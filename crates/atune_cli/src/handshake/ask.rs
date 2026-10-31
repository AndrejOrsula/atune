//! The `atune ask` command and its durable trial handoff.

use atune::atune_core::scheduler::ScriptedSchedulerCapability;
use atune::atune_core::storage::{
    FencedMutation, FencedMutationRequest, ParamWrite, TrialOwnerToken,
};
use atune::sampler::Sampler;
use atune::space::{Distribution, ParamSpec, SpacePolicy, SpaceSchema, dsl};
use atune::storage::{JournalStorage, Storage};
use atune::study::{Study, StudyConfig, StudyCreateOutcome, StudyLocator};
use atune::trial::TrialState;
use std::path::Path;
use std::sync::Arc;

use crate::cli::{AskArgs, SamplerKind};
use crate::common::{self, CliError, CliResult};

use super::pending_session::{self, PendingSession, SessionSource};
use super::session::{self, ScriptSession};

/// Runs `atune ask`: sample one parameter and print its value.
///
/// # Errors
///
/// [`CliError::Usage`] for an incomplete/stale handoff or unsupported sampler;
/// [`CliError::Atune`] for DSL, lifecycle, storage, or sampler failures.
pub(crate) fn ask(args: &AskArgs) -> CliResult<()> {
    let path = common::resolve_study_path(args.study.clone())?;
    let parsed = dsl::parse_growing(&args.spec)?;
    let dist = parsed.distribution;
    let open = parsed.open;
    let storage = common::open_journal(&path, &args.journal)?;
    let pending = pending_session::resolve_session_identity(&path)?;
    let sampler_kind = pending
        .as_ref()
        .map_or(args.sampler, |pending| pending.identity.sampler);
    let sampler = common::build_sampler(sampler_kind, None)?;
    pending_session::reject_stateful_script_sampler(&sampler)?;

    let existing_id = common::locate_study(storage.as_ref())?;
    if pending.is_some() && existing_id.is_none() {
        return Err(CliError::usage(
            "scripted handoff names a study that does not exist in this journal",
        ));
    }
    if let Some(id) = existing_id {
        pending_session::require_scripted_scheduler(&storage.study_config(id)?)?;
    }
    let study = if let Some(id) = existing_id {
        Study::builder()
            .storage(Arc::<JournalStorage>::clone(&storage))
            .sampler(Arc::clone(&sampler))
            .load(id)?
    } else {
        let mut cfg = StudyConfig::new(common::study_name(&path, args.study_name.as_deref()))
            .with_seed(args.seed)
            .with_directions([common::direction(args.maximize)])?
            .with_scheduler_capability(ScriptedSchedulerCapability::Nop);
        // An `open` spec declares the parameter: the fresh study gets a
        // one-parameter declared space, which is what lets `suggest_declared`
        // — the study-owned spelling — resolve it now and grow it later. A
        // closed spec keeps the historical caller-owned shape untouched.
        if open.is_some() {
            cfg = cfg.with_space(SpaceSchema::try_new([ParamSpec::try_new(
                args.name.clone(),
                dist.clone(),
            )?])?);
        }
        let id = match StudyLocator::new(&*storage).create_if_empty(cfg)? {
            StudyCreateOutcome::Created(id) => id,
            StudyCreateOutcome::Occupied => {
                return Err(CliError::Runtime(
                    "another process created the study while this ask was starting; rerun to join it".to_owned(),
                ));
            }
        };
        Study::builder()
            .storage(Arc::<JournalStorage>::clone(&storage))
            .sampler(Arc::clone(&sampler))
            .load(id)?
    };
    pending_session::require_scripted_scheduler(study.config())?;
    study.recover_finalizations()?;

    let declared_open = if let Some(open) = open {
        if study.policy_for(&args.name)?.is_none() {
            study.register_policy(&SpacePolicy::new().insert(args.name.clone(), open)?)?;
        }
        true
    } else {
        false
    };

    let value_text = match resolve_ask_target(&study, &path, &storage, pending)? {
        Some(session) => join_and_sample(&storage, &sampler, &study, &session, &args.name, &dist)?,
        None => create_and_sample(
            &study,
            sampler_kind,
            &path,
            &args.name,
            &dist,
            declared_open,
        )?,
    };

    // Only the value on stdout — a shell captures exactly this and nothing else.
    common::write_stdout(&format!("{value_text}\n"))
}

/// Resolves and validates a joined operation after Study recovery has run.
fn resolve_ask_target(
    study: &Study,
    path: &Path,
    storage: &JournalStorage,
    pending: Option<PendingSession>,
) -> CliResult<Option<ScriptSession>> {
    let Some(pending) = pending else {
        return Ok(None);
    };
    let session = pending.identity;
    pending_session::validate_study_identity(study, &session)?;
    let frozen = storage.get_trial(session.trial)?;
    if frozen.study != session.study {
        return Err(CliError::usage(format!(
            "session trial#{} belongs to {}, not {}",
            session.trial.get(),
            frozen.study,
            session.study
        )));
    }
    match frozen.state {
        TrialState::Running => {
            pending_session::validate_live_owner(storage, &session)?;
            Ok(Some(session))
        }
        state if state.is_finished() && pending.source == SessionSource::Pointer => {
            // A prior tell may have committed and crashed before pointer cleanup.
            // Study recovery above has finished its outbox, so this stale local
            // convenience pointer can now be retired before starting new work.
            session::clear_session(path, &session);
            Ok(None)
        }
        state => Err(CliError::usage(format!(
            "trial#{} is {state:?}, not the running operation named by the handoff",
            session.trial.get()
        ))),
    }
}

/// Samples onto an existing owner-fenced running trial.
fn join_and_sample(
    storage: &JournalStorage,
    sampler: &Arc<dyn Sampler>,
    study: &Study,
    session: &ScriptSession,
    name: &str,
    dist: &Distribution,
) -> CliResult<String> {
    pending_session::renew_session(storage, session)?;
    let frozen = storage.get_trial(session.trial)?;
    if let Some(existing) = frozen.params.get(name) {
        return Ok(common::render_value(
            frozen.distributions.get(name),
            existing,
        ));
    }

    let view = study.view()?;
    let meta = frozen.meta(study.config().seed());
    // Fixed at its own door: this path has no lease to interpose on, so it
    // widens here — sampling from, recording, and
    // rendering against the **live** range, never the caller's seed.
    let dist = study.live_distribution(name, dist)?;
    let value = sampler.sample_independent(&view, &meta, name, &dist)?;
    pending_session::reject_stateful_script_sampler(sampler)?;
    pending_session::lifecycle(storage)?.fenced_mutate(FencedMutationRequest::new(
        session.token(),
        FencedMutation::WriteParams(vec![ParamWrite {
            name: name.to_owned(),
            distribution: dist.clone(),
            value,
        }]),
    ))?;
    Ok(common::render_value(Some(&dist), &value))
}

/// Creates and durably hands off a fresh scripted operation.
fn create_and_sample(
    study: &Study,
    sampler_kind: SamplerKind,
    path: &Path,
    name: &str,
    dist: &Distribution,
    declared_open: bool,
) -> CliResult<String> {
    let mut ctx = study
        .ask()?
        .ok_or_else(|| CliError::usage("could not create a trial for this study"))?;

    // The claim is now followed immediately by a complete, durable handoff.
    // Everything before this point can safely return without an addressable
    // trial; everything after it either terminalizes or leaves this pointer
    // available for a later `ask`/`tell` retry.
    let token = match handoff_token(&ctx) {
        Ok(token) => token,
        Err(error) => {
            retire_failed_handoff(study, &mut ctx, &error)?;
            return Err(error);
        }
    };
    let storage = match session::canonical_storage_identity(path) {
        Ok(identity) => identity,
        Err(error) => {
            retire_failed_handoff(study, &mut ctx, &error)?;
            return Err(error);
        }
    };
    let session = ScriptSession {
        storage,
        study: study.id(),
        trial: token.trial_id(),
        worker: token.worker(),
        epoch: token.epoch(),
        sampler: sampler_kind,
    };
    if let Err(error) = session::write_session(path, &session) {
        retire_failed_handoff(study, &mut ctx, &error)?;
        return Err(error);
    }

    // The pointer is intentionally published before `suggest`: a sampler or
    // distribution fault can now be retried by joining this exact owner.
    //
    // An open spec resolves through the study-owned spelling — the study
    // declared the parameter at create, and a caller-owned range on a
    // policy-open parameter is exactly what the study refuses. A closed spec
    // keeps the caller-owned range it always had: a study `atune ask` creates
    // declares no space, so the caller's spec is the only source of bounds.
    let value = if declared_open {
        ctx.suggest_declared(name)?
    } else {
        ctx.suggest(name, dist)?
    };
    // The context is released only after the complete identity is fsync'd and
    // atomically renamed into place.
    drop(ctx);
    Ok(common::render_value(Some(dist), &value))
}

/// Obtains the owner token at the claim boundary.
///
/// Debug builds honour `ATUNE_HANDOFF_TOKEN_FAIL`, the CLI tests' fault
/// hook; release builds never read it.
fn handoff_token(ctx: &atune::objective::TrialCtx<'_>) -> CliResult<TrialOwnerToken> {
    if cfg!(debug_assertions) && std::env::var_os("ATUNE_HANDOFF_TOKEN_FAIL").is_some() {
        return Err(CliError::Atune(atune::Error::Storage(
            "injected scripted-handoff token failure".into(),
        )));
    }
    Ok(ctx.handoff_token()?)
}

/// Makes a failed pointer handoff diagnosable instead of leaving Running work.
fn retire_failed_handoff(
    study: &Study,
    ctx: &mut atune::objective::TrialCtx<'_>,
    cause: &CliError,
) -> CliResult<()> {
    study.tell_failed_recoverable(ctx, &format!("scripted handoff failed: {cause}"))?;
    Ok(())
}
