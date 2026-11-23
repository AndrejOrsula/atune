//! The `atune ask` command and its durable trial handoff.

use atune::atune_core::scheduler::ScriptedSchedulerCapability;
use atune::atune_core::storage::{
    FencedMutation, FencedMutationRequest, ParamWrite, TrialOwnerToken,
};
use atune::id::StudyId;
use atune::sampler::Sampler;
use atune::space::dsl::GrowingDistribution;
use atune::space::{Distribution, Open, ParamSpec, ParamValue, SpacePolicy, SpaceSchema, dsl};
use atune::storage::{JournalStorage, Storage};
use atune::study::{Study, StudyConfig, StudyCreateOutcome, StudyLocator, StudyView};
use atune::trial::{TrialMeta, TrialState};
use std::path::Path;
use std::sync::Arc;

use crate::cli::{AskArgs, SamplerKind};
use crate::common::{self, CliError, CliResult};

use super::pending_session::{self, PendingSession, SessionSource};
use super::session::{self, ScriptSession};
use atune::objective::TrialCtx;
use std::env;

/// Runs `atune ask`: sample one parameter and print its value.
///
/// # Errors
///
/// [`CliError::Usage`] for an incomplete/stale handoff or unsupported sampler;
/// [`CliError::Atune`] for DSL, lifecycle, storage, or sampler failures.
pub(crate) fn ask(args: &AskArgs) -> CliResult<()> {
    let path = common::resolve_study_path(args.study.clone())?;
    let parsed = dsl::parse_growing(&args.spec)?;
    let storage = common::open_journal(&path, &args.journal)?;
    let (pending, sampler_kind, sampler) = scripted_sampler(args.sampler, &path, &storage)?;
    let study = open_study(args, &path, &storage, pending.is_some(), &sampler, &parsed)?;
    let dist = parsed.distribution;
    let declared_open = declare_open(&study, &args.name, parsed.open)?;

    let value_text = resolve_ask_target(&study, &path, &storage, pending)?.map_or_else(
        || {
            create_and_sample(
                &study,
                sampler_kind,
                &path,
                &args.name,
                &dist,
                declared_open,
            )
        },
        |session| {
            join_and_sample(
                &storage,
                sampler.as_ref(),
                &study,
                &session,
                &args.name,
                &dist,
            )
        },
    )?;

    // Only the value on stdout — a shell captures exactly this and nothing else.
    common::write_stdout(&format!("{value_text}\n"))
}

/// Reads the handoff beside `path` and builds the sampler it names, else
/// `requested`, over the journal's stored search space when it has one, so a
/// grid child of `atune run` rebuilds its parent's grid.
///
/// A stateful sampler is refused unless the handoff is a child's environment
/// handoff from `atune run`: only that joins without ever creating a trial,
/// and its draw is checked to leave the sampler state alone instead.
fn scripted_sampler(
    requested: SamplerKind,
    path: &Path,
    storage: &JournalStorage,
) -> CliResult<(Option<PendingSession>, SamplerKind, Arc<dyn Sampler>)> {
    let pending = pending_session::resolve_session_identity(path)?;
    let kind = pending
        .as_ref()
        .map_or(requested, |pending| pending.identity.sampler);
    let stored = common::locate_study(storage)?
        .map(|id| storage.study_config(id))
        .transpose()?;
    let sampler = common::build_sampler(kind, stored.as_ref().and_then(StudyConfig::space))?;
    if pending
        .as_ref()
        .is_none_or(|pending| pending.source != SessionSource::Environment)
    {
        pending_session::reject_stateful_script_sampler(sampler.as_ref())?;
    }
    Ok((pending, kind, sampler))
}

/// Opens the journal's study for a scripted operation, creating it unless a
/// handoff (`joining`) names it, then checks its scheduler and recovers its
/// pending finalizations.
fn open_study(
    args: &AskArgs,
    path: &Path,
    storage: &Arc<JournalStorage>,
    joining: bool,
    sampler: &Arc<dyn Sampler>,
    parsed: &GrowingDistribution,
) -> CliResult<Study> {
    let existing_id = common::locate_study(storage.as_ref())?;
    if joining && existing_id.is_none() {
        return Err(CliError::usage(
            "scripted handoff names a study that does not exist in this journal".to_owned(),
        ));
    }
    let id = study_id(args, path, storage, existing_id, parsed)?;
    let study = Study::builder()
        .storage(Arc::<JournalStorage>::clone(storage))
        .sampler(Arc::clone(sampler))
        .load(id)?;
    pending_session::require_scripted_scheduler(study.config())?;
    study.recover_finalizations()?;
    Ok(study)
}

/// The existing study, once its stored scheduler marker is one scripted
/// ask/tell can reconstruct, else a freshly created one.
fn study_id(
    args: &AskArgs,
    path: &Path,
    storage: &JournalStorage,
    existing_id: Option<StudyId>,
    parsed: &GrowingDistribution,
) -> CliResult<StudyId> {
    match existing_id {
        Some(id) => {
            pending_session::require_scripted_scheduler(&storage.study_config(id)?)?;
            Ok(id)
        }
        None => create_study(args, path, storage, parsed),
    }
}

/// Creates the fresh study a first `ask` names, with the no-op scheduler
/// marker scripted ask/tell can reconstruct.
fn create_study(
    args: &AskArgs,
    path: &Path,
    storage: &JournalStorage,
    parsed: &GrowingDistribution,
) -> CliResult<StudyId> {
    let mut cfg = StudyConfig::new(common::study_name(path, args.study_name.as_deref()))
        .with_seed(args.seed)
        .with_directions([common::direction(args.maximize)])?
        .with_scheduler_capability(ScriptedSchedulerCapability::Nop);
    // An `open` spec declares the parameter: the fresh study gets a
    // one-parameter declared space, which is what lets `suggest_declared`
    // — the study-owned spelling — resolve it now and grow it later. A
    // closed spec keeps the historical caller-owned shape untouched.
    if parsed.open.is_some() {
        cfg = cfg.with_space(SpaceSchema::try_new([ParamSpec::try_new(
            args.name.clone(),
            parsed.distribution.clone(),
        )?])?);
    }
    match StudyLocator::new(storage).create_if_empty(cfg)? {
        StudyCreateOutcome::Created(id) => Ok(id),
        StudyCreateOutcome::Occupied => Err(CliError::Runtime(
            "another process created the study while this ask was starting; rerun to join it"
                .to_owned(),
        )),
    }
}

/// Registers an `open` spec's policy for `name` unless the study already holds
/// one; returns whether the spec was open.
fn declare_open(study: &Study, name: &str, open: Option<Open>) -> CliResult<bool> {
    let Some(open) = open else {
        return Ok(false);
    };
    if study.policy_for(name)?.is_none() {
        study.register_policy(&SpacePolicy::new().insert(name.to_owned(), open)?)?;
    }
    Ok(true)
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
    sampler: &dyn Sampler,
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
    let value = draw_independent(sampler, &view, &meta, name, &dist)?;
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

/// Draws `name` outside any relative space, refusing a draw that changed the
/// sampler's state: the joined write carries only the parameter.
fn draw_independent(
    sampler: &dyn Sampler,
    view: &StudyView,
    meta: &TrialMeta,
    name: &str,
    dist: &Distribution,
) -> CliResult<ParamValue> {
    let before = sampler.state()?;
    let value = sampler.sample_independent(view, meta, name, dist)?;
    pending_session::reject_state_change(sampler, before.as_ref())?;
    Ok(value)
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
        .ok_or_else(|| CliError::usage("could not create a trial for this study".to_owned()))?;
    publish_handoff(study, &mut ctx, sampler_kind, path)?;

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
    // published exclusively, never over another `ask`'s pointer.
    drop(ctx);
    Ok(common::render_value(Some(dist), &value))
}

fn publish_handoff(
    study: &Study,
    ctx: &mut TrialCtx<'_>,
    sampler_kind: SamplerKind,
    path: &Path,
) -> CliResult<()> {
    // The claim is now followed immediately by a complete, durable handoff.
    // Everything before this point can safely return without an addressable
    // trial; everything after it either terminalizes or leaves this pointer
    // available for a later `ask`/`tell` retry.
    let token = match handoff_token(ctx) {
        Ok(token) => token,
        Err(error) => {
            retire_failed_handoff(study, ctx, &error)?;
            return Err(error);
        }
    };
    let storage = match session::canonical_storage_identity(path) {
        Ok(identity) => identity,
        Err(error) => {
            retire_failed_handoff(study, ctx, &error)?;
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
        retire_failed_handoff(study, ctx, &error)?;
        return Err(error);
    }
    Ok(())
}

/// Obtains the owner token at the claim boundary.
///
/// Debug builds honour `ATUNE_HANDOFF_TOKEN_FAIL`, the CLI tests' fault
/// hook; release builds never read it.
fn handoff_token(ctx: &TrialCtx<'_>) -> CliResult<TrialOwnerToken> {
    if cfg!(debug_assertions) && env::var_os("ATUNE_HANDOFF_TOKEN_FAIL").is_some() {
        return Err(CliError::Atune(atune::Error::Storage(
            "injected scripted-handoff token failure".into(),
        )));
    }
    Ok(ctx.handoff_token()?)
}

/// Makes a failed pointer handoff diagnosable instead of leaving Running work.
fn retire_failed_handoff(study: &Study, ctx: &mut TrialCtx<'_>, cause: &CliError) -> CliResult<()> {
    study.tell_failed_recoverable(ctx, &format!("scripted handoff failed: {cause}"))?;
    Ok(())
}
