//! `atune ask` and `atune tell` — the recoverable scripted handshake.
//!
//! The journal remains the coordination point, but a trial id is no longer
//! treated as authority to mutate a running record. A standalone `ask` writes
//! an atomic sibling session containing the storage, study, trial, worker,
//! owner epoch, and sampler identity before its
//! [`TrialCtx`](atune::objective::TrialCtx) is released.
//! `tell` reconstructs that exact operation and uses Study's durable
//! finalization outbox, so a process failure can be replayed safely.
//!
//! A child launched by `atune run` receives the same identity in
//! `ATUNE_STUDY`, `ATUNE_TRIAL`, `ATUNE_TRIAL_WORKER`,
//! `ATUNE_TRIAL_EPOCH`, and `ATUNE_SAMPLER`. Partial handoffs fail loudly;
//! `ATUNE_TRIAL` alone never falls back to raw storage writes.

use atune::atune_core::scheduler::ScriptedSchedulerCapability;
use atune::atune_core::storage::{
    FencedMutation, FencedMutationRequest, RenewRequest, TerminalOutcome, TrialLifecycleStorage,
    TrialOwnerToken,
};
use atune::exec::{ENV_STUDY, ENV_TRIAL, ENV_TRIAL_EPOCH, ENV_TRIAL_WORKER};
use atune::id::{StudyId, TrialId, WorkerId};
use atune::sampler::Sampler;
use atune::space::{Distribution, ParamSpec, SpacePolicy, SpaceSchema, dsl};
use atune::storage::{JournalStorage, Storage};
use atune::study::{Study, StudyConfig, StudyCreateOutcome, StudyLocator};
use atune::trial::TrialState;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::cli::{AskArgs, SamplerKind, TellArgs};
use crate::common::{
    self, CliError, CliResult, ENV_SAMPLER, ScriptSession, build_sampler,
    canonical_storage_identity, direction, locate_study, open_journal, parse_sampler_kind,
    read_session, resolve_study_path, study_name,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionSource {
    Pointer,
    Environment,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingSession {
    identity: ScriptSession,
    source: SessionSource,
}

/// Runs `atune ask`: sample one parameter and print its value.
///
/// # Errors
///
/// [`CliError::Usage`] for an incomplete/stale handoff or unsupported sampler;
/// [`CliError::Atune`] for DSL, lifecycle, storage, or sampler failures.
pub(crate) fn ask(args: &AskArgs) -> CliResult<()> {
    let path = resolve_study_path(args.study.clone())?;
    let (dist, open) = dsl::parse_growing(&args.spec)?;
    let storage = open_journal(&path)?;
    let pending = resolve_session_identity(&path)?;
    let sampler_kind = pending
        .as_ref()
        .map_or(args.sampler, |pending| pending.identity.sampler);
    let sampler = build_sampler(sampler_kind, None)?;
    reject_stateful_script_sampler(&sampler)?;

    let existing_id = locate_study(storage.as_ref())?;
    if pending.is_some() && existing_id.is_none() {
        return Err(CliError::usage(
            "scripted handoff names a study that does not exist in this journal",
        ));
    }
    if let Some(id) = existing_id {
        require_scripted_scheduler(&storage.study_config(id)?)?;
    }
    let study = if let Some(id) = existing_id {
        Study::builder()
            .storage(storage.clone())
            .sampler(Arc::clone(&sampler))
            .load(id)?
    } else {
        let mut cfg = StudyConfig::new(study_name(&path, args.study_name.as_deref()))
            .with_seed(args.seed)
            .with_directions([direction(args.maximize)])?
            .with_scheduler_capability(ScriptedSchedulerCapability::Nop);
        // An `open` spec declares the parameter: the fresh study gets a
        // one-parameter declared space, which is what lets `suggest_declared`
        // — the study-owned spelling — resolve it now and grow it later. A
        // closed spec keeps the historical caller-owned shape untouched.
        if open.is_some() {
            cfg = cfg.with_space(SpaceSchema::new([ParamSpec::new(
                args.name.clone(),
                dist.clone(),
            )?])?);
        }
        let id = match StudyLocator::new(&*storage).create_if_empty(cfg)? {
            StudyCreateOutcome::Created(id) => id,
            StudyCreateOutcome::Occupied => {
                return Err(CliError::usage(
                    "another process created the study while this ask was starting; rerun to join it",
                ));
            }
        };
        Study::builder()
            .storage(storage.clone())
            .sampler(Arc::clone(&sampler))
            .load(id)?
    };
    require_scripted_scheduler(study.config())?;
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
    println!("{value_text}");
    Ok(())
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
    validate_study_identity(study, &session)?;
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
            validate_live_owner(storage, &session)?;
            Ok(Some(session))
        }
        state if state.is_finished() && pending.source == SessionSource::Pointer => {
            // A prior tell may have committed and crashed before pointer cleanup.
            // Study recovery above has finished its outbox, so this stale local
            // convenience pointer can now be retired before starting new work.
            common::clear_session(path);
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
    renew_session(storage, session)?;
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
    reject_stateful_script_sampler(sampler)?;
    lifecycle(storage)?.fenced_mutate(FencedMutationRequest::new(
        session.token(),
        FencedMutation::WriteParams(vec![(name.to_owned(), dist.clone(), value)]),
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
    let storage = match canonical_storage_identity(path) {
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
    if let Err(error) = common::write_session(path, &session) {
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
fn handoff_token(ctx: &atune::objective::TrialCtx<'_>) -> CliResult<TrialOwnerToken> {
    if std::env::var_os("ATUNE_HANDOFF_TOKEN_FAIL").is_some() {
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

/// Runs `atune tell` through the same terminal outbox as normal Study work.
///
/// # Errors
///
/// [`CliError::Usage`] if no exact operation is available or objective arity
/// differs; [`CliError::Atune`] for lifecycle, callback, or storage failures.
pub(crate) fn tell(args: &TellArgs) -> CliResult<()> {
    let path = resolve_study_path(args.study.clone())?;
    let storage = open_journal(&path)?;
    let pending = resolve_session_identity(&path)?.ok_or_else(|| {
        CliError::usage(
            "no current trial: run `atune ask` first or inherit its complete owner handoff",
        )
    })?;
    let session = pending.identity;
    require_scripted_scheduler(&storage.study_config(session.study)?)?;
    let sampler = build_sampler(session.sampler, None)?;
    reject_stateful_script_sampler(&sampler)?;
    let study = Study::builder()
        .storage(storage.clone())
        .sampler(sampler)
        .load(session.study)?;
    study.recover_finalizations()?;
    validate_study_identity(&study, &session)?;

    let expected = study.config().directions().len();
    if args.values.len() != expected {
        return Err(CliError::usage(format!(
            "this study has {expected} objective(s); `tell` got {} value(s)",
            args.values.len()
        )));
    }
    let outcome = TerminalOutcome::Complete(args.values.clone());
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
        TrialState::Running => renew_session(&storage, &session)?,
        state if state.is_finished() => {
            // Idempotent retry after terminal commit but before pointer removal.
            // `finalize_owned` below validates the durable epoch/outcome record.
        }
        state => {
            return Err(CliError::usage(format!(
                "trial#{} is {state:?}, not running; there is nothing to tell",
                session.trial.get()
            )));
        }
    }
    study.finalize_owned(session.token(), outcome)?;

    if pending.source == SessionSource::Pointer {
        common::clear_session(&path);
    }
    let rendered: Vec<String> = args.values.iter().map(ToString::to_string).collect();
    eprintln!(
        "atune tell: trial#{} = {}",
        session.trial.get(),
        rendered.join(", ")
    );
    Ok(())
}

fn validate_study_identity(study: &Study, session: &ScriptSession) -> CliResult<()> {
    if session.study != study.id() {
        return Err(CliError::usage(format!(
            "session belongs to {}, not {}",
            session.study,
            study.id()
        )));
    }
    Ok(())
}

fn lifecycle(storage: &JournalStorage) -> CliResult<&dyn TrialLifecycleStorage> {
    storage.trial_lifecycle().ok_or_else(|| {
        atune::Error::Unsupported("scripted operation requires trial lifecycle support".into())
            .into()
    })
}

fn validate_live_owner(storage: &JournalStorage, session: &ScriptSession) -> CliResult<()> {
    let observed = lifecycle(storage)?.observe(session.trial)?;
    if observed.state() != TrialState::Running
        || observed.owner() != Some(session.worker)
        || observed.epoch() != session.epoch
    {
        return Err(CliError::usage(format!(
            "scripted handoff for trial#{} no longer owns worker {} epoch {}",
            session.trial.get(),
            session.worker,
            session.epoch
        )));
    }
    Ok(())
}

fn renew_session(storage: &JournalStorage, session: &ScriptSession) -> CliResult<()> {
    validate_live_owner(storage, session)?;
    lifecycle(storage)?.renew(RenewRequest::new(session.token(), now_millis()))?;
    Ok(())
}

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
        })
}

/// CLI samplers are deliberately the stateless Random/TPE/QMC set. Refuse a
/// future stateful addition until its state can be atomically coupled to each
/// cross-process parameter write instead of silently losing it.
fn reject_stateful_script_sampler(sampler: &Arc<dyn Sampler>) -> CliResult<()> {
    if sampler.state()?.is_some() {
        return Err(CliError::usage(
            "scripted ask/tell does not support stateful samplers; use `atune run`",
        ));
    }
    Ok(())
}

/// Refuses a study whose scheduler is not exactly the built-in no-op scheduler
/// that scripted `ask`/`tell` can reconstruct.
fn require_scripted_scheduler(config: &StudyConfig) -> CliResult<()> {
    match config.scheduler_capability() {
        Some(ScriptedSchedulerCapability::Nop) => Ok(()),
        Some(ScriptedSchedulerCapability::Unsupported) => Err(CliError::usage(
            "scripted ask/tell cannot reconstruct this study's pruning/stateful/custom scheduler",
        )),
        None => Err(CliError::usage(
            "scripted ask/tell refuses a legacy or ambiguous study without a scheduler capability marker",
        )),
    }
}

/// Reads a complete subprocess handoff when any identity environment variable
/// is present; otherwise reads the standalone atomic pointer.
fn resolve_session_identity(path: &Path) -> CliResult<Option<PendingSession>> {
    let names = [
        ENV_STUDY,
        ENV_TRIAL,
        ENV_TRIAL_WORKER,
        ENV_TRIAL_EPOCH,
        ENV_SAMPLER,
    ];
    let values = names.map(read_env);
    let mut parsed = Vec::with_capacity(names.len());
    for value in values {
        parsed.push(value?);
    }
    if parsed.iter().all(Option::is_none) {
        return Ok(read_session(path)?.map(|identity| PendingSession {
            identity,
            source: SessionSource::Pointer,
        }));
    }
    let required = |index: usize| -> CliResult<&str> {
        parsed[index].as_deref().ok_or_else(|| {
            CliError::usage(format!(
                "incomplete scripted handoff: `{}` is missing",
                names[index]
            ))
        })
    };
    let identity = ScriptSession {
        storage: canonical_storage_identity(path)?,
        study: StudyId::new(parse_env_u64(ENV_STUDY, required(0)?)?),
        trial: TrialId::new(parse_env_u64(ENV_TRIAL, required(1)?)?),
        worker: WorkerId::new(parse_env_u64(ENV_TRIAL_WORKER, required(2)?)?),
        epoch: parse_env_u64(ENV_TRIAL_EPOCH, required(3)?)?,
        sampler: parse_sampler_kind(required(4)?)?,
    };
    Ok(Some(PendingSession {
        identity,
        source: SessionSource::Environment,
    }))
}

fn read_env(name: &str) -> CliResult<Option<String>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(CliError::usage(format!("`{name}` is not valid Unicode")))
        }
    }
}

fn parse_env_u64(name: &str, value: &str) -> CliResult<u64> {
    value.trim().parse::<u64>().map_err(|_| {
        CliError::usage(format!(
            "`{name}` must be an unsigned integer, got {value:?}"
        ))
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "tests may panic on invalid built-in configuration"
)]
mod tests {
    use super::*;

    #[test]
    fn every_scripted_sampler_is_stateless() {
        for kind in [SamplerKind::Random, SamplerKind::Tpe, SamplerKind::Qmc] {
            let sampler = build_sampler(kind, None).unwrap();
            reject_stateful_script_sampler(&sampler).unwrap();
        }
    }
}
