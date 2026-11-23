//! Parsed handoff identity and shared owner-lifecycle checks for `ask` and `tell`.

use atune::atune_core::scheduler::ScriptedSchedulerCapability;
use atune::atune_core::storage::{RenewRequest, TrialLifecycleStorage};
use atune::exec::{ENV_STUDY, ENV_TRIAL, ENV_TRIAL_EPOCH, ENV_TRIAL_WORKER};
use atune::id::{StudyId, TrialId, WorkerId};
use atune::sampler::{Sampler, SamplerState};
use atune::storage::JournalStorage;
use atune::study::{Study, StudyConfig};
use atune::trial::TrialState;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::common::{CliError, CliResult, ENV_SAMPLER};

use super::session::{self, ScriptSession};
use std::env;
use std::env::VarError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SessionSource {
    Pointer,
    Environment,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PendingSession {
    pub(super) identity: ScriptSession,
    pub(super) source: SessionSource,
}

pub(super) fn validate_study_identity(study: &Study, session: &ScriptSession) -> CliResult<()> {
    if session.study != study.id() {
        return Err(CliError::usage(format!(
            "session belongs to {}, not {}",
            session.study,
            study.id()
        )));
    }
    Ok(())
}

pub(super) fn lifecycle(storage: &JournalStorage) -> CliResult<&dyn TrialLifecycleStorage> {
    use atune::storage::Storage as _;

    storage.trial_lifecycle().ok_or_else(|| {
        atune::Error::Unsupported("scripted operation requires trial lifecycle support".into())
            .into()
    })
}

pub(super) fn validate_live_owner(
    storage: &JournalStorage,
    session: &ScriptSession,
) -> CliResult<()> {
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

pub(super) fn renew_session(storage: &JournalStorage, session: &ScriptSession) -> CliResult<()> {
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

/// Scripted ask/tell runs only samplers that keep no state between
/// invocations (Random, TPE, QMC, GP-EI): refuse a stateful one (CMA-ES)
/// until its state can be atomically coupled to each cross-process parameter
/// write instead of silently losing it.
pub(super) fn reject_stateful_script_sampler(sampler: &dyn Sampler) -> CliResult<()> {
    if sampler.state()?.is_some() {
        return Err(stateful_sampler_error());
    }
    Ok(())
}

/// A joined `ask` writes only the parameter it drew, so its draw must leave
/// the sampler state exactly as `before`: CMA-ES draws a parameter
/// outside its relative space from the seeded `Random` stream, which touches
/// none of its state; a draw that changes state is refused before the write.
pub(super) fn reject_state_change(
    sampler: &dyn Sampler,
    before: Option<&SamplerState>,
) -> CliResult<()> {
    if sampler.state()?.as_ref() != before {
        return Err(stateful_sampler_error());
    }
    Ok(())
}

/// The refusal both stateful-sampler checks report.
fn stateful_sampler_error() -> CliError {
    CliError::usage(
        "scripted ask/tell does not support stateful samplers; use `atune run`".to_owned(),
    )
}

/// Refuses a study whose scheduler is not exactly the built-in no-op scheduler
/// that scripted `ask`/`tell` can reconstruct.
pub(super) fn require_scripted_scheduler(config: &StudyConfig) -> CliResult<()> {
    match config.scheduler_capability() {
        Some(ScriptedSchedulerCapability::Nop) => Ok(()),
        Some(ScriptedSchedulerCapability::Unsupported) => Err(CliError::usage(
            "scripted ask/tell cannot reconstruct this study's pruning/stateful/custom scheduler".to_owned(),
        )),
        Some(_) => reject_unrecognized_scheduler_capability(),
        None => Err(CliError::usage(
            "scripted ask/tell refuses a legacy or ambiguous study without a scheduler capability marker".to_owned(),
        )),
    }
}

/// Rejects a capability marker added after this CLI was compiled.
fn reject_unrecognized_scheduler_capability() -> CliResult<()> {
    Err(CliError::usage(
        "scripted ask/tell cannot reconstruct this study's pruning/stateful/custom scheduler"
            .to_owned(),
    ))
}

/// Reads a complete subprocess handoff when any identity environment variable
/// is present; otherwise reads the standalone atomic pointer.
pub(super) fn resolve_session_identity(path: &Path) -> CliResult<Option<PendingSession>> {
    let names = [
        ENV_STUDY,
        ENV_TRIAL,
        ENV_TRIAL_WORKER,
        ENV_TRIAL_EPOCH,
        ENV_SAMPLER,
    ];
    let parsed: Vec<_> = names.into_iter().map(read_env).collect::<CliResult<_>>()?;
    if parsed.iter().all(Option::is_none) {
        return Ok(session::read_session(path)?.map(|identity| PendingSession {
            identity,
            source: SessionSource::Pointer,
        }));
    }
    Ok(Some(parse_environment_session(path, &names, &parsed)?))
}

fn parse_environment_session(
    path: &Path,
    names: &[&str],
    parsed: &[Option<String>],
) -> CliResult<PendingSession> {
    let storage = session::canonical_storage_identity(path)?;
    let (study, trial, worker) = parse_session_ids(names, parsed)?;
    let identity = ScriptSession {
        storage,
        study,
        trial,
        worker,
        epoch: parse_env_u64(
            ENV_TRIAL_EPOCH,
            required_environment_value(names, parsed, 3)?,
        )?,
        sampler: session::parse_sampler_kind(required_environment_value(names, parsed, 4)?)?,
    };
    Ok(PendingSession {
        identity,
        source: SessionSource::Environment,
    })
}

fn parse_session_ids(
    names: &[&str],
    parsed: &[Option<String>],
) -> CliResult<(StudyId, TrialId, WorkerId)> {
    let study = StudyId::new(parse_env_u64(
        ENV_STUDY,
        required_environment_value(names, parsed, 0)?,
    )?);
    let trial = TrialId::new(parse_env_u64(
        ENV_TRIAL,
        required_environment_value(names, parsed, 1)?,
    )?);
    let worker = WorkerId::new(parse_env_u64(
        ENV_TRIAL_WORKER,
        required_environment_value(names, parsed, 2)?,
    )?);
    Ok((study, trial, worker))
}

fn required_environment_value<'a>(
    names: &[&str],
    parsed: &'a [Option<String>],
    index: usize,
) -> CliResult<&'a str> {
    parsed[index].as_deref().ok_or_else(|| {
        CliError::usage(format!(
            "incomplete scripted handoff: `{}` is missing",
            names[index]
        ))
    })
}

fn read_env(name: &str) -> CliResult<Option<String>> {
    match env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(VarError::NotPresent) => Ok(None),
        Err(VarError::NotUnicode(_)) => {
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
