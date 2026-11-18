//! The `atune tell` command and its terminal-outbox retry path.

use atune::atune_core::storage::TerminalOutcome;
use atune::storage::{JournalStorage, Storage};
use atune::study::Study;
use atune::trial::TrialState;
use std::sync::Arc;

use crate::cli::TellArgs;
use crate::common::{self, CliError, CliResult};

use super::pending_session::{self, SessionSource};
use super::session;

/// Runs `atune tell` through the same terminal outbox as normal Study work.
///
/// # Errors
///
/// [`CliError::Usage`] if no exact operation is available or objective arity
/// differs; [`CliError::Atune`] for lifecycle, callback, or storage failures.
pub(crate) fn tell(args: &TellArgs) -> CliResult<()> {
    let path = common::resolve_study_path(args.study.clone())?;
    let storage = common::open_journal(&path, &args.journal)?;
    let pending = pending_session::resolve_session_identity(&path)?.ok_or_else(|| {
        CliError::usage(
            "no current trial: run `atune ask` first or inherit its complete owner handoff"
                .to_owned(),
        )
    })?;
    let session = pending.identity;
    pending_session::require_scripted_scheduler(&storage.study_config(session.study)?)?;
    let sampler = common::build_sampler(session.sampler, None)?;
    pending_session::reject_stateful_script_sampler(sampler.as_ref())?;
    let study = Study::builder()
        .storage(Arc::<JournalStorage>::clone(&storage))
        .sampler(sampler)
        .load(session.study)?;
    study.recover_finalizations()?;
    pending_session::validate_study_identity(&study, &session)?;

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
        TrialState::Running => pending_session::renew_session(&storage, &session)?,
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
        session::clear_session(&path, &session);
    }
    let rendered: Vec<String> = args.values.iter().map(ToString::to_string).collect();
    common::write_stderr_line(&format!(
        "atune tell: trial#{} = {}",
        session.trial.get(),
        rendered.join(", ")
    ));
    Ok(())
}
