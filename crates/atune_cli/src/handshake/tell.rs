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
    let study = load_tell_study(&storage, &session, args.values.len())?;
    let outcome = TerminalOutcome::Complete(args.values.clone());
    validate_tell_trial(&storage, &session)?;
    study.finalize_owned(session.token(), outcome)?;

    if pending.source == SessionSource::Pointer {
        session::clear_session(&path, &session);
    }
    write_tell_result(&session, &args.values);
    Ok(())
}

fn load_tell_study(
    storage: &Arc<JournalStorage>,
    session: &session::ScriptSession,
    value_count: usize,
) -> CliResult<Study> {
    pending_session::require_scripted_scheduler(&storage.study_config(session.study)?)?;
    let sampler = common::build_sampler(session.sampler, None)?;
    pending_session::reject_stateful_script_sampler(sampler.as_ref())?;
    let study = Study::builder()
        .storage(Arc::<JournalStorage>::clone(storage))
        .sampler(sampler)
        .load(session.study)?;
    study.recover_finalizations()?;
    pending_session::validate_study_identity(&study, session)?;

    let expected = study.config().directions().len();
    if value_count != expected {
        return Err(CliError::usage(format!(
            "this study has {expected} objective(s); `tell` got {value_count} value(s)"
        )));
    }
    Ok(study)
}

fn validate_tell_trial(
    storage: &Arc<JournalStorage>,
    session: &session::ScriptSession,
) -> CliResult<()> {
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
        TrialState::Running => pending_session::renew_session(storage, session)?,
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
    Ok(())
}

fn write_tell_result(session: &session::ScriptSession, values: &[f64]) {
    let rendered: Vec<String> = values.iter().map(ToString::to_string).collect();
    common::write_stderr_line(&format!(
        "atune tell: trial#{} = {}",
        session.trial.get(),
        rendered.join(", ")
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::SamplerKind;
    use atune::atune_core::scheduler::ScriptedSchedulerCapability;
    use atune::id::{StudyId, WorkerId};
    use atune::study::StudyConfig;
    use std::path::Path;

    fn trial_fixture(
        path: &Path,
        terminal_state: Option<TrialState>,
    ) -> (Arc<JournalStorage>, session::ScriptSession) {
        let storage = Arc::new(JournalStorage::try_new(path).unwrap());
        let study = Study::builder()
            .storage(Arc::<JournalStorage>::clone(&storage))
            .create(
                StudyConfig::new("tell-validation")
                    .with_scheduler_capability(ScriptedSchedulerCapability::Nop),
            )
            .unwrap();
        let ctx = study.ask().unwrap().unwrap();
        let token = ctx.handoff_token().unwrap();
        let (trial, worker, epoch) = match terminal_state {
            Some(TrialState::Complete) => {
                study.tell(ctx, 1.0.into()).unwrap();
                (token.trial_id(), token.worker(), token.epoch())
            }
            Some(TrialState::Waiting) => {
                drop(ctx);
                let waiting = storage.create_trial(study.id(), None).unwrap();
                (waiting.id, WorkerId::new(0), 0)
            }
            None => {
                drop(ctx);
                (token.trial_id(), token.worker(), token.epoch())
            }
            Some(state) => panic!("unsupported fixture state: {state:?}"),
        };
        let identity = session::ScriptSession {
            storage: session::canonical_storage_identity(path).unwrap(),
            study: study.id(),
            trial,
            worker,
            epoch,
            sampler: SamplerKind::Random,
        };
        (storage, identity)
    }

    #[test]
    fn validation_renews_a_running_trial_owner() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("study.atj");
        let (storage, identity) = trial_fixture(&path, None);

        validate_tell_trial(&storage, &identity).unwrap();
        assert_eq!(
            storage.get_trial(identity.trial).unwrap().state,
            TrialState::Running
        );
    }

    #[test]
    fn validation_rejects_a_trial_from_another_study() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("study.atj");
        let (storage, mut identity) = trial_fixture(&path, None);
        identity.study = StudyId::new(identity.study.get() + 1);

        let error = validate_tell_trial(&storage, &identity).unwrap_err();

        assert!(matches!(error, CliError::Usage(_)), "{error:?}");
        assert!(error.to_string().contains(&format!(
            "session trial#{} belongs to",
            identity.trial.get()
        )));
    }

    #[test]
    fn validation_allows_retry_after_terminal_commit() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("study.atj");
        let (storage, identity) = trial_fixture(&path, Some(TrialState::Complete));

        validate_tell_trial(&storage, &identity).unwrap();
    }

    #[test]
    fn validation_rejects_a_waiting_trial() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("study.atj");
        let (storage, identity) = trial_fixture(&path, Some(TrialState::Waiting));

        let error = validate_tell_trial(&storage, &identity).unwrap_err();

        assert!(matches!(error, CliError::Usage(_)), "{error:?}");
        assert!(error.to_string().contains(&format!(
            "trial#{} is Waiting, not running; there is nothing to tell",
            identity.trial.get()
        )));
    }
}
