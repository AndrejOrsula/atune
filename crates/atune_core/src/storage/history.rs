//! Appending finished history through the trial lifecycle capability.
//!
//! [`append_terminal_trial`] adds one already-terminal [`FrozenTrial`] to a
//! study without evaluating an objective: no sampler draws, queue consumption,
//! scheduler reports, or objective calls occur. It is the backend-neutral
//! sequence behind bindings' `add_trial`: hold study finalization, reserve,
//! claim, write fenced side data, commit the terminal outcome, and advance the
//! empty outbox to `Done`.
//!
//! It differs from [`ImportBatch`](super::ImportBatch) publication
//! deliberately. Import runs inside a backend transaction or shadow state,
//! uses unowned lifecycle calls, and reports incompatible records as skips.
//! History appends run against live storage, so every write is fenced by a
//! held finalization token and every error is returned.

use crate::clock::Clock;
use crate::error::{Error, Result};
use crate::id::{StudyId, WorkerId};
use crate::pareto;
use crate::pareto::{CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, TrialConstraints};
use crate::storage::outbox::OutboxKey;
use crate::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest,
    FinalizationAcquireRequest, FinalizationIntent, FinalizationToken, OutboxAdvanceRequest,
    OutboxPhase, ParamWrite, ReservationOutcome, ReserveAndCreateRequest, StateBlob, Storage,
    TerminalOutcome, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
};
use crate::telemetry::OperationId;
use crate::trial::{FrozenTrial, TrialState};

/// Appends one finished trial as new history in `study`.
///
/// The trial's source id, number, study, and timestamps are ignored: the
/// destination assigns a new trial id and number, and the claim heartbeat is
/// read from `clock`. Its parameters (each with its distribution),
/// canonical constraint vector, user attributes, intermediates, and terminal
/// outcome are written in that order through the owned lifecycle calls while
/// the study's finalization ownership is held. Only
/// [`Complete`](TrialState::Complete), [`Pruned`](TrialState::Pruned), and
/// [`Failed`](TrialState::Failed) trials are terminal history.
///
/// Callers validate the trial against the study (objective arity, parameter
/// compatibility, attribute keys) before calling; this function only refuses
/// records it cannot write.
///
/// Finalization ownership is always released, including after a failure. A
/// failure after the claim but before the terminal commit leaves the new
/// trial [`Failed`](TrialState::Failed) with an `"add_trial aborted: …"`
/// reason; a trial whose terminal commit already succeeded is never
/// overwritten.
///
/// # Errors
///
/// - [`Error::Unsupported`] when `storage` has no trial lifecycle capability.
/// - [`Error::Conflict`] when a parameter has no distribution, a complete
///   trial has no values, the trial is not terminal, the constraint vector is
///   longer than `u32::MAX`, or the unbounded reservation reports exhaustion.
/// - [`Error::LostRace`] when the claim failed and its reservation was
///   already gone.
/// - [`Error::Storage`] naming both errors when the operation and its cleanup
///   (abandon, failed terminal, or finalization release) both failed.
/// - Any error from the backend's lifecycle calls.
pub fn append_terminal_trial(
    storage: &dyn Storage,
    study: StudyId,
    trial: &FrozenTrial,
    clock: &dyn Clock,
) -> Result<()> {
    let lifecycle = storage
        .trial_lifecycle()
        .ok_or_else(|| Error::Unsupported("add_trial requires lifecycle storage".into()))?;
    let owner = lifecycle.acquire_finalization(FinalizationAcquireRequest::new(study))?;
    let result = append_owned(storage, lifecycle, owner, study, trial, clock);
    // No return before release, even if reservation, writes, cleanup, or outbox
    // advancement failed. Report both errors when release also fails.
    let release = lifecycle.release_finalization(owner);
    match (result, release) {
        (Ok(()), result) | (result, Ok(())) => result,
        (Err(error), Err(cleanup)) => Err(cleanup_error(&error, &cleanup)),
    }
}

fn append_owned(
    storage: &dyn Storage,
    lifecycle: &dyn TrialLifecycleStorage,
    owner: FinalizationToken,
    study: StudyId,
    trial: &FrozenTrial,
    clock: &dyn Clock,
) -> Result<()> {
    let params = history_params(trial)?;
    let token = claim_history_trial(lifecycle, study, params, clock)?;
    if let Err(error) = write_history(lifecycle, owner, token, study, trial) {
        return cleanup_failed_history(storage, lifecycle, owner, token, error);
    }
    Ok(())
}

fn history_params(trial: &FrozenTrial) -> Result<Vec<ParamWrite>> {
    trial
        .params
        .iter()
        .map(|(name, value)| {
            let distribution = trial.distributions.get(name).ok_or_else(|| {
                Error::Conflict(format!("history parameter {name:?} has no distribution"))
            })?;
            Ok(ParamWrite {
                name: name.clone(),
                distribution: distribution.clone(),
                value: *value,
            })
        })
        .collect()
}

fn claim_history_trial(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    params: Vec<ParamWrite>,
    clock: &dyn Clock,
) -> Result<TrialOwnerToken> {
    let reservation =
        match lifecycle.reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))? {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => {
                return Err(Error::Conflict(
                    "unbounded history reservation was exhausted".into(),
                ));
            }
        };
    match lifecycle.claim(
        ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(0),
            clock.now_millis(),
        )
        .with_params(params),
    ) {
        Ok(token) => Ok(token),
        Err(error) => {
            let cleanup = lifecycle.abandon(AbandonRequest::new(
                reservation,
                format!("add_trial claim failed: {error}"),
            ));
            match cleanup {
                Ok(true) => Err(error),
                Ok(false) => Err(Error::LostRace),
                Err(cleanup) => Err(cleanup_error(&error, &cleanup)),
            }
        }
    }
}

fn cleanup_failed_history(
    storage: &dyn Storage,
    lifecycle: &dyn TrialLifecycleStorage,
    owner: FinalizationToken,
    token: TrialOwnerToken,
    error: Error,
) -> Result<()> {
    // A terminal operation can have committed before outbox advancement
    // fails. Never overwrite a committed complete/pruned record with Failed.
    let cleanup = || -> Result<()> {
        if storage.get_trial(token.trial_id())?.state == TrialState::Running {
            let key = lifecycle.terminal_with_intent_owned(
                owner,
                TerminalRequest::new(
                    token,
                    TerminalOutcome::Failed(format!("add_trial aborted: {error}")),
                ),
                FinalizationIntent::default(),
            )?;
            finish_empty_outbox(lifecycle, owner, key)?;
        }
        Ok(())
    };
    match cleanup() {
        Ok(()) => Err(error),
        Err(cleanup) => Err(cleanup_error(&error, &cleanup)),
    }
}

fn write_history(
    lifecycle: &dyn TrialLifecycleStorage,
    owner: FinalizationToken,
    token: TrialOwnerToken,
    study: StudyId,
    trial: &FrozenTrial,
) -> Result<()> {
    write_history_constraints(lifecycle, owner, token, study, trial)?;
    write_history_attrs(lifecycle, owner, token, trial)?;
    write_history_intermediates(lifecycle, owner, token, trial)?;
    let outcome = history_outcome(trial)?;
    let key = lifecycle.terminal_with_intent_owned(
        owner,
        TerminalRequest::new(token, outcome),
        FinalizationIntent::default(),
    )?;
    finish_empty_outbox(lifecycle, owner, key)
}

fn write_history_constraints(
    lifecycle: &dyn TrialLifecycleStorage,
    owner: FinalizationToken,
    token: TrialOwnerToken,
    study: StudyId,
    trial: &FrozenTrial,
) -> Result<()> {
    if !trial.constraints.is_empty() {
        let blob = StateBlob::encode(
            CONSTRAINT_BLOB_KIND,
            CONSTRAINT_BLOB_VERSION,
            &TrialConstraints::new(trial.constraints.clone()),
        )?;
        let arity = u32::try_from(trial.constraints.len())
            .map_err(|_| Error::Conflict("too many constraints".into()))?;
        lifecycle.mutate_owned(
            owner,
            FencedMutationRequest::new(
                token,
                FencedMutation::PutConstraints {
                    scope: pareto::constraint_scope(study, token.trial_id()),
                    blob,
                    arity,
                },
            ),
        )?;
    }
    Ok(())
}

fn write_history_attrs(
    lifecycle: &dyn TrialLifecycleStorage,
    owner: FinalizationToken,
    token: TrialOwnerToken,
    trial: &FrozenTrial,
) -> Result<()> {
    for (key, value) in &trial.user_attrs {
        lifecycle.mutate_owned(
            owner,
            FencedMutationRequest::new(
                token,
                FencedMutation::SetUserAttr {
                    key: key.clone(),
                    value: value.clone(),
                },
            ),
        )?;
    }
    Ok(())
}

fn write_history_intermediates(
    lifecycle: &dyn TrialLifecycleStorage,
    owner: FinalizationToken,
    token: TrialOwnerToken,
    trial: &FrozenTrial,
) -> Result<()> {
    for intermediate in &trial.intermediates {
        lifecycle.mutate_owned(
            owner,
            FencedMutationRequest::new(
                token,
                FencedMutation::Report {
                    step: intermediate.step,
                    values: intermediate.values.clone(),
                },
            ),
        )?;
    }
    Ok(())
}

/// The terminal outcome a terminal history record commits; a pruned record
/// keeps its objective values.
fn history_outcome(trial: &FrozenTrial) -> Result<TerminalOutcome> {
    Ok(match trial.state {
        TrialState::Complete => TerminalOutcome::Complete(
            trial
                .values
                .clone()
                .ok_or_else(|| Error::Conflict("complete history requires values".into()))?,
        ),
        TrialState::Pruned => TerminalOutcome::Pruned(trial.values.clone()),
        TrialState::Failed => TerminalOutcome::Failed(trial.error.clone().unwrap_or_default()),
        _ => return Err(Error::Conflict("history must be terminal".into())),
    })
}

/// History has no callbacks or external effects: advance its empty outbox
/// through every phase to `Done` under the held finalization token.
fn finish_empty_outbox(
    lifecycle: &dyn TrialLifecycleStorage,
    owner: FinalizationToken,
    key: OutboxKey,
) -> Result<()> {
    for phase in OutboxPhase::BEFORE_DONE {
        lifecycle.advance_outbox_owned(
            owner,
            OutboxAdvanceRequest::new(key, phase),
            OperationId::NONE,
        )?;
    }
    Ok(())
}

fn cleanup_error(error: &Error, cleanup: &Error) -> Error {
    Error::Storage(format!(
        "add_trial failed ({error}); cleanup failed ({cleanup})"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ManualClock;
    use crate::id::{TrialId, TrialNumber};
    use crate::pareto;
    use crate::space::{Distribution, ParamValue};
    use crate::storage::MemStorage;
    use crate::storage::lifecycle::{
        AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest, LeaseObservation,
        RenewRequest, ReservationOutcome, ReserveAndCreateRequest, TerminalRequest,
        TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
    };
    use crate::study::StudyConfig;
    #[cfg(feature = "system")]
    use crate::test_support::TempDir;
    use crate::trial::Intermediate;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[derive(Clone, Copy)]
    enum AbandonBehavior {
        Return(bool),
        Fail,
    }

    struct ClaimLifecycle {
        reservation: ReservationOutcome,
        abandon: AbandonBehavior,
        abandoned: AtomicBool,
    }

    impl TrialLifecycleStorage for ClaimLifecycle {
        fn reserve_and_create_if_budget(
            &self,
            _request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            Ok(self.reservation)
        }

        fn abandon(&self, _request: AbandonRequest) -> Result<bool> {
            self.abandoned.store(true, Ordering::SeqCst);
            match self.abandon {
                AbandonBehavior::Return(abandoned) => Ok(abandoned),
                AbandonBehavior::Fail => Err(Error::Unsupported("abandon refused".into())),
            }
        }

        fn observe(&self, _trial: TrialId) -> Result<LeaseObservation> {
            Err(Error::Unsupported("unexpected lease observation".into()))
        }

        fn claim(&self, _request: ClaimRequest) -> Result<TrialOwnerToken> {
            Err(Error::Conflict("claim refused".into()))
        }

        fn renew(&self, _request: RenewRequest) -> Result<LeaseObservation> {
            Err(Error::Unsupported("unexpected lease renewal".into()))
        }

        fn fail_stale(&self, _request: FailStaleRequest) -> Result<bool> {
            Err(Error::Unsupported("unexpected stale lease failure".into()))
        }

        fn fenced_mutate(&self, _request: FencedMutationRequest) -> Result<()> {
            Err(Error::Unsupported("unexpected fenced mutation".into()))
        }

        fn terminal(&self, _request: TerminalRequest) -> Result<()> {
            Err(Error::Unsupported("unexpected terminal transition".into()))
        }
    }

    fn claim_lifecycle(
        reservation: ReservationOutcome,
        abandon: AbandonBehavior,
    ) -> ClaimLifecycle {
        ClaimLifecycle {
            reservation,
            abandon,
            abandoned: AtomicBool::new(false),
        }
    }

    fn source(state: TrialState) -> FrozenTrial {
        let mut trial =
            FrozenTrial::new(TrialId::new(9), TrialNumber::new(9), StudyId::new(9), 123);
        trial.state = state;
        trial.distributions.insert(
            "x".into(),
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        );
        trial.params.insert("x", ParamValue::F64(0.25));
        trial.intermediates = vec![
            Intermediate {
                step: 1,
                values: vec![0.5],
            },
            Intermediate {
                step: 3,
                values: vec![0.375],
            },
        ];
        trial
            .user_attrs
            .insert("note".into(), serde_json::json!("kept"));
        trial.constraints = vec![-1.0, 0.5];
        if state == TrialState::Complete {
            trial.values = Some(vec![0.125]);
        }
        trial
    }

    /// Appends `trial`, then checks the record, its side data, the drained
    /// outbox, and that finalization ownership was released.
    fn append_and_check(storage: &dyn Storage, trial: &FrozenTrial) -> FrozenTrial {
        let study = storage.create_study(StudyConfig::new("history")).unwrap();
        let clock = ManualClock::new(77);
        append_terminal_trial(storage, study, trial, &clock).unwrap();
        let stored = storage.get_trial(TrialId::new(0)).unwrap();
        assert_eq!(stored.study, study);
        assert_eq!(stored.number.get(), 0);
        assert_eq!(stored.state, trial.state);
        assert_eq!(stored.params, trial.params);
        assert_eq!(stored.distributions, trial.distributions);
        assert_eq!(stored.intermediates, trial.intermediates);
        assert_eq!(stored.user_attrs["note"], serde_json::json!("kept"));
        let constraints = storage
            .get_state(&pareto::constraint_scope(study, TrialId::new(0)))
            .unwrap()
            .expect("constraint blob");
        assert!(constraints.is(CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION));
        assert_eq!(
            constraints.decode::<TrialConstraints>().unwrap().values,
            trial.constraints
        );
        let lifecycle = storage.trial_lifecycle().unwrap();
        let outbox = lifecycle.list_outbox().unwrap();
        let [only_outbox] = outbox.as_slice() else {
            panic!("expected `outbox` to have length 1, got {}", outbox.len());
        };
        assert_eq!(only_outbox.phase, OutboxPhase::Done);
        assert!(!lifecycle.observe_finalization(study).unwrap().held());
        stored
    }

    #[test]
    fn mem_appends_each_terminal_state() {
        let complete = append_and_check(&MemStorage::new(), &source(TrialState::Complete));
        assert_eq!(complete.values, Some(vec![0.125]));
        append_and_check(&MemStorage::new(), &source(TrialState::Pruned));
        let mut failed = source(TrialState::Failed);
        failed.error = Some("boom".into());
        let failed = append_and_check(&MemStorage::new(), &failed);
        assert_eq!(failed.error.as_deref(), Some("boom"));
    }

    #[test]
    fn mem_keeps_a_pruned_trials_objective_values() {
        // a pruned trial added with values keeps them.
        let mut pruned = source(TrialState::Pruned);
        pruned.values = Some(vec![0.375]);
        let stored = append_and_check(&MemStorage::new(), &pruned);
        assert_eq!(stored.values, Some(vec![0.375]));
        let bare = append_and_check(&MemStorage::new(), &source(TrialState::Pruned));
        assert_eq!(bare.values, None);
    }

    #[test]
    fn exhausted_history_reservation_is_a_conflict() {
        let lifecycle =
            claim_lifecycle(ReservationOutcome::Exhausted, AbandonBehavior::Return(true));
        let error = claim_history_trial(
            &lifecycle,
            StudyId::new(4),
            Vec::new(),
            &ManualClock::new(77),
        )
        .unwrap_err();

        assert!(
            matches!(&error, Error::Conflict(reason) if reason == "unbounded history reservation was exhausted")
        );
        assert!(!lifecycle.abandoned.load(Ordering::SeqCst));
    }

    #[test]
    fn failed_history_claim_returns_error_when_reservation_is_abandoned() {
        let lifecycle = claim_lifecycle(
            ReservationOutcome::Created(TrialReservation::new(TrialId::new(8))),
            AbandonBehavior::Return(true),
        );
        let error = claim_history_trial(
            &lifecycle,
            StudyId::new(4),
            Vec::new(),
            &ManualClock::new(77),
        )
        .unwrap_err();

        assert!(matches!(&error, Error::Conflict(reason) if reason == "claim refused"));
        assert!(lifecycle.abandoned.load(Ordering::SeqCst));
    }

    #[test]
    fn failed_history_claim_reports_race_loss_or_cleanup_error() {
        let lost = claim_lifecycle(
            ReservationOutcome::Created(TrialReservation::new(TrialId::new(8))),
            AbandonBehavior::Return(false),
        );
        assert!(matches!(
            claim_history_trial(&lost, StudyId::new(4), Vec::new(), &ManualClock::new(77),),
            Err(Error::LostRace)
        ));
        assert!(lost.abandoned.load(Ordering::SeqCst));

        let cleanup_failed = claim_lifecycle(
            ReservationOutcome::Created(TrialReservation::new(TrialId::new(9))),
            AbandonBehavior::Fail,
        );
        let error = claim_history_trial(
            &cleanup_failed,
            StudyId::new(4),
            Vec::new(),
            &ManualClock::new(77),
        )
        .unwrap_err();
        assert!(matches!(
            &error,
            Error::Storage(message)
                if message.contains("claim refused") && message.contains("abandon refused")
        ));
        assert!(cleanup_failed.abandoned.load(Ordering::SeqCst));
    }

    #[test]
    fn missing_distribution_is_refused_before_reservation() {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("history")).unwrap();
        let mut trial = source(TrialState::Complete);
        trial.distributions.clear();
        let error =
            append_terminal_trial(&storage, study, &trial, &ManualClock::new(0)).unwrap_err();
        assert!(
            matches!(&error, Error::Conflict(reason) if reason == "history parameter \"x\" has no distribution"),
            "{error:?}"
        );
        assert_eq!(storage.trial_count().unwrap(), 0);
        assert!(
            !storage
                .trial_lifecycle()
                .unwrap()
                .observe_finalization(study)
                .unwrap()
                .held()
        );
    }

    #[test]
    fn a_non_terminal_record_leaves_a_diagnosable_failed_trial() {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("history")).unwrap();
        let error = append_terminal_trial(
            &storage,
            study,
            &source(TrialState::Running),
            &ManualClock::new(0),
        )
        .unwrap_err();
        assert!(
            matches!(&error, Error::Conflict(reason) if reason == "history must be terminal"),
            "{error:?}"
        );
        let stored = storage.get_trial(TrialId::new(0)).unwrap();
        assert_eq!(stored.state, TrialState::Failed);
        assert_eq!(stored.error, Some(format!("add_trial aborted: {error}")));
        let lifecycle = storage.trial_lifecycle().unwrap();
        assert_eq!(lifecycle.list_outbox().unwrap()[0].phase, OutboxPhase::Done);
        assert!(!lifecycle.observe_finalization(study).unwrap().held());
    }

    #[cfg(feature = "system")]
    #[test]
    fn journal_append_survives_reopen() {
        use crate::storage::JournalStorage;

        let dir = TempDir::new("history");
        let path = dir.join("study.atj");

        let trial = source(TrialState::Complete);
        {
            let storage = JournalStorage::try_new(&path).unwrap();
            append_and_check(&storage, &trial);
        }
        let reopened = JournalStorage::try_new(&path).unwrap();
        let stored = reopened.get_trial(TrialId::new(0)).unwrap();
        assert_eq!(stored.state, TrialState::Complete);
        assert_eq!(stored.values, Some(vec![0.125]));
        assert_eq!(stored.params, trial.params);
        assert_eq!(stored.intermediates, trial.intermediates);
        assert!(
            reopened
                .get_state(&pareto::constraint_scope(stored.study, TrialId::new(0)))
                .unwrap()
                .is_some()
        );
        let lifecycle = reopened.trial_lifecycle().unwrap();
        assert_eq!(lifecycle.list_outbox().unwrap()[0].phase, OutboxPhase::Done);
    }
}
