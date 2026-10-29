use super::{ImportBatch, ImportBatchResult, ImportOutcome, ImportTrial, ImportTrialOutcome};
use crate::attrs::UserAttrs;
use crate::error::{Error, Result};
use crate::id::{StudyId, WorkerId};
use crate::pareto::{CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, TrialConstraints};
use crate::storage::outbox::OutboxKey;
use crate::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest,
    FinalizationIntent, OutboxAdvanceRequest, OutboxPhase, ReservationOutcome,
    ReserveAndCreateRequest, StateBlob, Storage, TerminalOutcome, TerminalRequest,
    TrialLifecycleStorage,
};

const IMPORT_WORKER: WorkerId = WorkerId::new(0);
const IMPORT_HEARTBEAT_MILLIS: u64 = 0;

/// Applies a staged import through the existing lifecycle capability.
///
/// This is a backend implementation helper, not an atomicity guarantee for a
/// caller that invokes it against ordinary live storage. The caller must hold
/// its transaction or pass an isolated shadow backend. It never calls
/// [`Storage::atomic_import`](Storage::atomic_import), which avoids recursive
/// capability dispatch for shadow implementations.
#[doc(hidden)]
pub fn apply_import_batch(storage: &dyn Storage, batch: &ImportBatch) -> Result<ImportBatchResult> {
    validate_batch(batch)?;
    let lifecycle = storage.trial_lifecycle().ok_or_else(|| {
        Error::Unsupported("atomic import requires the trial lifecycle capability".into())
    })?;

    let mut study_ids = Vec::with_capacity(batch.studies.len());
    for study in &batch.studies {
        let id = storage.create_study(study.config.clone())?;
        for (key, value) in &study.user_attrs {
            storage.set_study_user_attr(id, key, value.clone())?;
        }
        study_ids.push(id);
    }

    let mut outcomes = Vec::with_capacity(batch.trials.len());
    for trial in &batch.trials {
        let study = *study_ids.get(trial.study).ok_or_else(|| {
            Error::Conflict(format!(
                "import trial references unknown study index {}",
                trial.study
            ))
        })?;
        outcomes.push(reconstruct_trial(lifecycle, study, trial)?);
    }

    Ok(ImportBatchResult {
        study_ids,
        outcomes,
    })
}

fn validate_batch(batch: &ImportBatch) -> Result<()> {
    for (index, study) in batch.studies.iter().enumerate() {
        study.config.validate()?;
        validate_attrs(&study.user_attrs, &format!("study {index}"))?;
    }

    for (index, trial) in batch.trials.iter().enumerate() {
        let study = batch.studies.get(trial.study).ok_or_else(|| {
            Error::Conflict(format!(
                "import trial {index} references unknown study index {}",
                trial.study
            ))
        })?;
        validate_attrs(&trial.user_attrs, &format!("trial {index}"))?;
        if let Some(constraints) = &trial.constraints
            && u32::try_from(constraints.len()).is_err()
        {
            return Err(Error::OutOfRange {
                param: "constraints".into(),
                detail: "constraint vector has more than u32::MAX dimensions".into(),
            });
        }
        if let ImportOutcome::Complete(values) = &trial.outcome
            && values.len() != study.config.directions().len()
        {
            return Err(Error::Conflict(format!(
                "import trial {index}: study declares {} objective(s), got {}",
                study.config.directions().len(),
                values.len()
            )));
        }
    }
    Ok(())
}

fn validate_attrs(attrs: &UserAttrs, owner: &str) -> Result<()> {
    for key in attrs.keys() {
        crate::attrs::validate_user_attr_key(key).map_err(|error| match error {
            Error::Conflict(reason) => Error::Conflict(format!("{owner}: {reason}")),
            other => other,
        })?;
    }
    Ok(())
}

/// Reconstructs one staged trial through the atomic lifecycle capability.
fn reconstruct_trial(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    trial: &ImportTrial,
) -> Result<ImportTrialOutcome> {
    let reservation =
        match lifecycle.reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None)) {
            Ok(ReservationOutcome::Created(reservation)) => reservation,
            Ok(ReservationOutcome::Exhausted) => {
                return Err(Error::Conflict(
                    "unbounded Optuna import reservation was exhausted".into(),
                ));
            }
            Err(Error::Incompatible { param, reason }) => {
                return Ok(ImportTrialOutcome::Incompatible { param, reason });
            }
            Err(error) => return Err(error),
        };

    let claim = ClaimRequest::new(
        ClaimTarget::Reservation(reservation),
        IMPORT_WORKER,
        IMPORT_HEARTBEAT_MILLIS,
    )
    .with_params(trial.params.clone());
    let token = match lifecycle.claim(claim) {
        Ok(token) => token,
        Err(error) => return after_reservation_failure(lifecycle, reservation, error),
    };

    if let Some(values) = &trial.constraints {
        let arity = u32::try_from(values.len()).map_err(|_| Error::OutOfRange {
            param: "constraints".into(),
            detail: "constraint vector has more than u32::MAX dimensions".into(),
        });
        let arity = match arity {
            Ok(arity) => arity,
            Err(error) => return after_claim_failure(lifecycle, token, error),
        };
        let blob = match StateBlob::encode(
            CONSTRAINT_BLOB_KIND,
            CONSTRAINT_BLOB_VERSION,
            &TrialConstraints::new(values.clone()),
        ) {
            Ok(blob) => blob,
            Err(error) => return after_claim_failure(lifecycle, token, error),
        };
        let request = FencedMutationRequest::new(
            token,
            FencedMutation::PutConstraints {
                scope: crate::pareto::constraint_scope(study, token.trial_id()),
                blob,
                arity,
            },
        );
        if let Err(error) = lifecycle.fenced_mutate(request) {
            return after_claim_failure(lifecycle, token, error);
        }
    }

    for (key, value) in &trial.user_attrs {
        let request = FencedMutationRequest::new(
            token,
            FencedMutation::SetUserAttr {
                key: key.clone(),
                value: value.clone(),
            },
        );
        if let Err(error) = lifecycle.fenced_mutate(request) {
            return after_claim_failure(lifecycle, token, error);
        }
    }

    for (step, values) in &trial.intermediates {
        let request = FencedMutationRequest::new(
            token,
            FencedMutation::Report {
                step: *step,
                values: values.clone(),
            },
        );
        if let Err(error) = lifecycle.fenced_mutate(request) {
            return after_claim_failure(lifecycle, token, error);
        }
    }

    let outcome = match &trial.outcome {
        ImportOutcome::Unfinished => {
            if let Err(error) =
                lifecycle.fenced_mutate(FencedMutationRequest::new(token, FencedMutation::Pause))
            {
                return after_claim_failure(lifecycle, token, error);
            }
            return Ok(ImportTrialOutcome::Committed);
        }
        ImportOutcome::Complete(values) => TerminalOutcome::Complete(values.clone()),
        ImportOutcome::Pruned => TerminalOutcome::Pruned,
        ImportOutcome::Failed(reason) => TerminalOutcome::Failed(reason.clone()),
    };

    let key = match lifecycle.terminal_with_intent(
        TerminalRequest::new(token, outcome),
        FinalizationIntent::default(),
    ) {
        Ok(key) => key,
        Err(error) => return after_claim_failure(lifecycle, token, error),
    };
    finish_empty_outbox(lifecycle, key)?;
    Ok(ImportTrialOutcome::Committed)
}

/// Abandons a reservation after a claim attempt failed.
fn after_reservation_failure(
    lifecycle: &dyn TrialLifecycleStorage,
    reservation: crate::storage::TrialReservation,
    error: Error,
) -> Result<ImportTrialOutcome> {
    let cleanup = lifecycle.abandon(AbandonRequest::new(
        reservation,
        format!("Optuna import claim failed: {error}"),
    ));
    match cleanup {
        Ok(true) => classify(error),
        Ok(false) => Err(Error::LostRace),
        Err(cleanup) => Err(cleanup_failure(&error, &cleanup)),
    }
}

/// Converts a post-claim failure into a terminal cleanup.
fn after_claim_failure(
    lifecycle: &dyn TrialLifecycleStorage,
    token: crate::storage::TrialOwnerToken,
    error: Error,
) -> Result<ImportTrialOutcome> {
    let cleanup = TerminalRequest::new(
        token,
        TerminalOutcome::Failed(format!("Optuna import aborted: {error}")),
    );
    if let Err(cleanup_error) =
        lifecycle.terminal_with_intent(cleanup, FinalizationIntent::default())
    {
        return Err(cleanup_failure(&error, &cleanup_error));
    }
    classify(error)
}

fn cleanup_failure(original: &Error, cleanup: &Error) -> Error {
    Error::Storage(format!(
        "Optuna import failed ({original}); cleanup failed ({cleanup})"
    ))
}

fn classify(error: Error) -> Result<ImportTrialOutcome> {
    match error {
        Error::Incompatible { param, reason } => {
            Ok(ImportTrialOutcome::Incompatible { param, reason })
        }
        other => Err(other),
    }
}

/// Import has no callbacks or external effects. Advance its empty outbox to
/// `Done`, preserving the existing importer cleanup/recovery semantics.
fn finish_empty_outbox(lifecycle: &dyn TrialLifecycleStorage, key: OutboxKey) -> Result<()> {
    for phase in OutboxPhase::BEFORE_DONE {
        lifecycle.advance_outbox(OutboxAdvanceRequest::new(key, phase))?;
    }
    Ok(())
}

// --------------------------------------------------------------------------
