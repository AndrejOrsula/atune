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

    let study_ids = create_studies(storage, batch)?;
    let outcomes = batch
        .trials
        .iter()
        .enumerate()
        .map(|(index, trial)| {
            reconstruct_trial(lifecycle, *study_of(&study_ids, index, trial)?, trial)
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(ImportBatchResult {
        study_ids,
        outcomes,
    })
}

/// Creates the batch's studies, with their attributes, in batch order.
fn create_studies(storage: &dyn Storage, batch: &ImportBatch) -> Result<Vec<StudyId>> {
    let mut study_ids = Vec::with_capacity(batch.studies.len());
    for study in &batch.studies {
        let id = storage.create_study(study.config.clone())?;
        for (key, value) in &study.user_attrs {
            storage.set_study_user_attr(id, key, value.clone())?;
        }
        study_ids.push(id);
    }
    Ok(study_ids)
}

/// The entry of `studies` (staged studies, or their created ids) that trial
/// `index` names.
fn study_of<'a, T>(studies: &'a [T], index: usize, trial: &ImportTrial) -> Result<&'a T> {
    studies.get(trial.study).ok_or_else(|| {
        Error::Conflict(format!(
            "import trial {index} references unknown study index {}",
            trial.study
        ))
    })
}

fn validate_batch(batch: &ImportBatch) -> Result<()> {
    for (index, study) in batch.studies.iter().enumerate() {
        study.config.validate()?;
        validate_attrs(&study.user_attrs, &format!("study {index}"))?;
    }

    for (index, trial) in batch.trials.iter().enumerate() {
        let study = study_of(&batch.studies, index, trial)?;
        validate_trial(index, trial, study.config.directions().len())?;
    }
    Ok(())
}

/// Checks one staged trial's attributes, constraint width and objective
/// arity against its study's `arity`.
fn validate_trial(index: usize, trial: &ImportTrial, arity: usize) -> Result<()> {
    validate_attrs(&trial.user_attrs, &format!("trial {index}"))?;
    if let Some(constraints) = &trial.constraints
        && u32::try_from(constraints.len()).is_err()
    {
        return Err(Error::OutOfRange {
            param: "constraints".into(),
            detail: "constraint vector has more than u32::MAX dimensions".into(),
        });
    }
    if let ImportOutcome::Complete(values) | ImportOutcome::Pruned(Some(values)) = &trial.outcome
        && values.len() != arity
    {
        return Err(Error::Conflict(format!(
            "import trial {index}: study declares {arity} objective(s), got {}",
            values.len()
        )));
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
    let reservation = match reserve(lifecycle, study)? {
        Ok(reservation) => reservation,
        Err(incompatible) => return Ok(incompatible),
    };
    match claim_reserved(lifecycle, reservation, trial)? {
        Ok(token) => commit_claimed(lifecycle, study, token, trial),
        Err(skip) => Ok(skip),
    }
}

/// Claims a reserved slot with the trial's parameters, or abandons the
/// reservation and returns the safe-skip outcome a claim refusal maps to.
fn claim_reserved(
    lifecycle: &dyn TrialLifecycleStorage,
    reservation: crate::storage::TrialReservation,
    trial: &ImportTrial,
) -> Result<core::result::Result<crate::storage::TrialOwnerToken, ImportTrialOutcome>> {
    let claim = ClaimRequest::new(
        ClaimTarget::Reservation(reservation),
        IMPORT_WORKER,
        IMPORT_HEARTBEAT_MILLIS,
    )
    .with_params(trial.params.clone());
    match lifecycle.claim(claim) {
        Ok(token) => Ok(Ok(token)),
        Err(error) => after_reservation_failure(lifecycle, reservation, error).map(Err),
    }
}

/// Writes a claimed trial and settles its outbox, or cleans up the claim.
fn commit_claimed(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    token: crate::storage::TrialOwnerToken,
    trial: &ImportTrial,
) -> Result<ImportTrialOutcome> {
    match write_claimed(lifecycle, study, token, trial) {
        Ok(Some(key)) => {
            finish_empty_outbox(lifecycle, key)?;
            Ok(ImportTrialOutcome::Committed)
        }
        Ok(None) => Ok(ImportTrialOutcome::Committed),
        Err(error) => after_claim_failure(lifecycle, token, error),
    }
}

/// Reserves the trial slot an import fills, or the safe-skip outcome when the
/// backend cannot represent the trial.
fn reserve(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
) -> Result<core::result::Result<crate::storage::TrialReservation, ImportTrialOutcome>> {
    match lifecycle.reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None)) {
        Ok(ReservationOutcome::Created(reservation)) => Ok(Ok(reservation)),
        Ok(ReservationOutcome::Exhausted) => Err(Error::Conflict(
            "unbounded Optuna import reservation was exhausted".into(),
        )),
        Err(Error::Incompatible { param, reason }) => {
            Ok(Err(ImportTrialOutcome::Incompatible { param, reason }))
        }
        Err(error) => Err(error),
    }
}

/// Writes a claimed trial's constraint vector.
fn put_constraints(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    token: crate::storage::TrialOwnerToken,
    values: &[f64],
) -> Result<()> {
    let arity = u32::try_from(values.len()).map_err(|_| Error::OutOfRange {
        param: "constraints".into(),
        detail: "constraint vector has more than u32::MAX dimensions".into(),
    })?;
    let blob = StateBlob::encode(
        CONSTRAINT_BLOB_KIND,
        CONSTRAINT_BLOB_VERSION,
        &TrialConstraints::new(values.to_vec()),
    )?;
    lifecycle.fenced_mutate(FencedMutationRequest::new(
        token,
        FencedMutation::PutConstraints {
            scope: crate::pareto::constraint_scope(study, token.trial_id()),
            blob,
            arity,
        },
    ))
}

/// Writes a claimed trial's constraints, user attributes and intermediates.
fn write_side_data(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    token: crate::storage::TrialOwnerToken,
    trial: &ImportTrial,
) -> Result<()> {
    let mutate = |mutation| lifecycle.fenced_mutate(FencedMutationRequest::new(token, mutation));
    if let Some(values) = &trial.constraints {
        put_constraints(lifecycle, study, token, values)?;
    }
    for (key, value) in &trial.user_attrs {
        mutate(FencedMutation::SetUserAttr {
            key: key.clone(),
            value: value.clone(),
        })?;
    }
    for (step, values) in &trial.intermediates {
        mutate(FencedMutation::Report {
            step: *step,
            values: values.clone(),
        })?;
    }
    Ok(())
}

/// Writes a claimed trial's side data, then pauses it (`None`) or commits its
/// terminal outcome (the outbox key). Any error leaves the claim for the
/// caller's terminal cleanup.
fn write_claimed(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    token: crate::storage::TrialOwnerToken,
    trial: &ImportTrial,
) -> Result<Option<OutboxKey>> {
    write_side_data(lifecycle, study, token, trial)?;
    let outcome = match &trial.outcome {
        ImportOutcome::Unfinished => {
            lifecycle.fenced_mutate(FencedMutationRequest::new(token, FencedMutation::Pause))?;
            return Ok(None);
        }
        ImportOutcome::Complete(values) => TerminalOutcome::Complete(values.clone()),
        ImportOutcome::Pruned(values) => TerminalOutcome::Pruned(values.clone()),
        ImportOutcome::Failed(reason) => TerminalOutcome::Failed(reason.clone()),
    };
    lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, outcome),
            FinalizationIntent::default(),
        )
        .map(Some)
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
        Err(cleanup) => Err(cleanup_failure(error, &cleanup)),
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
        return Err(cleanup_failure(error, &cleanup_error));
    }
    classify(error)
}

/// The error for a failed trial whose cleanup also failed. A cleanup refused
/// by the very resource limit that stopped the trial adds nothing, so the
/// original typed limit is kept; any other cleanup failure is reported
/// alongside the original.
fn cleanup_failure(original: Error, cleanup: &Error) -> Error {
    if let (
        Error::ResourceLimit { resource, limit },
        Error::ResourceLimit {
            resource: cleanup_resource,
            limit: cleanup_limit,
        },
    ) = (&original, cleanup)
        && resource == cleanup_resource
        && limit == cleanup_limit
    {
        return original;
    }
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

#[cfg(test)]
mod tests {
    use super::cleanup_failure;
    use crate::error::Error;

    fn limit(resource: &str, limit: usize) -> Error {
        Error::ResourceLimit {
            resource: resource.to_owned(),
            limit,
        }
    }

    /// a cleanup refused by the same limit keeps the original typed
    /// limit; any other cleanup failure is reported alongside the original.
    #[test]
    fn a_cleanup_refused_by_the_same_limit_keeps_the_typed_limit() {
        assert!(matches!(
            cleanup_failure(limit("journal records", 2), &limit("journal records", 2)),
            Error::ResourceLimit { resource, limit: 2 } if resource == "journal records"
        ));
        for (original, cleanup) in [
            (limit("journal records", 2), limit("journal records", 3)),
            (limit("journal records", 2), limit("journal bytes", 2)),
            (limit("journal records", 2), Error::Storage("disk".into())),
            (Error::Storage("disk".into()), limit("journal records", 2)),
        ] {
            let error = cleanup_failure(original, &cleanup);
            assert!(
                matches!(&error, Error::Storage(reason) if reason.contains("cleanup failed")),
                "{error}"
            );
        }
    }
}
