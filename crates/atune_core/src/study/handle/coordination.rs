//! Lifecycle, callback, and local-queue coordination for study handles.

use super::{
    AbandonRequest, BTreeMap, Error, Finalization, FinalizationAcquireRequest, FinalizationLease,
    OperationId, PendingReplacement, Queued, Result, Study, StudyEvent, TrialId,
    TrialLifecycleStorage, TrialNumber, TrialOwnerToken, TrialReservation, TrialState, VecDeque,
};
use crate::study::finalization::RecoveryClaim;
use std::sync::Arc;

/// Keeps both the operation's cause and its recovery failure visible.
///
/// `Error` predates multi-stage lifecycle recovery and has no generic compound
/// variant. A storage error is the least misleading carrier here: the returned
/// message names the primary operation and the cleanup that also failed, while
/// preserving both complete `Display` forms for callers and logs.
pub(super) fn combine_errors(context: &str, primary: &Error, cleanup: &Error) -> Error {
    Error::Storage(format!(
        "{context}: primary error: {primary}; cleanup error: {cleanup}"
    ))
}

impl Study {
    /// Emits one committed lifecycle event to tracing and the injected
    /// observer, if any.
    pub(super) fn emit(&self, event: StudyEvent) {
        self.finalization
            .with_user_callback(|| crate::study::observer::emit(self.observer.as_deref(), event));
    }

    /// Remembers the operation a trial entered `Running` under, so that the
    /// transition out of `Running` can be correlated with the one into it.
    pub(super) fn begin_trial_operation(
        &self,
        trial: TrialId,
        operation: OperationId,
    ) -> Result<()> {
        self.lock_operations()?.insert(trial, operation);
        Ok(())
    }

    /// Reads the operation a trial entered `Running` under without ending it.
    ///
    /// The terminal path needs the id *before* the event that consumes it: the
    /// request that commits the terminal state has to carry the same id the
    /// event will, or the two halves of the finalization would correlate to
    /// different things — the storage side to nothing, the observer side to the
    /// trial. Same `NONE` contract as [`end_trial_operation`](Self::end_trial_operation).
    pub(super) fn trial_operation(&self, trial: TrialId) -> Result<OperationId> {
        Ok(self
            .lock_operations()?
            .get(&trial)
            .copied()
            .unwrap_or(OperationId::NONE))
    }

    /// Takes the operation a trial entered `Running` under.
    ///
    /// [`OperationId::NONE`] when this handle did not start it: a trial
    /// finalized on behalf of an external scripted worker, or one adopted after
    /// a restart, has no operation here to belong to. An honest gap beats a
    /// fabricated correlation.
    pub(super) fn end_trial_operation(&self, trial: TrialId) -> Result<OperationId> {
        Ok(self
            .lock_operations()?
            .remove(&trial)
            .unwrap_or(OperationId::NONE))
    }

    /// Locks the essential operation correlation map, reporting poisoning as
    /// a storage fault rather than silently losing event identity.
    fn lock_operations(&self) -> Result<std::sync::MutexGuard<'_, BTreeMap<TrialId, OperationId>>> {
        self.operations
            .lock()
            .map_err(|_| Error::Storage("the study operation map lock is poisoned".into()))
    }

    /// The atomic lifecycle capability required by every Study-driven trial.
    pub(super) fn lifecycle(&self) -> Result<&dyn TrialLifecycleStorage> {
        self.storage.trial_lifecycle().ok_or_else(|| {
            Error::Unsupported(
                "Study ask/tell requires a storage TrialLifecycleStorage capability".into(),
            )
        })
    }

    /// Runs one sampler/scheduler seam call under local finalization admission.
    ///
    /// Admission waits through non-callback finalization bookkeeping and
    /// returns typed backpressure while a finalization callback is running.
    /// The coordinator mutex is released before the seam callback starts, so
    /// callback-triggered reentry and callback-joined workers cannot deadlock.
    pub(super) fn seam_call<T>(&self, callback: impl FnOnce() -> Result<T>) -> Result<T> {
        let _guard = self.finalization.enter_seam_wait()?;
        callback()
    }

    /// Holds seam admission across the storage and sampler portions of
    /// [`ask`](Self::ask). This prevents a finalizer from starting between an
    /// ask's reservation and its sampler callback; callback-spawned workers
    /// still receive immediate typed backpressure before reserving work.
    ///
    /// Seams a hand-off load left unrestored are restored first, so the ask
    /// never samples from constructed state.
    pub(super) fn enter_seam_scope(&self) -> Result<crate::study::finalization::SeamCall<'_>> {
        self.restore_seams_after_hand_off()?;
        self.finalization.enter_seam_wait()
    }

    /// Starts exclusive local finalization admission.
    pub(super) fn enter_finalization(&self) -> Result<FinalizationLease<'_>> {
        let local = self.finalization.enter_finalization()?;
        let lifecycle = self.lifecycle()?;
        let token = lifecycle.acquire_finalization(FinalizationAcquireRequest::new(self.id))?;
        FinalizationLease::start(local, Arc::clone(&self.storage), token)
    }

    /// The one admission decision every terminal entry point makes.
    ///
    /// `Some` owns local and durable finalization for the full callback and
    /// outbox pipeline. `None` means admission met backpressure — another
    /// worker of this handle is inside a sampler/scheduler call or drains
    /// finalization, or another handle holds the study's durable claim — and
    /// waiting could deadlock a callback that re-enters this handle. The
    /// caller then commits its terminal state without seam effects, fenced by
    /// the trial owner token, and leaves callbacks and outbox effects to the
    /// active drainer or a later recovery.
    pub(super) fn admit_or_state_free(&self) -> Result<Option<FinalizationLease<'_>>> {
        match self.enter_finalization() {
            Ok(admission) => Ok(Some(admission)),
            Err(Error::Backpressure(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Starts recovery admission after proving any held durable claim stayed
    /// unchanged for the local recovery grace period.
    pub(super) fn enter_finalization_for_recovery(&self) -> Result<FinalizationLease<'_>> {
        let local = self.finalization.enter_finalization()?;
        self.start_finalization_recovery(local)
    }

    /// Starts a writable load's recovery admission. `None` means another
    /// live owner holds the durable claim: it drains the outboxes it
    /// committed, so the load leaves the drain to it. Local admission
    /// backpressure and every other acquisition failure stay errors.
    pub(super) fn enter_finalization_for_load(&self) -> Result<Option<FinalizationLease<'_>>> {
        let local = self.finalization.enter_finalization()?;
        let lifecycle = self.lifecycle()?;
        match crate::study::finalization::claim_finalization_for_recovery(lifecycle, self.id)? {
            RecoveryClaim::Acquired(token) => {
                FinalizationLease::start(local, Arc::clone(&self.storage), token).map(Some)
            }
            RecoveryClaim::LiveOwner(_) => Ok(None),
        }
    }

    fn start_finalization_recovery<'a>(
        &'a self,
        local: Finalization<'a>,
    ) -> Result<FinalizationLease<'a>> {
        let lifecycle = self.lifecycle()?;
        let token =
            crate::study::finalization::acquire_finalization_for_recovery(lifecycle, self.id)?;
        FinalizationLease::start(local, Arc::clone(&self.storage), token)
    }

    /// Tries to start recovery after a state-free terminal commit. Local
    /// contention is a normal handoff to another same-handle drainer and is
    /// reported as `None`; durable ownership contention remains a typed error
    /// so another handle or process cannot be mistaken for a successful drain.
    pub(super) fn try_enter_finalization_for_recovery(
        &self,
    ) -> Result<Option<FinalizationLease<'_>>> {
        let local = match self.finalization.enter_finalization() {
            Ok(local) => local,
            Err(Error::Backpressure(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        Ok(Some(self.start_finalization_recovery(local)?))
    }

    /// Requests that the currently active finalization drainer rescan durable
    /// outboxes before it releases local admission. Returns `true` when the
    /// request was accepted by an active drainer; callers must recover
    /// independently when it already released local admission.
    pub(super) fn request_finalization_rescan(&self) -> Result<bool> {
        self.finalization.request_rescan_if_active()
    }

    /// Whether an ordinary sampler or scheduler callback is in flight; if so,
    /// this handle's next finalization rescans for the caller's outbox.
    pub(super) fn defer_while_seam_calls(&self) -> Result<bool> {
        self.finalization.defer_while_seam_calls()
    }

    /// Recovers a claim whose commit may have succeeded before its response
    /// failed (notably a dropped remote response).
    ///
    /// A `Running` observation owned by this worker is proof that the atomic
    /// claim—including params, side state and initial heartbeat—committed. Any
    /// other state is not reconstructed from partial CRUD writes.
    pub(super) fn recover_ambiguous_claim(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        trial: TrialId,
        original: &Error,
    ) -> Result<Option<TrialOwnerToken>> {
        if matches!(original, Error::LeaseLost) {
            return Ok(None);
        }
        let observation = lifecycle.observe(trial)?;
        if observation.state() == TrialState::Running
            && observation.owner() == Some(self.worker)
            && observation.epoch() > 0
        {
            return Ok(Some(TrialOwnerToken::new(
                trial,
                self.worker,
                observation.epoch(),
            )));
        }
        Ok(None)
    }

    /// Conditionally fails an unclaimed reservation and emits only committed
    /// observer state. The original cause remains the caller-facing error.
    pub(super) fn abandon_reservation(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        reservation: TrialReservation,
        number: Option<TrialNumber>,
        cause: Error,
        operation: OperationId,
    ) -> Error {
        match lifecycle
            .abandon(AbandonRequest::new(reservation, cause.to_string()).with_operation(operation))
        {
            Ok(true) => {
                if let Some(number) = number {
                    self.emit(StudyEvent::TrialAbandoned {
                        study: self.id,
                        trial: reservation.trial_id(),
                        number,
                        worker: self.worker,
                        operation,
                    });
                }
                cause
            }
            Ok(false) => cause,
            Err(cleanup) => combine_errors(
                "failed ask cleanup while abandoning trial reservation",
                &cause,
                &cleanup,
            ),
        }
    }

    /// Keeps a durable outbox replacement retryable; ordinary ask-time
    /// reservations are abandoned because no durable effect can rediscover
    /// them.
    pub(super) fn reservation_failure(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        reservation: TrialReservation,
        number: Option<TrialNumber>,
        cause: Error,
        durable_replacement: bool,
        operation: OperationId,
    ) -> Error {
        if durable_replacement {
            cause
        } else {
            self.abandon_reservation(lifecycle, reservation, number, cause, operation)
        }
    }

    /// Locks the template queue, reporting poisoning as a storage fault.
    pub(super) fn lock_queue(&self) -> Result<std::sync::MutexGuard<'_, VecDeque<Queued>>> {
        self.queue
            .lock()
            .map_err(|_| Error::Storage("the study queue lock is poisoned".into()))
    }

    /// Locks the durable replacement queue, reporting poisoning as storage.
    pub(super) fn lock_replacements(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, VecDeque<PendingReplacement>>> {
        self.replacements
            .lock()
            .map_err(|_| Error::Storage("the replacement queue lock is poisoned".into()))
    }

    /// Locks the resume queue, reporting poisoning as a storage fault.
    pub(super) fn lock_resume_queue(&self) -> Result<std::sync::MutexGuard<'_, VecDeque<TrialId>>> {
        self.resume_queue
            .lock()
            .map_err(|_| Error::Storage("the study resume queue lock is poisoned".into()))
    }
}
