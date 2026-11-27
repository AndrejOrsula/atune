//! Durable ownership and cleanup for parked ask/tell contexts.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

use atune_facade::atune_core::telemetry::{OperationId, Outcome as TelemetryOutcome};
use atune_facade::id::TrialId;
use atune_facade::objective::TrialCtx;
use atune_facade::storage::{TerminalOutcome, TrialOwnerToken};
use pyo3::prelude::PyResult;
use serde_json::Value;

use super::CLEANUP_TARGET;
use crate::errors;
use atune_facade::Study;
use std::mem;

/// The core handle used by a dropped Python owner to finish its durable trial.
///
/// `atune_facade::Study` coordinates through thread-safe storage and scheduler
/// seams, and its `finalize_owned` entry point is specifically the non-borrowed
/// companion to ask/tell. Keeping it behind an `Arc` means cleanup does not
/// need to access the borrowed `TrialCtx` from the finalizing thread.
#[derive(Debug)]
struct OwnerFinalizer {
    study: Arc<Study>,
}

impl OwnerFinalizer {
    fn finalize(&self, token: TrialOwnerToken) {
        let outcome = TerminalOutcome::Failed("Python trial was dropped before tell()".to_owned());
        let Err(error) = self.study.finalize_owned(token, outcome) else {
            // The healthy path is silent. Deterministic cleanup is not news,
            // and one event per dropped trial would bury the rare real one.
            return;
        };
        // Finalization owns an idempotent durable outbox. If the callback
        // phase failed after the terminal state was committed, replaying
        // it here gives the next owner no Running record to inherit. Drop
        // cannot report an error, so the normal public recovery path is
        // also attempted as a best-effort second boundary.
        let recovery = self.study.recover_finalizations();
        // Both results are now known, so the caller's whole cleanup story fits
        // in one event instead of two that a reader would have to correlate.
        report_cleanup_failure(token, &error, recovery.as_ref().err());
    }
}

/// Emits the one event a failed best-effort cleanup leaves behind.
///
/// This is the entire error channel for a `Drop` that cannot report one, so it
/// has to answer two questions and no others: *which* durable trial may have
/// been left behind, and *why* the two attempts to finish it did not. It is
/// emitted at `WARN` because it means durable state may still read `Running`
/// with nobody working on it — an operator wants that in an ordinary log — and
/// it is rare by construction: at most one per abandoned trial, and only when
/// the backend has already failed.
///
/// # Fields
///
/// | Field | Type | Role |
/// |---|---|---|
/// | `trial` | `u64` | the abandoned trial, from the owner token |
/// | `worker` | `u64` | the worker that owned it, from the owner token |
/// | `operation` | `u64` | correlation; always [`OperationId::NONE`] here |
/// | `error` | `&'static str` | the *variant* of the finalization error |
/// | `recovery` | `&'static str` | whether the replay second boundary worked |
/// | `recovery_error` | `&'static str` | the *variant* of the replay error |
///
/// `recovery` uses `atune_core`'s [`TelemetryOutcome`] vocabulary so a reader
/// filtering this event and a metric event reads the same words, and
/// `recovery_error` is the string `none` exactly when `recovery` is `ok`.
///
/// # Why `operation` is always `NONE`
///
/// `atune_core` does track the operation this trial entered `Running` under —
/// `Study::finalize_owned` reads it and puts it on the `StudyEvent` it emits —
/// but that map is private to `atune_core::study` and no public accessor
/// exposes it. Minting a fresh id here would produce a number nothing else in
/// the trial's lifecycle shares, which correlates nothing while looking as if
/// it does; `NONE` is the reserved honest gap for exactly this case. The join
/// key that *is* real is `(trial, worker)`: the `StudyEvent::TrialStateChanged`
/// this same path emits carries both of them alongside the true operation id,
/// so a consumer that has the study's event stream can still stitch the two
/// together.
///
/// # Privacy
///
/// Every field is an integer identifier or a compile-time constant string, and
/// that is not an accident. No parameter value, objective value, command
/// argument, environment value, storage specification, checkpoint reference or
/// path can reach any of them, because none of those are ever in scope here and
/// the one value that *could* carry them — the error's rendered message — is
/// discarded by [`error_kind`] rather than logged. Trial and worker ids are
/// per-study counters, not user data, and are values rather than label
/// dimensions in the sense of `atune_core::telemetry::record`'s cardinality
/// contract: nothing here may be used to slice a time series.
fn report_cleanup_failure(
    token: TrialOwnerToken,
    error: &atune_facade::Error,
    recovery_error: Option<&atune_facade::Error>,
) {
    tracing::warn!(
        target: CLEANUP_TARGET,
        trial = token.trial_id().get(),
        worker = token.worker().get(),
        operation = OperationId::NONE.get(),
        error = error_kind(error),
        recovery = if recovery_error.is_some() {
            TelemetryOutcome::Failed.name()
        } else {
            TelemetryOutcome::Ok.name()
        },
        recovery_error = recovery_error.map_or("none", |error| error_kind(error)),
    );
}

/// Names a core error's variant, discarding everything it renders.
///
/// The rendered message is not safe to log from here and never becomes one.
/// `Error::Storage` carries whatever the backend said, which for the remote
/// backend is an `atune://host:port` specification and for the journal and
/// `sqlite` backends is a filesystem path; `NotFound`, `Conflict`, `Unsupported`,
/// `OutcomeUncertain` and `Backpressure` carry free-form context assembled
/// elsewhere; `Objective` wraps an arbitrary user error whose text is entirely
/// outside this crate's control. A variant name is a closed, compile-time set,
/// so it can be read by a log aggregator without any of that following it
/// there. A coarse label that still identifies the failure mode is a cheap
/// loss; a path in an aggregator is not one that can be taken back.
///
/// `atune_facade::Error` is `#[non_exhaustive]`, so a variant added upstream
/// falls through to `other` rather than breaking the build. That default is the
/// conservative direction: an unnamed failure mode is a diagnosis someone has
/// to work harder for, whereas a default that rendered the message would turn
/// every future variant into a potential leak.
fn error_kind(error: &atune_facade::Error) -> &'static str {
    use atune_facade::Error;
    match error {
        Error::TrialPruned => "trial_pruned",
        Error::TrialPaused => "trial_paused",
        Error::LostRace => "lost_race",
        Error::LeaseLost => "lease_lost",
        Error::OutcomeUncertain(_) => "outcome_uncertain",
        Error::Incompatible { .. } => "incompatible",
        Error::UnknownParam(_) => "unknown_param",
        Error::OutOfRange { .. } => "out_of_range",
        Error::InvalidSpace(_) => "invalid_space",
        Error::SpaceExhausted => "space_exhausted",
        Error::Backpressure(_) => "backpressure",
        Error::ResourceLimit { .. } => "resource_limit",
        Error::Unsupported(_) => "unsupported",
        Error::Conflict(_) => "conflict",
        Error::NotFound(_) => "not_found",
        Error::Storage(_) => "storage",
        Error::Sampler(_) => "sampler",
        Error::Scheduler(_) => "scheduler",
        Error::Objective(_) => "objective",
        _ => "other",
    }
}

/// A parked, owning ask/tell context.
///
/// The `slot` field is declared before `finalizer`: when it still contains a
/// context, Rust drops that borrowed context before the `Arc` that keeps its
/// core study alive. The context is lifetime-erased only after that owning
/// relationship has been installed.
#[derive(Debug)]
pub(crate) struct ParkedTrial {
    slot: Mutex<ParkedSlot>,
    finalizer: Arc<OwnerFinalizer>,
    token: TrialOwnerToken,
    owner_thread: ThreadId,
    cleanup: AtomicU8,
}

/// State of a parked context while no operation owns its mutable borrow.
#[derive(Debug)]
enum ParkedSlot {
    Present(Box<TrialCtx<'static>>),
    Entered,
    Closed,
}

/// The first close or retirement request, independent of the context slot.
#[derive(Clone, Copy, Debug)]
enum CleanupIntent {
    Close,
    Retire,
}

// OPEN accepts one cleanup intent; CLOSE_CLAIMED permanently prevents finalizing.
const OPEN: u8 = 0;
const CLOSE_PENDING: u8 = 1;
const RETIRE_PENDING: u8 = 2;
const CLOSE_CLAIMED: u8 = 3;

/// Owns the context for one operation and drains deferred cleanup on every exit.
struct ParkedFrame<'owner> {
    owner: &'owner ParkedTrial,
    ctx: Option<Box<TrialCtx<'static>>>,
}

impl Drop for ParkedFrame<'_> {
    fn drop(&mut self) {
        let Ok(mut slot) = self.owner.slot.lock() else {
            // The frame owns the context. Poisoned slot contents are never
            // inspected; closing through the independent atomic state keeps
            // the borrowed Study alive until the local context is dropped.
            // During unwind, finalization is deferred so a scheduler panic
            // cannot abort the process or replace the original panic.
            self.owner.request_close();
            self.owner.finalize_pending_close();
            drop(self.ctx.take());
            return;
        };

        let fallback_close = if matches!(&*slot, ParkedSlot::Entered) {
            match self.owner.cleanup.load(Ordering::SeqCst) {
                OPEN => {
                    if let Some(ctx) = self.ctx.take() {
                        *slot = ParkedSlot::Present(ctx);
                    } else {
                        *slot = ParkedSlot::Closed;
                    }
                    return;
                }
                CLOSE_PENDING | RETIRE_PENDING | CLOSE_CLAIMED => {
                    *slot = ParkedSlot::Closed;
                    false
                }
                _ => {
                    *slot = ParkedSlot::Closed;
                    true
                }
            }
        } else {
            // This cannot occur through healthy transitions, but do not lose
            // the context or skip the independent cleanup state transition.
            *slot = ParkedSlot::Closed;
            true
        };
        drop(slot);
        if fallback_close {
            self.owner.request_close();
        }
        self.owner.finalize_pending_close();
        drop(self.ctx.take());
    }
}

impl ParkedTrial {
    /// Poisons only the slot mutex for ownership regressions.
    #[cfg(test)]
    pub(super) fn poison_slot_for_test(&self) {
        let _slot = self.slot.lock().expect("slot starts healthy");
        panic!("inject parked-slot poison");
    }

    /// Takes ownership of a context while retaining the core study it borrows.
    pub(crate) fn try_new(ctx: TrialCtx<'_>, study: Arc<Study>) -> atune_facade::Result<Arc<Self>> {
        let token = ctx.handoff_token()?;
        let ctx = Box::new(super::borrowed_ctx::erase_ctx_lifetime(ctx));
        Ok(Arc::new(Self {
            slot: Mutex::new(ParkedSlot::Present(ctx)),
            finalizer: Arc::new(OwnerFinalizer { study }),
            token,
            owner_thread: thread::current().id(),
            cleanup: AtomicU8::new(OPEN),
        }))
    }

    /// Runs one live-context operation on the thread that created the ask.
    pub(crate) fn with_ctx<R>(
        &self,
        f: impl FnOnce(&mut TrialCtx<'static>) -> PyResult<R>,
    ) -> PyResult<R> {
        let ctx = self.enter_ctx()?;
        let mut frame = ParkedFrame {
            owner: self,
            ctx: Some(ctx),
        };
        let result = match frame.ctx.as_deref_mut() {
            Some(ctx) => f(ctx),
            None => Err(super::expired_trial()),
        };
        drop(frame);
        result
    }

    fn enter_ctx(&self) -> PyResult<Box<TrialCtx<'static>>> {
        if thread::current().id() != self.owner_thread {
            return Err(super::wrong_thread("Trial"));
        }
        let entered = {
            let mut slot = self
                .slot
                .lock()
                .map_err(|_| super::poisoned_ownership_state())?;
            if self.cleanup.load(Ordering::SeqCst) != OPEN {
                return Err(super::expired_trial());
            }
            match mem::replace(&mut *slot, ParkedSlot::Closed) {
                ParkedSlot::Present(ctx) => {
                    *slot = ParkedSlot::Entered;
                    Ok(ctx)
                }
                ParkedSlot::Entered => {
                    *slot = ParkedSlot::Entered;
                    Err(true)
                }
                ParkedSlot::Closed => {
                    *slot = ParkedSlot::Closed;
                    Err(false)
                }
            }
        };
        let ctx = entered.map_err(|is_reentrant| {
            if is_reentrant {
                super::reentrant_trial()
            } else {
                super::expired_trial()
            }
        })?;
        Ok(ctx)
    }

    /// Reads the durable attrs for the still-live trial represented by this
    /// owner. The live context owns writes; storage remains authoritative for
    /// the read because the write may already have crossed the sync boundary.
    pub(crate) fn user_attrs(&self) -> PyResult<BTreeMap<String, Value>> {
        self.ensure_active_on_owner()?;
        let id = self.with_ctx(|ctx| Ok(ctx.meta().id))?;
        trial_user_attrs(&self.finalizer.study, id).map_err(errors::err_to_py)
    }

    /// Whether this owner is the exact operation represented by `trial`.
    pub(crate) fn is_active(&self) -> PyResult<bool> {
        let slot = self
            .slot
            .lock()
            .map_err(|_| super::poisoned_ownership_state())?;
        Ok(self.cleanup.load(Ordering::SeqCst) == OPEN
            && matches!(&*slot, ParkedSlot::Present(_) | ParkedSlot::Entered))
    }

    /// Marks a successful tell as retired and releases the parked context.
    pub(crate) fn retire(&self) -> PyResult<()> {
        self.request_cleanup(CleanupIntent::Retire)
    }

    /// Terminalizes an abandoned ask/tell operation through the core's
    /// thread-safe owner-token path, then releases its borrowed context.
    pub(crate) fn close(&self) -> PyResult<()> {
        self.request_cleanup(CleanupIntent::Close)
    }

    fn request_cleanup(&self, intent: CleanupIntent) -> PyResult<()> {
        match intent {
            CleanupIntent::Close => self.request_close(),
            CleanupIntent::Retire => self.request_retire(),
        }
        let mut slot = self
            .slot
            .lock()
            .map_err(|_| super::poisoned_ownership_state())?;
        let ctx = match mem::replace(&mut *slot, ParkedSlot::Closed) {
            ParkedSlot::Present(ctx) => Some(ctx),
            ParkedSlot::Entered => {
                *slot = ParkedSlot::Entered;
                None
            }
            ParkedSlot::Closed => None,
        };
        drop(slot);
        if let Some(ctx) = ctx {
            self.finalize_pending_close();
            drop(ctx);
        }
        Ok(())
    }

    fn request_close(&self) {
        let _ =
            self.cleanup
                .compare_exchange(OPEN, CLOSE_PENDING, Ordering::SeqCst, Ordering::SeqCst);
    }

    fn request_retire(&self) {
        let _ =
            self.cleanup
                .compare_exchange(OPEN, RETIRE_PENDING, Ordering::SeqCst, Ordering::SeqCst);
    }

    fn finalize_pending_close(&self) {
        // User scheduler code runs in finalization. Calling it while unwinding
        // could trigger a second panic and abort the process. Keep the pending
        // intent unclaimed; the last owner can retry after unwinding ends.
        if thread::panicking() {
            return;
        }
        if self
            .cleanup
            .compare_exchange(
                CLOSE_PENDING,
                CLOSE_CLAIMED,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
        {
            self.finalizer.finalize(self.token);
        }
    }

    fn ensure_active_on_owner(&self) -> PyResult<()> {
        if thread::current().id() != self.owner_thread {
            return Err(super::wrong_thread("Trial"));
        }
        if !self.is_active()? {
            return Err(super::expired_trial());
        }
        Ok(())
    }
}

impl Drop for ParkedTrial {
    fn drop(&mut self) {
        // This independent state transition handles a poisoned slot without
        // inspecting its contents. The slot field then drops before `finalizer`, preserving
        // the erased context's borrow of the retained core Study.
        self.request_close();
        self.finalize_pending_close();
    }
}

/// Reads one trial's durable JSON attrs through the study view.
pub(crate) fn trial_user_attrs(
    study: &Study,
    id: TrialId,
) -> atune_facade::Result<BTreeMap<String, Value>> {
    study
        .view()?
        .all()
        .find(|trial| trial.id == id)
        .map(|trial| trial.user_attrs.clone())
        .ok_or_else(|| atune_facade::Error::NotFound(format!("trial {id}")))
}
