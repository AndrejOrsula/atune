//! Thread-aware ownership for live Python ask/tell trials.
//!
//! A core [`TrialCtx`] is borrowed from a core study, so it cannot simply be
//! put in a Python object and forgotten. The parked path gives the context an
//! owning `Arc` state, checks the creating thread before every operation, and
//! keeps a thread-safe owner token for finalization. A Python reference may
//! therefore be released on any thread without asking `PyO3` to dereference the
//! context there.
//!
//! # Evidence for a cleanup that fails
//!
//! Releasing that reference runs [`ParkedTrial::drop`], which terminalizes the
//! abandoned trial. `Drop` has no error return channel and must not panic, so
//! when the durable side of that cleanup fails — a remote backend that
//! disconnected mid-finalization is the motivating case — nothing can be
//! returned to the Python caller, who has by then already let go of the handle.
//! Rather than invent a fallible `Drop`, this module writes one structured
//! `tracing` event per failure on the [`CLEANUP_TARGET`] target and leaves the
//! decision about where it goes to the application, exactly as
//! `atune_core::telemetry` does. Nothing here installs a subscriber; with no
//! subscriber the emit site is a disabled-callsite check and a return, and the
//! observable behaviour of a drop is identical either way.
//!
//! The event is deliberately thin. See [`report_cleanup_failure`] for the field
//! set and for why an error's rendered message is never one of the fields.

use std::collections::BTreeMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

use atune_facade::atune_core::telemetry::{OperationId, Outcome as TelemetryOutcome};
use atune_facade::id::TrialId;
use atune_facade::objective::{Outcome, TrialCtx};
use atune_facade::storage::{TerminalOutcome, TrialOwnerToken};
use pyo3::prelude::*;
use pyo3::types::PyAny;
use serde_json::Value;

use crate::convert::outcome_from_py;
use crate::errors::AtuneError;

/// The `tracing` target every best-effort-cleanup failure event is emitted on.
///
/// Deliberately *not* `atune_core::telemetry::METRICS_TARGET`. That target's
/// contract is a fixed four-field measurement whose `metric` label comes from a
/// closed enum in `atune_core`; a cleanup failure is neither a measurement nor
/// one of those metrics, and widening that field set on that target would break
/// the exporters bound to it. Stable in the same sense the core's target is: an
/// exporter filters on this string, so changing it silently disconnects a
/// deployed filter instead of failing a build.
pub(crate) const CLEANUP_TARGET: &str = "atune_py::cleanup";

/// The core handle used by a dropped Python owner to finish its durable trial.
///
/// `atune_facade::Study` coordinates through thread-safe storage and scheduler
/// seams, and its `finalize_owned` entry point is specifically the non-borrowed
/// companion to ask/tell. Keeping it behind an `Arc` means cleanup does not
/// need to access the borrowed `TrialCtx` from the finalizing thread.
#[derive(Debug)]
struct OwnerFinalizer {
    study: Arc<atune_facade::Study>,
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
/// `sqlite` backends is a filesystem path; `NotFound`, `Conflict`, `Unsupported`
/// and `Backpressure` carry free-form context assembled elsewhere; `Objective`
/// wraps an arbitrary user error whose text is entirely outside this crate's
/// control. A variant name is a closed, compile-time set, so it can be read by
/// a log aggregator without any of that following it there. A coarse label that
/// still identifies the failure mode is a cheap loss; a path in an aggregator
/// is not one that can be taken back.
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
        Error::Incompatible { .. } => "incompatible",
        Error::UnknownParam(_) => "unknown_param",
        Error::OutOfRange { .. } => "out_of_range",
        Error::InvalidSpace(_) => "invalid_space",
        Error::SpaceExhausted => "space_exhausted",
        Error::LostRace => "lost_race",
        Error::Backpressure(_) => "backpressure",
        Error::ResourceLimit { .. } => "resource_limit",
        Error::Unsupported(_) => "unsupported",
        Error::LeaseLost => "lease_lost",
        Error::Conflict(_) => "conflict",
        Error::NotFound(_) => "not_found",
        Error::Storage(_) => "storage",
        Error::Sampler(_) => "sampler",
        Error::Scheduler(_) => "scheduler",
        Error::Objective(_) => "objective",
        _ => "other",
    }
}

/// The per-wrapper slot for one active mutation run.
///
/// The slot owns only a run-local stop flag. It never retains the Python
/// wrapper, objective, callback or core handle, so a callback scheduler cannot
/// form a cycle back to its owner.
#[derive(Debug, Default)]
pub(crate) struct ActiveRunSlot {
    active: Mutex<Option<Arc<ActiveRunState>>>,
}

/// State owned by one [`ActiveRunGuard`].
#[derive(Debug)]
struct ActiveRunState {
    stop: Arc<AtomicBool>,
}

/// RAII ownership of one active mutation run.
///
/// Dropping the guard clears the slot on every return path, including Python
/// exceptions, storage errors, timeout and panic unwinding.
#[derive(Debug)]
pub(crate) struct ActiveRunGuard {
    slot: Arc<ActiveRunSlot>,
    state: Arc<ActiveRunState>,
}

impl ActiveRunSlot {
    /// Creates an empty run slot.
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Claims the slot, or refuses a nested/competing mutation.
    pub(crate) fn acquire(self: &Arc<Self>) -> PyResult<ActiveRunGuard> {
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if active.is_some() {
            return Err(active_run_error());
        }
        let state = Arc::new(ActiveRunState {
            stop: Arc::new(AtomicBool::new(false)),
        });
        *active = Some(Arc::clone(&state));
        Ok(ActiveRunGuard {
            slot: Arc::clone(self),
            state,
        })
    }

    /// Refuses a mutation while another run owns the slot.
    pub(crate) fn ensure_idle(&self) -> PyResult<()> {
        let active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if active.is_some() {
            Err(active_run_error())
        } else {
            Ok(())
        }
    }

    /// Requests stop for the current run, if one exists.
    pub(crate) fn stop(&self) {
        let active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(state) = active.as_ref() {
            state.stop.store(true, Ordering::SeqCst);
        }
    }
}

impl ActiveRunGuard {
    /// Clones the run-local stop flag for the core clock.
    pub(crate) fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.state.stop)
    }
}

impl Drop for ActiveRunGuard {
    fn drop(&mut self) {
        let mut active = self
            .slot
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if active
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, &self.state))
        {
            active.take();
        }
    }
}

/// Error returned when a Study mutation is already in progress.
pub(crate) fn active_run_error() -> PyErr {
    AtuneError::new_err(
        "a Study mutation is already running: nested optimize(), ask(), tell(), or reevaluate() is not allowed",
    )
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
}

/// State of a parked context while no operation owns its mutable borrow.
#[derive(Debug)]
enum ParkedSlot {
    Present(Box<TrialCtx<'static>>),
    Entered { pending: Option<CleanupIntent> },
    Closed,
}

/// The first close or retirement requested while an operation is entered.
#[derive(Clone, Copy, Debug)]
enum CleanupIntent {
    Close,
    Retire,
}

/// Owns the context for one operation and drains deferred cleanup on every exit.
struct ParkedFrame<'a> {
    owner: &'a ParkedTrial,
    ctx: Option<Box<TrialCtx<'static>>>,
}

impl Drop for ParkedFrame<'_> {
    fn drop(&mut self) {
        let (ctx, intent) = {
            let mut slot = self
                .owner
                .slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ParkedSlot::Entered { pending } = &mut *slot else {
                // Only this frame can replace Entered, and it does so once.
                return;
            };
            let intent = pending.take();
            if intent.is_some() {
                *slot = ParkedSlot::Closed;
                (self.ctx.take(), intent)
            } else {
                let Some(ctx) = self.ctx.take() else {
                    *slot = ParkedSlot::Closed;
                    return;
                };
                *slot = ParkedSlot::Present(ctx);
                (None, None)
            }
        };

        if let Some(ctx) = ctx {
            if matches!(intent, Some(CleanupIntent::Close)) {
                self.owner.finalizer.finalize(self.owner.token);
            }
            drop(ctx);
        }
    }
}

impl ParkedTrial {
    /// Takes ownership of a context while retaining the core study it borrows.
    pub(crate) fn new(
        ctx: TrialCtx<'_>,
        study: Arc<atune_facade::Study>,
    ) -> atune_facade::Result<Arc<Self>> {
        let token = ctx.handoff_token()?;
        let ctx = Box::new(erase_ctx_lifetime(ctx));
        Ok(Arc::new(Self {
            slot: Mutex::new(ParkedSlot::Present(ctx)),
            finalizer: Arc::new(OwnerFinalizer { study }),
            token,
            owner_thread: thread::current().id(),
        }))
    }

    /// Runs one live-context operation on the thread that created the ask.
    pub(crate) fn with_ctx<R>(
        &self,
        f: impl FnOnce(&mut TrialCtx<'static>) -> PyResult<R>,
    ) -> PyResult<R> {
        if thread::current().id() != self.owner_thread {
            return Err(wrong_thread("Trial"));
        }
        let entered = {
            let mut slot = self
                .slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match std::mem::replace(&mut *slot, ParkedSlot::Closed) {
                ParkedSlot::Present(ctx) => {
                    *slot = ParkedSlot::Entered { pending: None };
                    Ok(ctx)
                }
                entered @ ParkedSlot::Entered { pending: None } => {
                    *slot = entered;
                    Err(true)
                }
                entered @ ParkedSlot::Entered { pending: Some(_) } => {
                    *slot = entered;
                    Err(false)
                }
                ParkedSlot::Closed => Err(false),
            }
        };
        let ctx = entered.map_err(|is_reentrant| {
            if is_reentrant {
                reentrant_trial()
            } else {
                expired_trial()
            }
        })?;
        let mut frame = ParkedFrame {
            owner: self,
            ctx: Some(ctx),
        };
        let result = match frame.ctx.as_deref_mut() {
            Some(ctx) => f(ctx),
            None => Err(expired_trial()),
        };
        drop(frame);
        result
    }

    /// Reads the durable attrs for the still-live trial represented by this
    /// owner. The live context owns writes; storage remains authoritative for
    /// the read because the write may already have crossed the sync boundary.
    pub(crate) fn user_attrs(&self) -> PyResult<BTreeMap<String, Value>> {
        self.ensure_active_on_owner()?;
        let id = self.with_ctx(|ctx| Ok(ctx.meta().id))?;
        trial_user_attrs(&self.finalizer.study, id).map_err(crate::errors::err_to_py)
    }

    /// Whether this owner is the exact operation represented by `trial`.
    pub(crate) fn is_active(&self) -> bool {
        let slot = self
            .slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        matches!(
            &*slot,
            ParkedSlot::Present(_) | ParkedSlot::Entered { pending: None }
        )
    }

    /// Marks a successful tell as retired and releases the parked context.
    pub(crate) fn retire(&self) {
        self.request_cleanup(CleanupIntent::Retire);
    }

    /// Terminalizes an abandoned ask/tell operation through the core's
    /// thread-safe owner-token path, then releases its borrowed context.
    pub(crate) fn close(&self) {
        self.request_cleanup(CleanupIntent::Close);
    }

    fn request_cleanup(&self, intent: CleanupIntent) {
        let ctx = {
            let mut slot = self
                .slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match std::mem::replace(&mut *slot, ParkedSlot::Closed) {
                ParkedSlot::Present(ctx) => Some(ctx),
                ParkedSlot::Entered { pending: None } => {
                    *slot = ParkedSlot::Entered {
                        pending: Some(intent),
                    };
                    None
                }
                entered @ ParkedSlot::Entered { pending: Some(_) } => {
                    *slot = entered;
                    None
                }
                ParkedSlot::Closed => None,
            }
        };
        if let Some(ctx) = ctx {
            if matches!(intent, CleanupIntent::Close) {
                self.finalizer.finalize(self.token);
            }
            drop(ctx);
        }
    }

    fn ensure_active_on_owner(&self) -> PyResult<()> {
        if thread::current().id() != self.owner_thread {
            return Err(wrong_thread("Trial"));
        }
        if !self.is_active() {
            return Err(expired_trial());
        }
        Ok(())
    }
}

impl Drop for ParkedTrial {
    fn drop(&mut self) {
        // This path is deliberately thread-agnostic. It never dereferences the
        // context, and `close` uses only the copied owner token and the core
        // handle's synchronized lifecycle state before dropping the context.
        self.close();
    }
}

/// A non-owning view of the worker-stack context used by `optimize`.
///
/// The pointer is only dereferenced after the creating-thread check **and** the
/// re-entrancy check, which are two different exclusions: the first rules out a
/// second thread, the second rules out this thread calling in twice through a
/// garbage-collector finalizer. The wrapper is `Send` because Python may release
/// its final reference elsewhere; moving the wrapper does not move or access the
/// referent, and its only cross-thread action is an atomic liveness flip.
#[derive(Debug)]
pub(crate) struct BorrowedCtx {
    ptr: NonNull<TrialCtx<'static>>,
    owner_thread: ThreadId,
    active: Arc<AtomicBool>,
    /// Set while [`BorrowedCtx::with_ctx`] holds the `&mut`.
    ///
    /// The owner-thread check alone does **not** establish exclusivity, because
    /// the thread can re-enter itself. Any Python allocation inside the closure
    /// can drive a garbage collection, an arbitrary `__del__` can run there, and
    /// that finalizer can call another `Trial` method — producing a second
    /// `&mut` to the same context while the first is live. `Trial.params` is the
    /// concrete case: it iterates `ctx.params()` while building a `dict`, so a
    /// re-entrant `suggest` would insert into the map being iterated.
    ///
    /// Atomic rather than `Cell` only so the manual `Sync` impl stays true; the
    /// flag is written by the owner thread alone.
    entered: AtomicBool,
}

// SAFETY: the pointer is never dereferenced unless `owner_thread` matches the
// current thread. Cross-thread destruction only updates `active` atomically.
#[allow(unsafe_code)]
unsafe impl Send for BorrowedCtx {}

// SAFETY: sharing the wrapper cannot create two mutable accesses. Only the
// unique creating thread passes the owner check and dereferences the pointer;
// every other thread can only observe or clear the atomic liveness flag. That
// alone bounds it to one thread but not to one *frame*, so `entered` bounds it
// to one frame as well — see the field, and `with_ctx`.
#[allow(unsafe_code)]
unsafe impl Sync for BorrowedCtx {}

impl BorrowedCtx {
    pub(crate) fn new(ctx: &mut TrialCtx<'_>) -> (Self, Arc<AtomicBool>) {
        let ptr = NonNull::from(ctx).cast();
        let active = Arc::new(AtomicBool::new(true));
        (
            Self {
                ptr,
                owner_thread: thread::current().id(),
                active: Arc::clone(&active),
                entered: AtomicBool::new(false),
            },
            active,
        )
    }

    #[allow(unsafe_code)]
    pub(crate) fn with_ctx<R>(
        &self,
        f: impl FnOnce(&mut TrialCtx<'static>) -> PyResult<R>,
    ) -> PyResult<R> {
        if thread::current().id() != self.owner_thread {
            return Err(wrong_thread("Trial"));
        }
        if !self.active.load(Ordering::SeqCst) {
            return Err(expired_trial());
        }
        // Claimed before the dereference and released by `Drop` on every exit,
        // so the `&mut` below is the only one in existence for its whole life.
        // See the field's documentation for the path this closes.
        let _entered = EntryGuard::claim(&self.entered).ok_or_else(reentrant_trial)?;
        // SAFETY: three conditions hold at this point and together give the
        // `&mut` its exclusivity. The owner-thread check rejects every other
        // thread, so no second *thread* can be here. The entry guard rejects
        // this thread re-entering itself, so no second *frame* can be here.
        // `active` is cleared before the core returns or drops the stack context
        // this points at, so the referent outlives the borrow. The pointer came
        // from a live `&mut TrialCtx`, so it is aligned and non-null.
        f(unsafe { &mut *self.ptr.as_ptr() })
    }

    pub(crate) fn retire(&self) {
        self.active.store(false, Ordering::SeqCst);
    }
}

/// The terminal action parsed before a parked owner is touched.
#[derive(Debug)]
pub(crate) enum Term {
    /// Complete with objective values.
    Complete(Outcome),
    /// Record a prune.
    Pruned,
    /// Record a failure with a message.
    Failed(String),
}

/// Parses and validates the public `tell` terminal arguments.
pub(crate) fn parse_term(
    values: Option<&Bound<'_, PyAny>>,
    state: Option<&str>,
    expected_objectives: usize,
) -> PyResult<Term> {
    match state {
        None => {
            let values = values.ok_or_else(|| {
                AtuneError::new_err("tell() needs a value unless a terminal state= is given")
            })?;
            let outcome = outcome_from_py(values).map_err(AtuneError::new_err)?;
            if outcome.len() != expected_objectives {
                return Err(AtuneError::new_err(format!(
                    "terminal complete: study declares {expected_objectives} objective(s), got {}",
                    outcome.len()
                )));
            }
            Ok(Term::Complete(outcome))
        }
        Some("pruned") => Ok(Term::Pruned),
        Some("failed") => {
            let message = match values {
                Some(value) => value.str()?.extract::<String>()?,
                None => "trial failed".to_owned(),
            };
            Ok(Term::Failed(message))
        }
        Some(other) => Err(AtuneError::new_err(format!(
            "unknown tell state {other:?}: expected \"pruned\" or \"failed\""
        ))),
    }
}

/// Error returned when a live handle is used after terminalization.
pub(crate) fn expired_trial() -> PyErr {
    AtuneError::new_err(
        "this trial is no longer active: its objective has already returned to atune",
    )
}

/// Error returned instead of entering a live context that is already entered.
///
/// The situation is always the same shape: a `Trial` method is running, that
/// method allocates a Python object, the allocation drives a garbage collection,
/// and the collection runs a `__del__` that reaches back into the same `Trial`
/// on the same thread. Nothing about it is the caller's fault in an obvious way,
/// so the message names the mechanism rather than blaming the call.
pub(crate) fn reentrant_trial() -> PyErr {
    AtuneError::new_err(
        "this trial is already in use on this thread: a Trial method was re-entered \
         from inside another one (usually a `__del__` run by the garbage collector \
         during a Trial call). Move the work out of the finalizer, or call \
         `gc.disable()` around the objective.",
    )
}

/// Clears the re-entrancy flag however the guarded call leaves — return, Python
/// error, or a panic pyo3 catches at the boundary.
struct EntryGuard<'a>(&'a AtomicBool);

impl Drop for EntryGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

impl<'a> EntryGuard<'a> {
    /// Claims `flag`, or `None` if the context is already entered.
    fn claim(flag: &'a AtomicBool) -> Option<Self> {
        flag.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .ok()
            .map(|_| Self(flag))
    }
}

/// Error returned instead of dereferencing a live context from another thread.
pub(crate) fn wrong_thread(kind: &str) -> PyErr {
    AtuneError::new_err(format!(
        "{kind} belongs to another thread and cannot be used from this thread"
    ))
}

/// Reads one trial's durable JSON attrs through the study view.
pub(crate) fn trial_user_attrs(
    study: &atune_facade::Study,
    id: TrialId,
) -> atune_facade::Result<BTreeMap<String, Value>> {
    study
        .view()?
        .all()
        .find(|trial| trial.id == id)
        .map(|trial| trial.user_attrs.clone())
        .ok_or_else(|| atune_facade::Error::NotFound(format!("trial {id}")))
}

/// Erases the context borrow after the parked owner has retained the core
/// `Study` in its finalizer. The context is dropped before that `Arc` field.
#[allow(
    unsafe_code,
    clippy::useless_transmute,
    clippy::missing_transmute_annotations
)]
fn erase_ctx_lifetime(ctx: TrialCtx<'_>) -> TrialCtx<'static> {
    // SAFETY: `ParkedTrial::new` stores the returned context in a field that is
    // dropped before `OwnerFinalizer::study`, which owns the core study borrowed
    // by this context. The owner state is itself held by every live `Trial` and
    // by the `Study`'s parked slot, so neither can outlive the borrowed core.
    unsafe { core::mem::transmute::<TrialCtx<'_>, TrialCtx<'static>>(ctx) }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "small ownership helpers are tested directly, and a test may panic"
)]
mod tests {
    //! The `Drop`-cleanup event is a *string* contract with a log aggregator:
    //! its target, its field names and the vocabulary of its constant-string
    //! values are what an exporter binds to, and its privacy guarantee is what
    //! makes it safe to send there. Both are pinned here so that changing
    //! either is a visible, deliberate edit rather than a silent break.

    const PARKED_CLOSE_CHILD_MODE: &str = "ATUNE_PY_PARKED_CLOSE_CHILD";

    use super::{CLEANUP_TARGET, ParkedTrial, wrong_thread};
    use atune_facade::atune_core::telemetry::OperationId;
    use atune_facade::atune_core::trial::{TrialDelta, TrialRecord, TrialTemplate};
    use atune_facade::id::{StudyId, TrialId};
    use atune_facade::storage::{
        AbandonRequest, ClaimRequest, Cursor, FailStaleRequest, FencedMutationRequest,
        FinalizationAcquireRequest, FinalizationIntent, FinalizationObservation, FinalizationToken,
        FinalizedStateRequest, LeaseObservation, MemStorage, OutboxAdvanceRequest,
        OutboxEffectCompletion, OutboxEffectKey, OutboxKey, OutboxPage, OutboxPageRequest,
        OutboxPhase, OutboxRecord, RenewRequest, ReplacementOutcome, ReservationOutcome,
        ReserveAndCreateRequest, Scope, StateBlob, Storage, StudyCatalog, TerminalRequest,
        TrialLifecycleStorage, TrialOwnerToken,
    };
    use atune_facade::trial::{FrozenTrial, TrialState};
    use atune_facade::{Distribution, ParamValue, Result, StudyConfig, UserAttrs};
    use pyo3::prelude::Python;
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::{Arc, Mutex};

    /// Fault selector: the backend behaves exactly like the real thing.
    const FAULT_NONE: u8 = 0;
    /// The durable terminal commit fails; the outbox replay still succeeds.
    const FAULT_TERMINAL: u8 = 1;
    /// The terminal commit fails and so does the outbox replay behind it.
    const FAULT_TERMINAL_AND_REPLAY: u8 = 2;

    /// What a broken backend puts in `Error::Storage`, shaped like the real
    /// thing.
    ///
    /// The remote backend renders its `atune://` endpoint into that variant and
    /// the journal backend renders its file, which is precisely why the
    /// variant's rendered message must never be logged. Injecting both shapes
    /// at once gives the privacy assertions something concrete to hunt for
    /// instead of asserting the absence of nothing in particular.
    const LEAKY_BACKEND_MESSAGE: &str =
        "atune://worker.invalid:7777 lost while writing /tmp/study.atj";

    /// The substrings that must never appear anywhere in an emitted event.
    const FORBIDDEN_FRAGMENTS: [&str; 5] = [
        "atune://",
        "worker.invalid",
        "/tmp",
        ".atj",
        LEAKY_BACKEND_MESSAGE,
    ];

    /// One captured event: field names in emission order and their values.
    #[derive(Debug, Default)]
    struct CapturedEvent {
        /// Field names, in the order the callsite declared them.
        fields: Vec<String>,
        /// Rendered field values, parallel to `fields`.
        values: Vec<String>,
    }

    impl tracing::field::Visit for CapturedEvent {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn core::fmt::Debug) {
            self.fields.push(field.name().to_owned());
            self.values.push(format!("{value:?}"));
        }

        // An aggregator stores a string field as the bare string, not as its
        // `Debug` rendering; capturing it the same way keeps the privacy
        // assertions honest about what would actually be shipped.
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            self.fields.push(field.name().to_owned());
            self.values.push(value.to_owned());
        }
    }

    /// A subscriber that keeps every cleanup event and ignores everything else.
    ///
    /// Modelled on the one in `atune_core::telemetry`'s own tests, which is
    /// private to that crate; the field-capturing shape is small enough that
    /// owning a copy costs less than a seam across a crate boundary would.
    #[derive(Debug, Default)]
    struct Capture {
        /// Events seen on the cleanup target, in order.
        events: Arc<Mutex<Vec<CapturedEvent>>>,
    }

    impl tracing::Subscriber for Capture {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == CLEANUP_TARGET
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut captured = CapturedEvent::default();
            event.record(&mut captured);
            self.events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(captured);
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    /// [`MemStorage`], breakable on the finalization path only.
    ///
    /// `atune_py` had no way to simulate a failing backend before this, and the
    /// failure this guards against — a backend that dies *during* finalization —
    /// cannot be produced by driving the public Python surface, because every
    /// public path either finalizes successfully or never starts. Injecting the
    /// fault at the two storage calls `finalize_owned` and
    /// `recover_finalizations` make is therefore the smallest honest way to
    /// reach the emit site. The switch is armed after `ask`, so trial creation
    /// and the claim run against an unbroken backend.
    #[derive(Debug)]
    struct FailingStorage {
        /// The real backend everything delegates to.
        inner: MemStorage,
        /// Which fault is currently armed.
        fault: Arc<AtomicU8>,
    }

    impl FailingStorage {
        /// A backend that breaks whatever `fault` currently selects.
        fn new(fault: &Arc<AtomicU8>) -> Self {
            Self {
                inner: MemStorage::new(),
                fault: Arc::clone(fault),
            }
        }

        /// The injected backend failure, shaped like a real one.
        fn injected() -> atune_facade::Error {
            atune_facade::Error::Storage(LEAKY_BACKEND_MESSAGE.to_owned())
        }

        /// Whether the durable terminal commit is currently broken.
        fn breaks_terminal(&self) -> bool {
            matches!(
                self.fault.load(Ordering::SeqCst),
                FAULT_TERMINAL | FAULT_TERMINAL_AND_REPLAY
            )
        }

        /// Whether the outbox replay behind it is currently broken.
        fn breaks_replay(&self) -> bool {
            self.fault.load(Ordering::SeqCst) == FAULT_TERMINAL_AND_REPLAY
        }
    }

    impl Storage for FailingStorage {
        fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
            self.inner.create_study(cfg)
        }

        fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
            self.inner.study_config(study)
        }

        fn study_user_attrs(&self, study: StudyId) -> Result<UserAttrs> {
            self.inner.study_user_attrs(study)
        }

        fn set_study_user_attr(
            &self,
            study: StudyId,
            key: &str,
            value: serde_json::Value,
        ) -> Result<()> {
            self.inner.set_study_user_attr(study, key, value)
        }

        fn create_trial(
            &self,
            study: StudyId,
            template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            self.inner.create_trial(study, template)
        }

        fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
            self.inner.try_transition(trial, from, to)
        }

        fn write_params(
            &self,
            trial: TrialId,
            batch: &[(String, Distribution, ParamValue)],
        ) -> Result<()> {
            self.inner.write_params(trial, batch)
        }

        fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
            self.inner.report(trial, step, values)
        }

        fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
            self.inner.set_values(trial, values)
        }

        fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
            self.inner.set_error(trial, message)
        }

        fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
            self.inner.heartbeat(trial, now_millis)
        }

        fn set_trial_user_attr(
            &self,
            trial: TrialId,
            key: &str,
            value: serde_json::Value,
        ) -> Result<()> {
            self.inner.set_trial_user_attr(trial, key, value)
        }

        fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
            self.inner.put_state(scope, blob)
        }

        fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
            self.inner.get_state(scope)
        }

        fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
            Some(self)
        }

        fn study_catalog(&self) -> Option<&dyn StudyCatalog> {
            self.inner.study_catalog()
        }

        fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
            self.inner.sync(study, cursor)
        }

        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            self.inner.get_trial(trial)
        }
    }

    impl TrialLifecycleStorage for FailingStorage {
        fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
            self.inner.observe_finalization(study)
        }

        fn acquire_finalization(
            &self,
            request: FinalizationAcquireRequest,
        ) -> Result<FinalizationToken> {
            self.inner.acquire_finalization(request)
        }

        fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
            self.inner.renew_finalization(token)
        }

        fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
            self.inner.release_finalization(token)
        }

        fn mutate_owned(
            &self,
            owner: FinalizationToken,
            request: FencedMutationRequest,
        ) -> Result<()> {
            self.inner.mutate_owned(owner, request)
        }

        fn terminal_with_intent_owned(
            &self,
            owner: FinalizationToken,
            request: TerminalRequest,
            intent: FinalizationIntent,
        ) -> Result<OutboxKey> {
            if self.breaks_terminal() {
                return Err(Self::injected());
            }
            self.inner
                .terminal_with_intent_owned(owner, request, intent)
        }

        fn advance_outbox_owned(
            &self,
            owner: FinalizationToken,
            request: OutboxAdvanceRequest,
            operation: OperationId,
        ) -> Result<OutboxPhase> {
            self.inner.advance_outbox_owned(owner, request, operation)
        }

        fn list_outbox_page(&self, request: OutboxPageRequest) -> Result<OutboxPage> {
            if self.breaks_replay() {
                return Err(Self::injected());
            }
            self.inner.list_outbox_page(request)
        }

        fn reserve_and_create_if_budget(
            &self,
            request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            TrialLifecycleStorage::reserve_and_create_if_budget(&self.inner, request)
        }

        fn abandon(&self, request: AbandonRequest) -> Result<bool> {
            TrialLifecycleStorage::abandon(&self.inner, request)
        }

        fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
            TrialLifecycleStorage::observe(&self.inner, trial)
        }

        fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
            TrialLifecycleStorage::claim(&self.inner, request)
        }

        fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
            TrialLifecycleStorage::renew(&self.inner, request)
        }

        fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
            TrialLifecycleStorage::fail_stale(&self.inner, request)
        }

        fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
            TrialLifecycleStorage::fenced_mutate(&self.inner, request)
        }

        fn terminal(&self, request: TerminalRequest) -> Result<()> {
            TrialLifecycleStorage::terminal(&self.inner, request)
        }

        fn terminal_with_intent(
            &self,
            request: TerminalRequest,
            intent: FinalizationIntent,
        ) -> Result<OutboxKey> {
            if self.breaks_terminal() {
                return Err(Self::injected());
            }
            TrialLifecycleStorage::terminal_with_intent(&self.inner, request, intent)
        }

        fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
            TrialLifecycleStorage::advance_outbox(&self.inner, request)
        }

        fn get_outbox(&self, key: OutboxKey) -> Result<Option<OutboxRecord>> {
            TrialLifecycleStorage::get_outbox(&self.inner, key)
        }

        fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
            if self.breaks_replay() {
                return Err(Self::injected());
            }
            TrialLifecycleStorage::list_outbox(&self.inner)
        }

        fn complete_outbox_effect(&self, request: OutboxEffectCompletion) -> Result<()> {
            TrialLifecycleStorage::complete_outbox_effect(&self.inner, request)
        }

        fn create_replacement(&self, effect: OutboxEffectKey) -> Result<ReplacementOutcome> {
            TrialLifecycleStorage::create_replacement(&self.inner, effect)
        }

        fn put_finalized_state(&self, request: FinalizedStateRequest) -> Result<()> {
            TrialLifecycleStorage::put_finalized_state(&self.inner, request)
        }
    }

    /// Asks for one trial, parks it the way the binding does, arms `fault`, and
    /// drops the owner — the exact sequence a Python `Trial` released without
    /// `tell()` produces.
    ///
    /// Returns the states the study's trials ended in, so a caller can assert
    /// that the *behaviour* of the drop is unchanged by telemetry.
    fn park_then_drop(fault: &Arc<AtomicU8>, armed: u8) -> Vec<TrialState> {
        let storage = Arc::new(FailingStorage::new(fault));
        let study = Arc::new(
            atune_facade::Study::builder()
                .storage(storage)
                .create(StudyConfig::new("adp-04"))
                .expect("the study is created against an unbroken backend"),
        );
        let owner = {
            let ctx = study
                .ask()
                .expect("ask succeeds before any fault is armed")
                .expect("the default budget yields a trial");
            ParkedTrial::new(ctx, Arc::clone(&study)).expect("the context hands off its token")
        };
        fault.store(armed, Ordering::SeqCst);
        drop(owner);
        fault.store(FAULT_NONE, Ordering::SeqCst);
        study
            .view()
            .expect("the view reads an unbroken backend")
            .all()
            .map(|trial| trial.state)
            .collect()
    }

    /// Runs `body` with a capturing subscriber installed and returns what it saw.
    fn captured(body: impl FnOnce()) -> Vec<CapturedEvent> {
        let events = Arc::new(Mutex::new(Vec::new()));
        let subscriber = Capture {
            events: Arc::clone(&events),
        };
        tracing::subscriber::with_default(subscriber, body);
        let mut events = events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        core::mem::take(&mut events)
    }

    /// Re-entering a live context on the owner thread is refused rather than
    /// aliased.
    ///
    /// The realistic trigger is a garbage collection: a `Trial` method allocates
    /// a Python object, the allocation drives a collection, and the collection
    /// runs a `__del__` that calls back into the same `Trial`. That path is
    /// asserted here at the seam instead of through `CPython`, because reproducing
    /// it through the collector means pinning *when* a collection happens — the
    /// one thing `CPython` does not promise. The condition the guard exists for is
    /// exactly this: `with_ctx` entered while `with_ctx` is on the stack.
    ///
    /// Without the guard the borrowed path hands out a second `&mut TrialCtx`
    /// while the first is live, which is undefined behaviour and, on
    /// `Trial.params`, a live iteration of the very map a re-entrant `suggest`
    /// inserts into. The parked path is not unsound — its `Mutex` prevents the
    /// second `&mut` — but `std`'s mutex is not reentrant, so it would hang on a
    /// lock only this thread can release.
    #[test]
    fn a_re_entered_context_is_refused_on_both_owner_kinds() {
        // The refusal is a `PyErr`, so rendering one needs a live interpreter.
        crate::init_python();
        let storage = Arc::new(FailingStorage::new(&Arc::new(AtomicU8::new(FAULT_NONE))));
        let study = Arc::new(
            atune_facade::Study::builder()
                .storage(storage)
                .create(StudyConfig::new("reentrancy"))
                .expect("the study is created against an unbroken backend"),
        );

        // The borrowed owner: the shape `optimize` hands to a Python objective.
        {
            let mut ctx = study
                .ask()
                .expect("ask succeeds")
                .expect("the default budget yields a trial");
            let (borrowed, _active) = super::BorrowedCtx::new(&mut ctx);
            let outcome = borrowed.with_ctx(|_outer| {
                let inner = borrowed.with_ctx(|_inner| Ok(()));
                Ok(inner)
            });
            let inner = outcome.expect("the outer call itself succeeds");
            let error = inner.expect_err("the inner call must be refused");
            assert!(
                Python::attach(|_| error.to_string()).contains("already in use"),
                "the refusal names the mechanism: {error}"
            );
            // And the flag is released, so the next ordinary call still works.
            borrowed
                .with_ctx(|_| Ok(()))
                .expect("a later call is unaffected by the refused one");
        }

        // The parked owner: the shape `ask`/`tell` hands to Python.
        let owner = {
            let ctx = study
                .ask()
                .expect("ask succeeds")
                .expect("the default budget yields a trial");
            ParkedTrial::new(ctx, Arc::clone(&study)).expect("the context hands off its token")
        };
        let outcome = owner.with_ctx(|_outer| {
            let inner = owner.with_ctx(|_inner| Ok(()));
            Ok(inner)
        });
        let inner = outcome.expect("the outer call itself succeeds");
        let error = inner.expect_err("the inner call must be refused, not deadlock");
        assert!(
            Python::attach(|_| error.to_string()).contains("already in use"),
            "the refusal names the mechanism: {error}"
        );
        owner
            .with_ctx(|_| Ok(()))
            .expect("a later call is unaffected by the refused one");
    }

    /// A close requested by Python finalization can run while a parked getter
    /// still holds the context. Run each case in a bounded child: the original
    /// bug recursively locked `ctx`, which otherwise hangs the whole test
    /// process and every test behind it.
    #[test]
    fn parked_close_during_with_ctx_is_deferred_through_all_exits() {
        const TEST_NAME: &str =
            "ownership::tests::parked_close_during_with_ctx_is_deferred_through_all_exits";

        if let Ok(mode) = std::env::var(PARKED_CLOSE_CHILD_MODE) {
            parked_close_child(&mode);
            return;
        }

        for mode in [
            "ok",
            "error",
            "unwind",
            "foreign-close",
            "retire",
            "successful-close",
            "error-control",
            "unwind-control",
            "noisy",
        ] {
            let mut child = std::process::Command::new(
                std::env::current_exe().expect("test executable path is available"),
            )
            .arg("--exact")
            .arg(TEST_NAME)
            .arg("--nocapture")
            .env(PARKED_CLOSE_CHILD_MODE, mode)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("bounded regression child starts");
            let mut stdout = child
                .stdout
                .take()
                .expect("regression child stdout is piped");
            let stdout_reader = std::thread::spawn(move || {
                use std::io::Read;

                let mut output = Vec::new();
                stdout.read_to_end(&mut output).map(|_| output)
            });
            let mut stderr = child
                .stderr
                .take()
                .expect("regression child stderr is piped");
            let stderr_reader = std::thread::spawn(move || {
                use std::io::Read;

                let mut output = Vec::new();
                stderr.read_to_end(&mut output).map(|_| output)
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let status = loop {
                if let Some(status) = child.try_wait().expect("child status is readable") {
                    break status;
                }
                if std::time::Instant::now() >= deadline {
                    child.kill().expect("hung regression child is stopped");
                    child.wait().expect("stopped regression child is reaped");
                    let stdout = stdout_reader
                        .join()
                        .expect("stdout reader finishes after child termination")
                        .expect("stdout is readable");
                    let stderr = stderr_reader
                        .join()
                        .expect("stderr reader finishes after child termination")
                        .expect("stderr is readable");
                    panic!(
                        "parked close {mode:?} child exceeded five seconds\nstdout:\n{}\nstderr:\n{}",
                        String::from_utf8_lossy(&stdout),
                        String::from_utf8_lossy(&stderr),
                    );
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            };
            let stdout = stdout_reader
                .join()
                .expect("stdout reader finishes after child exit")
                .expect("stdout is readable");
            let stderr = stderr_reader
                .join()
                .expect("stderr reader finishes after child exit")
                .expect("stderr is readable");
            assert_parked_close_child_output(mode, status, &stdout, &stderr, TEST_NAME);
        }
    }

    fn assert_parked_close_child_output(
        mode: &str,
        status: std::process::ExitStatus,
        stdout: &[u8],
        stderr: &[u8],
        test_name: &str,
    ) {
        let stdout = String::from_utf8_lossy(stdout);
        let stderr = String::from_utf8_lossy(stderr);
        assert!(
            status.success(),
            "parked close {mode:?} child failed ({status})\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            stdout.contains("1 passed; 0 failed") && stdout.contains(test_name),
            "parked close {mode:?} child did not run the exact regression test:\n{stdout}"
        );
        if mode == "noisy" {
            assert!(
                stdout.contains("NOISY_STDOUT_END") && stderr.contains("NOISY_STDERR_END"),
                "noisy child output was truncated\nstdout ends with: {}\nstderr ends with: {}",
                stdout
                    .chars()
                    .rev()
                    .take(80)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect::<String>(),
                stderr
                    .chars()
                    .rev()
                    .take(80)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect::<String>(),
            );
        }
    }

    fn parked_close_child(mode: &str) {
        crate::init_python();
        if mode == "noisy" {
            use std::io::Write;

            std::thread::scope(|scope| {
                let payload = vec![b'x'; 256 * 1024];
                let stderr_payload = payload.clone();
                scope.spawn(move || {
                    let stdout = std::io::stdout();
                    let mut stdout = stdout.lock();
                    stdout.write_all(b"NOISY_STDOUT_BEGIN\n").unwrap();
                    stdout.write_all(&payload).unwrap();
                    stdout.write_all(b"\nNOISY_STDOUT_END\n").unwrap();
                });
                scope.spawn(move || {
                    let stderr = std::io::stderr();
                    let mut stderr = stderr.lock();
                    stderr.write_all(b"NOISY_STDERR_BEGIN\n").unwrap();
                    stderr.write_all(&stderr_payload).unwrap();
                    stderr.write_all(b"\nNOISY_STDERR_END\n").unwrap();
                });
            });
            return;
        }
        let (owner, study, fault) = parked_close_fixture();
        let injected_fault = if mode == "successful-close" {
            FAULT_NONE
        } else {
            FAULT_TERMINAL
        };
        fault.store(injected_fault, Ordering::SeqCst);
        let events = exercise_parked_close(&owner, mode);
        assert_parked_close_result(&owner, &study, mode, &events);
    }

    fn parked_close_fixture() -> (Arc<ParkedTrial>, Arc<atune_facade::Study>, Arc<AtomicU8>) {
        let fault = Arc::new(AtomicU8::new(FAULT_NONE));
        let storage = Arc::new(FailingStorage::new(&fault));
        let study = Arc::new(
            atune_facade::Study::builder()
                .storage(storage)
                .create(StudyConfig::new("parked-close-reentry"))
                .expect("the study is created before the terminalization fault"),
        );
        let owner = {
            let ctx = study
                .ask()
                .expect("ask succeeds")
                .expect("the default budget yields a trial");
            ParkedTrial::new(ctx, Arc::clone(&study)).expect("the context hands off its token")
        };
        (owner, study, fault)
    }

    fn exercise_parked_close(owner: &Arc<ParkedTrial>, mode: &str) -> Vec<CapturedEvent> {
        use std::panic::AssertUnwindSafe;

        use pyo3::exceptions::PyRuntimeError;

        captured(|| match mode {
            "ok" => {
                owner
                    .with_ctx(|_| {
                        owner.close();
                        let error = owner
                            .with_ctx(|_| Ok(()))
                            .expect_err("a queued close expires nested access immediately");
                        assert!(
                            Python::attach(|_| error.to_string()).contains("no longer active"),
                            "queued close reports expiration rather than re-entry: {error}"
                        );
                        owner.close();
                        Ok(())
                    })
                    .expect("a close request does not change the operation result");
            }
            "error" => {
                let error: pyo3::PyResult<()> = owner.with_ctx(|_| {
                    owner.close();
                    Err(PyRuntimeError::new_err("expected context error"))
                });
                assert!(error.is_err(), "the closure error is preserved");
            }
            "unwind" => {
                let panic = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    let _ = owner.with_ctx(|_| -> pyo3::PyResult<()> {
                        owner.close();
                        panic!("expected context unwind");
                    });
                }));
                assert!(panic.is_err(), "the closure panic is preserved");
            }
            "foreign-close" => {
                owner
                    .with_ctx(|_| {
                        let foreign = Arc::clone(owner);
                        std::thread::spawn(move || foreign.close())
                            .join()
                            .expect("foreign close request completes without the context lock");
                        assert!(!owner.is_active(), "queued close expires the owner at once");
                        Ok(())
                    })
                    .expect("foreign close drains after the operation releases its borrow");
            }
            "retire" => {
                owner
                    .with_ctx(|_| {
                        owner.retire();
                        owner.close();
                        assert!(!owner.is_active(), "retire is immediately visible");
                        Ok(())
                    })
                    .expect("retire drains after the operation releases its borrow");
            }
            "successful-close" => {
                owner
                    .with_ctx(|_| {
                        owner.close();
                        owner.close();
                        Ok(())
                    })
                    .expect("successful close drains after the operation releases its borrow");
            }
            "error-control" => {
                let error: pyo3::PyResult<()> = owner.with_ctx(|_| {
                    Err(PyRuntimeError::new_err(
                        "expected recoverable context error",
                    ))
                });
                assert!(error.is_err(), "the context error is preserved");
                owner
                    .with_ctx(|_| Ok(()))
                    .expect("a recoverable error without close restores the context");
                owner.close();
            }
            "unwind-control" => {
                let panic = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    let _ = owner.with_ctx(|_| -> pyo3::PyResult<()> {
                        panic!("expected recoverable context unwind");
                    });
                }));
                assert!(panic.is_err(), "the context panic is preserved");
                owner
                    .with_ctx(|_| Ok(()))
                    .expect("an unwind without close restores the context");
                owner.close();
            }
            _ => panic!("unknown parked-close child mode: {mode}"),
        })
    }

    fn assert_parked_close_result(
        owner: &ParkedTrial,
        study: &atune_facade::Study,
        mode: &str,
        events: &[CapturedEvent],
    ) {
        if mode != "retire" {
            owner.close();
        }
        assert!(!owner.is_active(), "close retires the parked owner");
        if mode == "retire" {
            assert!(events.is_empty(), "retirement never finalizes the trial");
        } else {
            let error = owner
                .with_ctx(|_| Ok(()))
                .expect_err("a closed parked owner cannot be entered again");
            assert!(
                Python::attach(|_| error.to_string()).contains("no longer active"),
                "the retired owner reports named expiration: {error}"
            );
            if mode == "successful-close" {
                assert!(events.is_empty(), "healthy terminalization is silent");
            } else {
                assert_eq!(events.len(), 1, "failed terminalization is attempted once");
            }
            let states = study
                .view()
                .expect("the recovered durable state can be read")
                .all()
                .map(|trial| trial.state)
                .collect::<Vec<_>>();
            let expected = if mode == "successful-close" {
                TrialState::Failed
            } else {
                TrialState::Running
            };
            assert_eq!(states, vec![expected]);
        }
    }

    #[test]
    fn wrong_thread_error_is_explicit() {
        crate::init_python();
        Python::attach(|_| {
            assert!(wrong_thread("Trial").to_string().contains("another thread"));
        });
    }

    #[test]
    fn a_failed_cleanup_on_drop_emits_exactly_one_event_with_the_contracted_fields() {
        let fault = Arc::new(AtomicU8::new(FAULT_NONE));
        let events = captured(|| {
            park_then_drop(&fault, FAULT_TERMINAL);
        });

        assert_eq!(events.len(), 1, "one failed cleanup records one event");
        assert_eq!(
            events[0].fields,
            [
                "trial",
                "worker",
                "operation",
                "error",
                "recovery",
                "recovery_error"
            ],
            "the cleanup field set is the aggregator's contract and is fixed"
        );
        assert_eq!(
            events[0].values[2], "0",
            "the operation id is the honest reserved NONE, never a minted one"
        );
        assert_eq!(
            events[0].values[3], "storage",
            "a backend failure is reported as its variant, not its message"
        );
        assert_eq!(
            events[0].values[4], "ok",
            "the outbox replay is the second boundary and it worked here"
        );
        assert_eq!(
            events[0].values[5], "none",
            "`none` is what a successful replay leaves in the error slot"
        );
        assert!(
            events[0].values[0].parse::<u64>().is_ok()
                && events[0].values[1].parse::<u64>().is_ok(),
            "the trial and worker join keys are bare integers: {:?}",
            events[0].values
        );
    }

    #[test]
    fn a_cleanup_event_never_carries_the_backend_message_that_caused_it() {
        let fault = Arc::new(AtomicU8::new(FAULT_NONE));
        for armed in [FAULT_TERMINAL, FAULT_TERMINAL_AND_REPLAY] {
            let events = captured(|| {
                park_then_drop(&fault, armed);
            });
            assert_eq!(events.len(), 1, "fault {armed} records one event");
            let rendered = format!("{:?}{:?}", events[0].fields, events[0].values);
            for fragment in FORBIDDEN_FRAGMENTS {
                assert!(
                    !rendered.contains(fragment),
                    "fault {armed} leaked {fragment:?} into {rendered}"
                );
            }
        }
    }

    #[test]
    fn a_replay_that_also_fails_is_reported_as_a_failed_recovery() {
        let fault = Arc::new(AtomicU8::new(FAULT_NONE));
        let events = captured(|| {
            park_then_drop(&fault, FAULT_TERMINAL_AND_REPLAY);
        });

        assert_eq!(
            events.len(),
            1,
            "both boundaries failing is still one event"
        );
        assert_eq!(
            events[0].values[4], "failed",
            "a broken second boundary must not read as a recovery"
        );
        assert_eq!(
            events[0].values[5], "storage",
            "the replay failure is reported as its variant too"
        );
    }

    #[test]
    fn a_healthy_drop_emits_no_cleanup_event_at_all() {
        let fault = Arc::new(AtomicU8::new(FAULT_NONE));
        let states = Mutex::new(Vec::new());
        let events = captured(|| {
            *states
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                park_then_drop(&fault, FAULT_NONE);
        });

        assert!(
            events.is_empty(),
            "deterministic cleanup is not news: {events:?}"
        );
        assert_eq!(
            *states
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            vec![TrialState::Failed],
            "the abandoned trial is still terminalized"
        );
    }

    #[test]
    fn dropping_behaves_identically_whether_or_not_a_subscriber_is_installed() {
        let fault = Arc::new(AtomicU8::new(FAULT_NONE));
        for armed in [FAULT_NONE, FAULT_TERMINAL, FAULT_TERMINAL_AND_REPLAY] {
            let without = park_then_drop(&fault, armed);
            let with = Mutex::new(Vec::new());
            let events = captured(|| {
                *with
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) =
                    park_then_drop(&fault, armed);
            });
            assert_eq!(
                without,
                *with
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                "fault {armed} must reach the same durable states either way"
            );
            assert_eq!(
                events.len(),
                usize::from(armed != FAULT_NONE),
                "fault {armed} must emit only when the cleanup actually failed"
            );
        }
    }
}
