//! Local admission for study finalization and seam calls.
//!
//! The durable lifecycle claim protects one study across handles and
//! processes.  This small coordinator protects the sampler and scheduler
//! objects owned by one [`Study`](super::Study): a callback may run arbitrary
//! user code, so the coordinator is held only while admitting or releasing an
//! operation and never while invoking a seam.
//!
//! # Callbacks must not wait on the same study's `optimize`
//!
//! While the finalizer runs user callback code (sampler `after_trial`,
//! scheduler `on_trial_end`, observer delivery), every other seam admission
//! on the handle yields typed backpressure instead of waiting, so a callback
//! may join a worker that touches the handle without deadlocking. The
//! converse is not safe: a callback that blocks on an `optimize` of the same
//! study (joining its thread, or waiting for it to finish) livelocks. That
//! loop's `ask` is refused for as long as the callback runs and is retried
//! with backoff, never failed, so neither side ever returns.

use crate::error::{Error, Result};
use crate::id::StudyId;
use crate::storage::{
    FinalizationAcquireRequest, FinalizationObservation, FinalizationToken, Storage,
    TrialLifecycleStorage,
};
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

#[cfg(feature = "system")]
use super::renewer::{Renewal, Renewer};
use std::sync::MutexGuard;
use std::thread::ThreadId;
#[cfg(feature = "system")]
use std::time::{Duration, Instant};
use std::{mem, thread};

#[cfg(feature = "system")]
#[cfg(not(test))]
const RECOVERY_FINALIZATION_GRACE: Duration = Duration::from_secs(3);
#[cfg(all(feature = "system", test))]
const RECOVERY_FINALIZATION_GRACE: Duration = Duration::from_millis(30);

#[cfg(feature = "system")]
#[cfg(not(test))]
const RECOVERY_FINALIZATION_POLL: Duration = Duration::from_millis(100);
#[cfg(all(feature = "system", test))]
const RECOVERY_FINALIZATION_POLL: Duration = Duration::from_millis(1);

/// How a recovery's attempt on the durable claim ended.
pub(super) enum RecoveryClaim {
    /// Recovery owns the claim.
    Acquired(FinalizationToken),
    /// Another owner holds the claim and changed it after recovery's
    /// observation, by renewing it or by acquiring it, so it is live and will
    /// drain the outboxes it committed. The reason names where recovery saw it.
    LiveOwner(&'static str),
}

/// Acquires the durable claim for recovery after locally proving that any
/// existing held observation stayed unchanged for the recovery grace period.
///
/// A live owner is typed backpressure here; see
/// [`claim_finalization_for_recovery`].
pub(super) fn acquire_finalization_for_recovery(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
) -> Result<FinalizationToken> {
    match claim_finalization_for_recovery(lifecycle, study)? {
        RecoveryClaim::Acquired(token) => Ok(token),
        RecoveryClaim::LiveOwner(reason) => Err(Error::Backpressure(reason.into())),
    }
}

/// Attempts the durable claim for recovery, reporting a live owner apart from
/// every other failure.
///
/// Ordinary finalization intentionally uses an immediate acquire. Recovery
/// alone is permitted to establish stale-owner proof. Every acquisition below
/// is a single exact-observation compare-and-acquire; an ambiguous backend
/// response is returned without retry. A claim already held at the first
/// observation is backpressure without `system`, which cannot prove an owner
/// stale or live.
pub(super) fn claim_finalization_for_recovery(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
) -> Result<RecoveryClaim> {
    let observed = lifecycle.observe_finalization(study)?;
    if !observed.held() {
        return acquire_for_observation(lifecycle, study, observed);
    }

    #[cfg(not(feature = "system"))]
    {
        let _ = (lifecycle, study, observed);
        Err(Error::Backpressure(
            "study finalization is held; automatic recovery reclaim requires the system feature"
                .into(),
        ))
    }

    #[cfg(feature = "system")]
    {
        let started = Instant::now();
        loop {
            let elapsed = started.elapsed();
            if elapsed >= RECOVERY_FINALIZATION_GRACE {
                return acquire_for_observation(lifecycle, study, observed);
            }
            thread::sleep(
                RECOVERY_FINALIZATION_POLL.min(RECOVERY_FINALIZATION_GRACE.saturating_sub(elapsed)),
            );
            let current = lifecycle.observe_finalization(study)?;
            if current != observed {
                if current.held() {
                    return Ok(RecoveryClaim::LiveOwner(
                        "study finalization ownership changed during recovery grace",
                    ));
                }
                return acquire_for_observation(lifecycle, study, current);
            }
            if started.elapsed() >= RECOVERY_FINALIZATION_GRACE {
                return acquire_for_observation(lifecycle, study, observed);
            }
        }
    }
}

fn acquire_for_observation(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    observed: FinalizationObservation,
) -> Result<RecoveryClaim> {
    match lifecycle.acquire_finalization(
        FinalizationAcquireRequest::new(study).with_stale_observation(observed),
    ) {
        Ok(token) => Ok(RecoveryClaim::Acquired(token)),
        // LeaseLost is shared with backend lock/ticket failures. Report a live
        // owner only when a read confirms that finalization ownership changed
        // to a held claim after our exact observation. This read is
        // diagnostic; never retry an acquisition whose result may be uncertain.
        Err(Error::LeaseLost) => match lifecycle.observe_finalization(study) {
            Ok(current) if current.held() && current != observed => Ok(RecoveryClaim::LiveOwner(
                "study finalization ownership changed during recovery acquisition",
            )),
            _ => Err(Error::LeaseLost),
        },
        Err(error) => Err(error),
    }
}

#[cfg(feature = "system")]
#[cfg(not(test))]
const FINALIZATION_RENEW_INTERVAL: Duration = Duration::from_secs(1);
#[cfg(all(feature = "system", test))]
const FINALIZATION_RENEW_INTERVAL: Duration = Duration::from_millis(10);

#[derive(Debug, Default)]
struct State {
    /// Number of ordinary sampler/scheduler calls currently in flight.
    seam_calls: usize,
    /// Whether a finalization callback pipeline owns this handle.
    finalization: bool,
    /// Thread that entered finalization, used to reject callback reentry while
    /// allowing unrelated same-handle workers to wait for the seam safely.
    finalization_thread: Option<ThreadId>,
    /// Generation of the currently active finalization guard. The generation
    /// prevents an older guard's `Drop` from clearing a newer guard which
    /// acquired local admission in the meantime.
    finalization_generation: u64,
    /// Threads currently executing user callback code. A worker spawned by
    /// one of those callbacks cannot safely wait for the callback to release
    /// finalization when the callback joins the worker.
    callback_threads: Vec<ThreadId>,
    /// A terminal call arrived while the active drainer was running.
    rescan_requested: bool,
    /// A state-free terminal committed while an ordinary seam call was in
    /// flight and no drainer was active. The next finalization on this handle
    /// rescans for its outbox before it releases.
    deferred_outbox: bool,
}

impl State {
    /// Whether the active finalizer is itself executing user callback code.
    ///
    /// Only then can waiting for it deadlock: user code may be joining, or
    /// waiting on, the very worker that waits for admission. Outside its
    /// callbacks the finalizer runs bounded internal bookkeeping and always
    /// releases, whatever other threads' observers are doing.
    fn finalizer_in_callback(&self) -> bool {
        self.finalization_thread
            .is_some_and(|finalizer| self.callback_threads.contains(&finalizer))
    }

    /// Whether a seam admission from `current` that met an active finalizer
    /// must return typed backpressure instead of waiting: the caller is the
    /// finalizer itself, or the finalizer is inside user callback code.
    fn seam_wait_must_yield(&self, current: ThreadId) -> bool {
        self.finalization_thread == Some(current) || self.finalizer_in_callback()
    }

    /// Whether a seam call from `current` that met backpressure must return
    /// it rather than wait for the finalizer: `current` is the finalizer, or
    /// is running a finalization callback, so it would wait on itself.
    fn seam_call_must_not_wait(&self, current: ThreadId) -> bool {
        self.finalization_thread == Some(current) || self.callback_threads.contains(&current)
    }
}

/// Per-study logical coordinator.
#[derive(Debug, Default)]
pub(crate) struct FinalizationRuntime {
    state: Mutex<State>,
    /// Signalled after every `state` change a waiting seam admission must
    /// observe: finalization release, callback entry and exit, and seam-call
    /// exit (replaces the `yield_now` spin).
    changed: Condvar,
    /// Independent of `state`: callback unwinding can poison that mutex, but
    /// absent-baseline callbacks must still block future local work.
    poisoned: AtomicBool,
}

impl FinalizationRuntime {
    /// Creates an idle coordinator.
    pub(crate) const fn new() -> Self {
        Self {
            state: Mutex::new(State {
                seam_calls: 0,
                finalization: false,
                finalization_thread: None,
                finalization_generation: 0,
                callback_threads: Vec::new(),
                rescan_requested: false,
                deferred_outbox: false,
            }),
            changed: Condvar::new(),
            poisoned: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> Result<MutexGuard<'_, State>> {
        self.state
            .lock()
            .map_err(|_| Error::Storage("study finalization coordinator lock poisoned".into()))
    }

    fn check_healthy(&self) -> Result<()> {
        if self.poisoned.load(Ordering::SeqCst) {
            return Err(Error::Conflict(
                "study seam runtime is poisoned; reopen with fresh sampler and scheduler seams"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Admits one ordinary sampler/scheduler call.
    ///
    /// Admission is deliberately nonblocking.  A finalizer cannot wait for a
    /// callback which might synchronously re-enter the same handle, and a
    /// worker cannot enter a seam while finalization is restoring shared state.
    /// Production admission goes through
    /// [`enter_seam_wait`](Self::enter_seam_wait); focused coordinator tests
    /// keep this nonblocking form.
    #[cfg(test)]
    pub(crate) fn enter_seam(&self) -> Result<SeamCall<'_>> {
        if self.poisoned.load(Ordering::SeqCst) {
            return Err(Self::poisoned_error());
        }
        let mut state = self.lock()?;
        if self.poisoned.load(Ordering::SeqCst) {
            return Err(Self::poisoned_error());
        }
        if state.finalization {
            return Err(Error::Backpressure(
                "study finalization is active; retry the seam call after it releases".into(),
            ));
        }
        state.seam_calls = state
            .seam_calls
            .checked_add(1)
            .ok_or_else(|| Error::Storage("study seam-call counter overflowed".into()))?;
        Ok(SeamCall { runtime: self })
    }

    /// Admits a seam call, waiting only while the finalizer, on another
    /// thread, runs its non-callback bookkeeping. Reentry from the finalizer
    /// itself, and any call while the finalizer is inside user callback code,
    /// returns typed backpressure instead: waiting there would deadlock a
    /// callback that must release finalization or is joining its worker. An
    /// observer running on some *other* thread does not stop the wait — the
    /// finalizer does not depend on it. The wait blocks on the coordinator's
    /// condition variable, which every release and callback entry signals.
    pub(crate) fn enter_seam_wait(&self) -> Result<SeamCall<'_>> {
        let current = thread::current().id();
        let mut state = self.lock()?;
        loop {
            self.check_healthy()?;
            if !state.finalization {
                state.seam_calls = state
                    .seam_calls
                    .checked_add(1)
                    .ok_or_else(|| Error::Storage("study seam-call counter overflowed".into()))?;
                return Ok(SeamCall { runtime: self });
            }
            if state.seam_wait_must_yield(current) {
                return Err(Error::Backpressure(
                    "study finalization is active; retry the seam call after it releases".into(),
                ));
            }
            state = self.changed.wait(state).map_err(|_| {
                Error::Storage("study finalization coordinator lock poisoned".into())
            })?;
        }
    }

    /// Blocks until the active finalizer leaves user callback code or
    /// releases, however long that takes.
    ///
    /// For a seam call that met backpressure while the finalizer ran a
    /// callback: the caller retries admission afterwards instead of spinning.
    pub(crate) fn wait_while_finalizer_in_callback(&self) -> Result<()> {
        let mut state = self.lock()?;
        // `finalizer_in_callback` implies `finalization`: both fields are
        // set and cleared together.
        while state.finalizer_in_callback() {
            self.check_healthy()?;
            state = self.changed.wait(state).map_err(|_| {
                Error::Storage("study finalization coordinator lock poisoned".into())
            })?;
        }
        Ok(())
    }

    /// Admits the exclusive local finalization pipeline.
    pub(crate) fn enter_finalization(&self) -> Result<Finalization<'_>> {
        if self.poisoned.load(Ordering::SeqCst) {
            return Err(Self::poisoned_error());
        }
        let mut state = self.lock()?;
        if self.poisoned.load(Ordering::SeqCst) {
            return Err(Self::poisoned_error());
        }
        if state.finalization {
            return Err(Error::Backpressure(
                "study finalization is already active on this handle".into(),
            ));
        }
        if state.seam_calls != 0 {
            return Err(Error::Backpressure(
                "study has sampler or scheduler calls in flight; retry finalization".into(),
            ));
        }
        let generation = state
            .finalization_generation
            .checked_add(1)
            .ok_or_else(|| Error::Storage("study finalization generation overflowed".into()))?;
        state.finalization = true;
        state.finalization_thread = Some(thread::current().id());
        state.rescan_requested = mem::take(&mut state.deferred_outbox);
        state.finalization_generation = generation;
        Ok(Finalization {
            runtime: self,
            generation,
            active: true,
        })
    }

    /// Marks a terminal intent for the active drainer to discover before it
    /// releases local admission.
    pub(crate) fn request_rescan(&self) -> Result<()> {
        let _ = self.request_rescan_if_active()?;
        Ok(())
    }

    /// Marks a terminal intent for an active drainer and reports whether one
    /// still owns local admission. The result closes the check/request race:
    /// callers recover independently when the drainer has already closed.
    pub(crate) fn request_rescan_if_active(&self) -> Result<bool> {
        let mut state = self.lock()?;
        let active = state.finalization;
        if active {
            state.rescan_requested = true;
        }
        Ok(active)
    }

    /// Whether an ordinary sampler or scheduler callback is in flight. If one
    /// is, the caller's state-free outbox is left to this handle's next
    /// finalization, which rescans for it before it releases.
    pub(crate) fn defer_while_seam_calls(&self) -> Result<bool> {
        let mut state = self.lock()?;
        let in_flight = state.seam_calls != 0;
        state.deferred_outbox |= in_flight;
        Ok(in_flight)
    }

    /// Whether a seam call on the current thread that met backpressure must
    /// return it rather than wait: this thread owns the active finalization
    /// pipeline or is executing a finalization callback.
    pub(crate) fn seam_call_must_not_wait(&self) -> Result<bool> {
        Ok(self.lock()?.seam_call_must_not_wait(thread::current().id()))
    }

    /// Poisons this local seam runtime after an unrecoverable absent-baseline
    /// callback failure.
    #[cfg(test)]
    pub(crate) fn poison(&self) {
        self.poisoned.store(true, Ordering::SeqCst);
    }

    fn poisoned_error() -> Error {
        Error::Conflict(
            "study seam runtime is poisoned; reopen with fresh sampler and scheduler seams".into(),
        )
    }

    /// Marks the interval in which a finalizer invokes user callback code.
    ///
    /// A live seam call on another thread waits the interval out, but
    /// a new [`Study::ask`](crate::study::Study::ask) gets typed backpressure
    /// during it: the asking thread may have been spawned by the callback,
    /// which may be joining it.
    fn enter_callback(&self) -> Result<Callback<'_>> {
        let mut state = self.lock()?;
        let thread = thread::current().id();
        state.callback_threads.push(thread);
        drop(state);
        // A waiting worker must observe the callback interval and yield.
        self.changed.notify_all();
        Ok(Callback {
            runtime: self,
            thread,
        })
    }

    /// Runs arbitrary user callback code while marking the callback interval.
    ///
    /// Observer delivery is synchronous with lifecycle operations and can
    /// itself call back into a live context. Keeping the marker active makes
    /// that reentry use the same seam policy as sampler/scheduler callbacks:
    /// backpressure on the callback's own thread, a wait on any other.
    /// A poisoned coordinator does not suppress observer delivery;
    /// it only means the marker cannot be installed.
    pub(crate) fn with_user_callback<T>(&self, callback: impl FnOnce() -> T) -> T {
        let _marker = self.enter_callback().ok();
        callback()
    }
}

struct PoisonOnUnwind<'runtime> {
    runtime: &'runtime FinalizationRuntime,
    armed: bool,
}

impl Drop for PoisonOnUnwind<'_> {
    fn drop(&mut self) {
        if self.armed && thread::panicking() {
            self.runtime.poisoned.store(true, Ordering::SeqCst);
        }
    }
}

/// A non-finalization seam call admitted by [`FinalizationRuntime`].
pub(crate) struct SeamCall<'runtime> {
    runtime: &'runtime FinalizationRuntime,
}

impl Drop for SeamCall<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.runtime.state.lock() {
            state.seam_calls = state.seam_calls.saturating_sub(1);
        }
        // Signalled even when the lock is poisoned: a waiter then observes
        // the poison as a typed error instead of blocking forever.
        self.runtime.changed.notify_all();
    }
}

/// Marker for the user-callback portion of finalization.
struct Callback<'runtime> {
    runtime: &'runtime FinalizationRuntime,
    thread: ThreadId,
}

impl Drop for Callback<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.runtime.state.lock()
            && let Some(index) = state
                .callback_threads
                .iter()
                .rposition(|thread| *thread == self.thread)
        {
            state.callback_threads.remove(index);
        }
        self.runtime.changed.notify_all();
    }
}

/// Exclusive local finalization admission.
pub(crate) struct Finalization<'runtime> {
    runtime: &'runtime FinalizationRuntime,
    generation: u64,
    active: bool,
}

impl Finalization<'_> {
    /// Runs a sampler/scheduler callback while retaining exclusive admission.
    ///
    /// The coordinator mutex is not held by this method.  A callback can
    /// therefore inspect, fail, or re-enter the public handle without a
    /// non-reentrant mutex deadlock.
    #[allow(
        dead_code,
        clippy::unused_self,
        reason = "the direct callback helper is retained for focused coordinator tests"
    )]
    pub(crate) fn call<T>(&self, callback: impl FnOnce() -> Result<T>) -> Result<T> {
        callback()
    }

    /// Runs a callback and lets its panic unwind normally.
    ///
    /// When no durable baseline existed, an error or panic may follow a
    /// mutation that the generic seam cannot restore. The independent poison
    /// flag blocks future work until the caller reopens with fresh seams.
    pub(crate) fn call_with_baseline<T>(
        &self,
        baseline_present: bool,
        callback: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        self.runtime.check_healthy()?;
        let poison_guard = PoisonOnUnwind {
            runtime: self.runtime,
            armed: !baseline_present,
        };
        let result = {
            let _callback = self.runtime.enter_callback()?;
            callback()
        };
        if result.is_err() && !baseline_present {
            self.runtime.poisoned.store(true, Ordering::SeqCst);
        }
        drop(poison_guard);
        result
    }

    /// Requests a rescan for work committed by a concurrent terminal call.
    #[allow(
        dead_code,
        reason = "the direct helper is retained for focused coordinator tests"
    )]
    pub(crate) fn request_rescan(&self) -> Result<()> {
        self.runtime.request_rescan()
    }

    /// Poisons the local seam runtime.
    #[cfg(test)]
    pub(crate) fn poison(&self) {
        self.runtime.poison();
    }

    /// Returns and clears the rescan request under the admission mutex.
    ///
    /// The caller must process any returned work before dropping this guard.
    #[allow(
        dead_code,
        reason = "the direct helper remains for focused coordinator tests; production recovery uses finish_or_rescan"
    )]
    pub(crate) fn take_rescan(&self) -> Result<bool> {
        let mut state = self.runtime.lock()?;
        let requested = state.rescan_requested;
        state.rescan_requested = false;
        Ok(requested)
    }
}

impl Drop for Finalization<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let Ok(mut state) = self.runtime.state.lock() else {
            // Wake waiters so they observe the poisoned lock as an error.
            self.runtime.changed.notify_all();
            return;
        };
        if state.finalization_generation != self.generation {
            return;
        }
        state.finalization = false;
        state.finalization_thread = None;
        state.callback_threads.clear();
        state.rescan_requested = false;
        drop(state);
        self.runtime.changed.notify_all();
    }
}

/// Local admission plus one durable study-wide ownership claim.
///
/// The local guard excludes seam calls on this handle. The durable token
/// fences canonical state and outbox writes across handles and processes. The
/// optional system renewer keeps a callback that runs longer than the normal
/// lease cadence from becoming an apparently abandoned owner.
pub(crate) struct FinalizationLease<'runtime> {
    local: Finalization<'runtime>,
    storage: Arc<dyn Storage>,
    token: FinalizationToken,
    durable_released: bool,
    #[cfg(feature = "system")]
    renewer: Renewer,
}

/// Runs one durable finalization-claim renewal.
///
/// Only [`Error::LeaseLost`] (a fence mismatch: another handle reclaimed the
/// study) is [`Renewal::Lost`]; any other error is retried under the
/// [loss rule](super::renewer#the-loss-rule), whose window
/// for this claim is the recovery grace another handle must wait out before it
/// may reclaim.
#[cfg(feature = "system")]
fn renew_finalization_once(storage: &dyn Storage, token: FinalizationToken) -> Renewal {
    let renewed = match storage.trial_lifecycle() {
        Some(lifecycle) => lifecycle.renew_finalization(token).map(|_| ()),
        None => Err(Error::Unsupported(
            "finalization renewal requires TrialLifecycleStorage".into(),
        )),
    };
    match renewed {
        Ok(()) => Renewal::Renewed,
        Err(Error::LeaseLost) => Renewal::Lost,
        Err(error) => {
            tracing::warn!(
                target: "atune_core::study",
                study_id = token.study().get(),
                fence = token.fence(),
                error = %error,
                event = "study_finalization_renewal_failed",
                "finalization claim renewal failed; retrying"
            );
            Renewal::Failed
        }
    }
}

impl<'runtime> FinalizationLease<'runtime> {
    /// Starts the durable claim's heartbeat owner.
    #[cfg_attr(
        not(feature = "system"),
        allow(
            clippy::unnecessary_wraps,
            reason = "infallible without `system`, whose heartbeat is what can fail"
        )
    )]
    pub(crate) fn start(
        local: Finalization<'runtime>,
        storage: Arc<dyn Storage>,
        token: FinalizationToken,
    ) -> Result<Self> {
        #[cfg(feature = "system")]
        {
            let thread_storage = Arc::clone(&storage);
            let renewer = match Renewer::spawn(
                format!("atune-finalization-{}", token.study().get()),
                FINALIZATION_RENEW_INTERVAL,
                RECOVERY_FINALIZATION_GRACE,
                move || renew_finalization_once(thread_storage.as_ref(), token),
                || {},
            ) {
                Ok(renewer) => renewer,
                Err(error) => {
                    if let Some(lifecycle) = storage.trial_lifecycle() {
                        let _ = lifecycle.release_finalization(token);
                    }
                    return Err(Error::Storage(format!(
                        "could not start finalization renewal: {error}"
                    )));
                }
            };
            Ok(Self {
                local,
                storage,
                token,
                durable_released: false,
                renewer,
            })
        }

        #[cfg(not(feature = "system"))]
        {
            Ok(Self {
                local,
                storage,
                token,
                durable_released: false,
            })
        }
    }

    /// The durable claim token used by guarded lifecycle operations.
    #[must_use]
    pub(crate) const fn token(&self) -> FinalizationToken {
        self.token
    }

    /// Fails promptly after the heartbeat owner lost its durable claim.
    #[cfg_attr(
        not(feature = "system"),
        allow(
            clippy::unnecessary_wraps,
            clippy::unused_self,
            reason = "infallible without `system`, whose heartbeat is what can fail"
        )
    )]
    pub(crate) fn check(&self) -> Result<()> {
        #[cfg(feature = "system")]
        if self.renewer.is_lost() {
            return Err(Error::LeaseLost);
        }
        Ok(())
    }

    /// Runs a callback only while this lease still owns its durable claim.
    ///
    /// The backend repeats the fence check on every guarded write. Checking at
    /// callback admission also prevents a stale owner from mutating its local
    /// seam after heartbeat loss and only discovering that loss at the later
    /// durable write.
    pub(crate) fn call_with_baseline<T>(
        &self,
        baseline_present: bool,
        callback: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        self.check()?;
        self.local.call_with_baseline(baseline_present, callback)
    }

    /// Closes local admission and releases the durable claim unless a
    /// concurrent terminal requested a rescan.
    ///
    /// The coordinator mutex remains held while the durable release runs.
    /// This makes the handoff atomic from a same-handle terminal's point of
    /// view: it either requests a rescan while the drainer is still active, or
    /// observes an inactive local guard after the durable claim is gone and can
    /// acquire recovery itself. The old order (local close, then lease drop)
    /// left a window where the second caller saw an inactive local guard but a
    /// still-held durable claim.
    pub(crate) fn finish_or_rescan(&mut self) -> Result<bool> {
        if !self.local.active {
            return Ok(false);
        }
        let runtime = self.local.runtime;
        let generation = self.local.generation;
        let mut state = runtime.lock()?;
        if state.finalization_generation != generation || !state.finalization {
            self.local.active = false;
            return Ok(false);
        }
        if state.rescan_requested {
            state.rescan_requested = false;
            return Ok(true);
        }

        #[cfg(feature = "system")]
        self.renewer.stop();
        if !self.durable_released {
            if let Some(lifecycle) = self.storage.trial_lifecycle() {
                lifecycle.release_finalization(self.token)?;
            }
            self.durable_released = true;
        }
        state.finalization = false;
        state.finalization_thread = None;
        state.callback_threads.clear();
        state.rescan_requested = false;
        self.local.active = false;
        drop(state);
        runtime.changed.notify_all();
        Ok(false)
    }
}

impl<'runtime> Deref for FinalizationLease<'runtime> {
    type Target = Finalization<'runtime>;

    fn deref(&self) -> &Self::Target {
        &self.local
    }
}

impl Drop for FinalizationLease<'_> {
    fn drop(&mut self) {
        #[cfg(feature = "system")]
        self.renewer.stop();
        if self.durable_released {
            return;
        }
        let result = self.storage.trial_lifecycle().map_or(Ok(()), |lifecycle| {
            lifecycle.release_finalization(self.token)
        });
        if let Err(error) = result {
            tracing::debug!(
                target: "atune_core::study",
                study_id = self.token.study().get(),
                fence = self.token.fence(),
                error = %error,
                event = "study_finalization_release_failed",
                "finalization claim release did not complete"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "system")]
    use super::FinalizationLease;
    use super::{FinalizationRuntime, State};
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId};
    use crate::storage::{
        AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest,
        FinalizationAcquireRequest, FinalizationHold, FinalizationObservation, FinalizationToken,
        LeaseObservation, RenewRequest, ReservationOutcome, ReserveAndCreateRequest,
        TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
    };
    #[cfg(feature = "system")]
    use crate::storage::{MemStorage, Storage};
    #[cfg(feature = "system")]
    use crate::study::StudyConfig;
    use std::collections::VecDeque;
    #[cfg(feature = "system")]
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    #[cfg(feature = "system")]
    use std::time;

    struct RecoveryProbe {
        study: StudyId,
        observations: Mutex<VecDeque<FinalizationObservation>>,
        last: Mutex<FinalizationObservation>,
        acquisitions: Mutex<Vec<FinalizationAcquireRequest>>,
        acquisition_error: bool,
        acquisition_lease_lost: bool,
        acquisition_outcome_uncertain: bool,
    }

    impl RecoveryProbe {
        fn new(
            study: StudyId,
            observations: impl IntoIterator<Item = FinalizationObservation>,
            acquisition_error: bool,
        ) -> Self {
            let observations: VecDeque<_> = observations.into_iter().collect();
            let last = observations.front().copied().unwrap_or_else(|| {
                FinalizationObservation::new(study, 0, 0, FinalizationHold::Vacant)
            });
            Self {
                study,
                observations: Mutex::new(observations),
                last: Mutex::new(last),
                acquisitions: Mutex::new(Vec::new()),
                acquisition_error,
                acquisition_lease_lost: false,
                acquisition_outcome_uncertain: false,
            }
        }

        fn with_acquisition_lease_lost(mut self) -> Self {
            self.acquisition_lease_lost = true;
            self
        }

        fn with_acquisition_outcome_uncertain(mut self) -> Self {
            self.acquisition_outcome_uncertain = true;
            self
        }
    }

    impl TrialLifecycleStorage for RecoveryProbe {
        fn reserve_and_create_if_budget(
            &self,
            _request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            Err(Error::Unsupported("unused recovery probe operation".into()))
        }

        fn abandon(&self, _request: AbandonRequest) -> Result<bool> {
            Err(Error::Unsupported("unused recovery probe operation".into()))
        }

        fn observe(&self, _trial: TrialId) -> Result<LeaseObservation> {
            Err(Error::Unsupported("unused recovery probe operation".into()))
        }

        fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
            assert_eq!(study, self.study);
            let mut observations = self.observations.lock().unwrap();
            if let Some(observed) = observations.pop_front() {
                *self.last.lock().unwrap() = observed;
                Ok(observed)
            } else {
                Ok(*self.last.lock().unwrap())
            }
        }

        fn acquire_finalization(
            &self,
            request: FinalizationAcquireRequest,
        ) -> Result<FinalizationToken> {
            self.acquisitions.lock().unwrap().push(request);
            if self.acquisition_lease_lost {
                return Err(Error::LeaseLost);
            }
            if self.acquisition_outcome_uncertain {
                return Err(Error::OutcomeUncertain("ambiguous acquire response".into()));
            }
            if self.acquisition_error {
                return Err(Error::Storage("ambiguous acquire response".into()));
            }
            let fence = request
                .stale_observation()
                .map_or(1, |observed| observed.fence().saturating_add(1));
            Ok(FinalizationToken::new(request.study, fence))
        }

        fn claim(&self, _request: ClaimRequest) -> Result<TrialOwnerToken> {
            Err(Error::Unsupported("unused recovery probe operation".into()))
        }

        fn renew(&self, _request: RenewRequest) -> Result<LeaseObservation> {
            Err(Error::Unsupported("unused recovery probe operation".into()))
        }

        fn fail_stale(&self, _request: FailStaleRequest) -> Result<bool> {
            Err(Error::Unsupported("unused recovery probe operation".into()))
        }

        fn fenced_mutate(&self, _request: FencedMutationRequest) -> Result<()> {
            Err(Error::Unsupported("unused recovery probe operation".into()))
        }

        fn terminal(&self, _request: TerminalRequest) -> Result<()> {
            Err(Error::Unsupported("unused recovery probe operation".into()))
        }
    }

    #[cfg(feature = "system")]
    struct RenewBeforeAcquire {
        storage: MemStorage,
        owner: FinalizationToken,
        acquire_calls: AtomicUsize,
    }

    #[cfg(feature = "system")]
    impl TrialLifecycleStorage for RenewBeforeAcquire {
        fn reserve_and_create_if_budget(
            &self,
            request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            self.storage.reserve_and_create_if_budget(request)
        }

        fn abandon(&self, request: AbandonRequest) -> Result<bool> {
            self.storage.abandon(request)
        }

        fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
            self.storage.observe(trial)
        }

        fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
            self.storage.observe_finalization(study)
        }

        fn acquire_finalization(
            &self,
            request: FinalizationAcquireRequest,
        ) -> Result<FinalizationToken> {
            self.acquire_calls.fetch_add(1, Ordering::SeqCst);
            self.storage.renew_finalization(self.owner)?;
            self.storage.acquire_finalization(request)
        }

        fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
            self.storage.claim(request)
        }

        fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
            self.storage.renew(request)
        }

        fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
            self.storage.fail_stale(request)
        }

        fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
            self.storage.fenced_mutate(request)
        }

        fn terminal(&self, request: TerminalRequest) -> Result<()> {
            self.storage.terminal(request)
        }
    }

    fn held(study: StudyId, fence: u64, heartbeat_seq: u64) -> FinalizationObservation {
        FinalizationObservation::new(study, fence, heartbeat_seq, FinalizationHold::Held)
    }

    fn vacant(study: StudyId, fence: u64, heartbeat_seq: u64) -> FinalizationObservation {
        FinalizationObservation::new(study, fence, heartbeat_seq, FinalizationHold::Vacant)
    }

    #[test]
    fn recovery_vacancy_uses_one_exact_observation_acquisition() {
        let study = StudyId::new(91);
        let observed = vacant(study, 4, 9);
        let probe = RecoveryProbe::new(study, [observed], false);
        super::acquire_finalization_for_recovery(&probe, study)
            .expect("recovery acquires vacant finalization");
        assert_eq!(
            *probe.acquisitions.lock().unwrap(),
            [FinalizationAcquireRequest::new(study).with_stale_observation(observed)]
        );
    }

    #[cfg(feature = "system")]
    #[test]
    fn recovery_acquires_the_original_held_observation_after_unchanged_grace() {
        let study = StudyId::new(92);
        let observed = held(study, 3, 7);
        let probe = RecoveryProbe::new(study, [observed], false);
        let started = time::Instant::now();
        super::acquire_finalization_for_recovery(&probe, study)
            .expect("recovery acquires finalization after grace period");
        assert!(started.elapsed() >= super::RECOVERY_FINALIZATION_GRACE);
        assert_eq!(
            *probe.acquisitions.lock().unwrap(),
            [FinalizationAcquireRequest::new(study).with_stale_observation(observed)]
        );
    }

    #[cfg(feature = "system")]
    #[test]
    fn recovery_rejects_changed_held_observation_without_restarting_grace() {
        let study = StudyId::new(93);
        let initial = held(study, 3, 7);
        let renewed = held(study, 3, 8);
        let probe = RecoveryProbe::new(study, [initial, renewed], false);
        assert!(matches!(
            super::acquire_finalization_for_recovery(&probe, study),
            Err(Error::Backpressure(_))
        ));
        assert!(probe.acquisitions.lock().unwrap().is_empty());
    }

    #[cfg(feature = "system")]
    #[test]
    fn recovery_acquires_a_changed_vacant_observation_once() {
        let study = StudyId::new(94);
        let initial = held(study, 3, 7);
        let released = vacant(study, 3, 8);
        let probe = RecoveryProbe::new(study, [initial, released], false);
        super::acquire_finalization_for_recovery(&probe, study)
            .expect("recovery acquires finalization after release");
        assert_eq!(
            *probe.acquisitions.lock().unwrap(),
            [FinalizationAcquireRequest::new(study).with_stale_observation(released)]
        );
    }

    #[test]
    fn recovery_never_retries_an_ambiguous_acquisition() {
        let study = StudyId::new(95);
        let observed = vacant(study, 0, 0);
        let probe = RecoveryProbe::new(study, [observed], true);
        assert!(matches!(
            super::acquire_finalization_for_recovery(&probe, study),
            Err(Error::Storage(message)) if message == "ambiguous acquire response"
        ));
        assert_eq!(probe.acquisitions.lock().unwrap().len(), 1);
    }

    #[test]
    fn recovery_preserves_outcome_uncertain_without_retry() {
        let study = StudyId::new(98);
        let observed = vacant(study, 0, 0);
        let probe =
            RecoveryProbe::new(study, [observed], false).with_acquisition_outcome_uncertain();
        assert!(matches!(
            super::acquire_finalization_for_recovery(&probe, study),
            Err(Error::OutcomeUncertain(message)) if message == "ambiguous acquire response"
        ));
        assert_eq!(probe.acquisitions.lock().unwrap().len(), 1);
    }

    #[test]
    fn recovery_preserves_lease_lost_when_observation_is_unchanged() {
        let study = StudyId::new(97);
        let observed = vacant(study, 0, 0);
        let probe = RecoveryProbe::new(study, [observed], false).with_acquisition_lease_lost();
        assert!(matches!(
            super::acquire_finalization_for_recovery(&probe, study),
            Err(Error::LeaseLost)
        ));
        assert_eq!(probe.acquisitions.lock().unwrap().len(), 1);
    }

    #[cfg(feature = "system")]
    #[test]
    fn renewal_at_atomic_acquire_race_returns_backpressure_without_retry() {
        let storage = MemStorage::new();
        let study = storage
            .create_study(StudyConfig::new("recovery-acquire-race"))
            .unwrap();
        let owner = storage
            .acquire_finalization(FinalizationAcquireRequest::new(study))
            .unwrap();
        let racing = RenewBeforeAcquire {
            storage,
            owner,
            acquire_calls: AtomicUsize::new(0),
        };
        assert!(matches!(
            super::acquire_finalization_for_recovery(&racing, study),
            Err(Error::Backpressure(_))
        ));
        assert_eq!(racing.acquire_calls.load(Ordering::SeqCst), 1);
    }

    #[cfg(not(feature = "system"))]
    #[test]
    fn recovery_fails_closed_for_held_claim_without_system_clock() {
        let study = StudyId::new(96);
        let probe = RecoveryProbe::new(study, [held(study, 2, 4)], false);
        assert!(matches!(
            super::acquire_finalization_for_recovery(&probe, study),
            Err(Error::Backpressure(_))
        ));
        assert!(probe.acquisitions.lock().unwrap().is_empty());
    }

    #[test]
    fn finalization_excludes_new_seam_calls_without_waiting() {
        let runtime = FinalizationRuntime::new();
        let finalization = runtime.enter_finalization().unwrap();
        assert!(matches!(runtime.enter_seam(), Err(Error::Backpressure(_))));
        assert!(matches!(
            runtime.enter_finalization(),
            Err(Error::Backpressure(_))
        ));
        drop(finalization);
        runtime
            .enter_seam()
            .expect("seam enters after finalization drops");
    }

    #[test]
    fn in_flight_seam_call_rejects_finalization() {
        let runtime = FinalizationRuntime::new();
        let seam = runtime.enter_seam().unwrap();
        assert!(matches!(
            runtime.enter_finalization(),
            Err(Error::Backpressure(_))
        ));
        drop(seam);
        runtime
            .enter_finalization()
            .expect("finalization enters after seam drops");
    }

    #[test]
    fn callback_reentry_gets_typed_backpressure() {
        let runtime = Arc::new(FinalizationRuntime::new());
        let finalization = runtime.enter_finalization().unwrap();
        let nested = Arc::clone(&runtime);
        let result = finalization.call(|| {
            let _ = thread::current();
            nested.enter_finalization().map(|_| ())
        });
        assert!(matches!(result, Err(Error::Backpressure(_))));
    }

    /// A seam admission that meets an active finalizer waits for it while
    /// it runs its own bookkeeping, even if an observer runs on some other
    /// thread, and yields only when the caller is the finalizer or the
    /// finalizer itself is inside user callback code.
    #[test]
    fn seam_waits_yield_only_to_the_finalizer_or_its_callbacks() {
        let spawned_id = || thread::spawn(|| thread::current().id()).join().unwrap();
        let (finalizer, observer, worker) = (spawned_id(), spawned_id(), spawned_id());
        let busy_elsewhere = State {
            finalization: true,
            finalization_thread: Some(finalizer),
            callback_threads: vec![observer],
            ..State::default()
        };
        assert!(
            !busy_elsewhere.seam_wait_must_yield(worker),
            "an observer on another thread does not cut the wait short"
        );
        assert!(
            busy_elsewhere.seam_wait_must_yield(finalizer),
            "the finalizer never waits on itself"
        );
        let finalizer_in_user_code = State {
            callback_threads: vec![observer, finalizer],
            ..busy_elsewhere
        };
        assert!(
            finalizer_in_user_code.seam_wait_must_yield(worker),
            "a finalizer in user code may be joining the waiting worker"
        );
    }

    /// A seam call that met backpressure returns it, instead of waiting,
    /// only from the finalizer's own thread or from a thread inside a
    /// finalization callback: both would wait on themselves.
    #[test]
    fn only_the_finalizer_and_callback_threads_refuse_to_wait() {
        let spawned_id = || thread::spawn(|| thread::current().id()).join().unwrap();
        let (finalizer, observer, worker) = (spawned_id(), spawned_id(), spawned_id());
        let state = State {
            finalization: true,
            finalization_thread: Some(finalizer),
            callback_threads: vec![observer],
            ..State::default()
        };
        assert!(state.seam_call_must_not_wait(finalizer));
        assert!(state.seam_call_must_not_wait(observer));
        assert!(!state.seam_call_must_not_wait(worker));
        assert!(!State::default().seam_call_must_not_wait(worker));
    }

    #[test]
    fn rescan_is_observed_before_release() {
        let runtime = FinalizationRuntime::new();
        let finalization = runtime.enter_finalization().unwrap();
        finalization.request_rescan().unwrap();
        assert!(finalization.take_rescan().unwrap());
        assert!(!finalization.take_rescan().unwrap());
    }

    #[test]
    fn poison_requires_a_fresh_runtime() {
        let runtime = FinalizationRuntime::new();
        let finalization = runtime.enter_finalization().unwrap();
        finalization.poison();
        drop(finalization);
        assert!(matches!(runtime.enter_seam(), Err(Error::Conflict(_))));
        FinalizationRuntime::new()
            .enter_seam()
            .expect("a fresh runtime admits a seam");
    }

    #[test]
    fn poisoned_active_finalization_rejects_further_callbacks() {
        let runtime = FinalizationRuntime::new();
        let finalization = runtime.enter_finalization().unwrap();
        finalization.poison();
        let called = Arc::new(AtomicBool::new(false));
        let callback_called = Arc::clone(&called);
        let result = finalization.call_with_baseline(false, || {
            callback_called.store(true, Ordering::SeqCst);
            Ok::<(), Error>(())
        });
        assert!(matches!(
            result,
            Err(Error::Conflict(message)) if message.contains("seam runtime is poisoned")
        ));
        assert!(!called.load(Ordering::SeqCst));
    }

    #[test]
    fn absent_baseline_panic_propagates_and_poison_survives_mutex_poison() {
        let runtime = FinalizationRuntime::new();
        let finalization = runtime.enter_finalization().unwrap();
        let worker = thread::scope(|scope| {
            scope
                .spawn(|| {
                    finalization.call_with_baseline(false, || -> Result<()> {
                        let _state = runtime.state.lock().unwrap();
                        panic!("injected callback panic while holding coordinator lock")
                    })
                })
                .join()
        });
        assert!(
            worker.is_err(),
            "callback panic must propagate to its joiner"
        );
        drop(finalization);
        assert!(
            matches!(runtime.enter_seam(), Err(Error::Conflict(message)) if message.contains("seam runtime is poisoned"))
        );
    }

    #[cfg(feature = "system")]
    #[test]
    fn callback_panic_drop_releases_durable_finalization_claim() {
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let study = storage
            .create_study(StudyConfig::new("finalization-callback-panic-drop"))
            .unwrap();
        let lifecycle = storage.trial_lifecycle().unwrap();
        let token = lifecycle
            .acquire_finalization(FinalizationAcquireRequest::new(study))
            .unwrap();
        let runtime = FinalizationRuntime::new();
        let local = runtime.enter_finalization().unwrap();
        let lease = FinalizationLease::start(local, Arc::clone(&storage), token).unwrap();

        let callback = thread::scope(|scope| {
            scope
                .spawn(|| {
                    lease.call_with_baseline(false, || -> Result<()> {
                        panic!("injected finalization callback panic")
                    })
                })
                .join()
        });
        assert!(
            callback.is_err(),
            "callback panic must propagate to its joiner"
        );

        drop(lease);
        assert!(
            !storage
                .trial_lifecycle()
                .unwrap()
                .observe_finalization(study)
                .unwrap()
                .held(),
            "dropping the lease after unwind releases its durable claim"
        );
    }
}
