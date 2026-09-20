//! Local admission for study finalization and seam calls.
//!
//! The durable lifecycle claim protects one study across handles and
//! processes.  This small coordinator protects the sampler and scheduler
//! objects owned by one [`Study`](super::Study): a callback may run arbitrary
//! user code, so the coordinator is held only while admitting or releasing an
//! operation and never while invoking a seam.

use crate::error::{Error, Result};
use crate::storage::{FinalizationToken, Storage};
use std::ops::Deref;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::Mutex;

#[cfg(feature = "system")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "system")]
use std::sync::mpsc::{self, SyncSender};
#[cfg(feature = "system")]
use std::thread::JoinHandle;
#[cfg(feature = "system")]
use std::time::Duration;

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
    finalization_thread: Option<std::thread::ThreadId>,
    /// Generation of the currently active finalization guard. The generation
    /// prevents an older guard's `Drop` from clearing a newer guard which
    /// acquired local admission in the meantime.
    finalization_generation: u64,
    /// Threads currently executing user callback code. A worker spawned by
    /// one of those callbacks cannot safely wait for the callback to release
    /// finalization when the callback joins the worker.
    callback_threads: Vec<std::thread::ThreadId>,
    /// A terminal call arrived while the active drainer was running.
    rescan_requested: bool,
    /// A callback mutated a seam whose durable baseline was absent and then
    /// failed.  The generic seam trait cannot restore that object to absence.
    poisoned: bool,
}

/// Per-study logical coordinator.
#[derive(Debug, Default)]
pub(crate) struct FinalizationRuntime {
    state: Mutex<State>,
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
                poisoned: false,
            }),
        }
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, State>> {
        self.state
            .lock()
            .map_err(|_| Error::Storage("study finalization coordinator lock poisoned".into()))
    }

    fn check_healthy(&self) -> Result<()> {
        if self.lock()?.poisoned {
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
    pub(crate) fn enter_seam(&self) -> Result<SeamCall<'_>> {
        let mut state = self.lock()?;
        if state.poisoned {
            return Err(Error::Conflict(
                "study seam runtime is poisoned; reopen with fresh sampler and scheduler seams"
                    .into(),
            ));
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

    /// Admits a seam call, waiting only during non-callback finalization work
    /// owned by another thread. Reentry from the finalizer's callback remains
    /// nonblocking and returns typed backpressure; waiting there would deadlock
    /// a callback that must release finalization or is joining its worker.
    pub(crate) fn enter_seam_wait(&self) -> Result<SeamCall<'_>> {
        loop {
            match self.enter_seam() {
                Ok(call) => return Ok(call),
                Err(error @ Error::Backpressure(_)) => {
                    let current = std::thread::current().id();
                    let (active, owned_by_current, callback_active) = {
                        let state = self.lock()?;
                        (
                            state.finalization,
                            state.finalization_thread == Some(current),
                            !state.callback_threads.is_empty(),
                        )
                    };
                    if !active {
                        // The finalizer released the coordinator between the
                        // failed admission and this observation. Retry the
                        // admission instead of leaking a transient
                        // Backpressure error to an ordinary worker.
                        continue;
                    }
                    if owned_by_current || callback_active {
                        return Err(error);
                    }
                    std::thread::yield_now();
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Admits the exclusive local finalization pipeline.
    pub(crate) fn enter_finalization(&self) -> Result<Finalization<'_>> {
        let mut state = self.lock()?;
        if state.poisoned {
            return Err(Error::Conflict(
                "study seam runtime is poisoned; reopen with fresh sampler and scheduler seams"
                    .into(),
            ));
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
        state.finalization_thread = Some(std::thread::current().id());
        state.rescan_requested = false;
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

    /// Whether an ordinary sampler or scheduler callback is in flight.
    pub(crate) fn has_seam_calls(&self) -> Result<bool> {
        Ok(self.lock()?.seam_calls != 0)
    }

    /// Whether a finalization callback is currently executing user code.
    ///
    /// A live context may have completed `Study::ask` before finalization
    /// started, then reach a seam while another worker's callback is running.
    /// Such a call must report typed backpressure instead of waiting forever:
    /// the callback may be synchronously joining that worker.
    #[cfg(feature = "system")]
    pub(crate) fn callback_active(&self) -> Result<bool> {
        Ok(!self.lock()?.callback_threads.is_empty())
    }

    /// Whether the current thread is executing a finalization callback.
    #[cfg(feature = "system")]
    pub(crate) fn callback_active_on_current_thread(&self) -> Result<bool> {
        let current = std::thread::current().id();
        Ok(self.lock()?.callback_threads.contains(&current))
    }

    /// Whether the current thread owns the active finalization pipeline.
    #[cfg(feature = "system")]
    pub(crate) fn finalization_active_on_current_thread(&self) -> Result<bool> {
        Ok(self.lock()?.finalization_thread == Some(std::thread::current().id()))
    }

    /// Poisons this local seam runtime after an unrecoverable absent-baseline
    /// callback failure.
    pub(crate) fn poison(&self) -> Result<()> {
        let mut state = self.lock()?;
        state.poisoned = true;
        Ok(())
    }

    /// Marks the interval in which a finalizer invokes user callback code.
    ///
    /// Ordinary same-handle workers may wait during internal finalization
    /// bookkeeping, but a thread spawned by a callback must receive typed
    /// backpressure immediately: the callback may be joining that thread.
    fn enter_callback(&self) -> Result<Callback<'_>> {
        let mut state = self.lock()?;
        let thread = std::thread::current().id();
        state.callback_threads.push(thread);
        Ok(Callback {
            runtime: self,
            thread,
        })
    }

    /// Runs arbitrary user callback code while marking the callback interval.
    ///
    /// Observer delivery is synchronous with lifecycle operations and can
    /// itself call back into a live context. Keeping the marker active makes
    /// that reentry use the same bounded seam policy as sampler/scheduler
    /// callbacks. A poisoned coordinator does not suppress observer delivery;
    /// it only means the marker cannot be installed.
    pub(crate) fn with_user_callback<T>(&self, callback: impl FnOnce() -> T) -> T {
        let _marker = self.enter_callback().ok();
        callback()
    }
}

/// A non-finalization seam call admitted by [`FinalizationRuntime`].
pub(crate) struct SeamCall<'a> {
    runtime: &'a FinalizationRuntime,
}

impl Drop for SeamCall<'_> {
    fn drop(&mut self) {
        let Ok(mut state) = self.runtime.state.lock() else {
            return;
        };
        state.seam_calls = state.seam_calls.saturating_sub(1);
    }
}

/// Marker for the user-callback portion of finalization.
struct Callback<'a> {
    runtime: &'a FinalizationRuntime,
    thread: std::thread::ThreadId,
}

impl Drop for Callback<'_> {
    fn drop(&mut self) {
        let Ok(mut state) = self.runtime.state.lock() else {
            return;
        };
        if let Some(index) = state
            .callback_threads
            .iter()
            .rposition(|thread| *thread == self.thread)
        {
            state.callback_threads.remove(index);
        }
    }
}

/// Exclusive local finalization admission.
pub(crate) struct Finalization<'a> {
    runtime: &'a FinalizationRuntime,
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

    /// Runs a callback and converts a panic into a typed failure.
    ///
    /// When no durable baseline existed, a callback may have mutated an
    /// object before panicking.  The generic seam has no operation that can
    /// restore that object to an absent value, so the local runtime is poisoned
    /// and callers must reopen with fresh seam instances.
    pub(crate) fn call_with_baseline<T>(
        &self,
        baseline_present: bool,
        callback: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        self.runtime.check_healthy()?;
        let result = {
            let _callback = self.runtime.enter_callback()?;
            catch_unwind(AssertUnwindSafe(callback))
        };
        match result {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(error)) => {
                if !baseline_present {
                    self.poison()?;
                }
                Err(error)
            }
            Err(_) => {
                if !baseline_present {
                    self.poison()?;
                }
                Err(Error::Storage(
                    "study finalization callback panicked".into(),
                ))
            }
        }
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
    pub(crate) fn poison(&self) -> Result<()> {
        self.runtime.poison()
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
            return;
        };
        if state.finalization_generation != self.generation {
            return;
        }
        state.finalization = false;
        state.finalization_thread = None;
        state.callback_threads.clear();
        state.rescan_requested = false;
    }
}

/// Local admission plus one durable study-wide ownership claim.
///
/// The local guard excludes seam calls on this handle. The durable token
/// fences canonical state and outbox writes across handles and processes. The
/// optional system renewer keeps a callback that runs longer than the normal
/// lease cadence from becoming an apparently abandoned owner.
pub(crate) struct FinalizationLease<'a> {
    local: Finalization<'a>,
    storage: Arc<dyn Storage>,
    token: FinalizationToken,
    durable_released: bool,
    #[cfg(feature = "system")]
    lost: Arc<AtomicBool>,
    #[cfg(feature = "system")]
    stop: Option<SyncSender<()>>,
    #[cfg(feature = "system")]
    renewer: Option<JoinHandle<()>>,
}

impl<'a> FinalizationLease<'a> {
    /// Starts the durable claim's heartbeat owner.
    #[cfg_attr(not(feature = "system"), allow(clippy::unnecessary_wraps))]
    pub(crate) fn start(
        local: Finalization<'a>,
        storage: Arc<dyn Storage>,
        token: FinalizationToken,
    ) -> Result<Self> {
        #[cfg(feature = "system")]
        {
            let lost = Arc::new(AtomicBool::new(false));
            let thread_lost = Arc::clone(&lost);
            let thread_storage = Arc::clone(&storage);
            let (stop, wake) = mpsc::sync_channel(1);
            let renewer = match std::thread::Builder::new()
                .name(format!("atune-finalization-{}", token.study().get()))
                .spawn(move || {
                    let result = catch_unwind(AssertUnwindSafe(|| loop {
                        match wake.recv_timeout(FINALIZATION_RENEW_INTERVAL) {
                            Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                let renewed = catch_unwind(AssertUnwindSafe(|| {
                                    thread_storage
                                        .trial_lifecycle()
                                        .ok_or_else(|| {
                                            Error::Unsupported(
                                                "finalization renewal requires TrialLifecycleStorage"
                                                    .into(),
                                            )
                                        })
                                        .and_then(|lifecycle| {
                                            lifecycle.renew_finalization(token).map(|_| ())
                                        })
                                }));
                                if !matches!(renewed, Ok(Ok(()))) {
                                    thread_lost.store(true, Ordering::SeqCst);
                                    break;
                                }
                            }
                        }
                    }));
                    if result.is_err() {
                        thread_lost.store(true, Ordering::SeqCst);
                    }
                })
            {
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
                lost,
                stop: Some(stop),
                renewer: Some(renewer),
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
        allow(clippy::unnecessary_wraps, clippy::unused_self)
    )]
    pub(crate) fn check(&self) -> Result<()> {
        #[cfg(feature = "system")]
        if self.lost.load(Ordering::SeqCst) {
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
        self.stop_renewer();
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
        Ok(false)
    }

    #[cfg(feature = "system")]
    fn stop_renewer(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.try_send(());
        }
        if let Some(renewer) = self.renewer.take()
            && renewer.join().is_err()
        {
            self.lost.store(true, Ordering::SeqCst);
        }
    }
}

impl<'a> Deref for FinalizationLease<'a> {
    type Target = Finalization<'a>;

    fn deref(&self) -> &Self::Target {
        &self.local
    }
}

impl Drop for FinalizationLease<'_> {
    fn drop(&mut self) {
        #[cfg(feature = "system")]
        self.stop_renewer();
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
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "coordinator tests use infallible setup"
)]
mod tests {
    use super::FinalizationRuntime;
    use crate::error::Error;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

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
        assert!(runtime.enter_seam().is_ok());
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
        assert!(runtime.enter_finalization().is_ok());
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
        finalization.poison().unwrap();
        drop(finalization);
        assert!(matches!(runtime.enter_seam(), Err(Error::Conflict(_))));
        assert!(FinalizationRuntime::new().enter_seam().is_ok());
    }

    #[test]
    fn poisoned_active_finalization_rejects_further_callbacks() {
        let runtime = FinalizationRuntime::new();
        let finalization = runtime.enter_finalization().unwrap();
        finalization.poison().unwrap();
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
}
