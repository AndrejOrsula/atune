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
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::Mutex;

#[cfg(feature = "system")]
use super::renewer::{Renewal, Renewer};
use std::thread;
#[cfg(feature = "system")]
use std::time::{Duration, Instant};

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

/// Acquires the durable claim for recovery after locally proving that any
/// existing held observation stayed unchanged for the recovery grace period.
///
/// Ordinary finalization intentionally uses an immediate acquire. Recovery
/// alone is permitted to establish stale-owner proof. Every acquisition below
/// is a single exact-observation compare-and-acquire; an ambiguous backend
/// response is returned without retry.
pub(super) fn acquire_finalization_for_recovery(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
) -> Result<FinalizationToken> {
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
                    return Err(Error::Backpressure(
                        "study finalization ownership changed during recovery grace".into(),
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
) -> Result<FinalizationToken> {
    lifecycle.acquire_finalization(
        FinalizationAcquireRequest::new(study).with_stale_observation(observed),
    )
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
    finalization_thread: Option<thread::ThreadId>,
    /// Generation of the currently active finalization guard. The generation
    /// prevents an older guard's `Drop` from clearing a newer guard which
    /// acquired local admission in the meantime.
    finalization_generation: u64,
    /// Threads currently executing user callback code. A worker spawned by
    /// one of those callbacks cannot safely wait for the callback to release
    /// finalization when the callback joins the worker.
    callback_threads: Vec<thread::ThreadId>,
    /// A terminal call arrived while the active drainer was running.
    rescan_requested: bool,
    /// A callback mutated a seam whose durable baseline was absent and then
    /// failed.  The generic seam trait cannot restore that object to absence.
    poisoned: bool,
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
    fn seam_wait_must_yield(&self, current: thread::ThreadId) -> bool {
        self.finalization_thread == Some(current) || self.finalizer_in_callback()
    }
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

    /// Admits a seam call, waiting only while the finalizer, on another
    /// thread, runs its non-callback bookkeeping. Reentry from the finalizer
    /// itself, and any call while the finalizer is inside user callback code,
    /// returns typed backpressure instead: waiting there would deadlock a
    /// callback that must release finalization or is joining its worker. An
    /// observer running on some *other* thread does not stop the wait — the
    /// finalizer does not depend on it.
    pub(crate) fn enter_seam_wait(&self) -> Result<SeamCall<'_>> {
        let current = thread::current().id();
        loop {
            match self.enter_seam() {
                Ok(call) => return Ok(call),
                Err(error @ Error::Backpressure(_)) => {
                    let (active, must_yield) = {
                        let state = self.lock()?;
                        (state.finalization, state.seam_wait_must_yield(current))
                    };
                    if !active {
                        // The finalizer released the coordinator between the
                        // failed admission and this observation. Retry the
                        // admission instead of leaking a transient
                        // Backpressure error to an ordinary worker.
                        continue;
                    }
                    if must_yield {
                        return Err(error);
                    }
                    thread::yield_now();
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
        state.finalization_thread = Some(thread::current().id());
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

    /// Whether the active finalizer is executing user callback code.
    ///
    /// A live context may have completed `Study::ask` before finalization
    /// started, then reach a seam while the finalizer's callback is running.
    /// Such a call must report typed backpressure instead of waiting forever:
    /// the callback may be synchronously joining that worker.
    #[cfg(feature = "system")]
    pub(crate) fn finalizer_in_callback(&self) -> Result<bool> {
        Ok(self.lock()?.finalizer_in_callback())
    }

    /// Whether the current thread is executing a finalization callback.
    #[cfg(feature = "system")]
    pub(crate) fn callback_active_on_current_thread(&self) -> Result<bool> {
        let current = thread::current().id();
        Ok(self.lock()?.callback_threads.contains(&current))
    }

    /// Whether the current thread owns the active finalization pipeline.
    #[cfg(feature = "system")]
    pub(crate) fn finalization_active_on_current_thread(&self) -> Result<bool> {
        Ok(self.lock()?.finalization_thread == Some(thread::current().id()))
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
        let thread = thread::current().id();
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
    thread: thread::ThreadId,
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
    renewer: Renewer,
}

/// Runs one durable finalization-claim renewal.
///
/// Only [`Error::LeaseLost`] (a fence mismatch: another handle reclaimed the
/// study) or a panicking renewal is [`Renewal::Lost`]; any other error is
/// retried under the [loss rule](super::renewer#the-loss-rule), whose window
/// for this claim is the recovery grace another handle must wait out before it
/// may reclaim.
#[cfg(feature = "system")]
fn renew_finalization_once(storage: &dyn Storage, token: FinalizationToken) -> Renewal {
    let renewed = catch_unwind(AssertUnwindSafe(|| {
        let lifecycle = storage.trial_lifecycle().ok_or_else(|| {
            Error::Unsupported("finalization renewal requires TrialLifecycleStorage".into())
        })?;
        lifecycle.renew_finalization(token).map(|_| ())
    }));
    match renewed {
        Ok(Ok(())) => Renewal::Renewed,
        Ok(Err(Error::LeaseLost)) | Err(_) => Renewal::Lost,
        Ok(Err(error)) => {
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

impl<'a> FinalizationLease<'a> {
    /// Starts the durable claim's heartbeat owner.
    #[cfg_attr(
        not(feature = "system"),
        allow(
            clippy::unnecessary_wraps,
            reason = "infallible without `system`, whose heartbeat is what can fail"
        )
    )]
    pub(crate) fn start(
        local: Finalization<'a>,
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
        Ok(false)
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
    use super::{FinalizationRuntime, State, acquire_finalization_for_recovery};
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId};
    use crate::storage::{
        AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest,
        FinalizationAcquireRequest, FinalizationObservation, FinalizationToken, LeaseObservation,
        ReservationOutcome, ReserveAndCreateRequest, TerminalRequest, TrialLifecycleStorage,
        TrialOwnerToken,
    };
    #[cfg(feature = "system")]
    use crate::storage::{MemStorage, Storage};
    #[cfg(feature = "system")]
    use crate::study::StudyConfig;
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::Mutex;
    #[cfg(feature = "system")]
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    struct RecoveryProbe {
        study: StudyId,
        observations: Mutex<VecDeque<FinalizationObservation>>,
        last: Mutex<FinalizationObservation>,
        acquisitions: Mutex<Vec<FinalizationAcquireRequest>>,
        acquisition_error: bool,
    }

    impl RecoveryProbe {
        fn new(
            study: StudyId,
            observations: impl IntoIterator<Item = FinalizationObservation>,
            acquisition_error: bool,
        ) -> Self {
            let observations = observations.into_iter().collect::<VecDeque<_>>();
            let last = observations
                .front()
                .copied()
                .unwrap_or_else(|| FinalizationObservation::new(study, 0, 0, false));
            Self {
                study,
                observations: Mutex::new(observations),
                last: Mutex::new(last),
                acquisitions: Mutex::new(Vec::new()),
                acquisition_error,
            }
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

        fn renew(&self, _request: crate::storage::RenewRequest) -> Result<LeaseObservation> {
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

        fn renew(&self, request: crate::storage::RenewRequest) -> Result<LeaseObservation> {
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
        FinalizationObservation::new(study, fence, heartbeat_seq, true)
    }

    fn vacant(study: StudyId, fence: u64, heartbeat_seq: u64) -> FinalizationObservation {
        FinalizationObservation::new(study, fence, heartbeat_seq, false)
    }

    #[test]
    fn recovery_vacancy_uses_one_exact_observation_acquisition() {
        let study = StudyId::new(91);
        let observed = vacant(study, 4, 9);
        let probe = RecoveryProbe::new(study, [observed], false);
        acquire_finalization_for_recovery(&probe, study)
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
        let started = std::time::Instant::now();
        acquire_finalization_for_recovery(&probe, study)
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
            acquire_finalization_for_recovery(&probe, study),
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
        acquire_finalization_for_recovery(&probe, study)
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
            acquire_finalization_for_recovery(&probe, study),
            Err(Error::Storage(message)) if message == "ambiguous acquire response"
        ));
        assert_eq!(probe.acquisitions.lock().unwrap().len(), 1);
    }

    #[cfg(feature = "system")]
    #[test]
    fn renewal_at_atomic_acquire_race_returns_lease_lost_without_retry() {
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
            acquire_finalization_for_recovery(&racing, study),
            Err(Error::LeaseLost)
        ));
        assert_eq!(racing.acquire_calls.load(Ordering::SeqCst), 1);
    }

    #[cfg(not(feature = "system"))]
    #[test]
    fn recovery_fails_closed_for_held_claim_without_system_clock() {
        let study = StudyId::new(96);
        let probe = RecoveryProbe::new(study, [held(study, 2, 4)], false);
        assert!(matches!(
            acquire_finalization_for_recovery(&probe, study),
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
        FinalizationRuntime::new()
            .enter_seam()
            .expect("a fresh runtime admits a seam");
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
