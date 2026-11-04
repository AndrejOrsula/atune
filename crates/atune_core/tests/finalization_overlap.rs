//! Deterministic probes for overlapping terminal-finalization recovery.
//!
//! These tests deliberately keep the existing callback-before-phase-advance
//! pipeline intact. They make the overlap observable with separate writable
//! handles, so the overlap can be characterized from evidence rather
//! than from source inspection alone.

#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "the test is a deterministic lifecycle probe"
)]

use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::sampler::Sampler;
use atune_core::scheduler::{Command, Decision, NopScheduler, Scheduler};
use atune_core::space::{Assignment, Distribution, ParamValue, Scale, SpaceSchema};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, DEFAULT_OUTBOX_PAGE_MAX_BYTES, FailStaleRequest,
    FencedMutationRequest, FinalizationAcquireRequest, FinalizationIntent, FinalizationObservation,
    FinalizationToken, FinalizedStateRequest, LeaseObservation, MemStorage, OutboxAdvanceRequest,
    OutboxEffectCompletion, OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPage,
    OutboxPageRequest, OutboxPhase, RenewRequest, ReplacementOutcome, ReplacementSpec,
    ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob, Storage, TerminalOutcome,
    TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
};
use atune_core::study::{Budget, RetryPolicy, Study, StudyConfig, StudyEvent, StudyView};
use atune_core::trial::{
    FrozenTrial, TrialDelta, TrialMeta, TrialRecord, TrialState, TrialTemplate,
};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

const SAMPLER_KIND: &str = "finalization-overlap.sampler";
const SCHEDULER_KIND: &str = "finalization-overlap.scheduler";
const STATE_VERSION: u32 = 1;
const GATE_TIMEOUT: Duration = Duration::from_secs(2);
const ACTIVE_RECOVERY_TIMEOUT: Duration = Duration::from_secs(8);
const CALLBACK_HOLD_TIMEOUT: Duration = Duration::from_secs(12);
#[cfg(not(feature = "system"))]
const HELD_RECOVERY_BACKPRESSURE_REASON: &str =
    "automatic recovery reclaim requires the system feature";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    SamplerCallback(TrialId),
    SamplerState,
    SchedulerCallback(TrialId),
    SchedulerState,
    Advance { key: OutboxKey, phase: OutboxPhase },
}

#[derive(Debug)]
struct GateState {
    arrivals: usize,
    released: bool,
    timed_out: bool,
}

/// A two-party barrier which releases itself when its peer is absent.
///
/// A regression test must fail cleanly when a future repair serializes the
/// callbacks; it must not strand a test thread forever waiting for overlap.
struct BoundedGate {
    expected: usize,
    state: Mutex<GateState>,
    wake: Condvar,
}

impl BoundedGate {
    fn new(expected: usize) -> Self {
        Self {
            expected,
            state: Mutex::new(GateState {
                arrivals: 0,
                released: expected <= 1,
                timed_out: false,
            }),
            wake: Condvar::new(),
        }
    }

    fn arrive(&self) {
        if self.expected <= 1 {
            return;
        }

        let mut state = self.state.lock().expect("gate lock");
        state.arrivals += 1;
        if state.arrivals >= self.expected {
            state.released = true;
            self.wake.notify_all();
            return;
        }

        let deadline = Instant::now() + GATE_TIMEOUT;
        while !state.released {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                state.timed_out = true;
                state.released = true;
                self.wake.notify_all();
                return;
            };
            let (next, result) = self.wake.wait_timeout(state, remaining).expect("gate wait");
            state = next;
            if result.timed_out() && !state.released {
                state.timed_out = true;
                state.released = true;
                self.wake.notify_all();
                return;
            }
        }
    }

    fn timed_out(&self) -> bool {
        self.state.lock().expect("gate lock").timed_out
    }
}

struct Probe {
    events: Mutex<Vec<Event>>,
    callback_hold: Option<Arc<CallbackHold>>,
    sampler_callbacks: BoundedGate,
    sampler_states: BoundedGate,
    scheduler_callbacks: BoundedGate,
    scheduler_states: BoundedGate,
    initial_advances: BoundedGate,
    sampler_advances: BoundedGate,
}

struct PageSpy {
    pages: AtomicUsize,
    unbounded_lists: AtomicUsize,
}

struct CallbackHold {
    armed: AtomicBool,
    entered: std::sync::mpsc::SyncSender<()>,
    entered_result: Mutex<std::sync::mpsc::Receiver<()>>,
    release: std::sync::mpsc::SyncSender<()>,
    release_result: Mutex<std::sync::mpsc::Receiver<()>>,
}

#[derive(Clone, Copy)]
enum PageFailure {
    Unsupported,
    ResourceLimitAtCall(usize),
}

impl PageSpy {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            pages: AtomicUsize::new(0),
            unbounded_lists: AtomicUsize::new(0),
        })
    }
}

impl CallbackHold {
    fn new() -> Arc<Self> {
        let (entered, entered_result) = std::sync::mpsc::sync_channel(1);
        let (release, release_result) = std::sync::mpsc::sync_channel(1);
        Arc::new(Self {
            armed: AtomicBool::new(true),
            entered,
            entered_result: Mutex::new(entered_result),
            release,
            release_result: Mutex::new(release_result),
        })
    }

    fn hold_once(&self) -> Result<()> {
        if !self.armed.swap(false, Ordering::SeqCst) {
            return Ok(());
        }
        self.entered
            .send(())
            .map_err(|error| Error::Sampler(format!("callback entry signal failed: {error}")))?;
        self.release_result
            .lock()
            .expect("callback release receiver lock")
            .recv_timeout(CALLBACK_HOLD_TIMEOUT)
            .map_err(|error| Error::Sampler(format!("callback hold release timed out: {error}")))?;
        Ok(())
    }

    fn wait_for_entry(&self) -> std::result::Result<(), std::sync::mpsc::RecvTimeoutError> {
        self.entered_result
            .lock()
            .expect("callback entry receiver lock")
            .recv_timeout(ACTIVE_RECOVERY_TIMEOUT)
    }

    fn release(&self) {
        let _ = self.release.send(());
    }
}

impl Probe {
    /// `sync_recovery` makes the sampler callback/state and Initial phase
    /// boundaries require two recoverers. `sync_scheduler` does the same for
    /// scheduler callback/state and the Sampler phase boundary.
    fn new(sync_recovery: bool, sync_scheduler: bool) -> Self {
        let recovery_expected = if sync_recovery { 2 } else { 1 };
        let scheduler_expected = if sync_scheduler { 2 } else { 1 };
        Self {
            events: Mutex::new(Vec::new()),
            callback_hold: None,
            sampler_callbacks: BoundedGate::new(recovery_expected),
            sampler_states: BoundedGate::new(recovery_expected),
            scheduler_callbacks: BoundedGate::new(scheduler_expected),
            scheduler_states: BoundedGate::new(scheduler_expected),
            initial_advances: BoundedGate::new(recovery_expected),
            sampler_advances: BoundedGate::new(scheduler_expected),
        }
    }

    fn new_with_callback_hold(
        sync_recovery: bool,
        sync_scheduler: bool,
        callback_hold: Arc<CallbackHold>,
    ) -> Self {
        let mut probe = Self::new(sync_recovery, sync_scheduler);
        probe.callback_hold = Some(callback_hold);
        probe
    }

    fn event(&self, event: Event) {
        self.events.lock().expect("event lock").push(event);
    }

    fn events(&self) -> Vec<Event> {
        self.events.lock().expect("event lock").clone()
    }

    fn timed_out(&self) -> bool {
        self.sampler_callbacks.timed_out()
            || self.sampler_states.timed_out()
            || self.scheduler_callbacks.timed_out()
            || self.scheduler_states.timed_out()
            || self.initial_advances.timed_out()
            || self.sampler_advances.timed_out()
    }
}

struct Reentry {
    owner: OnceLock<Arc<Study>>,
    attempted: AtomicBool,
    error: Mutex<Option<String>>,
}

#[derive(Debug)]
enum ChildOutcome {
    Finished,
    Backpressure,
    Failed(String),
}

struct CrossThreadJoin {
    owner: OnceLock<Arc<Study>>,
    attempted: AtomicBool,
    timed_out: AtomicBool,
    child: Mutex<Option<thread::JoinHandle<Result<()>>>>,
}

impl CrossThreadJoin {
    fn new() -> Self {
        Self {
            owner: OnceLock::new(),
            attempted: AtomicBool::new(false),
            timed_out: AtomicBool::new(false),
            child: Mutex::new(None),
        }
    }
}

/// Longer than the 1 s callback wait removed, after which a waiting seam
/// call used to give up with backpressure.
const SLOW_CALLBACK: Duration = Duration::from_millis(1_500);

/// A terminal callback that wakes a pre-admitted worker, then outlasts
/// [`SLOW_CALLBACK`] without waiting on it.
struct SlowCallback {
    trigger: std::sync::mpsc::SyncSender<()>,
    attempted: AtomicBool,
    finished: AtomicBool,
}

struct SlowCallbackScheduler {
    slow: Arc<SlowCallback>,
}

impl Scheduler for SlowCallbackScheduler {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Continue)
    }

    fn on_trial_end(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<Vec<Command>> {
        if self.slow.attempted.swap(true, Ordering::SeqCst) {
            return Ok(Vec::new());
        }
        self.slow.trigger.send(()).map_err(|error| {
            Error::Scheduler(format!("pre-admitted worker trigger failed: {error}"))
        })?;
        thread::sleep(SLOW_CALLBACK);
        self.slow.finished.store(true, Ordering::SeqCst);
        Ok(Vec::new())
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        Ok(None)
    }

    fn restore_state(&self, _blob: &StateBlob) -> Result<()> {
        Ok(())
    }
}

impl Reentry {
    fn new() -> Self {
        Self {
            owner: OnceLock::new(),
            attempted: AtomicBool::new(false),
            error: Mutex::new(None),
        }
    }

    fn run_once(&self) {
        if self.attempted.swap(true, Ordering::SeqCst) {
            return;
        }
        let owner = self.owner.get().expect("reentrant owner handle");
        if let Err(error) = owner.recover_finalizations() {
            *self.error.lock().expect("reentry result lock") = Some(error.to_string());
        }
    }
}

struct ProbeSampler {
    probe: Arc<Probe>,
    count: Mutex<u64>,
    reentry: Option<Arc<Reentry>>,
}

impl ProbeSampler {
    fn new(probe: Arc<Probe>, reentry: Option<Arc<Reentry>>) -> Self {
        Self {
            probe,
            count: Mutex::new(0),
            reentry,
        }
    }

    fn state_blob(&self) -> StateBlob {
        let count = *self.count.lock().expect("sampler state lock");
        StateBlob::new(
            SAMPLER_KIND,
            STATE_VERSION,
            serde_json::json!({ "count": count }),
        )
    }

    fn restore(&self, blob: &StateBlob) -> Result<()> {
        if !blob.is(SAMPLER_KIND, STATE_VERSION) {
            return Err(Error::Sampler(format!(
                "unexpected sampler state {}/v{}",
                blob.kind, blob.version
            )));
        }
        let count = blob
            .data
            .get("count")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| Error::Sampler("sampler state has no count".into()))?;
        *self.count.lock().expect("sampler state lock") = count;
        Ok(())
    }
}

impl Sampler for ProbeSampler {
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        Ok(SpaceSchema::new())
    }

    fn sample_relative(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _space: &SpaceSchema,
    ) -> Result<Assignment> {
        Ok(Assignment::new())
    }

    fn sample_independent(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _name: &str,
        _dist: &Distribution,
    ) -> Result<ParamValue> {
        Ok(ParamValue::F64(0.0))
    }

    fn after_trial(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<()> {
        self.probe.event(Event::SamplerCallback(trial.id));
        self.probe.sampler_callbacks.arrive();
        if let Some(hold) = &self.probe.callback_hold {
            hold.hold_once()?;
        }
        *self.count.lock().expect("sampler state lock") += 1;
        if let Some(reentry) = &self.reentry {
            reentry.run_once();
        }
        Ok(())
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        self.probe.event(Event::SamplerState);
        self.probe.sampler_states.arrive();
        Ok(Some(self.state_blob()))
    }

    fn restore_state(&self, blob: &StateBlob) -> Result<()> {
        self.restore(blob)
    }

    fn reseed(&self, _seed: u64) {}
}

/// A state seam which mutates its object and then fails once while no durable
/// baseline exists. The runtime must carry that poison to a fresh handle when
/// the caller deliberately reuses the same seam `Arc`.
struct FailsOnceSampler {
    failed: AtomicBool,
    pause_gate: Option<Arc<RescanRaceGate>>,
    after_trials: AtomicUsize,
}

impl FailsOnceSampler {
    fn new() -> Self {
        Self {
            failed: AtomicBool::new(false),
            pause_gate: None,
            after_trials: AtomicUsize::new(0),
        }
    }

    fn new_with_pause_gate(gate: Arc<RescanRaceGate>) -> Self {
        Self {
            failed: AtomicBool::new(false),
            pause_gate: Some(gate),
            after_trials: AtomicUsize::new(0),
        }
    }
}

impl Sampler for FailsOnceSampler {
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        Ok(SpaceSchema::new())
    }

    fn sample_relative(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _space: &SpaceSchema,
    ) -> Result<Assignment> {
        Ok(Assignment::new())
    }

    fn sample_independent(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _name: &str,
        _dist: &Distribution,
    ) -> Result<ParamValue> {
        Ok(ParamValue::F64(0.0))
    }

    fn after_trial(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<()> {
        self.after_trials.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        if !self.failed.swap(true, Ordering::SeqCst) {
            if let Some(gate) = &self.pause_gate {
                gate.block_pause_state();
            }
            return Err(Error::Sampler(
                "state seam failed after mutating an absent baseline".into(),
            ));
        }
        Ok(None)
    }

    fn reseed(&self, _seed: u64) {}
}

struct RescanSampler {
    gate: Arc<RescanRaceGate>,
}

impl Sampler for RescanSampler {
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        Ok(SpaceSchema::new())
    }

    fn sample_relative(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _space: &SpaceSchema,
    ) -> Result<Assignment> {
        Ok(Assignment::new())
    }

    fn sample_independent(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _name: &str,
        _dist: &Distribution,
    ) -> Result<ParamValue> {
        Ok(ParamValue::F64(0.0))
    }

    fn after_trial(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<()> {
        self.gate.block_first_callback();
        Ok(())
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        self.gate.block_pause_state();
        Ok(None)
    }

    fn restore_state(&self, _blob: &StateBlob) -> Result<()> {
        Ok(())
    }

    fn reseed(&self, _seed: u64) {}
}

struct ProbeScheduler {
    probe: Arc<Probe>,
    count: Mutex<u64>,
    reentry: Option<Arc<Reentry>>,
}

struct CrossThreadJoinScheduler {
    join: Arc<CrossThreadJoin>,
}

impl Scheduler for CrossThreadJoinScheduler {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Continue)
    }

    fn on_trial_end(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<Vec<Command>> {
        if self.join.attempted.swap(true, Ordering::SeqCst) {
            return Ok(Vec::new());
        }
        let owner = Arc::clone(self.join.owner.get().expect("callback owner handle"));
        let (done, received) = std::sync::mpsc::sync_channel(1);
        let child = thread::spawn(move || {
            let result = match owner.ask() {
                Ok(Some(mut ctx)) => {
                    ctx.report(0, &[0.0])?;
                    owner.tell(ctx, Outcome::from(0.0))
                }
                Ok(None) => Ok(()),
                Err(error) => Err(error),
            };
            let outcome = match &result {
                Ok(()) => ChildOutcome::Finished,
                Err(Error::Backpressure(_)) => ChildOutcome::Backpressure,
                Err(error) => ChildOutcome::Failed(error.to_string()),
            };
            let _ = done.send(outcome);
            result
        });
        *self.join.child.lock().expect("child handle lock") = Some(child);

        let outcome = match received.recv_timeout(GATE_TIMEOUT) {
            Ok(outcome) => outcome,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                self.join.timed_out.store(true, Ordering::SeqCst);
                return Err(Error::Scheduler(
                    "cross-thread callback child did not return before timeout".into(),
                ));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                return Err(Error::Scheduler(
                    "cross-thread callback child dropped its result".into(),
                ));
            }
        };
        let child = self
            .join
            .child
            .lock()
            .expect("child handle lock")
            .take()
            .expect("callback child handle");
        let result = child.join().expect("callback child thread");
        match (outcome, result) {
            (ChildOutcome::Backpressure, Err(Error::Backpressure(_))) => Ok(Vec::new()),
            (ChildOutcome::Finished, Ok(())) => Err(Error::Scheduler(
                "cross-thread callback child unexpectedly completed the ask/report seam".into(),
            )),
            (ChildOutcome::Failed(message), Err(error)) => Err(Error::Scheduler(format!(
                "cross-thread callback child failed: {message}; join: {error}"
            ))),
            (outcome, result) => Err(Error::Scheduler(format!(
                "cross-thread callback child outcome mismatch: {outcome:?}, {result:?}"
            ))),
        }
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        Ok(None)
    }

    fn restore_state(&self, _blob: &StateBlob) -> Result<()> {
        Ok(())
    }
}

impl ProbeScheduler {
    fn new(probe: Arc<Probe>, reentry: Option<Arc<Reentry>>) -> Self {
        Self {
            probe,
            count: Mutex::new(0),
            reentry,
        }
    }

    fn state_blob(&self) -> StateBlob {
        let count = *self.count.lock().expect("scheduler state lock");
        StateBlob::new(
            SCHEDULER_KIND,
            STATE_VERSION,
            serde_json::json!({ "count": count }),
        )
    }

    fn restore(&self, blob: &StateBlob) -> Result<()> {
        if !blob.is(SCHEDULER_KIND, STATE_VERSION) {
            return Err(Error::Scheduler(format!(
                "unexpected scheduler state {}/v{}",
                blob.kind, blob.version
            )));
        }
        let count = blob
            .data
            .get("count")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| Error::Scheduler("scheduler state has no count".into()))?;
        *self.count.lock().expect("scheduler state lock") = count;
        Ok(())
    }
}

impl Scheduler for ProbeScheduler {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Continue)
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        self.probe.event(Event::SchedulerCallback(trial.id));
        self.probe.scheduler_callbacks.arrive();
        *self.count.lock().expect("scheduler state lock") += 1;
        if let Some(reentry) = &self.reentry {
            reentry.run_once();
        }
        Ok(Vec::new())
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        self.probe.event(Event::SchedulerState);
        self.probe.scheduler_states.arrive();
        Ok(Some(self.state_blob()))
    }

    fn restore_state(&self, blob: &StateBlob) -> Result<()> {
        self.restore(blob)
    }
}

struct InvalidForkOnSecondReport {
    reports: AtomicUsize,
}

impl Scheduler for InvalidForkOnSecondReport {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        if self.reports.fetch_add(1, Ordering::SeqCst) == 1 {
            let mut mutation = Assignment::new();
            mutation.insert("shape", ParamValue::Cat(1));
            return Ok(Decision::Fork {
                parent: trial.id,
                mutation,
            });
        }
        Ok(Decision::Continue)
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        Ok(None)
    }

    fn restore_state(&self, _blob: &StateBlob) -> Result<()> {
        Ok(())
    }
}

struct RescanRaceGate {
    callback_started: std::sync::mpsc::SyncSender<()>,
    callback_started_result: Mutex<std::sync::mpsc::Receiver<()>>,
    callback_release: std::sync::mpsc::SyncSender<()>,
    callback_release_result: Mutex<std::sync::mpsc::Receiver<()>>,
    callback_armed: AtomicBool,
    terminal_started: std::sync::mpsc::SyncSender<()>,
    terminal_started_result: Mutex<std::sync::mpsc::Receiver<()>>,
    release_started: std::sync::mpsc::SyncSender<()>,
    release_started_result: Mutex<std::sync::mpsc::Receiver<()>>,
    terminal_done: std::sync::mpsc::SyncSender<()>,
    terminal_done_result: Mutex<std::sync::mpsc::Receiver<()>>,
    release_armed: AtomicBool,
    release_before_delegate: AtomicBool,
    terminal_armed: AtomicBool,
    pause_state_started: std::sync::mpsc::SyncSender<()>,
    pause_state_started_result: Mutex<std::sync::mpsc::Receiver<()>>,
    pause_state_release: std::sync::mpsc::SyncSender<()>,
    pause_state_release_result: Mutex<std::sync::mpsc::Receiver<()>>,
    pause_state_armed: AtomicBool,
}

impl RescanRaceGate {
    fn new() -> Arc<Self> {
        let (callback_started, callback_started_result) = std::sync::mpsc::sync_channel(1);
        let (callback_release, callback_release_result) = std::sync::mpsc::sync_channel(1);
        let (terminal_started, terminal_started_result) = std::sync::mpsc::sync_channel(1);
        let (release_started, release_started_result) = std::sync::mpsc::sync_channel(1);
        let (terminal_done, terminal_done_result) = std::sync::mpsc::sync_channel(1);
        let (pause_state_started, pause_state_started_result) = std::sync::mpsc::sync_channel(1);
        let (pause_state_release, pause_state_release_result) = std::sync::mpsc::sync_channel(1);
        Arc::new(Self {
            callback_started,
            callback_started_result: Mutex::new(callback_started_result),
            callback_release,
            callback_release_result: Mutex::new(callback_release_result),
            callback_armed: AtomicBool::new(true),
            terminal_started,
            terminal_started_result: Mutex::new(terminal_started_result),
            release_started,
            release_started_result: Mutex::new(release_started_result),
            terminal_done,
            terminal_done_result: Mutex::new(terminal_done_result),
            release_armed: AtomicBool::new(false),
            release_before_delegate: AtomicBool::new(false),
            terminal_armed: AtomicBool::new(false),
            pause_state_started,
            pause_state_started_result: Mutex::new(pause_state_started_result),
            pause_state_release,
            pause_state_release_result: Mutex::new(pause_state_release_result),
            pause_state_armed: AtomicBool::new(false),
        })
    }

    fn arm(&self) {
        self.release_armed.store(true, Ordering::SeqCst);
        self.terminal_armed.store(true, Ordering::SeqCst);
    }

    fn arm_release_before_delegate(&self) {
        self.release_before_delegate.store(true, Ordering::SeqCst);
        self.release_armed.store(true, Ordering::SeqCst);
        self.terminal_armed.store(true, Ordering::SeqCst);
    }

    fn arm_pause_state(&self) {
        self.pause_state_armed.store(true, Ordering::SeqCst);
    }

    fn wait_for_pause_state(&self) {
        self.pause_state_started_result
            .lock()
            .expect("pause state started lock")
            .recv_timeout(GATE_TIMEOUT)
            .expect("pause state capture started");
    }

    fn release_pause_state(&self) {
        self.pause_state_release
            .send(())
            .expect("release pause state capture");
    }

    fn block_pause_state(&self) {
        if !self.pause_state_armed.swap(false, Ordering::SeqCst) {
            return;
        }
        self.pause_state_started
            .send(())
            .expect("signal pause state capture");
        self.pause_state_release_result
            .lock()
            .expect("pause state release lock")
            .recv_timeout(GATE_TIMEOUT)
            .expect("release pause state capture");
    }

    fn wait_for_callback(&self) {
        self.callback_started_result
            .lock()
            .expect("callback started lock")
            .recv_timeout(GATE_TIMEOUT)
            .expect("finalizer callback started");
    }

    fn release_callback(&self) {
        self.callback_release
            .send(())
            .expect("release finalizer callback");
    }

    fn block_first_callback(&self) {
        if !self.callback_armed.swap(false, Ordering::SeqCst) {
            return;
        }
        self.callback_started
            .send(())
            .expect("signal finalizer callback");
        self.callback_release_result
            .lock()
            .expect("callback release lock")
            .recv_timeout(GATE_TIMEOUT)
            .expect("release finalizer callback");
    }

    fn wait_for_terminal(&self) {
        self.terminal_started_result
            .lock()
            .expect("terminal started lock")
            .recv_timeout(GATE_TIMEOUT)
            .expect("state-free terminal started");
    }

    fn block_terminal(&self) -> Result<()> {
        self.terminal_started
            .send(())
            .map_err(|error| Error::Storage(format!("signal terminal start: {error}")))?;
        self.release_started_result
            .lock()
            .map_err(|_| Error::Storage("release-started lock poisoned".into()))?
            .recv_timeout(GATE_TIMEOUT)
            .map_err(|error| Error::Storage(format!("wait for finalizer release: {error}")))?;
        Ok(())
    }

    fn signal_release(&self) -> Result<()> {
        self.release_started
            .send(())
            .map_err(|error| Error::Storage(format!("signal finalizer release: {error}")))
    }

    fn signal_terminal_done(&self) {
        let _ = self.terminal_done.send(());
    }

    fn wait_for_terminal_done(&self) -> Result<()> {
        self.terminal_done_result
            .lock()
            .map_err(|_| Error::Storage("terminal-done lock poisoned".into()))?
            .recv_timeout(GATE_TIMEOUT)
            .map_err(|error| Error::Storage(format!("wait for terminal completion: {error}")))?;
        Ok(())
    }
}

/// Storage view exposing exactly one outbox to one recoverer.
///
/// `StudyBuilder::load` normally enumerates every outbox. Filtering the listing
/// lets the different-outbox case assign one record to each writable handle;
/// all actual lifecycle writes still delegate to one shared `MemStorage`.
/// Pins another handle's claim acquisition between a recovery's observation
/// and its compare-and-acquire: the first armed recovery acquisition
/// starts that handle's `tell` and waits until its finalization callback holds
/// the study-wide claim, then proceeds with its now stale observation.
struct AcquireHandoff {
    armed: AtomicBool,
    start: std::sync::mpsc::SyncSender<()>,
    start_result: Mutex<std::sync::mpsc::Receiver<()>>,
    holder: Arc<CallbackHold>,
}

impl AcquireHandoff {
    fn new(holder: Arc<CallbackHold>) -> Arc<Self> {
        let (start, start_result) = std::sync::mpsc::sync_channel(1);
        Arc::new(Self {
            armed: AtomicBool::new(false),
            start,
            start_result: Mutex::new(start_result),
            holder,
        })
    }

    fn arm(&self) {
        self.armed.store(true, Ordering::SeqCst);
    }

    fn fired(&self) -> bool {
        !self.armed.load(Ordering::SeqCst)
    }

    /// Runs inside the recovery acquisition: hands the claim to the holder.
    fn hand_over(&self) -> Result<()> {
        if !self.armed.swap(false, Ordering::SeqCst) {
            return Ok(());
        }
        self.start
            .send(())
            .map_err(|error| Error::Storage(format!("holder start signal failed: {error}")))?;
        self.holder
            .wait_for_entry()
            .map_err(|error| Error::Storage(format!("holder never took the claim: {error}")))
    }

    /// Runs on the holder's thread before its `tell`.
    fn wait_for_start(&self) -> Result<()> {
        self.start_result
            .lock()
            .expect("handoff start receiver lock")
            .recv_timeout(ACTIVE_RECOVERY_TIMEOUT)
            .map_err(|error| Error::Storage(format!("recovery never reached acquisition: {error}")))
    }
}

struct ScopedStorage {
    inner: Arc<MemStorage>,
    lifecycle: ScopedLifecycle,
}

impl ScopedStorage {
    fn new(inner: Arc<MemStorage>, key: OutboxKey, probe: Arc<Probe>) -> Self {
        Self {
            lifecycle: ScopedLifecycle {
                inner: Arc::clone(&inner),
                key,
                probe,
                all_outboxes: false,
                rescan_gate: None,
                page_spy: None,
                page_failure: None,
                acquire_handoff: None,
            },
            inner,
        }
    }

    /// A wrapper that sees every outbox, with the injections `configure` sets.
    fn all_outboxes(inner: Arc<MemStorage>, configure: impl FnOnce(&mut ScopedLifecycle)) -> Self {
        let key = OutboxKey::new(TrialId::new(u64::MAX), WorkerId::new(u64::MAX), u64::MAX);
        let mut storage = Self::new(inner, key, Arc::new(Probe::new(false, false)));
        storage.lifecycle.all_outboxes = true;
        configure(&mut storage.lifecycle);
        storage
    }

    fn new_with_rescan(inner: Arc<MemStorage>, gate: Arc<RescanRaceGate>) -> Self {
        Self::all_outboxes(inner, |lifecycle| lifecycle.rescan_gate = Some(gate))
    }

    fn new_with_acquire_handoff(inner: Arc<MemStorage>, handoff: Arc<AcquireHandoff>) -> Self {
        Self::all_outboxes(inner, |lifecycle| lifecycle.acquire_handoff = Some(handoff))
    }

    fn new_with_paged(inner: Arc<MemStorage>, page_spy: Arc<PageSpy>) -> Self {
        Self::all_outboxes(inner, |lifecycle| lifecycle.page_spy = Some(page_spy))
    }

    fn new_with_page_failure(
        inner: Arc<MemStorage>,
        page_spy: Arc<PageSpy>,
        page_failure: PageFailure,
    ) -> Self {
        Self::all_outboxes(inner, |lifecycle| {
            lifecycle.page_spy = Some(page_spy);
            lifecycle.page_failure = Some(page_failure);
        })
    }
}

impl Storage for ScopedStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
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

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(&self.lifecycle)
    }

    fn sync(
        &self,
        study: StudyId,
        cursor: atune_core::storage::Cursor,
    ) -> Result<(Vec<TrialDelta>, atune_core::storage::Cursor)> {
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

struct ScopedLifecycle {
    inner: Arc<MemStorage>,
    key: OutboxKey,
    probe: Arc<Probe>,
    all_outboxes: bool,
    rescan_gate: Option<Arc<RescanRaceGate>>,
    page_spy: Option<Arc<PageSpy>>,
    page_failure: Option<PageFailure>,
    acquire_handoff: Option<Arc<AcquireHandoff>>,
}

impl ScopedLifecycle {
    fn delegate(&self) -> &dyn TrialLifecycleStorage {
        self.inner
            .trial_lifecycle()
            .expect("memory lifecycle capability")
    }

    fn advance_outbox_probe(&self, request: &OutboxAdvanceRequest) {
        if self.all_outboxes || request.key == self.key {
            match request.phase {
                OutboxPhase::Initial => self.probe.initial_advances.arrive(),
                OutboxPhase::Sampler => self.probe.sampler_advances.arrive(),
                OutboxPhase::Scheduler
                | OutboxPhase::Resume
                | OutboxPhase::Effects
                | OutboxPhase::Done => {}
            }
            self.probe.event(Event::Advance {
                key: request.key,
                phase: request.phase,
            });
        }
    }
}

impl TrialLifecycleStorage for ScopedLifecycle {
    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        self.delegate().reserve_and_create_if_budget(request)
    }

    fn abandon(&self, request: AbandonRequest) -> Result<bool> {
        self.delegate().abandon(request)
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        self.delegate().observe(trial)
    }

    fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
        self.delegate().observe_finalization(study)
    }

    fn acquire_finalization(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<FinalizationToken> {
        if let Some(handoff) = &self.acquire_handoff
            && request.stale_observation().is_some()
        {
            handoff.hand_over()?;
        }
        self.delegate().acquire_finalization(request)
    }

    fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
        self.delegate().renew_finalization(token)
    }

    fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
        let Some(gate) = &self.rescan_gate else {
            return self.delegate().release_finalization(token);
        };
        if !gate.release_armed.swap(false, Ordering::SeqCst) {
            return self.delegate().release_finalization(token);
        }
        gate.signal_release()?;
        let (released, completed) = if gate.release_before_delegate.load(Ordering::SeqCst) {
            let completed = gate.wait_for_terminal_done();
            let released = self.delegate().release_finalization(token);
            (released, completed)
        } else {
            let released = self.delegate().release_finalization(token);
            let completed = gate.wait_for_terminal_done();
            (released, completed)
        };
        match (released, completed) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
            (Err(released), Err(completed)) => Err(Error::Storage(format!(
                "finalizer release synchronization failed: {released}; {completed}"
            ))),
        }
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        self.delegate().claim(request)
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        self.delegate().renew(request)
    }

    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
        self.delegate().fail_stale(request)
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        self.delegate().fenced_mutate(request)
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        self.delegate().terminal(request)
    }

    fn terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        if let Some(gate) = &self.rescan_gate
            && gate.terminal_armed.load(Ordering::SeqCst)
        {
            gate.block_terminal()?;
            let result = self.delegate().terminal_with_intent(request, intent);
            gate.terminal_armed.store(false, Ordering::SeqCst);
            gate.signal_terminal_done();
            return result;
        }
        self.delegate().terminal_with_intent(request, intent)
    }

    fn terminal_with_intent_owned(
        &self,
        owner: FinalizationToken,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        self.delegate()
            .terminal_with_intent_owned(owner, request, intent)
    }

    fn mutate_owned(&self, owner: FinalizationToken, request: FencedMutationRequest) -> Result<()> {
        self.delegate().mutate_owned(owner, request)
    }

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        self.advance_outbox_probe(&request);
        self.delegate().advance_outbox(request)
    }

    fn advance_outbox_owned(
        &self,
        owner: FinalizationToken,
        request: OutboxAdvanceRequest,
        operation: atune_core::OperationId,
    ) -> Result<OutboxPhase> {
        self.advance_outbox_probe(&request);
        self.delegate()
            .advance_outbox_owned(owner, request, operation)
    }

    fn get_outbox(&self, key: OutboxKey) -> Result<Option<atune_core::storage::OutboxRecord>> {
        if self.all_outboxes || key == self.key {
            self.delegate().get_outbox(key)
        } else {
            Ok(None)
        }
    }

    fn list_outbox(&self) -> Result<Vec<atune_core::storage::OutboxRecord>> {
        if let Some(spy) = &self.page_spy {
            spy.unbounded_lists.fetch_add(1, Ordering::SeqCst);
            return Err(Error::Storage(
                "bounded recovery unexpectedly requested an unbounded outbox list".into(),
            ));
        }
        let records = self.delegate().list_outbox()?;
        if self.all_outboxes {
            Ok(records)
        } else {
            Ok(records
                .into_iter()
                .filter(|record| record.key == self.key)
                .collect())
        }
    }

    fn list_outbox_page(&self, request: OutboxPageRequest) -> Result<OutboxPage> {
        let call = self
            .page_spy
            .as_ref()
            .map(|spy| spy.pages.fetch_add(1, Ordering::SeqCst) + 1);
        if let Some(failure) = self.page_failure {
            match failure {
                PageFailure::Unsupported => {
                    return Err(Error::Unsupported("bounded outbox page capability".into()));
                }
                PageFailure::ResourceLimitAtCall(failed_call) if call == Some(failed_call) => {
                    return Err(Error::ResourceLimit {
                        resource: "injected later outbox page".into(),
                        limit: 1,
                    });
                }
                PageFailure::ResourceLimitAtCall(_) => {}
            }
        }

        let mut request = request;
        loop {
            let page = self.delegate().list_outbox_page(request.clone())?;
            if self.all_outboxes {
                return Ok(page);
            }
            if let Some(index) = page
                .items
                .iter()
                .position(|item| item.record.key == self.key)
            {
                let cursor = page.items[index].cursor;
                let has_later_items = index + 1 < page.items.len();
                let more = has_later_items || page.more;
                return Ok(OutboxPage::new(
                    vec![
                        page.items
                            .into_iter()
                            .nth(index)
                            .expect("selected page item"),
                    ],
                    more.then_some(cursor),
                    page.horizon,
                    more,
                ));
            }
            if !page.more {
                return Ok(OutboxPage::new(Vec::new(), None, page.horizon, false));
            }
            let Some(next) = page.next else {
                return Err(Error::Conflict(
                    "scoped test page omitted its continuation".into(),
                ));
            };
            request = request.with_after(next);
        }
    }

    fn complete_outbox_effect(&self, request: OutboxEffectCompletion) -> Result<()> {
        self.delegate().complete_outbox_effect(request)
    }

    fn create_replacement(&self, effect: OutboxEffectKey) -> Result<ReplacementOutcome> {
        self.delegate().create_replacement(effect)
    }

    fn put_finalized_state(&self, request: FinalizedStateRequest) -> Result<()> {
        self.delegate().put_finalized_state(request)
    }
}

fn initial_state(kind: &str) -> StateBlob {
    StateBlob::new(kind, STATE_VERSION, serde_json::json!({ "count": 0 }))
}

fn new_study() -> (Arc<MemStorage>, StudyId) {
    let storage = Arc::new(MemStorage::new());
    let study = storage
        .create_study(StudyConfig::new("finalization-overlap"))
        .expect("create study");
    (storage, study)
}

fn add_outboxes(storage: &Arc<MemStorage>, study: StudyId, count: usize) -> Vec<OutboxKey> {
    let lifecycle = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability");
    (0..count)
        .map(|index| {
            let reservation = match lifecycle
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
                .expect("reserve trial")
            {
                ReservationOutcome::Created(reservation) => reservation,
                ReservationOutcome::Exhausted => panic!("unbounded study exhausted"),
            };
            let token = lifecycle
                .claim(ClaimRequest::new(
                    ClaimTarget::Reservation(reservation),
                    WorkerId::new((index + 1) as u64),
                    1,
                ))
                .expect("claim trial");
            lifecycle
                .terminal_with_intent(
                    TerminalRequest::new(
                        token,
                        TerminalOutcome::Complete(vec![f64::from(
                            u32::try_from(index).expect("fixture index fits u32"),
                        )]),
                    ),
                    FinalizationIntent::new()
                        .with_sampler_state(initial_state(SAMPLER_KIND))
                        .with_scheduler_state(initial_state(SCHEDULER_KIND)),
                )
                .expect("commit terminal outbox")
        })
        .collect()
}

fn add_state_free_outbox(storage: &Arc<MemStorage>, study: StudyId) -> OutboxKey {
    let lifecycle = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .expect("reserve trial")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded study exhausted"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(501),
            1,
        ))
        .expect("claim trial");
    lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.0])),
            FinalizationIntent::new(),
        )
        .expect("commit terminal outbox")
}

fn add_oversized_outbox(storage: &Arc<MemStorage>, study: StudyId) -> OutboxKey {
    let lifecycle = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .expect("reserve oversized outbox trial")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded study exhausted"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(503),
            1,
        ))
        .expect("claim oversized outbox trial");
    let oversized_state = StateBlob::new(
        SAMPLER_KIND,
        STATE_VERSION,
        serde_json::json!({
            "count": 0,
            "padding": "x".repeat(DEFAULT_OUTBOX_PAGE_MAX_BYTES + 1),
        }),
    );
    lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.0])),
            FinalizationIntent::new().with_sampler_state(oversized_state),
        )
        .expect("commit oversized outbox");
    OutboxKey::from_token(token)
}

fn add_done_effect_outbox(storage: &Arc<MemStorage>, study: StudyId) -> OutboxKey {
    let lifecycle = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .expect("reserve effect trial")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded study exhausted"),
    };
    let source = reservation.trial_id();
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(777),
            1,
        ))
        .expect("claim effect trial");
    let spec = ReplacementSpec::new(TrialTemplate::default(), 1, Some(source));
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.0])),
            FinalizationIntent::new()
                .with_effect(OutboxEffectIntent::new_with_replacement(7, spec.clone())),
        )
        .expect("commit effect outbox");
    let effect = OutboxEffectIntent::new_with_replacement(7, spec).key(key);
    lifecycle
        .create_replacement(effect)
        .expect("create completed replacement effect");
    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
        OutboxPhase::Effects,
    ] {
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, phase))
            .expect("advance effect outbox");
    }
    key
}

fn spawn_recoverer(
    storage: &Arc<MemStorage>,
    study: StudyId,
    key: OutboxKey,
    probe: &Arc<Probe>,
    worker: u64,
) -> (
    thread::JoinHandle<()>,
    std::sync::mpsc::Receiver<Result<Study>>,
) {
    let scoped = Arc::new(ScopedStorage::new(
        Arc::clone(storage),
        key,
        Arc::clone(probe),
    ));
    let sampler = Arc::new(ProbeSampler::new(Arc::clone(probe), None));
    let scheduler = Arc::new(ProbeScheduler::new(Arc::clone(probe), None));
    let (completed, result) = std::sync::mpsc::sync_channel(1);
    let handle = thread::spawn(move || {
        let result = Study::builder()
            .storage(scoped)
            .sampler(sampler)
            .scheduler(scheduler)
            .worker(WorkerId::new(worker))
            .load(study);
        let _ = completed.send(result);
    });
    (handle, result)
}

fn load_recoverers_with_live_owner(
    storage: &Arc<MemStorage>,
    study: StudyId,
    keys: &[OutboxKey],
    probe: &Arc<Probe>,
) -> Vec<Result<Study>> {
    assert_eq!(keys.len(), 2, "the overlap probe needs two recoverers");
    let hold = probe
        .callback_hold
        .as_ref()
        .expect("live-owner overlap probe has a callback hold");
    let (owner, owner_result) = spawn_recoverer(storage, study, keys[0], probe, 100);
    if hold.wait_for_entry().is_err() {
        hold.release();
        let _ = owner.join();
        panic!("the recovery owner never entered its sampler callback");
    }

    let (competitor, competitor_result) = spawn_recoverer(storage, study, keys[1], probe, 101);
    let competitor_while_held = competitor_result.recv_timeout(ACTIVE_RECOVERY_TIMEOUT);
    let competitor_returned_while_held = competitor_while_held.is_ok();

    // The owner remains inside user callback code until after the contender
    // has rejected reclaiming the currently held durable claim.
    hold.release();
    let owner_result = owner_result
        .recv_timeout(CALLBACK_HOLD_TIMEOUT)
        .expect("recovery owner result");
    let competitor_result = match competitor_while_held {
        Ok(result) => result,
        Err(_) => competitor_result
            .recv_timeout(CALLBACK_HOLD_TIMEOUT)
            .expect("competitor result after releasing owner"),
    };
    owner.join().expect("recovery owner thread");
    competitor.join().expect("competing recoverer thread");
    assert!(
        competitor_returned_while_held,
        "active owner did not return contention before release"
    );
    vec![owner_result, competitor_result]
}

/// Checks the owner-then-contender results of
/// [`load_recoverers_with_live_owner`]. With `system` the owner's renewal
/// during the recovery grace proves it live, so the contending load opens and
/// leaves the drain to it; without `system` a claim held at the first
/// observation stays immediate backpressure.
fn assert_contender_result(results: &[Result<Study>]) {
    assert!(
        results[0].is_ok(),
        "the first recoverer owns the study finalization claim: {:?}",
        results[0].as_ref().err()
    );
    let contender = &results[1];
    #[cfg(feature = "system")]
    assert!(
        contender.is_ok(),
        "a live claim owner must not fail the contending load: {:?}",
        contender.as_ref().err()
    );
    #[cfg(not(feature = "system"))]
    assert!(
        matches!(
            contender,
            Err(Error::Backpressure(message)) if message.contains(HELD_RECOVERY_BACKPRESSURE_REASON)
        ),
        "the contending recoverer gets typed backpressure: {:?}",
        contender.as_ref().err()
    );
}

fn load_one_recoverer(
    storage: &Arc<MemStorage>,
    study: StudyId,
    key: OutboxKey,
    probe: &Arc<Probe>,
    worker: u64,
) -> Result<Study> {
    let scoped = Arc::new(ScopedStorage::new(
        Arc::clone(storage),
        key,
        Arc::clone(probe),
    ));
    let sampler = Arc::new(ProbeSampler::new(Arc::clone(probe), None));
    let scheduler = Arc::new(ProbeScheduler::new(Arc::clone(probe), None));
    Study::builder()
        .storage(scoped)
        .sampler(sampler)
        .scheduler(scheduler)
        .worker(WorkerId::new(worker))
        .load(study)
}

fn state_count(storage: &MemStorage, scope: Scope, kind: &str) -> u64 {
    let blob = storage
        .get_state(scope)
        .expect("read persisted seam state")
        .expect("persisted seam state");
    assert!(blob.is(kind, STATE_VERSION), "unexpected persisted state");
    blob.data["count"].as_u64().expect("state count")
}

fn assert_serialized_order(probe: &Probe, keys: &[OutboxKey]) {
    assert!(
        !probe.timed_out(),
        "a bounded synchronization gate timed out"
    );
    let events = probe.events();
    let sampler_trials: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::SamplerCallback(trial) => Some(*trial),
            _ => None,
        })
        .collect();
    let scheduler_trials: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::SchedulerCallback(trial) => Some(*trial),
            _ => None,
        })
        .collect();
    let expected_trials: BTreeSet<_> = keys.iter().map(|key| key.trial_id()).collect();
    assert_eq!(
        sampler_trials.len(),
        expected_trials.len(),
        "sampler callback count"
    );
    assert_eq!(
        scheduler_trials.len(),
        expected_trials.len(),
        "scheduler callback count"
    );
    let sampler_unique: BTreeSet<_> = sampler_trials.iter().copied().collect();
    let scheduler_unique: BTreeSet<_> = scheduler_trials.iter().copied().collect();
    assert_eq!(
        sampler_unique, expected_trials,
        "sampler callback trial set"
    );
    assert_eq!(
        scheduler_unique, expected_trials,
        "scheduler callback trial set"
    );

    let initial = events
        .iter()
        .position(|event| {
            matches!(
                event,
                Event::Advance {
                    phase: OutboxPhase::Initial,
                    ..
                }
            )
        })
        .expect("Initial phase advance");
    assert_eq!(
        events[..initial]
            .iter()
            .filter(|event| matches!(event, Event::SamplerCallback(_)))
            .count(),
        1,
        "one sampler callback precedes Initial phase advance"
    );

    let sampler_phase = events
        .iter()
        .position(|event| {
            matches!(
                event,
                Event::Advance {
                    phase: OutboxPhase::Sampler,
                    ..
                }
            )
        })
        .expect("Sampler phase advance");
    assert_eq!(
        events[..sampler_phase]
            .iter()
            .filter(|event| matches!(event, Event::SchedulerCallback(_)))
            .count(),
        1,
        "one scheduler callback precedes Sampler phase advance"
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::SamplerState))
            .count(),
        expected_trials.len(),
        "sampler state snapshots are serialized"
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::SchedulerState))
            .count(),
        expected_trials.len(),
        "scheduler state snapshots are serialized"
    );
}

fn assert_done(storage: &MemStorage, expected: usize) {
    let records = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability")
        .list_outbox()
        .expect("list finalization outboxes");
    assert_eq!(records.len(), expected, "outbox count");
    assert!(
        records
            .iter()
            .all(|record| record.phase == OutboxPhase::Done),
        "all recovered outboxes reach Done"
    );
}

/// Runs a live recovery owner and a contender, both on the first outbox when
/// `same_key`, then retries the contender's outbox once the owner released
/// its study-wide claim.
fn contend_then_retry(
    outboxes: usize,
    same_key: bool,
) -> (Arc<MemStorage>, StudyId, Vec<OutboxKey>, Arc<Probe>) {
    let (storage, study) = new_study();
    let keys = add_outboxes(&storage, study, outboxes);
    let probe = Arc::new(Probe::new_with_callback_hold(
        false,
        false,
        CallbackHold::new(),
    ));
    let contended = if same_key { keys[0] } else { keys[1] };

    let results = load_recoverers_with_live_owner(&storage, study, &[keys[0], contended], &probe);
    assert_contender_result(&results);
    drop(results);

    // The contending outbox remains durable and is recovered after the first
    // owner releases its study-wide claim.
    load_one_recoverer(&storage, study, contended, &probe, 300)
        .expect("retry the contended outbox after release");
    assert_serialized_order(&probe, &keys);
    assert_done(&storage, outboxes);
    (storage, study, keys, probe)
}

fn assert_seam_state_counts(storage: &MemStorage, study: StudyId, expected: u64) {
    assert_eq!(
        state_count(storage, Scope::Sampler(study), SAMPLER_KIND),
        expected,
        "one serialized sampler state snapshot per outbox"
    );
    assert_eq!(
        state_count(storage, Scope::Scheduler(study), SCHEDULER_KIND),
        expected,
        "one serialized scheduler state snapshot per outbox"
    );
}

#[test]
fn same_study_different_outboxes_serialize_stateful_callbacks() {
    let (storage, study, _, _) = contend_then_retry(2, false);
    assert_seam_state_counts(&storage, study, 2);
}

#[test]
fn same_study_same_outbox_serializes_callbacks_and_replays_idempotently() {
    let (storage, study, keys, probe) = contend_then_retry(1, true);
    assert_seam_state_counts(&storage, study, 1);

    // Reopening after completion must not replay callbacks merely because a
    // second recoverer had previously contended for the same key.
    load_one_recoverer(&storage, study, keys[0], &probe, 301).expect("reopen the completed outbox");
    assert_serialized_order(&probe, &keys);
}

#[test]
fn recovery_pages_large_history_without_unbounded_listing() {
    let storage = Arc::new(MemStorage::new());
    let study = storage
        .create_study(StudyConfig::new("paged-recovery"))
        .expect("create paged recovery study");
    let foreign = storage
        .create_study(StudyConfig::new("paged-recovery-foreign"))
        .expect("create foreign study");
    let keys = add_outboxes(&storage, study, 513);
    let done_key = add_done_effect_outbox(&storage, study);
    let foreign_key = add_state_free_outbox(&storage, foreign);
    let spy = PageSpy::new();
    let paged_storage: Arc<dyn Storage> = Arc::new(ScopedStorage::new_with_paged(
        Arc::clone(&storage),
        Arc::clone(&spy),
    ));
    let probe = Arc::new(Probe::new(false, false));

    Study::builder()
        .storage(paged_storage)
        .sampler(Arc::new(ProbeSampler::new(Arc::clone(&probe), None)))
        .scheduler(Arc::new(ProbeScheduler::new(Arc::clone(&probe), None)))
        .worker(WorkerId::new(778))
        .load(study)
        .expect("recover paged history");

    assert_eq!(
        spy.unbounded_lists.load(Ordering::SeqCst),
        0,
        "page-capable recovery never requests the unbounded listing"
    );
    assert!(
        spy.pages.load(Ordering::SeqCst) >= 2,
        "more than one bounded page is required for 514 target outboxes"
    );
    let lifecycle = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability");
    let target_records: Vec<_> = lifecycle
        .list_outbox()
        .expect("list target records")
        .into_iter()
        .filter(|record| {
            storage
                .get_trial(record.key.trial_id())
                .expect("read target record trial")
                .study
                == study
        })
        .collect();
    assert_eq!(target_records.len(), keys.len() + 1);
    assert!(
        target_records
            .iter()
            .all(|record| record.phase == OutboxPhase::Done),
        "every target outbox reaches Done"
    );
    let done = target_records
        .iter()
        .find(|record| record.key == done_key)
        .expect("retain done effect record");
    assert_eq!(done.phase, OutboxPhase::Done);
    assert_eq!(done.completed_effects.len(), 1);
    assert_eq!(
        lifecycle
            .get_outbox(foreign_key)
            .expect("read foreign outbox")
            .expect("foreign outbox remains durable")
            .phase,
        OutboxPhase::Initial,
        "foreign-study history is excluded from target recovery"
    );
}

#[test]
fn unsupported_recovery_paging_fails_closed_without_full_listing() {
    let storage = Arc::new(MemStorage::new());
    let study = storage
        .create_study(StudyConfig::new("unsupported-paged-recovery"))
        .expect("create unsupported-paging study");
    let key = add_state_free_outbox(&storage, study);
    let spy = PageSpy::new();
    let scoped: Arc<dyn Storage> = Arc::new(ScopedStorage::new_with_page_failure(
        Arc::clone(&storage),
        Arc::clone(&spy),
        PageFailure::Unsupported,
    ));
    let probe = Arc::new(Probe::new(false, false));

    let result = Study::builder()
        .storage(scoped)
        .sampler(Arc::new(ProbeSampler::new(Arc::clone(&probe), None)))
        .scheduler(Arc::new(ProbeScheduler::new(Arc::clone(&probe), None)))
        .worker(WorkerId::new(504))
        .load(study);

    assert!(
        matches!(result, Err(Error::Unsupported(_))),
        "recovery must preserve the bounded-page capability error: {result:?}"
    );
    assert_eq!(spy.pages.load(Ordering::SeqCst), 1);
    assert_eq!(
        spy.unbounded_lists.load(Ordering::SeqCst),
        0,
        "unsupported bounded recovery must not fall back to list_outbox"
    );
    assert!(
        probe.events().iter().all(|event| !matches!(
            event,
            Event::SamplerCallback(_) | Event::SchedulerCallback(_)
        )),
        "unsupported paging invokes no terminal callbacks"
    );
    assert_eq!(
        storage
            .trial_lifecycle()
            .expect("memory lifecycle capability")
            .get_outbox(key)
            .expect("read unsupported outbox")
            .expect("unsupported outbox remains durable")
            .phase,
        OutboxPhase::Initial,
        "unsupported recovery leaves the outbox unchanged"
    );
}

#[test]
fn oversized_recovery_record_fails_closed_without_full_listing() {
    let storage = Arc::new(MemStorage::new());
    let study = storage
        .create_study(StudyConfig::new("oversized-paged-recovery"))
        .expect("create oversized-paging study");
    let key = add_oversized_outbox(&storage, study);
    let spy = PageSpy::new();
    let scoped: Arc<dyn Storage> = Arc::new(ScopedStorage::new_with_paged(
        Arc::clone(&storage),
        Arc::clone(&spy),
    ));
    let probe = Arc::new(Probe::new(false, false));

    let result = Study::builder()
        .storage(scoped)
        .sampler(Arc::new(ProbeSampler::new(Arc::clone(&probe), None)))
        .scheduler(Arc::new(ProbeScheduler::new(Arc::clone(&probe), None)))
        .worker(WorkerId::new(505))
        .load(study);

    assert!(
        matches!(result, Err(Error::ResourceLimit { .. })),
        "recovery must preserve the oversized-record limit: {result:?}"
    );
    assert_eq!(spy.pages.load(Ordering::SeqCst), 1);
    assert_eq!(
        spy.unbounded_lists.load(Ordering::SeqCst),
        0,
        "an oversized bounded page must not fall back to list_outbox"
    );
    assert!(
        probe.events().iter().all(|event| !matches!(
            event,
            Event::SamplerCallback(_) | Event::SchedulerCallback(_)
        )),
        "an oversized page invokes no terminal callbacks"
    );
    assert_eq!(
        storage
            .trial_lifecycle()
            .expect("memory lifecycle capability")
            .get_outbox(key)
            .expect("read oversized outbox")
            .expect("oversized outbox remains durable")
            .phase,
        OutboxPhase::Initial,
        "oversized recovery leaves the outbox unchanged"
    );
}

#[test]
fn later_page_resource_limit_preserves_prior_progress_and_stops_before_failed_page() {
    let storage = Arc::new(MemStorage::new());
    let study = storage
        .create_study(StudyConfig::new("later-page-resource-limit"))
        .expect("create later-page recovery study");
    let keys = add_outboxes(&storage, study, 513);
    let spy = PageSpy::new();
    let scoped: Arc<dyn Storage> = Arc::new(ScopedStorage::new_with_page_failure(
        Arc::clone(&storage),
        Arc::clone(&spy),
        PageFailure::ResourceLimitAtCall(2),
    ));
    let probe = Arc::new(Probe::new(false, false));

    let result = Study::builder()
        .storage(scoped)
        .sampler(Arc::new(ProbeSampler::new(Arc::clone(&probe), None)))
        .scheduler(Arc::new(ProbeScheduler::new(Arc::clone(&probe), None)))
        .worker(WorkerId::new(506))
        .load(study);

    assert!(
        matches!(
            result,
            Err(Error::ResourceLimit { ref resource, limit: 1 })
                if resource == "injected later outbox page"
        ),
        "recovery propagates the later page error unchanged: {result:?}"
    );
    assert_eq!(spy.pages.load(Ordering::SeqCst), 2);
    assert_eq!(
        spy.unbounded_lists.load(Ordering::SeqCst),
        0,
        "a later page failure never requests the unbounded listing"
    );

    let lifecycle = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability");
    for key in &keys[..512] {
        assert_eq!(
            lifecycle
                .get_outbox(*key)
                .expect("read completed prior-page outbox")
                .expect("prior-page outbox remains durable")
                .phase,
            OutboxPhase::Done,
            "recovery keeps completed progress from earlier pages"
        );
    }
    assert_eq!(
        lifecycle
            .get_outbox(keys[512])
            .expect("read failed-page outbox")
            .expect("failed-page outbox remains durable")
            .phase,
        OutboxPhase::Initial,
        "recovery does not process records from the failed page"
    );
    let events = probe.events();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::SamplerCallback(_)))
            .count(),
        512,
        "callbacks run only for the successfully fetched page"
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::SchedulerCallback(_)))
            .count(),
        512,
        "scheduler callbacks run only for the successfully fetched page"
    );
}

#[test]
fn callback_triggered_reentry_gets_typed_backpressure() {
    let (storage, study) = new_study();
    let probe = Arc::new(Probe::new(false, false));
    let reentry = Arc::new(Reentry::new());
    let owner_storage: Arc<dyn Storage> = Arc::<MemStorage>::clone(&storage);

    let owner = Arc::new(
        Study::builder()
            .storage(owner_storage)
            .sampler(Arc::new(ProbeSampler::new(
                Arc::clone(&probe),
                Some(Arc::clone(&reentry)),
            )))
            .scheduler(Arc::new(ProbeScheduler::new(
                Arc::clone(&probe),
                Some(Arc::clone(&reentry)),
            )))
            .worker(WorkerId::new(200))
            .load(study)
            .expect("load owner before outbox exists"),
    );
    reentry.owner.set(Arc::clone(&owner)).unwrap();

    let ctx = owner
        .ask()
        .expect("ask reentry trial")
        .expect("reentry trial available");
    owner
        .tell(ctx, Outcome::from(0.0))
        .expect("terminal callback survives typed reentry rejection");

    assert!(
        reentry.attempted.load(Ordering::SeqCst),
        "callback attempted reentrant recovery"
    );
    assert!(
        reentry
            .error
            .lock()
            .expect("reentry result lock")
            .as_deref()
            .is_some_and(|message| message.contains("finalization is already active")),
        "reentrant recovery gets typed backpressure"
    );
    let events = probe.events();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::SamplerCallback(_)))
            .count(),
        1,
        "reentry does not duplicate the sampler callback"
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::SchedulerCallback(_)))
            .count(),
        1,
        "reentry does not duplicate the scheduler callback"
    );
    assert_done(&storage, 1);
    assert_eq!(
        state_count(&storage, Scope::Sampler(study), SAMPLER_KIND),
        1,
        "reentrant recovery leaves one durable sampler snapshot"
    );
    assert_eq!(
        state_count(&storage, Scope::Scheduler(study), SCHEDULER_KIND),
        1,
        "reentrant recovery leaves one durable scheduler snapshot"
    );
}

#[test]
fn callback_cross_thread_join_gets_typed_backpressure_without_deadlock() {
    let join = Arc::new(CrossThreadJoin::new());
    let storage = Arc::new(MemStorage::new());
    let storage_trait: Arc<dyn Storage> = Arc::clone(&storage) as Arc<dyn Storage>;
    let owner = Arc::new(
        Study::builder()
            .storage(storage_trait)
            .sampler(Arc::new(ProbeSampler::new(
                Arc::new(Probe::new(false, false)),
                None,
            )))
            .scheduler(Arc::new(CrossThreadJoinScheduler {
                join: Arc::clone(&join),
            }))
            .worker(WorkerId::new(600))
            .create(StudyConfig::new("cross-thread-join"))
            .expect("create callback-join study"),
    );
    join.owner.set(Arc::clone(&owner)).unwrap();

    let ctx = owner
        .ask()
        .expect("ask callback-join trial")
        .expect("callback-join trial available");
    let result = owner.tell(ctx, Outcome::from(0.0));

    // A timed-out probe must release the finalizer before the test joins its
    // child, so even a regressed waiting implementation cannot strand a test
    // thread. The assertion below remains red for that implementation.
    let child = join.child.lock().expect("child handle lock").take();
    if let Some(child) = child {
        let _ = child.join().expect("callback child cleanup");
    }
    if join.timed_out.load(Ordering::SeqCst) {
        let _ = owner.recover_finalizations();
    }
    assert!(
        !join.timed_out.load(Ordering::SeqCst),
        "callback child waited for the finalizer that was joining it"
    );
    result.expect("callback-join finalization");
}

/// A live trial's seam call waits out another thread's slow
/// terminal callback, however long it runs, instead of failing its trial with
/// backpressure once the old 1 s bound passed.
#[test]
fn a_pre_admitted_context_waits_out_a_slow_callback() {
    let (trigger_tx, trigger_rx) = std::sync::mpsc::sync_channel(1);
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
    let slow = Arc::new(SlowCallback {
        trigger: trigger_tx,
        attempted: AtomicBool::new(false),
        finished: AtomicBool::new(false),
    });
    let storage = Arc::new(MemStorage::new());
    let storage_trait: Arc<dyn Storage> = Arc::clone(&storage) as Arc<dyn Storage>;
    let owner = Arc::new(
        Study::builder()
            .storage(storage_trait)
            .sampler(Arc::new(ProbeSampler::new(
                Arc::new(Probe::new(false, false)),
                None,
            )))
            .scheduler(Arc::new(SlowCallbackScheduler {
                slow: Arc::clone(&slow),
            }))
            .worker(WorkerId::new(601))
            .parallelism(2)
            .create(StudyConfig::new("slow-callback"))
            .expect("create slow-callback study"),
    );

    let child_owner = Arc::clone(&owner);
    let child_slow = Arc::clone(&slow);
    let child = thread::spawn(move || {
        let mut ctx = child_owner
            .ask()
            .expect("ask pre-admitted trial")
            .expect("pre-admitted trial available");
        ready_tx.send(()).expect("signal pre-admitted context");
        trigger_rx.recv().expect("wait for the callback");
        let dist = Distribution::try_new_with_float(0.0, 1.0).expect("unit interval");
        let suggested = ctx.suggest("x", &dist).map(|_| ());
        let after_callback = child_slow.finished.load(Ordering::SeqCst);
        let reported = ctx.report(0, &[0.0]);
        let told = child_owner.tell(ctx, Outcome::from(0.0));
        (suggested, reported, after_callback, told)
    });

    ready_rx
        .recv_timeout(GATE_TIMEOUT)
        .expect("pre-admitted context was created");
    let ctx = owner
        .ask()
        .expect("ask callback owner trial")
        .expect("callback owner trial available");
    owner
        .tell(ctx, Outcome::from(1.0))
        .expect("the slow callback's trial finalizes");
    let (suggested, reported, after_callback, told) =
        child.join().expect("pre-admitted worker thread");

    suggested.expect("the suggestion waits out the slow callback");
    assert!(
        after_callback,
        "the suggestion returned before the callback that held the seam finished"
    );
    reported.expect("the report reaches the scheduler");
    told.expect("the pre-admitted trial finalizes");
    let completed = owner
        .view()
        .expect("read completed trials")
        .completed()
        .count();
    assert_eq!(completed, 2, "both trials complete");
}

fn run_current_finalizer_reentry_probe() {
    let storage = Arc::new(MemStorage::new());
    let storage_trait: Arc<dyn Storage> = Arc::clone(&storage) as Arc<dyn Storage>;
    let pre_admitted: Arc<Mutex<Option<TrialCtx<'static>>>> = Arc::new(Mutex::new(None));
    let reported = Arc::new(AtomicBool::new(false));
    let observer_context = Arc::clone(&pre_admitted);
    let observer_reported = Arc::clone(&reported);
    let owner: &'static Study = Box::leak(Box::new(
        Study::builder()
            .storage(storage_trait)
            .sampler(Arc::new(ProbeSampler::new(
                Arc::new(Probe::new(false, false)),
                None,
            )))
            .scheduler(Arc::new(ProbeScheduler::new(
                Arc::new(Probe::new(false, false)),
                None,
            )))
            .observer(Arc::new(move |event: &StudyEvent| {
                if !matches!(
                    event,
                    StudyEvent::TrialStateChanged {
                        to: TrialState::Complete,
                        ..
                    }
                ) {
                    return;
                }
                let Some(mut ctx) = observer_context.lock().expect("context lock").take() else {
                    return;
                };
                ctx.report(0, &[0.0]).expect("same-thread observer report");
                observer_reported.store(true, Ordering::SeqCst);
                *observer_context.lock().expect("context lock") = Some(ctx);
            }))
            .worker(WorkerId::new(602))
            .create(StudyConfig::new("current-finalizer-reentry"))
            .expect("create current-finalizer study"),
    ));

    let context = owner
        .ask()
        .expect("ask pre-admitted observer context")
        .expect("pre-admitted observer trial available");
    *pre_admitted.lock().expect("context lock") = Some(context);
    let context = owner
        .ask()
        .expect("ask finalizer context")
        .expect("finalizer trial available");
    owner
        .tell(context, Outcome::from(1.0))
        .expect("finalizer context terminalizes");
    assert!(
        reported.load(Ordering::SeqCst),
        "observer reached its pre-admitted context"
    );
    let context = pre_admitted
        .lock()
        .expect("context lock")
        .take()
        .expect("retain pre-admitted context");
    owner
        .tell(context, Outcome::from(0.0))
        .expect("pre-admitted observer context terminalizes");
}

/// What the observer's child thread saw: its report's result, and whether
/// the observer had already returned when the report did.
type ChildReport = (std::result::Result<(), String>, bool);

/// an observer hands a live context to another thread and returns
/// without waiting on it. That thread's report waits the observer out,
/// however long it takes; before, it gave up on the seam after 1 s.
#[test]
fn observer_cross_thread_reentry_waits_for_the_observer() {
    let storage = Arc::new(MemStorage::new());
    let storage_trait: Arc<dyn Storage> = Arc::clone(&storage) as Arc<dyn Storage>;
    let pre_admitted: Arc<Mutex<Option<TrialCtx<'static>>>> = Arc::new(Mutex::new(None));
    let child_slot: Arc<Mutex<Option<thread::JoinHandle<ChildReport>>>> =
        Arc::new(Mutex::new(None));
    let finished = Arc::new(AtomicBool::new(false));
    let observer_context = Arc::clone(&pre_admitted);
    let observer_child = Arc::clone(&child_slot);
    let observer_finished = Arc::clone(&finished);
    let owner: &'static Study = Box::leak(Box::new(
        Study::builder()
            .storage(storage_trait)
            .sampler(Arc::new(ProbeSampler::new(
                Arc::new(Probe::new(false, false)),
                None,
            )))
            .scheduler(Arc::new(ProbeScheduler::new(
                Arc::new(Probe::new(false, false)),
                None,
            )))
            .observer(Arc::new(move |event: &StudyEvent| {
                if !matches!(
                    event,
                    StudyEvent::TrialStateChanged {
                        to: TrialState::Complete,
                        ..
                    }
                ) {
                    return;
                }
                let Some(mut ctx) = observer_context.lock().expect("context lock").take() else {
                    return;
                };
                let returned = Arc::clone(&observer_finished);
                let child = thread::spawn(move || {
                    let outcome = ctx.report(0, &[0.0]).map_err(|error| error.to_string());
                    (outcome, returned.load(Ordering::SeqCst))
                });
                *observer_child.lock().expect("child slot lock") = Some(child);
                thread::sleep(SLOW_CALLBACK);
                observer_finished.store(true, Ordering::SeqCst);
            }))
            .worker(WorkerId::new(603))
            .create(StudyConfig::new("observer-cross-thread-reentry"))
            .expect("create observer-cross-thread study"),
    ));

    let context = owner
        .ask()
        .expect("ask pre-admitted observer context")
        .expect("pre-admitted observer trial available");
    *pre_admitted.lock().expect("context lock") = Some(context);
    let context = owner
        .ask()
        .expect("ask observer finalizer context")
        .expect("observer finalizer trial available");
    owner
        .tell(context, Outcome::from(1.0))
        .expect("observer finalizer context terminalizes");
    let (outcome, after_observer) = child_slot
        .lock()
        .expect("child slot lock")
        .take()
        .expect("the observer spawned its child")
        .join()
        .expect("observer child thread");
    assert_eq!(outcome, Ok(()), "the child's report succeeds");
    assert!(after_observer, "the child's report waited out the observer");
}

#[test]
fn state_free_terminal_after_drain_scan_is_recovered_before_release() {
    let gate = RescanRaceGate::new();
    let inner = Arc::new(MemStorage::new());
    let storage: Arc<dyn Storage> = Arc::new(ScopedStorage::new_with_rescan(
        Arc::clone(&inner),
        Arc::clone(&gate),
    ));
    let owner: &'static Study = Box::leak(Box::new(
        Study::builder()
            .storage(storage)
            .sampler(Arc::new(RescanSampler {
                gate: Arc::clone(&gate),
            }))
            .scheduler(Arc::new(ProbeScheduler::new(
                Arc::new(Probe::new(false, false)),
                None,
            )))
            .worker(WorkerId::new(604))
            .parallelism(2)
            .create(StudyConfig::new("state-free-rescan"))
            .expect("create state-free rescan study"),
    ));

    let first = owner
        .ask()
        .expect("ask first rescan trial")
        .expect("first rescan trial available");
    let second = owner
        .ask()
        .expect("ask second rescan trial")
        .expect("second rescan trial available");
    gate.arm();

    let (first_done, first_result) = std::sync::mpsc::sync_channel(1);
    let first_owner = owner;
    let first_thread = thread::spawn(move || {
        let result = first_owner.tell(first, Outcome::from(0.0));
        let _ = first_done.send(result);
    });
    gate.wait_for_callback();

    let (second_done, second_result) = std::sync::mpsc::sync_channel(1);
    let second_owner = owner;
    let second_thread = thread::spawn(move || {
        let result = second_owner.tell(second, Outcome::from(1.0));
        let _ = second_done.send(result);
    });
    gate.wait_for_terminal();
    gate.release_callback();

    first_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("first terminal result")
        .expect("first terminal succeeds");
    second_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("second terminal result")
        .expect("state-free terminal recovers its outbox");
    first_thread.join().expect("first terminal thread");
    second_thread.join().expect("second terminal thread");

    assert_done(&inner, 2);
}

#[test]
fn normal_tell_rescans_state_free_terminal_before_release() {
    let gate = RescanRaceGate::new();
    let inner = Arc::new(MemStorage::new());
    let storage: Arc<dyn Storage> = Arc::new(ScopedStorage::new_with_rescan(
        Arc::clone(&inner),
        Arc::clone(&gate),
    ));
    let owner: &'static Study = Box::leak(Box::new(
        Study::builder()
            .storage(storage)
            .sampler(Arc::new(RescanSampler {
                gate: Arc::clone(&gate),
            }))
            .scheduler(Arc::new(ProbeScheduler::new(
                Arc::new(Probe::new(false, false)),
                None,
            )))
            .worker(WorkerId::new(605))
            .parallelism(2)
            .create(StudyConfig::new("normal-tell-rescan"))
            .expect("create normal-tell rescan study"),
    ));

    let first = owner
        .ask()
        .expect("ask first normal-tell trial")
        .expect("first normal-tell trial available");
    let second = owner
        .ask()
        .expect("ask second normal-tell trial")
        .expect("second normal-tell trial available");
    gate.arm_release_before_delegate();

    let (first_done, first_result) = std::sync::mpsc::sync_channel(1);
    let first_owner = owner;
    let first_thread = thread::spawn(move || {
        let result = first_owner.tell(first, Outcome::from(0.0));
        let _ = first_done.send(result);
    });
    gate.wait_for_callback();

    let (second_done, second_result) = std::sync::mpsc::sync_channel(1);
    let second_owner = owner;
    let second_thread = thread::spawn(move || {
        let result = second_owner.tell(second, Outcome::from(1.0));
        let _ = second_done.send(result);
    });
    gate.wait_for_terminal();
    gate.release_callback();

    second_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("second normal-tell result")
        .expect("state-free terminal succeeds after handoff");
    first_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("first normal-tell result")
        .expect("normal terminal drains the requested rescan");
    first_thread.join().expect("first normal-tell thread");
    second_thread.join().expect("second normal-tell thread");

    assert_done(&inner, 2);
}

#[test]
fn finalize_owned_rescans_state_free_terminal_before_release() {
    let gate = RescanRaceGate::new();
    let inner = Arc::new(MemStorage::new());
    let storage: Arc<dyn Storage> = Arc::new(ScopedStorage::new_with_rescan(
        Arc::clone(&inner),
        Arc::clone(&gate),
    ));
    let owner: &'static Study = Box::leak(Box::new(
        Study::builder()
            .storage(storage)
            .sampler(Arc::new(RescanSampler {
                gate: Arc::clone(&gate),
            }))
            .scheduler(Arc::new(ProbeScheduler::new(
                Arc::new(Probe::new(false, false)),
                None,
            )))
            .worker(WorkerId::new(606))
            .parallelism(2)
            .create(StudyConfig::new("owned-finalize-rescan"))
            .expect("create owned-finalize rescan study"),
    ));

    let first = owner
        .ask()
        .expect("ask first owned-finalize trial")
        .expect("first owned-finalize trial available");
    let token = first.handoff_token().expect("read handoff token");
    drop(first);
    let second = owner
        .ask()
        .expect("ask second owned-finalize trial")
        .expect("second owned-finalize trial available");
    gate.arm_release_before_delegate();

    let (first_done, first_result) = std::sync::mpsc::sync_channel(1);
    let first_owner = owner;
    let first_thread = thread::spawn(move || {
        let result = first_owner.finalize_owned(token, TerminalOutcome::Complete(vec![0.0]));
        let _ = first_done.send(result);
    });
    gate.wait_for_callback();

    let (second_done, second_result) = std::sync::mpsc::sync_channel(1);
    let second_owner = owner;
    let second_thread = thread::spawn(move || {
        let result = second_owner.tell(second, Outcome::from(1.0));
        let _ = second_done.send(result);
    });
    gate.wait_for_terminal();
    gate.release_callback();

    second_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("second owned-finalize result")
        .expect("state-free terminal succeeds after handoff");
    first_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("first owned-finalize result")
        .expect("owned finalizer drains the requested rescan");
    first_thread.join().expect("first owned-finalize thread");
    second_thread.join().expect("second owned-finalize thread");

    assert_done(&inner, 2);
}

#[test]
fn tell_paused_rescans_state_free_terminal_before_release() {
    let gate = RescanRaceGate::new();
    let inner = Arc::new(MemStorage::new());
    let storage: Arc<dyn Storage> = Arc::new(ScopedStorage::new_with_rescan(
        Arc::clone(&inner),
        Arc::clone(&gate),
    ));
    let owner: &'static Study = Box::leak(Box::new(
        Study::builder()
            .storage(storage)
            .sampler(Arc::new(RescanSampler {
                gate: Arc::clone(&gate),
            }))
            .scheduler(Arc::new(ProbeScheduler::new(
                Arc::new(Probe::new(false, false)),
                None,
            )))
            .worker(WorkerId::new(607))
            .parallelism(2)
            .create(StudyConfig::new("paused-rescan"))
            .expect("create paused rescan study"),
    ));

    let first = owner
        .ask()
        .expect("ask first paused trial")
        .expect("first paused trial available");
    let first_id = first.meta().id;
    let second = owner
        .ask()
        .expect("ask second paused trial")
        .expect("second paused trial available");
    gate.arm_pause_state();

    let (first_done, first_result) = std::sync::mpsc::sync_channel(1);
    let first_owner = owner;
    let first_thread = thread::spawn(move || {
        let result = first_owner.tell_paused(first);
        let _ = first_done.send(result);
    });
    gate.wait_for_pause_state();

    let (second_done, second_result) = std::sync::mpsc::sync_channel(1);
    let second_owner = owner;
    let second_thread = thread::spawn(move || {
        let result = second_owner.tell(second, Outcome::from(1.0));
        let _ = second_done.send(result);
    });
    second_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("state-free terminal result")
        .expect("state-free terminal commits while pause owns admission");
    gate.release_pause_state();
    gate.wait_for_callback();
    gate.release_callback();

    first_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("first paused result")
        .expect("pause drains the requested rescan");
    first_thread.join().expect("first paused thread");
    second_thread.join().expect("second terminal thread");

    assert_done(&inner, 1);
    assert_eq!(
        inner.get_trial(first_id).expect("read paused trial").state,
        TrialState::Paused,
        "pause remains non-terminal while the concurrent terminal is recovered"
    );
}

#[test]
fn state_free_invalid_fork_falls_back_to_failed_retry() {
    let gate = RescanRaceGate::new();
    let storage = Arc::new(MemStorage::new());
    let owner: &'static Study = Box::leak(Box::new(
        Study::builder()
            .storage(Arc::clone(&storage) as Arc<dyn Storage>)
            .sampler(Arc::new(RescanSampler {
                gate: Arc::clone(&gate),
            }))
            .scheduler(Arc::new(InvalidForkOnSecondReport {
                reports: AtomicUsize::new(0),
            }))
            .budget(Budget::new_with_trials(3))
            .retry_policy(RetryPolicy::new_with_max_retries(1))
            .parallelism(2)
            .worker(WorkerId::new(608))
            .create(StudyConfig::new("state-free-invalid-fork"))
            .expect("create state-free invalid-fork study"),
    ));

    let mut first = owner
        .ask()
        .expect("ask first invalid-fork trial")
        .expect("first invalid-fork trial available");
    let mut second = owner
        .ask()
        .expect("ask second invalid-fork trial")
        .expect("second invalid-fork trial available");
    let second_id = second.meta().id;
    second
        .suggest_f64("x", 0.0..=1.0, Scale::Linear)
        .expect("second trial records a retryable parameter");
    first
        .report(0, &[0.0])
        .expect("first report stays on the trial");
    second
        .report(0, &[0.0])
        .expect("second report buffers the invalid fork");

    let (first_done, first_result) = std::sync::mpsc::sync_channel(1);
    let first_owner = owner;
    let first_thread = thread::spawn(move || {
        let result = first_owner.tell(first, Outcome::from(0.0));
        let _ = first_done.send(result);
    });
    gate.wait_for_callback();

    let (second_done, second_result) = std::sync::mpsc::sync_channel(1);
    let second_owner = owner;
    let second_thread = thread::spawn(move || {
        let result = second_owner.tell_failed(second, "objective failed");
        let _ = second_done.send(result);
    });
    let second_error = second_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("state-free invalid-fork result")
        .expect_err("the original invalid fork error remains visible");
    assert!(second_error.to_string().contains("not a scalar"));

    gate.release_callback();
    first_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("first finalizer result")
        .expect("first finalizer drains the rescan");
    first_thread.join().expect("first finalizer thread");
    second_thread
        .join()
        .expect("state-free invalid-fork thread");

    let view = owner.view().expect("read final state");
    assert_eq!(
        view.running().count(),
        0,
        "invalid fork cannot strand Running"
    );
    let failed = view
        .all()
        .find(|trial| trial.id == second_id)
        .expect("read failed source");
    assert_eq!(failed.state, TrialState::Failed);
    assert!(
        failed
            .error
            .as_deref()
            .is_some_and(|message| message.contains("not a scalar"))
    );
    assert!(
        !failed.params.is_empty(),
        "failed source keeps its configuration"
    );
    let retry = view
        .all()
        .find(|trial| trial.state == TrialState::Waiting)
        .expect("failed source retains its retry intent");
    assert_eq!(owner.retry_record(retry.id).unwrap().unwrap().attempt, 1);
    assert_eq!(retry.params, failed.params);
    assert_eq!(retry.params.get("x"), Some(&ParamValue::F64(0.0)));
    assert_done(&storage, 2);
}

#[test]
fn state_free_terminal_validation_falls_back_to_failed_retry() {
    let gate = RescanRaceGate::new();
    let storage = Arc::new(MemStorage::new());
    let owner: &'static Study = Box::leak(Box::new(
        Study::builder()
            .storage(Arc::clone(&storage) as Arc<dyn Storage>)
            .sampler(Arc::new(RescanSampler {
                gate: Arc::clone(&gate),
            }))
            .scheduler(Arc::new(NopScheduler::new()))
            .budget(Budget::new_with_trials(3))
            .retry_policy(RetryPolicy::new_with_max_retries(1))
            .parallelism(2)
            .worker(WorkerId::new(609))
            .create(StudyConfig::new("state-free-terminal-validation"))
            .expect("create state-free terminal-validation study"),
    ));

    let first = owner
        .ask()
        .expect("ask first terminal-validation trial")
        .expect("first terminal-validation trial available");
    let mut second = owner
        .ask()
        .expect("ask second terminal-validation trial")
        .expect("second terminal-validation trial available");
    let second_id = second.meta().id;
    second
        .suggest_f64("x", 0.0..=1.0, Scale::Linear)
        .expect("second trial records a retryable parameter");

    let (first_done, first_result) = std::sync::mpsc::sync_channel(1);
    let first_owner = owner;
    let first_thread = thread::spawn(move || {
        let result = first_owner.tell(first, Outcome::from(0.0));
        let _ = first_done.send(result);
    });
    gate.wait_for_callback();

    let (second_done, second_result) = std::sync::mpsc::sync_channel(1);
    let second_owner = owner;
    let second_thread = thread::spawn(move || {
        let result = second_owner.tell(second, Outcome::new(vec![0.0, 1.0]));
        let _ = second_done.send(result);
    });
    let second_error = second_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("state-free terminal-validation result")
        .expect_err("the original terminal validation error remains visible");
    assert!(second_error.to_string().contains("terminal complete"));

    gate.release_callback();
    first_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("first terminalizer result")
        .expect("first terminalizer drains the rescan");
    first_thread.join().expect("first terminalizer thread");
    second_thread
        .join()
        .expect("state-free terminal-validation thread");

    let view = owner.view().expect("read final terminal-validation state");
    assert_eq!(
        view.running().count(),
        0,
        "terminal validation cannot strand Running"
    );
    let failed = view
        .all()
        .find(|trial| trial.id == second_id)
        .expect("read failed terminal-validation source");
    assert_eq!(failed.state, TrialState::Failed);
    assert!(
        failed
            .error
            .as_deref()
            .is_some_and(|message| message.contains("objective"))
    );
    assert!(
        !failed.params.is_empty(),
        "failed terminal-validation source keeps its configuration"
    );
    let retry = view
        .all()
        .find(|trial| trial.state == TrialState::Waiting)
        .expect("terminal validation retains its retry intent");
    assert_eq!(owner.retry_record(retry.id).unwrap().unwrap().attempt, 1);
    assert_eq!(retry.params, failed.params);
    assert_eq!(retry.params.get("x"), Some(&ParamValue::F64(0.0)));
    assert_done(&storage, 2);
}

#[test]
fn current_finalizer_reentry_gets_bounded_backpressure() {
    const CHILD_ENV: &str = "ATUNE_CURRENT_FINALIZER_REENTRY_CHILD";
    if std::env::var_os(CHILD_ENV).is_some() {
        run_current_finalizer_reentry_probe();
        return;
    }

    let mut child = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "current_finalizer_reentry_gets_bounded_backpressure",
            "--nocapture",
        ])
        .env(CHILD_ENV, "1")
        .spawn()
        .expect("spawn bounded reentry probe");
    let deadline = Instant::now() + GATE_TIMEOUT;
    loop {
        if let Some(status) = child.try_wait().expect("poll bounded reentry probe") {
            assert!(status.success(), "bounded reentry probe failed: {status}");
            break;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("same-thread finalizer reentry did not return before timeout");
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn sequential_fresh_load_with_same_seams_carries_absent_baseline_poison() {
    let storage = Arc::new(MemStorage::new());
    let study = storage
        .create_study(StudyConfig::new("fresh-load-poison"))
        .expect("create study");
    let probe = Arc::new(Probe::new(false, false));
    let sampler = Arc::new(FailsOnceSampler::new());
    let scheduler = Arc::new(ProbeScheduler::new(Arc::clone(&probe), None));
    let storage_trait: Arc<dyn Storage> = Arc::clone(&storage) as Arc<dyn Storage>;
    let source = Study::builder()
        .storage(storage_trait)
        .sampler(Arc::clone(&sampler) as Arc<dyn Sampler>)
        .scheduler(Arc::clone(&scheduler) as Arc<dyn Scheduler>)
        .worker(WorkerId::new(500))
        .load(study)
        .expect("load source handle");
    let key = add_state_free_outbox(&storage, study);

    assert!(matches!(
        source.recover_finalizations(),
        Err(Error::Sampler(message)) if message.contains("absent baseline")
    ));
    assert_eq!(
        storage
            .trial_lifecycle()
            .expect("memory lifecycle capability")
            .get_outbox(key)
            .expect("read failed outbox")
            .expect("failed outbox remains durable")
            .phase,
        OutboxPhase::Initial,
        "a failed state callback must leave its phase for recovery"
    );

    let storage_trait: Arc<dyn Storage> = Arc::clone(&storage) as Arc<dyn Storage>;
    let fresh = Study::builder()
        .storage(storage_trait)
        .sampler(Arc::clone(&sampler) as Arc<dyn Sampler>)
        .scheduler(Arc::clone(&scheduler) as Arc<dyn Scheduler>)
        .worker(WorkerId::new(502))
        .share_queue_from(&source)
        .share_finalization_runtime_from(&source)
        .load(study);
    assert!(
        matches!(fresh, Err(Error::Conflict(message)) if message.contains("seam runtime is poisoned")),
        "fresh load with reused seam Arcs must not bypass absent-baseline poison"
    );
}

#[test]
fn active_poison_preserves_primary_error_and_pending_outboxes() {
    let gate = RescanRaceGate::new();
    let storage = Arc::new(MemStorage::new());
    let storage_trait: Arc<dyn Storage> = Arc::clone(&storage) as Arc<dyn Storage>;
    let sampler = Arc::new(FailsOnceSampler::new_with_pause_gate(Arc::clone(&gate)));
    let owner: &'static Study = Box::leak(Box::new(
        Study::builder()
            .storage(storage_trait)
            .sampler(Arc::clone(&sampler) as Arc<dyn Sampler>)
            .scheduler(Arc::new(ProbeScheduler::new(
                Arc::new(Probe::new(false, false)),
                None,
            )))
            .worker(WorkerId::new(508))
            .parallelism(2)
            .create(StudyConfig::new("active-poison"))
            .expect("create active-poison study"),
    ));

    let first = owner
        .ask()
        .expect("ask poison trial")
        .expect("poison trial available");
    let second = owner
        .ask()
        .expect("ask concurrent terminal trial")
        .expect("concurrent terminal trial available");
    gate.arm_pause_state();

    let (first_done, first_result) = std::sync::mpsc::sync_channel(1);
    let first_owner = owner;
    let first_thread = thread::spawn(move || {
        let result = first_owner.tell(first, Outcome::from(0.0));
        let _ = first_done.send(result);
    });
    gate.wait_for_pause_state();

    let (second_done, second_result) = std::sync::mpsc::sync_channel(1);
    let second_owner = owner;
    let second_thread = thread::spawn(move || {
        let result = second_owner.tell(second, Outcome::from(1.0));
        let _ = second_done.send(result);
    });
    second_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("concurrent terminal result")
        .expect("state-free terminal commits while poison is being prepared");
    gate.release_pause_state();

    let first_error = first_result
        .recv_timeout(GATE_TIMEOUT)
        .expect("poison terminal result")
        .expect_err("absent-baseline failure remains visible");
    first_thread.join().expect("poison terminal thread");
    second_thread.join().expect("concurrent terminal thread");
    let message = first_error.to_string();
    assert!(message.contains("primary error"));
    assert!(message.contains("absent baseline"));
    assert_eq!(
        sampler.after_trials.load(Ordering::SeqCst),
        0,
        "poisoned active runtime never invokes another sampler callback"
    );
    let records = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability")
        .list_outbox()
        .expect("list pending outboxes");
    assert_eq!(records.len(), 2);
    assert!(
        records
            .iter()
            .all(|record| record.phase == OutboxPhase::Initial),
        "poison leaves durable callback work pending for a fresh seam runtime"
    );
}

/// A seam call held from outside `optimize` makes both workers'
/// terminals state-free, the first worker report forks, and the workers'
/// final asks release the holder only once both are past their trials.
///
/// Nothing inside the run can drain the deferred outbox, so only the
/// recovery that follows the workers' join materializes the fork child.
#[cfg(feature = "system")]
struct DeferredForkScheduler {
    /// Objective runs so far, shared with the objective.
    runs: Arc<AtomicUsize>,
    /// The parent of the single fork, once requested.
    parent: Mutex<Option<TrialId>>,
    holder_entered: std::sync::mpsc::SyncSender<()>,
    holder_release: std::sync::mpsc::SyncSender<()>,
    holder_release_result: Mutex<std::sync::mpsc::Receiver<()>>,
    /// Signalled by the holder thread once its report, and so its seam
    /// call, has returned.
    holder_left: Mutex<std::sync::mpsc::Receiver<()>>,
    holder_timed_out: AtomicBool,
    final_asks: AtomicUsize,
    final_ask_gate: BoundedGate,
}

#[cfg(feature = "system")]
impl DeferredForkScheduler {
    fn new(
        runs: Arc<AtomicUsize>,
        holder_left: std::sync::mpsc::Receiver<()>,
    ) -> (Self, std::sync::mpsc::Receiver<()>) {
        let (holder_entered, holder_entered_result) = std::sync::mpsc::sync_channel(1);
        let (holder_release, holder_release_result) = std::sync::mpsc::sync_channel(1);
        (
            Self {
                runs,
                parent: Mutex::new(None),
                holder_entered,
                holder_release,
                holder_release_result: Mutex::new(holder_release_result),
                holder_left: Mutex::new(holder_left),
                holder_timed_out: AtomicBool::new(false),
                final_asks: AtomicUsize::new(0),
                final_ask_gate: BoundedGate::new(2),
            },
            holder_entered_result,
        )
    }
}

#[cfg(feature = "system")]
impl Scheduler for DeferredForkScheduler {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        if step == 0 {
            // The holder: an ordinary seam call that stays in flight while
            // both workers tell.
            let _ = self.holder_entered.send(());
            let released = self
                .holder_release_result
                .lock()
                .expect("holder release lock")
                .recv_timeout(CALLBACK_HOLD_TIMEOUT);
            if released.is_err() {
                self.holder_timed_out.store(true, Ordering::SeqCst);
            }
            return Ok(Decision::Continue);
        }
        let mut parent = self.parent.lock().expect("fork parent lock");
        if parent.is_some() {
            return Ok(Decision::Continue);
        }
        *parent = Some(trial.id);
        Ok(Decision::Fork {
            parent: trial.id,
            mutation: Assignment::new(),
        })
    }

    fn resume_candidates(&self, _study: &StudyView) -> Result<Vec<Command>> {
        // Once both fresh objectives have started, the next two calls are
        // the workers' asks after their terminals. Later asks find the gate
        // spent and pass straight through.
        if self.runs.load(Ordering::SeqCst) < 2 {
            return Ok(Vec::new());
        }
        let arrival = self.final_asks.fetch_add(1, Ordering::SeqCst);
        if arrival < 2 {
            self.final_ask_gate.arrive();
        }
        if arrival == 1 {
            // Both workers are past their post-trial points. Release the
            // holder and wait until its seam call has left, so the recovery
            // after the join never meets it.
            let _ = self.holder_release.send(());
            let left = self
                .holder_left
                .lock()
                .expect("holder left lock")
                .recv_timeout(CALLBACK_HOLD_TIMEOUT);
            if left.is_err() {
                self.holder_timed_out.store(true, Ordering::SeqCst);
            }
        }
        Ok(Vec::new())
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        Ok(None)
    }

    fn restore_state(&self, _blob: &StateBlob) -> Result<()> {
        Ok(())
    }
}

#[cfg(feature = "system")]
#[test]
fn deferred_fork_is_asked_before_parallel_optimize_returns() {
    let runs = Arc::new(AtomicUsize::new(0));
    let (holder_left, holder_left_result) = std::sync::mpsc::sync_channel(1);
    let (scheduler, holder_entered) =
        DeferredForkScheduler::new(Arc::clone(&runs), holder_left_result);
    let scheduler = Arc::new(scheduler);
    let storage = Arc::new(MemStorage::new());
    // Two units of fidelity: once both fresh trials report step 1, every
    // later ask refuses fresh work, while an outbox-created child stays
    // claimable because its record budget is already spent.
    let owner: &'static Study = Box::leak(Box::new(
        Study::builder()
            .storage(Arc::clone(&storage) as Arc<dyn Storage>)
            .scheduler(Arc::clone(&scheduler) as Arc<dyn Scheduler>)
            .budget(Budget::new().with_fidelity_units(2))
            .parallelism(2)
            .worker(WorkerId::new(609))
            .create(StudyConfig::new("deferred-fork-optimize"))
            .expect("create deferred-fork study"),
    ));

    let mut held = owner
        .ask()
        .expect("ask the holder trial")
        .expect("holder trial available");
    let held_id = held.meta().id;
    let holder = thread::spawn(move || {
        // Step 0 charges no fidelity.
        let report = held.report(0, &[0.0]);
        let _ = holder_left.send(());
        (held, report)
    });
    holder_entered
        .recv_timeout(GATE_TIMEOUT)
        .expect("the holder enters its scheduler seam call");

    let reported = BoundedGate::new(2);
    let optimized = owner.optimize(|ctx| {
        if runs.fetch_add(1, Ordering::SeqCst) < 2 {
            ctx.report(1, &[1.0])?;
            // Both fresh reports are durable before either terminal, so
            // each worker's next ask already sees the fidelity budget spent.
            reported.arrive();
        }
        Ok(Outcome::from(1.0))
    });
    let (held, held_report) = holder.join().expect("holder thread");
    held_report.expect("the held report returns once released");
    assert!(!reported.timed_out(), "both fresh trials reported together");
    assert!(
        !scheduler.final_ask_gate.timed_out(),
        "both workers reached their final asks while the holder was in flight"
    );
    assert!(
        !scheduler.holder_timed_out.load(Ordering::SeqCst),
        "the holder was released by the workers' final asks"
    );
    optimized.expect("optimize succeeds");

    let parent = scheduler
        .parent
        .lock()
        .expect("fork parent lock")
        .expect("one worker trial forked");
    let view = owner.view().expect("read final state");
    let child = view
        .all()
        .find(|trial| trial.parent == Some(parent))
        .expect("recovery materialized the fork child");
    let evaluated = runs.load(Ordering::SeqCst);
    assert!(
        child.state.is_finished(),
        "fork child {} is {:?} after optimize returned: it was queued but never asked \
         ({evaluated} objective runs)",
        child.id,
        child.state
    );
    assert_eq!(
        evaluated, 3,
        "two fresh trials and the fork child are evaluated"
    );
    assert!(
        view.all()
            .filter(|trial| trial.id != held_id)
            .all(|trial| trial.state.is_finished()),
        "optimize leaves no worker or child trial unfinished"
    );
    owner
        .tell(held, Outcome::from(0.0))
        .expect("close the holder trial");
}

/// [`DeferredForkScheduler`]'s seam choreography with a resume in place of
/// the fork: the first worker trial to report step 1 pauses, and the other
/// worker trial's end, finalized only by the recovery after the workers
/// join, resumes it.
#[cfg(feature = "system")]
struct DeferredResumeScheduler {
    inner: DeferredForkScheduler,
    paused: Mutex<Option<TrialId>>,
    resumed: AtomicBool,
}

#[cfg(feature = "system")]
impl Scheduler for DeferredResumeScheduler {
    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        if step == 0 {
            return self.inner.on_report(study, trial, step, values);
        }
        let mut paused = self.paused.lock().expect("paused trial lock");
        if paused.is_some() {
            return Ok(Decision::Continue);
        }
        *paused = Some(trial.id);
        Ok(Decision::Pause)
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        let paused = *self.paused.lock().expect("paused trial lock");
        match paused {
            Some(target) if target != trial.id && !self.resumed.swap(true, Ordering::SeqCst) => {
                Ok(vec![Command::ResumeTrial(target)])
            }
            _ => Ok(Vec::new()),
        }
    }

    fn resume_candidates(&self, study: &StudyView) -> Result<Vec<Command>> {
        self.inner.resume_candidates(study)
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        Ok(None)
    }

    fn restore_state(&self, _blob: &StateBlob) -> Result<()> {
        Ok(())
    }
}

/// On resume, recovery after the join can queue a resume of a paused
/// trial, and `optimize` asks it before returning rather than leaving the
/// trial `Paused`.
#[cfg(feature = "system")]
#[test]
fn deferred_resume_is_asked_before_parallel_optimize_returns() {
    let runs = Arc::new(AtomicUsize::new(0));
    let (holder_left, holder_left_result) = std::sync::mpsc::sync_channel(1);
    let (inner, holder_entered) = DeferredForkScheduler::new(Arc::clone(&runs), holder_left_result);
    let scheduler = Arc::new(DeferredResumeScheduler {
        inner,
        paused: Mutex::new(None),
        resumed: AtomicBool::new(false),
    });
    let storage = Arc::new(MemStorage::new());
    // As in the fork case, two units of fidelity: once both fresh trials
    // report step 1, every later ask refuses fresh work, while a queued
    // resume still outranks the spent budget.
    let owner: &'static Study = Box::leak(Box::new(
        Study::builder()
            .storage(Arc::clone(&storage) as Arc<dyn Storage>)
            .scheduler(Arc::clone(&scheduler) as Arc<dyn Scheduler>)
            .budget(Budget::new().with_fidelity_units(2))
            .parallelism(2)
            .worker(WorkerId::new(610))
            .create(StudyConfig::new("deferred-resume-optimize"))
            .expect("create deferred-resume study"),
    ));

    let mut held = owner
        .ask()
        .expect("ask the holder trial")
        .expect("holder trial available");
    let held_id = held.meta().id;
    let holder = thread::spawn(move || {
        // Step 0 charges no fidelity.
        let report = held.report(0, &[0.0]);
        let _ = holder_left.send(());
        (held, report)
    });
    holder_entered
        .recv_timeout(GATE_TIMEOUT)
        .expect("the holder enters its scheduler seam call");

    let reported = BoundedGate::new(2);
    let optimized = owner.optimize(|ctx| {
        if runs.fetch_add(1, Ordering::SeqCst) < 2 {
            let report = ctx.report(1, &[1.0]);
            // Both fresh reports are durable before either trial leaves its
            // objective, one of them paused.
            reported.arrive();
            report?;
        }
        Ok(Outcome::from(1.0))
    });
    let (held, held_report) = holder.join().expect("holder thread");
    held_report.expect("the held report returns once released");
    assert!(!reported.timed_out(), "both fresh trials reported together");
    assert!(
        !scheduler.inner.final_ask_gate.timed_out(),
        "both workers reached their final asks while the holder was in flight"
    );
    assert!(
        !scheduler.inner.holder_timed_out.load(Ordering::SeqCst),
        "the holder was released by the workers' final asks"
    );
    optimized.expect("optimize succeeds");

    let paused = scheduler
        .paused
        .lock()
        .expect("paused trial lock")
        .expect("one worker trial paused");
    assert!(
        scheduler.resumed.load(Ordering::SeqCst),
        "recovery finalized the other trial's end, which resumed the paused one"
    );
    let view = owner.view().expect("read final state");
    let resumed = view
        .all()
        .find(|trial| trial.id == paused)
        .expect("the paused trial is recorded");
    let evaluated = runs.load(Ordering::SeqCst);
    assert!(
        resumed.state.is_finished(),
        "trial {} is {:?} after optimize returned: its resume was queued but never asked \
         ({evaluated} objective runs)",
        resumed.id,
        resumed.state
    );
    assert_eq!(
        evaluated, 3,
        "two fresh trials and the resumed one are evaluated"
    );
    assert!(
        view.all()
            .filter(|trial| trial.id != held_id)
            .all(|trial| trial.state.is_finished()),
        "optimize leaves no worker trial unfinished"
    );
    owner
        .tell(held, Outcome::from(0.0))
        .expect("close the holder trial");
}

/// Holds its first report inside the scheduler seam until released, and
/// records every trial end it is told about.
struct HeldReportScheduler {
    entered: std::sync::mpsc::SyncSender<()>,
    release: Mutex<std::sync::mpsc::Receiver<()>>,
    held: AtomicBool,
    ended: Mutex<Vec<TrialId>>,
}

impl HeldReportScheduler {
    fn new() -> (
        Self,
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::SyncSender<()>,
    ) {
        let (entered, entered_result) = std::sync::mpsc::sync_channel(1);
        let (release, release_result) = std::sync::mpsc::sync_channel(1);
        (
            Self {
                entered,
                release: Mutex::new(release_result),
                held: AtomicBool::new(false),
                ended: Mutex::new(Vec::new()),
            },
            entered_result,
            release,
        )
    }

    fn ended(&self) -> Vec<TrialId> {
        self.ended.lock().expect("ended trials lock").clone()
    }
}

impl Scheduler for HeldReportScheduler {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        if !self.held.swap(true, Ordering::SeqCst) {
            let _ = self.entered.send(());
            self.release
                .lock()
                .expect("report release lock")
                .recv_timeout(CALLBACK_HOLD_TIMEOUT)
                .map_err(|error| Error::Scheduler(format!("held report timed out: {error}")))?;
        }
        Ok(Decision::Continue)
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        self.ended.lock().expect("ended trials lock").push(trial.id);
        Ok(Vec::new())
    }
}

/// a tell that meets another worker's seam call on the same handle
/// commits state-free and leaves its outbox for later. The handle's next
/// finalization drains it, so its callbacks and effects do not wait for the
/// recovery that ends an optimize round.
#[test]
fn the_next_finalization_drains_an_outbox_a_seam_call_deferred() {
    let (scheduler, entered, release) = HeldReportScheduler::new();
    let scheduler = Arc::new(scheduler);
    let storage = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .scheduler(Arc::clone(&scheduler) as Arc<dyn Scheduler>)
        .worker(WorkerId::new(611))
        .create(StudyConfig::new("deferred-drain"))
        .expect("create deferred-drain study");

    let mut held = study.ask().expect("ask the holder").expect("holder trial");
    let held_id = held.meta().id;
    let held = thread::scope(|scope| {
        let holder = scope.spawn(move || {
            let report = held.report(0, &[0.0]);
            (held, report)
        });
        entered
            .recv_timeout(GATE_TIMEOUT)
            .expect("the holder enters its scheduler seam call");
        let deferred = study.ask().expect("ask beside the holder").expect("trial");
        let deferred_id = deferred.meta().id;
        study
            .tell(deferred, Outcome::from(1.0))
            .expect("the state-free tell commits");
        assert!(
            scheduler.ended().is_empty(),
            "the tell defers its callbacks while the seam call is in flight"
        );
        release.send(()).expect("release the held report");
        let (held, report) = holder.join().expect("holder thread");
        report.expect("the held report returns once released");
        (held, deferred_id)
    });
    let (held, deferred_id) = held;
    study
        .tell(held, Outcome::from(0.0))
        .expect("the holder's tell finalizes");

    let ended = scheduler.ended();
    assert!(
        ended.contains(&deferred_id),
        "the next finalization drains the deferred outbox; trial ends seen: {ended:?}"
    );
    assert!(ended.contains(&held_id), "trial ends seen: {ended:?}");
    assert!(
        storage
            .trial_lifecycle()
            .expect("lifecycle")
            .list_outbox()
            .expect("list outbox")
            .iter()
            .all(|record| record.phase == OutboxPhase::Done),
        "no outbox is left for the round-end recovery"
    );
}

/// Loads a handle with `sampler` while another handle's `tell` takes the
/// study-wide claim between the load's claim observation and its acquisition
///; `while_held` runs on the loaded handle before the holder's
/// callback returns; the holder's `tell` has finished when this returns.
fn load_beside_tell_holder(
    sampler: Option<Arc<dyn Sampler>>,
    while_held: impl FnOnce(&Study),
) -> (Arc<MemStorage>, StudyId, Study) {
    let (storage, study) = new_study();
    let hold = CallbackHold::new();
    let probe = Arc::new(Probe::new_with_callback_hold(
        false,
        false,
        Arc::clone(&hold),
    ));
    let handoff = AcquireHandoff::new(Arc::clone(&hold));
    let shared: Arc<dyn Storage> = Arc::new(ScopedStorage::new_with_acquire_handoff(
        Arc::clone(&storage),
        Arc::clone(&handoff),
    ));
    let holder = Study::builder()
        .storage(Arc::clone(&shared))
        .sampler(Arc::new(ProbeSampler::new(Arc::clone(&probe), None)))
        .worker(WorkerId::new(600))
        .load(study)
        .expect("load the claim holder");
    let ctx = holder
        .ask()
        .expect("holder asks")
        .expect("the study has trial budget");
    handoff.arm();

    let (loaded, told) = thread::scope(|scope| {
        let teller = scope.spawn(|| {
            handoff.wait_for_start()?;
            holder.tell(ctx, 1.0.into())
        });
        let mut builder = Study::builder()
            .storage(Arc::clone(&shared))
            .worker(WorkerId::new(601));
        if let Some(sampler) = sampler {
            builder = builder.sampler(sampler);
        }
        let loaded = builder.load(study);
        if let Ok(loaded) = &loaded {
            while_held(loaded);
        }
        hold.release();
        (loaded, teller.join().expect("holder thread"))
    });

    assert!(
        handoff.fired(),
        "the load's recovery acquisition must meet the holder's claim"
    );
    let loaded = loaded.expect("a live claim holder must not fail the load");
    told.expect("the holder's tell finishes");
    (storage, study, loaded)
}

/// The load opens the study and leaves the drain to the live
/// owner, which finishes its outbox once its callback returns.
#[test]
fn load_opens_when_a_tell_takes_the_claim_inside_its_acquisition_window() {
    let (storage, study, loaded) = load_beside_tell_holder(None, |_| {});
    assert_eq!(loaded.trial_count().expect("loaded trial count"), 1);
    assert_done(&storage, 1);
    assert!(
        !storage
            .trial_lifecycle()
            .expect("memory lifecycle capability")
            .observe_finalization(study)
            .expect("observe the claim")
            .held(),
        "the holder releases the study-wide claim after its drain"
    );
}

/// Records the order of seam state restores and samples.
#[derive(Default)]
struct RestoreOrderSampler {
    calls: Mutex<Vec<String>>,
}

impl RestoreOrderSampler {
    fn record(&self, call: String) {
        self.calls.lock().expect("call log lock").push(call);
    }

    fn calls(&self) -> Vec<String> {
        self.calls.lock().expect("call log lock").clone()
    }
}

impl Sampler for RestoreOrderSampler {
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        self.record("infer".into());
        Ok(SpaceSchema::new())
    }

    fn sample_relative(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _space: &SpaceSchema,
    ) -> Result<Assignment> {
        self.record("sample".into());
        Ok(Assignment::new())
    }

    fn sample_independent(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _name: &str,
        _dist: &Distribution,
    ) -> Result<ParamValue> {
        self.record("sample".into());
        Ok(ParamValue::F64(0.0))
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        self.record("state".into());
        Ok(None)
    }

    fn restore_state(&self, blob: &StateBlob) -> Result<()> {
        let count = blob.data.get("count").and_then(serde_json::Value::as_u64);
        self.record(format!("restore {}/{count:?}", blob.kind));
        Ok(())
    }

    fn reseed(&self, _seed: u64) {}
}

/// a load that left the drain to a live owner restores the stored seam
/// state on its first `ask`, before sampling, and only once. While the owner
/// still holds the claim, that `ask` is backpressure and samples nothing.
#[test]
fn first_ask_after_a_hand_off_load_restores_the_stored_seam_state() {
    let sampler = Arc::new(RestoreOrderSampler::default());
    let (_storage, _study, loaded) =
        load_beside_tell_holder(Some(Arc::clone(&sampler) as Arc<dyn Sampler>), |loaded| {
            assert!(
                matches!(loaded.ask(), Err(Error::Backpressure(_))),
                "an ask while the live owner holds the claim is backpressure"
            );
        });
    assert!(
        sampler.calls().is_empty(),
        "neither the hand-off load nor a refused ask touches the seams: {:?}",
        sampler.calls()
    );

    let first = loaded.ask().expect("first ask").expect("trial budget");
    let restored = format!("restore {SAMPLER_KIND}/Some(1)");
    assert_eq!(
        sampler.calls(),
        [restored.as_str(), "infer", "sample"],
        "the holder's committed sampler state is restored before sampling"
    );
    let second = loaded.ask().expect("second ask").expect("trial budget");
    assert_eq!(
        sampler.calls(),
        [restored.as_str(), "infer", "sample", "infer", "sample"],
        "a later ask does not restore again"
    );
    drop((first, second));
}

/// Same-handle admission remains backpressured: a load that shares a
/// runtime whose finalizer is inside a callback is refused before it touches
/// the durable claim.
#[test]
fn load_sharing_a_finalizing_runtime_keeps_admission_backpressure() {
    let (storage, study) = new_study();
    let hold = CallbackHold::new();
    let probe = Arc::new(Probe::new_with_callback_hold(
        false,
        false,
        Arc::clone(&hold),
    ));
    let source = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .sampler(Arc::new(ProbeSampler::new(Arc::clone(&probe), None)))
        .worker(WorkerId::new(610))
        .load(study)
        .expect("load the source handle");
    let ctx = source
        .ask()
        .expect("source asks")
        .expect("the study has trial budget");

    let (loaded, told) = thread::scope(|scope| {
        let teller = scope.spawn(|| source.tell(ctx, 1.0.into()));
        let entered = hold.wait_for_entry();
        let loaded = Study::builder()
            .worker(WorkerId::new(611))
            .share_finalization_runtime_from(&source)
            .load(study);
        hold.release();
        entered.expect("the source's tell enters its callback");
        (loaded, teller.join().expect("source thread"))
    });

    assert!(
        matches!(
            &loaded,
            Err(Error::Backpressure(message)) if message.contains("already active on this handle")
        ),
        "same-handle admission must stay backpressure, got {:?}",
        loaded.as_ref().err()
    );
    told.expect("the source's tell finishes");
    assert_done(&storage, 1);
}

/// a hand-off handle that finalizes before it ever asks (here an
/// external `finalize_owned` of a trial another handle asked) restores the
/// stored seam state before it captures the sampler state into the terminal
/// intent, and a later `ask` does not restore again.
#[test]
fn hand_off_handle_restores_seam_state_before_finalization_captures_it() {
    let sampler = Arc::new(RestoreOrderSampler::default());
    let (storage, study, loaded) =
        load_beside_tell_holder(Some(Arc::clone(&sampler) as Arc<dyn Sampler>), |_| {});
    let asker = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .sampler(Arc::new(ProbeSampler::new(
            Arc::new(Probe::new(false, false)),
            None,
        )))
        .worker(WorkerId::new(620))
        .load(study)
        .expect("load the asking handle");
    let ctx = asker
        .ask()
        .expect("asker asks")
        .expect("the study has trial budget");
    let token = ctx.handoff_token().expect("read handoff token");
    drop(ctx);
    assert!(
        sampler.calls().is_empty(),
        "nothing touched the hand-off seams"
    );

    loaded
        .finalize_owned(token, TerminalOutcome::Complete(vec![0.0]))
        .expect("the hand-off handle finalizes the external trial");
    let restored = format!("restore {SAMPLER_KIND}/Some(1)");
    let calls = sampler.calls();
    assert_eq!(
        calls.get(..2),
        Some([restored, "state".to_owned()].as_slice()),
        "the stored state is restored before the terminal intent captures it: {calls:?}"
    );

    let before = sampler.calls().len();
    let next = loaded
        .ask()
        .expect("ask after finalizing")
        .expect("trial budget");
    assert_eq!(
        sampler.calls()[before..],
        ["infer", "sample"],
        "the finalization cleared the pending restore"
    );
    drop(next);
}
