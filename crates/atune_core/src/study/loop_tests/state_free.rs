//! State-free terminals: a pause, an owned finalize or a startup failure that
//! meets finalization backpressure still records the trial, and the loop's
//! seam admission neither drops decisions silently nor reads on refusal.

#[cfg(feature = "system")]
use super::support::{HookedStorage, LeaseHooks};
use crate::clock::ManualClock;
use crate::error::{Error, Result};
use crate::objective::{Outcome, TrialCtx};
use crate::scheduler::{Command, Decision, Scheduler};
use crate::storage::{MemStorage, OutboxPhase, Storage, TerminalOutcome, TrialLifecycleStorage};
use crate::study::{Budget, Study, StudyConfig, StudyView};
use crate::trial::{FrozenTrial, TrialMeta, TrialState};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::study::StudyEvent;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{OnceLock, Weak};

/// Diagnostic bound for a hung gate, never a pass condition.
const DIAGNOSTIC: std::time::Duration = std::time::Duration::from_mins(2);

/// The scheduler side of a two-way rendezvous: a held call announces itself,
/// then waits for the test to release it.
#[derive(Debug)]
struct Gate {
    entered: Mutex<SyncSender<()>>,
    release: Mutex<Receiver<()>>,
}

/// The test side of a [`Gate`].
#[derive(Debug)]
struct GateHandle {
    entered: Receiver<()>,
    release: SyncSender<()>,
}

fn gate() -> (Gate, GateHandle) {
    let (entered_tx, entered_rx) = sync_channel(1);
    let (release_tx, release_rx) = sync_channel(1);
    (
        Gate {
            entered: Mutex::new(entered_tx),
            release: Mutex::new(release_rx),
        },
        GateHandle {
            entered: entered_rx,
            release: release_tx,
        },
    )
}

impl Gate {
    /// Announces the held call, then blocks until the test releases it.
    fn hold(&self) -> Result<()> {
        self.entered
            .lock()
            .expect("gate entered sender mutex poisoned")
            .send(())
            .map_err(|error| Error::Scheduler(format!("gate observer left: {error}")))?;
        self.release
            .lock()
            .expect("gate release receiver mutex poisoned")
            .recv_timeout(DIAGNOSTIC)
            .map_err(|error| Error::Scheduler(format!("gate never released: {error}")))
    }
}

impl GateHandle {
    /// Blocks until the held call is inside the scheduler seam.
    fn wait_entered(&self) {
        self.entered
            .recv_timeout(DIAGNOSTIC)
            .expect("diagnostic timeout waiting for the held scheduler call");
    }

    /// Lets the held call return.
    fn release(&self) {
        self.release.send(()).expect("release the held call");
    }
}

/// A scheduler that holds one trial's report or terminal callback at a
/// [`Gate`], answers `decision` for every other report, and counts terminal
/// callbacks.
#[derive(Debug)]
struct GateScheduler {
    /// The trial number whose `on_report` is held (and continues).
    hold_report: Option<u64>,
    /// The trial number whose `on_trial_end` is held.
    hold_end: Option<u64>,
    /// What every other report decides.
    decision: Decision,
    gate: Gate,
    trial_ends: AtomicUsize,
}

impl GateScheduler {
    fn new(gate: Gate, decision: Decision) -> Self {
        Self {
            hold_report: None,
            hold_end: None,
            decision,
            gate,
            trial_ends: AtomicUsize::new(0),
        }
    }

    fn ends(&self) -> usize {
        self.trial_ends.load(Ordering::SeqCst)
    }
}

impl Scheduler for GateScheduler {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        if self.hold_report == Some(trial.number.get()) {
            self.gate.hold()?;
            return Ok(Decision::Continue);
        }
        Ok(self.decision.clone())
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        self.trial_ends.fetch_add(1, Ordering::SeqCst);
        if self.hold_end == Some(trial.number.get()) {
            self.gate.hold()?;
        }
        Ok(Vec::new())
    }
}

/// A two-worker study on `storage` driven by `scheduler`.
fn gated_study(storage: &Arc<MemStorage>, scheduler: &Arc<GateScheduler>, name: &str) -> Study {
    Study::builder()
        .storage(Arc::clone(storage) as Arc<dyn Storage>)
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::clone(scheduler) as Arc<dyn Scheduler>)
        .parallelism(2)
        .create(StudyConfig::new(name))
        .unwrap()
}

/// How many outboxes `lifecycle` holds, asserting every one reached `Done`.
fn drained_outboxes(lifecycle: &dyn TrialLifecycleStorage) -> usize {
    let records = lifecycle.list_outbox().unwrap();
    assert!(
        records
            .iter()
            .all(|record| record.phase == OutboxPhase::Done),
        "every finalization outbox is drained: {records:?}"
    );
    records.len()
}

fn trial_state(study: &Study, number: u64) -> TrialState {
    study
        .view()
        .unwrap()
        .all()
        .find(|trial| trial.number.get() == number)
        .map(|trial| trial.state)
        .expect("the trial exists")
}

/// A pause while another worker of the handle is inside the scheduler
/// seam cannot take finalization admission. It commits `Running -> Paused`
/// without seam state instead of returning backpressure with the trial left
/// `Running`, and the held worker still finalizes normally afterwards.
#[test]
fn a_pause_commits_state_free_while_another_worker_holds_a_seam() {
    let storage = Arc::new(MemStorage::new());
    let (gate, handle) = gate();
    let scheduler = Arc::new(GateScheduler {
        hold_report: Some(1),
        ..GateScheduler::new(gate, Decision::Pause)
    });
    let study = gated_study(&storage, &scheduler, "pause-under-backpressure");
    let study = &study;
    let mut pauser = study.ask().unwrap().unwrap();
    let mut holder = study.ask().unwrap().unwrap();
    assert_eq!(holder.meta().number.get(), 1);

    std::thread::scope(|scope| {
        let held = scope.spawn(move || {
            holder.report(0, &[1.0])?;
            study.tell(holder, 1.0.into())
        });
        handle.wait_entered();
        let reported = pauser.report(0, &[0.5]);
        let decided = pauser.is_paused();
        let pause_result = study.tell_paused(pauser);
        // Release before asserting, so a failure cannot strand the holder.
        handle.release();
        held.join().unwrap().unwrap();
        assert!(
            matches!(reported, Err(Error::TrialPaused)) && decided,
            "the scheduler decided a pause: {reported:?}"
        );
        pause_result.expect("a pause under seam backpressure commits state-free");
    });

    assert_eq!(trial_state(study, 0), TrialState::Paused);
    assert_eq!(trial_state(study, 1), TrialState::Complete);
    assert_eq!(scheduler.ends(), 1, "a pause runs no terminal callback");
    assert_eq!(drained_outboxes(&*storage), 1);
}

/// An owned (scripted-handoff) finalize while another worker holds the
/// scheduler seam commits its terminal state-free. Fencing and idempotency
/// survive: a disagreeing retry is refused, an agreeing one is a no-op, and
/// recovery later runs the trial's callbacks exactly once.
#[test]
fn an_owned_finalize_commits_state_free_while_another_worker_holds_a_seam() {
    let storage = Arc::new(MemStorage::new());
    let (gate, handle) = gate();
    let scheduler = Arc::new(GateScheduler {
        hold_report: Some(1),
        ..GateScheduler::new(gate, Decision::Continue)
    });
    let study = gated_study(&storage, &scheduler, "owned-finalize-under-backpressure");
    let study = &study;
    let handed = study.ask().unwrap().unwrap();
    let token = handed.handoff_token().unwrap();
    drop(handed);
    let mut holder = study.ask().unwrap().unwrap();

    std::thread::scope(|scope| {
        let held = scope.spawn(move || {
            holder.report(0, &[1.0])?;
            study.tell(holder, 1.0.into())
        });
        handle.wait_entered();
        let finalized = study.finalize_owned(token, TerminalOutcome::Complete(vec![0.25]));
        let disagreeing = study.finalize_owned(token, TerminalOutcome::Complete(vec![0.5]));
        let repeated = study.finalize_owned(token, TerminalOutcome::Complete(vec![0.25]));
        handle.release();
        held.join().unwrap().unwrap();
        finalized.expect("an owned finalize under seam backpressure commits state-free");
        assert!(
            matches!(disagreeing, Err(Error::Conflict(_))),
            "a disagreeing retry is refused: {disagreeing:?}"
        );
        repeated.expect("an agreeing retry is idempotent");
    });

    let view = study.view().unwrap();
    let handed = view.all().find(|trial| trial.number.get() == 0).unwrap();
    assert_eq!(handed.state, TrialState::Complete);
    assert_eq!(handed.values.as_deref(), Some(&[0.25][..]));
    study.recover_finalizations().unwrap();
    assert_eq!(
        scheduler.ends(),
        2,
        "each terminal trial's callback runs once"
    );
    assert_eq!(drained_outboxes(&*storage), 2);
    study
        .finalize_owned(token, TerminalOutcome::Complete(vec![0.25]))
        .unwrap();
    assert_eq!(
        scheduler.ends(),
        2,
        "a drained retry runs no callback again"
    );
}

/// A startup failure after the durable claim happens inside the
/// claiming `ask`'s own seam scope, where admission can never be granted.
/// Under parallelism the trial still commits `Failed` with the startup
/// error — not a combined cleanup failure with the claim left `Running` —
/// and optimize's closing recovery drains its outbox.
#[test]
fn a_parallel_startup_failure_commits_failed_state_free() {
    let hooks = Arc::new(LeaseHooks::default());
    hooks
        .hide_lifecycle_after_claim
        .store(true, Ordering::SeqCst);
    let storage = Arc::new(HookedStorage::new(&hooks));
    let (gate, _handle) = gate();
    let scheduler = Arc::new(GateScheduler::new(gate, Decision::Continue));
    let study = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::clone(&scheduler) as Arc<dyn Scheduler>)
        .parallelism(2)
        .budget(Budget::new_with_trials(4))
        .create(StudyConfig::new("parallel-startup-failure"))
        .unwrap();

    let error = study
        .optimize(|_ctx: &mut TrialCtx<'_>| -> Result<Outcome> { Ok(1.0.into()) })
        .unwrap_err();
    assert!(
        matches!(&error, Error::Unsupported(message)
            if message.contains("trial lease renewal requires")),
        "the startup error itself is reported, without a cleanup failure: {error}"
    );

    let view = study.view().unwrap();
    let failed: Vec<&FrozenTrial> = view.failed().collect();
    assert_eq!(failed.len(), 1, "exactly the trial whose startup failed");
    let message = failed[0].error.as_deref().unwrap_or_default();
    assert!(
        message.contains("trial lease renewal requires"),
        "{message}"
    );
    assert!(
        view.all().all(|trial| trial.state.is_finished()),
        "no claim is left Running"
    );
    let finished = view.all().count();
    assert_eq!(drained_outboxes(&*storage), finished);
    assert_eq!(
        scheduler.ends(),
        finished,
        "each callback runs exactly once"
    );
}

/// A state-free terminal whose commit landed but whose outbox handoff then
/// failed is retried idempotently: the retry finds the durable terminal
/// record, skips a second commit (and its state event), and repeats only the
/// handoff, which now drains the outbox and runs the callback once.
#[test]
fn a_state_free_retry_after_a_failed_handoff_commits_once() {
    let hooks = Arc::new(LeaseHooks::default());
    let storage = Arc::new(HookedStorage::new(&hooks));
    let (gate, _handle) = gate();
    let scheduler = Arc::new(GateScheduler::new(gate, Decision::Continue));
    let study = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::clone(&scheduler) as Arc<dyn Scheduler>)
        .create(StudyConfig::new("state-free-handoff-retry"))
        .unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    let number = ctx.meta().number.get();
    hooks
        .acquire_script
        .lock()
        .expect("finalization script mutex poisoned")
        .extend([
            // Another handle holds the durable claim: commit state-free.
            Error::Backpressure("injected: finalization held elsewhere".into()),
            // The handoff's recovery acquisition then fails.
            Error::Storage("injected: recovery acquisition failed".into()),
            // The retry meets backpressure again and takes the same path.
            Error::Backpressure("injected: finalization held elsewhere".into()),
        ]);

    let failed = study.tell_recoverable(&mut ctx, 1.0.into());
    assert!(
        matches!(&failed, Err(Error::Storage(message)) if message.contains("recovery acquisition")),
        "the handoff failed after the commit: {failed:?}"
    );
    assert_eq!(hooks.state_free_terminals.load(Ordering::SeqCst), 1);
    assert_eq!(trial_state(&study, number), TrialState::Complete);
    assert_eq!(scheduler.ends(), 0, "nothing drained the outbox yet");

    study
        .tell_recoverable(&mut ctx, 1.0.into())
        .expect("the retry repeats only the handoff");
    assert_eq!(
        hooks.state_free_terminals.load(Ordering::SeqCst),
        1,
        "the retry did not commit the terminal a second time"
    );
    assert!(
        hooks
            .acquire_script
            .lock()
            .expect("finalization script mutex poisoned")
            .is_empty(),
        "every scripted admission was consumed"
    );
    assert_eq!(trial_state(&study, number), TrialState::Complete);
    assert_eq!(drained_outboxes(&*storage), 1);
    assert_eq!(scheduler.ends(), 1, "the callback ran exactly once");
}

/// Captures the `event` field of every `atune_core::study` tracing event.
#[derive(Debug, Default)]
struct StudyEvents {
    seen: Arc<Mutex<Vec<String>>>,
}

#[derive(Debug, Default)]
struct EventName(String);

impl tracing::field::Visit for EventName {
    fn record_debug(&mut self, _field: &tracing::field::Field, _value: &dyn std::fmt::Debug) {}

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "event" {
            value.clone_into(&mut self.0);
        }
    }
}

impl tracing::Subscriber for StudyEvents {
    fn register_callsite(
        &self,
        metadata: &'static tracing::Metadata<'static>,
    ) -> tracing::subscriber::Interest {
        if self.enabled(metadata) {
            tracing::subscriber::Interest::sometimes()
        } else {
            tracing::subscriber::Interest::never()
        }
    }

    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == "atune_core::study"
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut name = EventName::default();
        event.record(&mut name);
        self.seen
            .lock()
            .expect("event capture mutex poisoned")
            .push(name.0);
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

/// a report from another thread while the finalizer is held inside a
/// terminal callback waits the callback out and then applies its decision.
/// Before, the wait gave up after a bound and the prune was dropped.
#[test]
fn a_report_overlapping_a_callback_waits_and_keeps_its_decision() {
    let storage = Arc::new(MemStorage::new());
    let (gate, handle) = gate();
    let scheduler = Arc::new(GateScheduler {
        hold_end: Some(0),
        ..GateScheduler::new(gate, Decision::Prune)
    });
    let study = gated_study(&storage, &scheduler, "report-waits-for-callback");
    let study = &study;
    let finishing = study.ask().unwrap().unwrap();
    let mut reporting = study.ask().unwrap().unwrap();
    crate::telemetry::tests::open_global_gates();
    let capture = StudyEvents::default();
    let seen = Arc::clone(&capture.seen);

    std::thread::scope(|scope| {
        let finisher = scope.spawn(move || study.tell(finishing, 0.0.into()));
        // The finalizer is now inside `on_trial_end`, a user callback.
        handle.wait_entered();
        // Held past the 100 ms test bound removed, so the report below
        // overlaps the callback; the delay is never a pass condition.
        let releaser = scope.spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            handle.release();
        });
        let reported = tracing::subscriber::with_default(capture, || reporting.report(0, &[1.0]));
        releaser.join().unwrap();
        finisher.join().unwrap().unwrap();
        let error = reported.expect_err("the waiting report gets its prune");
        assert!(error.is_pruned(), "got {error:?}");
    });

    assert!(reporting.is_pruned(), "the prune was applied");
    let dropped = seen
        .lock()
        .unwrap()
        .iter()
        .filter(|name| *name == "scheduler_report_dropped")
        .count();
    assert_eq!(dropped, 0, "no decision was dropped");
    study.tell_pruned(reporting).unwrap();
    assert_eq!(drained_outboxes(&*storage), 2);
}

/// The study and the live context of
/// [`a_report_from_inside_a_callback_is_dropped_and_warned`]: its scheduler
/// is `'static`, so the context it reports on borrows a `'static` study.
static IN_CALLBACK_STUDY: OnceLock<(Arc<MemStorage>, Study)> = OnceLock::new();

thread_local! {
    static IN_CALLBACK: std::cell::RefCell<Option<TrialCtx<'static>>> =
        const { std::cell::RefCell::new(None) };
}

/// A scheduler that prunes every report it sees and, inside its terminal
/// callback, reports on the context parked in [`IN_CALLBACK`].
#[derive(Debug, Default)]
struct ReportInCallback {
    /// Whether the callback's report returned `Ok`, once it ran.
    reported: Mutex<Option<bool>>,
}

impl Scheduler for ReportInCallback {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Prune)
    }

    fn on_trial_end(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<Vec<Command>> {
        IN_CALLBACK.with_borrow_mut(|parked| {
            if let Some(ctx) = parked.as_mut() {
                let reported = ctx.report(0, &[1.0]).is_ok();
                *self
                    .reported
                    .lock()
                    .expect("report-in-callback mutex poisoned") = Some(reported);
            }
        });
        Ok(Vec::new())
    }
}

/// A report from inside a user callback, on the finalizing thread,
/// meets backpressure because waiting there would wait on itself. The
/// trial continues without the decision, and says so with a warning instead
/// of dropping the prune silently.
#[test]
fn a_report_from_inside_a_callback_is_dropped_and_warned() {
    let scheduler = Arc::new(ReportInCallback::default());
    let (storage, study) = IN_CALLBACK_STUDY.get_or_init(|| {
        let storage = Arc::new(MemStorage::new());
        let study = Study::builder()
            .storage(Arc::clone(&storage) as Arc<dyn Storage>)
            .clock(Arc::new(ManualClock::new(0)))
            .scheduler(Arc::clone(&scheduler) as Arc<dyn Scheduler>)
            .parallelism(2)
            .create(StudyConfig::new("report-in-callback"))
            .unwrap();
        (storage, study)
    });
    let finishing = study.ask().unwrap().unwrap();
    let reporting = study.ask().unwrap().unwrap();
    IN_CALLBACK.with_borrow_mut(|parked| *parked = Some(reporting));
    crate::telemetry::tests::open_global_gates();
    let capture = StudyEvents::default();
    let seen = Arc::clone(&capture.seen);

    tracing::subscriber::with_default(capture, || study.tell(finishing, 0.0.into())).unwrap();

    let reporting = IN_CALLBACK
        .with_borrow_mut(Option::take)
        .expect("the parked context");
    assert_eq!(
        *scheduler.reported.lock().unwrap(),
        Some(true),
        "a dropped decision does not fail the report"
    );
    assert!(!reporting.is_pruned(), "the dropped prune was not applied");
    let dropped = seen
        .lock()
        .unwrap()
        .iter()
        .filter(|name| *name == "scheduler_report_dropped")
        .count();
    assert_eq!(dropped, 1, "the dropped decision is warned about once");
    study.tell(reporting, 1.0.into()).unwrap();
    assert_eq!(drained_outboxes(&**storage), 2);
}

/// What an observer's reentrant `ask` saw.
#[derive(Debug, Default)]
struct ReentrantAsk {
    owner: OnceLock<Weak<Study>>,
    /// Whether the ask was refused with backpressure, and how many snapshot
    /// reads it cost.
    outcome: Mutex<Option<(bool, usize)>>,
}

/// An `ask` refused at seam admission — here from an observer of the
/// finalizer's own terminal event — returns before its target check, so the
/// loop's backpressure retries cost no snapshot read.
#[test]
fn an_ask_refused_by_backpressure_reads_no_snapshot() {
    let hooks = Arc::new(LeaseHooks::default());
    let storage = Arc::new(HookedStorage::new(&hooks));
    let probe = Arc::new(ReentrantAsk::default());
    let observer = {
        let probe = Arc::clone(&probe);
        let hooks = Arc::clone(&hooks);
        move |event: &StudyEvent| {
            let StudyEvent::TrialStateChanged {
                to: TrialState::Complete,
                ..
            } = *event
            else {
                return;
            };
            let Some(study) = probe.owner.get().and_then(Weak::upgrade) else {
                return;
            };
            let before = hooks.snapshots.load(Ordering::SeqCst);
            let refused = matches!(
                study.ask().map(|ctx| ctx.is_some()),
                Err(Error::Backpressure(_))
            );
            let reads = hooks.snapshots.load(Ordering::SeqCst) - before;
            *probe
                .outcome
                .lock()
                .expect("state-free probe mutex poisoned") = Some((refused, reads));
        }
    };
    let study = Arc::new(
        Study::builder()
            .storage(Arc::clone(&storage) as Arc<dyn Storage>)
            .clock(Arc::new(ManualClock::new(0)))
            .target_value(-1.0e9)
            .observer(Arc::new(observer))
            .create(StudyConfig::new("refused-ask-reads-nothing"))
            .unwrap(),
    );
    probe.owner.set(Arc::downgrade(&study)).unwrap();

    let ctx = study.ask().unwrap().unwrap();
    study.tell(ctx, 1.0.into()).unwrap();

    let outcome = *probe.outcome.lock().unwrap();
    assert_eq!(
        outcome,
        Some((true, 0)),
        "the reentrant ask is refused before reading a snapshot"
    );
}
