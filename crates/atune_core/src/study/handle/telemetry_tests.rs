//! The correlation contract: one unit of lifecycle work emits one operation
//! id, and installing a non-panicking `tracing` subscriber does not change
//! successful lifecycle results or their operation ids.

use super::Study;
use crate::clock::ManualClock;
use crate::objective::TrialCtx;
use crate::study::{Budget, StudyConfig, StudyEvent};
use crate::telemetry::OperationId;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// A study whose events are collected in emission order.
fn observed(name: &str, trials: u64) -> (Study, Arc<Mutex<Vec<StudyEvent>>>) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let collected = Arc::clone(&events);
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .observer(Arc::new(move |event: &StudyEvent| {
            collected.lock().unwrap().push(*event);
        }))
        .budget(Budget::new_with_trials(trials))
        .create(StudyConfig::new(name))
        .unwrap();
    (study, events)
}

/// The operation id of every event, in emission order.
fn operations(events: &[StudyEvent]) -> Vec<OperationId> {
    events
        .iter()
        .map(|event| match *event {
            StudyEvent::StudyCreated { operation, .. }
            | StudyEvent::StudyLoaded { operation, .. }
            | StudyEvent::OptimizationStarted { operation, .. }
            | StudyEvent::OptimizationFinished { operation, .. }
            | StudyEvent::TrialStateChanged { operation, .. }
            | StudyEvent::TrialAbandoned { operation, .. }
            | StudyEvent::SpaceGrowthDecided { operation, .. } => operation,
        })
        .collect()
}

#[test]
fn every_event_of_one_trial_lifecycle_carries_the_same_operation_id() {
    let (study, events) = observed("one-trial-one-operation", 2);
    events.lock().unwrap().clear();

    let ctx = study.ask().unwrap().expect("a fresh trial");
    let first_trial = ctx.meta().id;
    study.tell(ctx, 0.5.into()).unwrap();
    let ctx = study.ask().unwrap().expect("a second fresh trial");
    let second_trial = ctx.meta().id;
    study.tell(ctx, 0.25.into()).unwrap();

    let events = events.lock().unwrap();
    let ids = |target| {
        events
            .iter()
            .filter_map(|event| match *event {
                StudyEvent::TrialStateChanged {
                    trial, operation, ..
                } if trial == target => Some(operation),
                _ => None,
            })
            .collect::<Vec<_>>()
    };

    let first = ids(first_trial);
    assert_eq!(first.len(), 2, "a trial reports its start and its terminal");
    assert!(!first[0].is_none(), "an owned lifecycle is correlated");
    assert_eq!(
        first[0], first[1],
        "the ask that starts a trial and the tell that ends it are one operation"
    );

    let second = ids(second_trial);
    assert_eq!(second.len(), 2);
    assert_eq!(second[0], second[1]);
    assert_ne!(
        first[0], second[0],
        "two lifecycles are two operations, or the correlation means nothing"
    );
}

#[test]
fn a_resumed_trial_starts_a_new_operation_and_keeps_it_to_its_terminal_event() {
    let (study, events) = observed("resume-operation", 2);
    events.lock().unwrap().clear();

    let ctx = study.ask().unwrap().expect("a fresh trial");
    let paused = ctx.meta().id;
    study.tell_paused(ctx).unwrap();
    study.resume_command(paused).unwrap();
    let ctx = study.try_resume(0).unwrap().expect("a resumed trial");
    study.tell(ctx, 0.5.into()).unwrap();

    let events = events.lock().unwrap();
    let ids: Vec<OperationId> = events
        .iter()
        .filter_map(|event| match *event {
            StudyEvent::TrialStateChanged {
                trial, operation, ..
            } if trial == paused => Some(operation),
            _ => None,
        })
        .collect();
    assert_eq!(ids.len(), 4, "start, pause, wake, terminal");
    assert_eq!(ids[0], ids[1], "the run up to the pause is one operation");
    assert_eq!(ids[2], ids[3], "the woken run is one operation");
    assert_ne!(
        ids[0], ids[2],
        "a pause closes the span; the resume opens a new one"
    );
}

#[test]
fn the_start_and_finish_of_one_optimize_run_share_an_operation_id() {
    let (study, events) = observed("run-operation", 2);
    study
        .optimize(|_: &mut TrialCtx<'_>| Ok(1.0.into()))
        .unwrap();
    let first_run = {
        let events = events.lock().unwrap();
        let started = events
            .iter()
            .find_map(|event| match *event {
                StudyEvent::OptimizationStarted { operation, .. } => Some(operation),
                _ => None,
            })
            .expect("the run started");
        let finished = events
            .iter()
            .find_map(|event| match *event {
                StudyEvent::OptimizationFinished { operation, .. } => Some(operation),
                _ => None,
            })
            .expect("the run finished");
        assert_eq!(started, finished, "one run is one operation");
        assert!(!started.is_none());
        started
    };

    events.lock().unwrap().clear();
    study
        .optimize(|_: &mut TrialCtx<'_>| Ok(1.0.into()))
        .unwrap();
    let events = events.lock().unwrap();
    let second_run = operations(&events)[0];
    assert_ne!(first_run, second_run, "a second run is a second operation");
}

#[test]
fn the_study_open_events_carry_their_own_operation_ids() {
    let (study, events) = observed("open-operation", 1);
    let created = operations(&events.lock().unwrap())[0];
    assert!(!created.is_none(), "creating a study is an operation");

    let storage = Arc::clone(&study.storage);
    let reloaded_events = Arc::new(Mutex::new(Vec::new()));
    let collected = Arc::clone(&reloaded_events);
    let _reloaded = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .observer(Arc::new(move |event: &StudyEvent| {
            collected.lock().unwrap().push(*event);
        }))
        .load(study.id())
        .unwrap();

    let loaded = operations(&reloaded_events.lock().unwrap())[0];
    assert_ne!(created, loaded, "create and load are separate operations");
}

/// Counts the study lifecycle events a subscriber actually receives.
#[derive(Debug, Default)]
struct CountingSubscriber {
    /// Events seen on the study target.
    seen: Arc<AtomicUsize>,
    /// How many times `enabled` was consulted at all, on any target.
    ///
    /// Not part of any claim — it exists so that a failure of the
    /// `seen > 0` guard below carries the one fact that separates its two
    /// possible causes. `asked == 0` means this subscriber was never
    /// consulted, so the events went somewhere else (another thread, or a
    /// dispatcher that got there first); `asked > 0` means it was consulted
    /// and answered, and the study emitted nothing on its target. The two
    /// need entirely different investigations, and the first time this
    /// assertion fired in the wild it said neither.
    asked: Arc<AtomicUsize>,
}

impl tracing::Subscriber for CountingSubscriber {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        self.asked.fetch_add(1, Ordering::Relaxed);
        metadata.target() == "atune_core::study"
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, _event: &tracing::Event<'_>) {
        self.seen.fetch_add(1, Ordering::Relaxed);
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

/// Runs a fixed study and returns everything a caller can see of it.
fn run(name: &str) -> (usize, Vec<f64>) {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(4))
        .create(StudyConfig::new(name).with_seed(7))
        .unwrap();
    study
        .optimize(|ctx: &mut TrialCtx<'_>| {
            let dist = crate::space::Distribution::try_new_with_float(0.0, 1.0)?;
            let x = ctx.suggest("x", &dist)?.as_f64().unwrap();
            Ok(x.into())
        })
        .unwrap();
    let drawn = study
        .view()
        .unwrap()
        .all()
        .map(|trial| trial.params.get("x").unwrap().as_f64().unwrap())
        .collect();
    (study.trial_count().unwrap(), drawn)
}

/// Raises the process-global `tracing` state once, so a *scoped* subscriber
/// can be heard at all.
///
/// `tracing`'s macros consult the global max-level filter and the cached
/// per-callsite `Interest` before they consult any subscriber, and both are
/// derived from the **global** default — which, with only
/// `with_default` in play, is `NoSubscriber`. A permissive global default
/// installed once puts those two gates in a state where the scoped
/// subscribers this module relies on are actually asked.
fn open_the_global_gates() {
    struct Permissive;
    impl tracing::Subscriber for Permissive {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
        fn event(&self, _event: &tracing::Event<'_>) {}
        fn enter(&self, _span: &tracing::span::Id) {}
        fn exit(&self, _span: &tracing::span::Id) {}
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // Err means another test won the race and set one first, which is
        // just as good: what matters is that *a* global default exists.
        let _ = tracing::subscriber::set_global_default(Permissive);
    });
}

/// # Why this test opens the global gates first
///
/// The `seen > 0` guard below used to fail intermittently, and the hunt for
/// why is worth keeping, because the two obvious answers were both wrong.
///
/// It is a meta-check: the real claim is the `assert_eq!` under it, and that
/// never failed. Nothing about the study was ever wrong when it fired —
/// `dark_trials` and `lit_trials` were both 4 on every occurrence.
///
/// **Reproduction.** Rare under default features: 1 failure in 11 full
/// `--workspace` runs, and 0 in 75 targeted runs of this binary — idle,
/// under saturating CPU load, and under `--all-features`. Reliable under
/// `--no-default-features`, at roughly 3 in 20: that build has a different
/// test set, so a different test wins the race to touch these callsites
/// first, which is itself evidence about the mechanism.
///
/// **What [`CountingSubscriber::asked`] established.** It counts every
/// consultation of `enabled`, on any target. On every observed failure it
/// was `0` — the events were not being filtered out by target, they were
/// not reaching a dispatcher at all. `tracing`'s macros consult the global
/// max-level filter and the cached per-callsite `Interest` *before* any
/// subscriber, and both are process-wide state derived from the **global**
/// default, which `with_default` — a scoped dispatcher — does not set.
///
/// **Two hypotheses, measured and rejected.**
///
/// 1. A sibling test's target-filtered subscriber
///    (`telemetry::tests::Capture` or `study::loop_tests::telemetry::Seen`, which both
///    answer `false` for `atune_core::study`) poisoning the interest cache
///    with `Interest::never()`. Installing exactly such a subscriber over a
///    full `run()` first, then this one, still saw events.
/// 2. `tracing::callsite::rebuild_interest_cache()` inside the closure — the
///    API that exists for this. It made things *worse*: 8 failures in 40
///    against a 3-in-20 baseline, with `asked` then reading 1 or 2. The
///    rebuild consults this subscriber for a callsite or two and the study's
///    own events still do not, which is what recomputing the global max
///    level from `NoSubscriber` would look like.
///
/// [`open_the_global_gates`] is what the evidence pointed at instead, and it
/// holds: **0 failures in 80** consecutive `--no-default-features` runs
/// where about twelve were expected, plus 15 clean default-feature runs.
/// `asked` stays, because it is the field that turned "sometimes red" into a
/// diagnosis.
///
/// The same mechanism, and the same fix, reached `crates/atune/tests/
/// remote_telemetry.rs` afterwards: a *scoped* capture in a fresh process
/// is inaudible until something raises those gates, which there made the
/// first test of that binary fail 10 runs out of 10 under
/// `--test-threads=1`. The helper cannot be shared — they are different
/// binaries — so it is written out twice, deliberately.
#[test]
fn installing_a_subscriber_changes_nothing_a_caller_can_observe() {
    open_the_global_gates();
    let dark = run("telemetry-off");

    let seen = Arc::new(AtomicUsize::new(0));
    let asked = Arc::new(AtomicUsize::new(0));
    let subscriber = CountingSubscriber {
        seen: Arc::clone(&seen),
        asked: Arc::clone(&asked),
    };
    let lit = tracing::subscriber::with_default(subscriber, || run("telemetry-on"));

    assert!(
        seen.load(Ordering::Relaxed) > 0,
        "the subscriber really was installed, so the comparison means something \
             [DIAG asked={} thread={:?} dark_trials={} lit_trials={}]",
        asked.load(Ordering::Relaxed),
        std::thread::current().id(),
        dark.0,
        lit.0
    );
    assert_eq!(
        dark, lit,
        "telemetry is observation only: the same seed produces the same study either way"
    );
}
