//! Space growth: decisions are emitted once each, outside the growth lock.

#[cfg(feature = "system")]
use super::support::{HookedStorage, LeaseHooks};
use crate::clock::ManualClock;
#[cfg(feature = "system")]
use crate::error::Error;
use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use crate::storage::{MemStorage, OutboxPhase, Storage, TrialLifecycleStorage};
use crate::study::{Study, StudyConfig};
use crate::trial::TrialTemplate;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::space::{Open, SpacePolicy};
use crate::study::{StudyEvent, StudyObserver};
use std::sync::{OnceLock, Weak, mpsc};
use std::thread;
use std::time::Duration;

/// Diagnostic bound for a hung study, never a pass condition.
const DIAGNOSTIC: Duration = Duration::from_mins(2);

/// The open seed range of `x`.
fn seed() -> Distribution {
    Distribution::try_new_with_float(0.0, 100.0).unwrap()
}

/// A study whose open upper bound of `x` is pressed by its queued templates.
fn growing_study(storage: Arc<dyn Storage>, observer: Arc<dyn StudyObserver>, name: &str) -> Study {
    let schema = SpaceSchema::try_new([ParamSpec::try_new("x", seed()).unwrap()]).unwrap();
    let study = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .policy(
            SpacePolicy::new()
                .insert("x", Open::new_with_linear(0.0..=100.0).up())
                .unwrap(),
        )
        .observer(observer)
        .create(StudyConfig::new(name).with_seed(11).with_space(schema))
        .unwrap();
    for i in 0..24_i32 {
        let x = if i < 12 {
            99.0 + f64::from(i) * 0.05
        } else {
            f64::from(i)
        };
        let mut fixed = Assignment::new();
        fixed.insert("x", ParamValue::F64(x));
        study
            .enqueue(TrialTemplate::new_with_fixed_params(fixed))
            .unwrap();
    }
    study
}

/// Runs enough trials, ranked by `-x`, for the upper bound to grow.
fn press_the_upper_bound(study: &Study) {
    for _ in 0..80 {
        let mut ctx = study.ask().unwrap().unwrap();
        let x = ctx.suggest_declared("x").unwrap().as_f64().unwrap();
        study.tell(ctx, (-x).into()).unwrap();
    }
}

/// What a reentrant observer saw.
#[derive(Debug, Default)]
struct GrowthProbe {
    owner: OnceLock<Weak<Study>>,
    decisions: AtomicUsize,
    /// The reentrant ask: whether it ran a trial, or its error.
    reentered: Mutex<Option<Result<bool, String>>>,
}

/// One growth run whose observer calls `ask` from its first decision.
fn run_reentrant_growth() -> (usize, Option<Result<bool, String>>, usize) {
    let storage = Arc::new(MemStorage::new());
    let probe = Arc::new(GrowthProbe::default());
    let observer = {
        let probe = Arc::clone(&probe);
        move |event: &StudyEvent| {
            if !matches!(event, StudyEvent::SpaceGrowthDecided { .. })
                || probe.decisions.fetch_add(1, Ordering::SeqCst) != 0
            {
                return;
            }
            let Some(study) = probe.owner.get().and_then(Weak::upgrade) else {
                return;
            };
            let outcome = match study.ask() {
                Ok(Some(ctx)) => study
                    .tell(ctx, 0.0.into())
                    .map(|()| true)
                    .map_err(|error| error.to_string()),
                Ok(None) => Ok(false),
                Err(error) => Err(error.to_string()),
            };
            *probe
                .reentered
                .lock()
                .expect("reentry probe mutex poisoned") = Some(outcome);
        }
    };
    let study = Arc::new(growing_study(
        Arc::clone(&storage) as Arc<dyn Storage>,
        Arc::new(observer),
        "reentrant-growth-observer",
    ));
    probe.owner.set(Arc::downgrade(&study)).unwrap();
    press_the_upper_bound(&study);
    study.recover_finalizations().unwrap();
    let records = TrialLifecycleStorage::list_outbox(&*storage).unwrap();
    assert!(
        records
            .iter()
            .all(|record| record.phase == OutboxPhase::Done)
    );
    let reentered = probe
        .reentered
        .lock()
        .expect("reentry probe mutex poisoned")
        .clone();
    (
        probe.decisions.load(Ordering::SeqCst),
        reentered,
        records.len(),
    )
}

/// An observer may call `ask` from a `SpaceGrowthDecided` event: decisions
/// are delivered after the growth lock is released, so the reentrant ask
/// neither deadlocks nor fails, and its trial is recorded.
#[test]
fn an_observer_may_ask_from_a_growth_decision() {
    let (done_tx, done_rx) = mpsc::sync_channel(1);
    // A deadlocked run would never return; the thread is left behind.
    thread::spawn(move || {
        let _ = done_tx.send(run_reentrant_growth());
    });
    let (decisions, reentered, outboxes) = done_rx
        .recv_timeout(DIAGNOSTIC)
        .expect("diagnostic timeout: an observer's ask from SpaceGrowthDecided deadlocked");
    assert!(decisions > 0, "the pressed bound grew");
    assert_eq!(
        reentered,
        Some(Ok(true)),
        "the reentrant ask ran and recorded a trial"
    );
    assert_eq!(
        outboxes, 81,
        "every trial, the reentrant one included, finished"
    );
}

/// A storage error after the growth replay exists leaves it in place: the
/// next call neither loses the replay nor re-emits a decision already
/// delivered.
#[cfg(feature = "system")]
#[test]
fn a_failed_growth_read_keeps_the_replay_and_emits_nothing_twice() {
    let hooks = Arc::new(LeaseHooks::default());
    let storage = Arc::new(HookedStorage::new(&hooks));
    let decided = Arc::new(AtomicUsize::new(0));
    let observer = {
        let decided = Arc::clone(&decided);
        move |event: &StudyEvent| {
            if matches!(event, StudyEvent::SpaceGrowthDecided { .. }) {
                decided.fetch_add(1, Ordering::SeqCst);
            }
        }
    };
    let study = growing_study(
        storage as Arc<dyn Storage>,
        Arc::new(observer),
        "growth-survives-a-failed-read",
    );
    press_the_upper_bound(&study);
    let widened = study.live_distribution("x", &seed()).unwrap();
    let before = decided.load(Ordering::SeqCst);
    assert!(before > 0, "the pressed bound grew");
    assert_ne!(widened, seed());

    hooks.snapshot_failures.store(1, Ordering::SeqCst);
    let failed = study.live_distribution("x", &seed());
    assert!(
        matches!(&failed, Err(Error::Storage(message)) if message.contains("snapshot")),
        "{failed:?}"
    );
    assert_eq!(study.live_distribution("x", &seed()).unwrap(), widened);
    assert_eq!(
        decided.load(Ordering::SeqCst),
        before,
        "no growth decision is emitted twice"
    );
}
