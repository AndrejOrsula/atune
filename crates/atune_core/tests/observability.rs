//! Integration tests for typed study lifecycle observers.

use atune_core::clock::ManualClock;
use atune_core::objective::TrialCtx;
use atune_core::study::{Budget, Study, StudyConfig, StudyEvent, StudyObserver};
use atune_core::trial::TrialState;
use std::sync::{Arc, Mutex};
use std::thread;

#[test]
fn observer_receives_ordered_committed_lifecycle_events() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let collected = Arc::clone(&events);
    let observer: Arc<dyn StudyObserver> = Arc::new(move |event: &StudyEvent| {
        collected.lock().unwrap().push(*event);
    });

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .observer(observer)
        .budget(Budget::new_with_trials(1))
        .create(StudyConfig::new("observed"))
        .unwrap();
    study
        .optimize(|_: &mut TrialCtx<'_>| Ok(1.0.into()))
        .unwrap();

    let events = events.lock().unwrap();
    assert_eq!(events.len(), 5);
    assert!(matches!(events[0], StudyEvent::StudyCreated { .. }));
    assert!(matches!(
        events[1],
        StudyEvent::OptimizationStarted { parallelism: 1, .. }
    ));
    assert!(matches!(
        events[2],
        StudyEvent::TrialStateChanged {
            from: TrialState::Waiting,
            to: TrialState::Running,
            ..
        }
    ));
    assert!(matches!(
        events[3],
        StudyEvent::TrialStateChanged {
            from: TrialState::Running,
            to: TrialState::Complete,
            ..
        }
    ));
    assert!(matches!(
        events[4],
        StudyEvent::OptimizationFinished {
            succeeded: true,
            ..
        }
    ));
}

#[test]
fn observer_panic_propagates_after_trial_start_commits() {
    let committed_events = Arc::new(Mutex::new(Vec::new()));
    let collected = Arc::clone(&committed_events);
    let observer: Arc<dyn StudyObserver> = Arc::new(move |event: &StudyEvent| {
        if matches!(
            event,
            StudyEvent::TrialStateChanged {
                from: TrialState::Waiting,
                to: TrialState::Running,
                ..
            }
        ) {
            collected.lock().unwrap().push(*event);
            panic!("observer failure");
        }
    });
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .observer(observer)
        .budget(Budget::new_with_trials(1))
        .create(StudyConfig::new("panicking-observer"))
        .unwrap();

    let outcome = thread::scope(|scope| {
        scope
            .spawn(|| {
                let _ = study.ask();
            })
            .join()
    });
    assert!(
        outcome.is_err(),
        "observer panic must reach the thread join"
    );
    assert_eq!(study.trial_count().unwrap(), 1);
    assert!(matches!(
        committed_events.lock().unwrap().as_slice(),
        [StudyEvent::TrialStateChanged {
            from: TrialState::Waiting,
            to: TrialState::Running,
            ..
        }]
    ));
}
