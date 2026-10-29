//! FIX D — the resume dispatch is idempotent and de-duplicated, so two
//! workers finishing near-simultaneously (whose pure `decide_resume` both
//! name the same best paused trial) resume it **exactly once**, never as a
//! double run and never as a spurious error.

use super::Study;
use crate::clock::ManualClock;
use crate::error::Error;
use crate::study::{Budget, Direction, StudyConfig, StudyEvent};
use crate::trial::TrialState;
use std::sync::{Arc, Mutex};

fn study() -> Study {
    Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(4))
        .create(
            StudyConfig::new("resume-idem")
                .with_seed(1)
                .with_directions([Direction::Maximize])
                .unwrap(),
        )
        .unwrap()
}

#[test]
fn a_double_resume_wakes_a_paused_trial_exactly_once() {
    let study = study();

    // Create a trial and pause it (as a scheduler's Decision::Pause would).
    let ctx = study.ask().unwrap().expect("a fresh trial");
    let paused = ctx.meta().id;
    study.tell_paused(ctx).unwrap();

    // Two ResumeTrial commands for the same paused trial — the doubled command
    // a TOCTOU race produces — enqueue it once, not twice (the FIX D dedup).
    study.resume_command(paused).unwrap();
    study.resume_command(paused).unwrap();
    assert_eq!(
        study.lock_resume_queue().unwrap().len(),
        1,
        "the doubled resume command is de-duplicated to a single queue entry"
    );

    // The wake is a single atomic Paused -> Running transition.
    let resumed = study
        .try_resume(0)
        .unwrap()
        .expect("the paused trial is resumed");
    assert_eq!(
        resumed.meta().id,
        paused,
        "the queued trial is the one woken"
    );

    // A further resume command for the now-Running trial is the benign
    // double-resume race: a clean no-op, not an error, and it does not
    // re-enqueue (so no double run).
    study.resume_command(paused).unwrap();
    assert!(
        study.lock_resume_queue().unwrap().is_empty(),
        "a resume for an already-running target is skipped, not re-enqueued"
    );

    study.tell(resumed, 0.5.into()).unwrap();

    // A resume naming the now-Complete trial — a scheduler *bug*, not a race —
    // is still refused loudly (the contract the loop tests pin).
    let err = study.resume_command(paused).unwrap_err();
    assert!(
        matches!(err, Error::Scheduler(ref m) if m.contains("ResumeTrial") && m.contains("not Paused")),
        "a terminal resume target is refused: {err:?}"
    );
}

#[test]
fn a_successful_resume_emits_its_committed_transition_immediately() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let collected = Arc::clone(&events);
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .observer(Arc::new(move |event: &StudyEvent| {
            collected.lock().unwrap().push(*event);
        }))
        .budget(Budget::new_with_trials(2))
        .create(StudyConfig::new("observed-resume"))
        .unwrap();

    let ctx = study.ask().unwrap().expect("a fresh trial");
    let paused = ctx.meta().id;
    study.tell_paused(ctx).unwrap();
    events.lock().unwrap().clear();

    study.resume_command(paused).unwrap();
    let _resumed = study.try_resume(0).unwrap().expect("a resumed trial");

    assert!(events.lock().unwrap().iter().any(|event| matches!(
        event,
        StudyEvent::TrialStateChanged {
            trial,
            from: TrialState::Paused,
            to: TrialState::Running,
            ..
        } if *trial == paused
    )));
}

#[test]
fn the_lenient_slot_driven_enqueue_never_errors_on_a_non_paused_target() {
    let study = study();

    // A completed trial is not a valid resume target, but the slot-driven path
    // reads its candidates from a live view of the paused set, so a target that
    // has since finished is a benign race — skipped silently, never an error
    // (unlike the strict on_trial_end resume_command).
    let ctx = study.ask().unwrap().expect("a fresh trial");
    let done = ctx.meta().id;
    study.tell(ctx, 0.5.into()).unwrap();

    study.enqueue_resume_if_paused(done).unwrap();
    assert!(
        study.lock_resume_queue().unwrap().is_empty(),
        "a non-paused slot-driven candidate is skipped, not queued"
    );
}
