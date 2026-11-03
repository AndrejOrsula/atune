//! How an optimize worker retries an `ask` refused before any objective ran:
//! a lost race counts toward a cap that a started trial resets, and
//! backpressure backs off.

use super::support::{HookedStorage, LeaseHooks};
use crate::clock::ManualClock;
use crate::error::{Error, Result};
use crate::objective::{Outcome, TrialCtx};
use crate::study::{Budget, Study, StudyConfig};
use crate::trial::TrialState;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Consecutive lost ask races one worker outlasts
/// (`MAX_CONSECUTIVE_LOST_RACES` in `study/handle/optimize.rs`).
const TOLERATED_LOST_RACES: usize = 64;

/// A sequential study of `trials` trials whose first reservations answer
/// `script` (`None` passes a reservation through), with its hooks.
fn scripted_study(
    name: &str,
    trials: u64,
    script: impl IntoIterator<Item = Option<Error>>,
) -> (Study, Arc<LeaseHooks>) {
    let hooks = Arc::new(LeaseHooks::default());
    hooks
        .reserve_script
        .lock()
        .expect("reservation script mutex poisoned")
        .extend(script);
    let study = Study::builder()
        .storage(Arc::new(HookedStorage::new(&hooks)))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(trials))
        .create(StudyConfig::new(name))
        .unwrap();
    (study, hooks)
}

/// `count` reservations refused as lost races.
fn lost_races(count: usize) -> impl Iterator<Item = Option<Error>> {
    (0..count).map(|_| Some(Error::LostRace))
}

/// `count` reservations refused with backpressure.
fn refusals(count: usize) -> impl Iterator<Item = Option<Error>> {
    (0..count).map(|_| Some(Error::Backpressure("injected: seam busy".into())))
}

/// How many of `study`'s trials completed.
fn completed(study: &Study) -> usize {
    study
        .view()
        .unwrap()
        .all()
        .filter(|trial| trial.state == TrialState::Complete)
        .count()
}

/// How many scripted reservation answers are still unserved.
fn unserved(hooks: &LeaseHooks) -> usize {
    hooks
        .reserve_script
        .lock()
        .expect("reservation script mutex poisoned")
        .len()
}

/// A worker outlasts exactly the tolerated run of lost races, and a started
/// trial resets that count, so a second full run is outlasted too.
#[test]
fn a_started_trial_resets_the_tolerated_lost_races() {
    let script = lost_races(TOLERATED_LOST_RACES)
        .chain([None])
        .chain(lost_races(TOLERATED_LOST_RACES))
        .chain([None]);
    let (study, hooks) = scripted_study("lost-races-reset", 2, script);

    study
        .optimize(|_: &mut TrialCtx<'_>| -> Result<Outcome> { Ok(1.0.into()) })
        .unwrap();

    assert_eq!(completed(&study), 2);
    assert_eq!(unserved(&hooks), 0, "every scripted reservation was asked");
}

/// One lost race past the tolerated run ends optimize with that race, before
/// any trial exists.
#[test]
fn one_lost_race_past_the_tolerated_run_ends_optimize() {
    let (study, hooks) = scripted_study(
        "lost-races-exceeded",
        1,
        lost_races(TOLERATED_LOST_RACES + 1).chain([None]),
    );

    let error = study
        .optimize(|_: &mut TrialCtx<'_>| -> Result<Outcome> { Ok(1.0.into()) })
        .expect_err("the cap is exceeded");

    assert!(matches!(error, Error::LostRace), "got {error:?}");
    assert_eq!(study.trial_count().unwrap(), 0);
    assert_eq!(unserved(&hooks), 1, "no ask follows the fatal race");
}

/// Backpressure between lost races does not count as one of them.
#[test]
fn backpressure_does_not_count_as_a_lost_race() {
    let script = lost_races(TOLERATED_LOST_RACES - 1)
        .chain(refusals(1))
        .chain(lost_races(1))
        .chain([None]);
    let (study, hooks) = scripted_study("backpressure-not-lost", 1, script);

    study
        .optimize(|_: &mut TrialCtx<'_>| -> Result<Outcome> { Ok(1.0.into()) })
        .unwrap();

    assert_eq!(completed(&study), 1);
    assert_eq!(unserved(&hooks), 0);
}

/// Backpressure between lost races does not reset their count either.
#[test]
fn backpressure_does_not_reset_the_lost_races() {
    let script = lost_races(TOLERATED_LOST_RACES)
        .chain(refusals(1))
        .chain(lost_races(1))
        .chain([None]);
    let (study, _hooks) = scripted_study("backpressure-no-reset", 1, script);

    let error = study
        .optimize(|_: &mut TrialCtx<'_>| -> Result<Outcome> { Ok(1.0.into()) })
        .expect_err("the cap is exceeded");

    assert!(matches!(error, Error::LostRace), "got {error:?}");
    assert_eq!(study.trial_count().unwrap(), 0);
}

/// Repeated backpressure first yields and then sleeps for a doubling interval
/// up to its cap, so 40 consecutive refusals wait at least the 252.75 ms the
/// schedule adds up to (eight yields, then 50 µs doubling to 6.4 ms, then
/// 24 sleeps of 10 ms) before the trial runs.
#[test]
fn repeated_backpressure_sleeps_a_growing_interval() {
    let (study, hooks) = scripted_study("backpressure-backoff", 1, refusals(40).chain([None]));

    let started = Instant::now();
    study
        .optimize(|_: &mut TrialCtx<'_>| -> Result<Outcome> { Ok(1.0.into()) })
        .unwrap();
    let waited = started.elapsed();

    assert_eq!(completed(&study), 1);
    assert_eq!(unserved(&hooks), 0);
    assert!(
        waited >= Duration::from_micros(252_750),
        "40 refusals waited only {waited:?}"
    );
}
