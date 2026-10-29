//! Cooperative stops: a handle's `StopHandle` and an opt-in target value end
//! a study through `ask` returning `Ok(None)`, so no trial is created and
//! failed to carry the signal — the cost of ending a study by returning
//! `Error::SpaceExhausted` from a sampler.

#![expect(clippy::unwrap_used, reason = "tests may panic")]

use atune_core::clock::ManualClock;
use atune_core::error::{Error, Result};
use atune_core::objective::TrialCtx;
use atune_core::space::Scale;
use atune_core::storage::{MemStorage, Storage};
use atune_core::study::{Budget, Direction, Study, StudyConfig};
use atune_core::trial::TrialState;
use std::sync::Arc;

fn builder(storage: &Arc<dyn Storage>, trials: u64) -> atune_core::study::StudyBuilder {
    Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .storage(Arc::clone(storage))
        .budget(Budget::new_with_trials(trials))
}

fn states(study: &Study) -> Vec<TrialState> {
    let mut trials: Vec<_> = study.view().unwrap().all().cloned().collect();
    trials.sort_by_key(|trial| trial.number.get());
    trials.into_iter().map(|trial| trial.state).collect()
}

#[test]
fn a_stop_from_the_objective_ends_the_study_without_a_failed_trial() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let study = builder(&storage, 100)
        .create(StudyConfig::new("stop").with_seed(1))
        .unwrap();
    let stop = study.stop_handle();
    assert!(!stop.is_stopped());
    study
        .optimize(move |ctx: &mut TrialCtx<'_>| {
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            if ctx.meta().number.get() == 4 {
                stop.stop();
            }
            Ok(x.into())
        })
        .unwrap();
    assert_eq!(states(&study), [TrialState::Complete; 5]);
    assert!(study.stop_handle().is_stopped());

    // A stopped handle stays stopped; a freshly loaded handle does not.
    study
        .optimize(|_ctx: &mut TrialCtx<'_>| Ok(0.0.into()))
        .unwrap();
    assert_eq!(study.trial_count().unwrap(), 5);
    let resumed = builder(&storage, 7).load(study.id()).unwrap();
    resumed
        .optimize(|ctx: &mut TrialCtx<'_>| {
            Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into())
        })
        .unwrap();
    assert_eq!(resumed.trial_count().unwrap(), 7);
}

#[test]
fn a_target_value_stops_at_the_first_trial_that_reaches_it() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let study = builder(&storage, 200)
        .target_value(0.05)
        .create(StudyConfig::new("target").with_seed(7))
        .unwrap();
    let objective = |ctx: &mut TrialCtx<'_>| -> Result<_> {
        Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into())
    };
    study.optimize(objective).unwrap();

    let mut trials: Vec<_> = study.view().unwrap().completed().cloned().collect();
    trials.sort_by_key(|trial| trial.number.get());
    assert!(trials.len() < 200, "the target must stop the study early");
    let (last, earlier) = trials.split_last().unwrap();
    assert!(last.single_objective_value().unwrap() <= 0.05);
    assert!(
        earlier
            .iter()
            .all(|trial| trial.single_objective_value().unwrap() > 0.05),
        "the study stops at the first trial that reaches the target"
    );
    assert_eq!(study.trial_count().unwrap(), trials.len());

    // Resuming a study that already met its target starts no trial.
    let resumed = builder(&storage, 200)
        .target_value(0.05)
        .load(study.id())
        .unwrap();
    resumed.optimize(objective).unwrap();
    assert_eq!(resumed.trial_count().unwrap(), trials.len());
}

#[test]
fn an_infeasible_best_does_not_meet_the_target() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let study = builder(&storage, 12)
        .target_value(10.0)
        .create(
            StudyConfig::new("target-feasibility")
                .with_seed(3)
                .with_directions([Direction::Maximize])
                .unwrap(),
        )
        .unwrap();
    // Every trial beats the target but violates its constraint.
    study
        .optimize(|ctx: &mut TrialCtx<'_>| {
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            ctx.record_constraints(&[1.0])?;
            Ok((100.0 + x).into())
        })
        .unwrap();
    assert_eq!(study.trial_count().unwrap(), 12);
}

#[test]
fn a_target_needs_a_finite_value_and_one_objective() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let refused = builder(&storage, 1)
        .target_value(f64::NAN)
        .create(StudyConfig::new("nan-target"))
        .unwrap_err();
    assert!(matches!(refused, Error::OutOfRange { .. }), "{refused:?}");

    let two = StudyConfig::new("two-objectives")
        .with_directions([Direction::Minimize, Direction::Minimize])
        .unwrap();
    let refused = builder(&storage, 1)
        .target_value(1.0)
        .create(two)
        .unwrap_err();
    assert!(matches!(refused, Error::Conflict(_)), "{refused:?}");
}
