//! The priority chain: enqueued, single-valued and replayed values before sampling.

use super::support;
use super::support::{CountingSampler, CountingStorage, WalkingSampler};
use crate::clock::ManualClock;
use crate::error::{Error, Result};
use crate::id::TrialNumber;
use crate::objective::{Outcome, TrialCtx};
use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, Scale, SpaceSchema};
use crate::study::{Budget, Study, StudyConfig};
use crate::trial::TrialTemplate;
use std::sync::Arc;
use std::sync::atomic::Ordering;

// ------------------------------------------------------- the priority chain

/// Priority step 2: an enqueued fixed parameter outranks the sampler, and is
/// persisted with the distribution the objective supplied.
#[test]
fn an_enqueued_fixed_param_wins_over_sampling() {
    let study = support::study(
        StudyConfig::new("enqueued")
            .with_seed(1)
            .with_space(support::one_param_space()),
    );

    let mut fixed = Assignment::new();
    fixed.insert("x", ParamValue::F64(0.125));
    study
        .enqueue(TrialTemplate::new_with_fixed_params(fixed))
        .unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    let enqueued = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap();
    assert_eq!(enqueued, 0.125, "the enqueued value, not a sampled one");
    study.tell(ctx, enqueued.into()).unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    let sampled = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap();
    study.tell(ctx, sampled.into()).unwrap();
    assert_ne!(sampled, 0.125, "the queue is FIFO and now empty");

    let view = study.view().unwrap();
    let first = view.get(TrialNumber::new(0)).unwrap();
    assert_eq!(first.params.get("x"), Some(&ParamValue::F64(0.125)));
    assert!(
        first.distributions.contains_key("x"),
        "the fixed value is recorded with the distribution it was suggested with"
    );
}

/// Priority step 3: a single-valued support is assigned, never sampled — the
/// sampler is not even asked.
#[test]
fn a_single_valued_distribution_is_not_sampled() {
    let sampler = Arc::new(CountingSampler::default());
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(Arc::<CountingSampler>::clone(&sampler))
        .create(StudyConfig::new("single-valued").with_seed(3))
        .unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    assert_eq!(ctx.suggest_int("k", 7..=7, Scale::Linear).unwrap(), 7);
    assert_eq!(ctx.suggest_cat("mode", &["only"]).unwrap(), 0);
    assert_eq!(
        sampler.independent.load(Ordering::SeqCst),
        0,
        "no sampler call is needed to know the only legal value"
    );

    let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap();
    assert!((0.0..=1.0).contains(&x));
    assert_eq!(
        sampler.independent.load(Ordering::SeqCst),
        1,
        "but a real support does go to the sampler"
    );
}

/// A repeat suggest **replays** the recorded value instead of resampling —
/// proven with a sampler that would answer differently every time.
#[test]
fn a_repeat_suggest_replays_the_recorded_value() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(Arc::new(WalkingSampler::default()))
        .create(StudyConfig::new("replay").with_seed(5))
        .unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    let first = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap();
    let again = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap();
    assert_eq!(first, again, "the second call must not resample");

    // Numeric bound drift is accepted, and still replays.
    let drifted = ctx.suggest_f64("x", 0.0..=2.0, Scale::Linear).unwrap();
    assert_eq!(drifted, first);

    // A fresh name does move the walking sampler on, so the test above was
    // not merely observing a constant sampler.
    let other = ctx.suggest_f64("y", 0.0..=1.0, Scale::Linear).unwrap();
    assert_ne!(other, first);
}

/// A categorical choice-set change is rejected; a log-flag change too.
#[test]
fn an_incompatible_repeat_suggest_is_rejected() {
    let study = support::study(StudyConfig::new("incompatible").with_seed(7));
    let mut ctx = study.ask().unwrap().unwrap();

    ctx.suggest_cat("opt", &["adam", "sgd"]).unwrap();
    let err = ctx
        .suggest_cat("opt", &["adam", "sgd", "rmsprop"])
        .unwrap_err();
    assert!(
        matches!(&err, Error::Incompatible { param, .. } if param == "opt"),
        "got {err:?}"
    );

    ctx.suggest_f64("lr", 0.1..=1.0, Scale::Linear).unwrap();
    let err = ctx.suggest_f64("lr", 0.1..=1.0, Scale::Log).unwrap_err();
    assert!(matches!(err, Error::Incompatible { .. }), "got {err:?}");
}

/// The whole chain in order, including the relative sample landing in storage
/// as **one** batch write rather than one write per suggest
/// (the Optuna chattiness fix).
#[test]
fn one_batch_write_covers_the_whole_relative_sample() {
    let counting = Arc::new(CountingStorage::new());
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("a", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ParamSpec::try_new("b", Distribution::try_new_with_int(1, 9).unwrap()).unwrap(),
        ParamSpec::try_new("c", Distribution::new_with_boolean()).unwrap(),
    ])
    .unwrap();
    let study = Study::builder()
        .storage(Arc::<CountingStorage>::clone(&counting))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(StudyConfig::new("batched").with_seed(11).with_space(space))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let a = ctx.suggest_f64("a", 0.0..=1.0, Scale::Linear)?;
            let b = ctx.suggest_int("b", 1..=9, Scale::Linear)?;
            let c = ctx.suggest_bool("c")?;
            #[expect(clippy::cast_precision_loss, reason = "b is in 1..=9")]
            let scalar = a + b as f64;
            Ok(f64::from(i32::from(c)).mul_add(0.5, scalar).into())
        })
        .unwrap();

    assert_eq!(
        counting.write_params.load(Ordering::SeqCst),
        1,
        "three suggests, one parameter write"
    );
    // Read before the assertions below, which sync themselves.
    let syncs = counting.syncs.load(Ordering::SeqCst);
    assert_eq!(
        syncs, 2,
        "one sync at ask, one when the trial ends — no per-suggest re-read"
    );
    let trial = study
        .view()
        .unwrap()
        .get(TrialNumber::new(0))
        .cloned()
        .unwrap();
    assert_eq!(trial.params.len(), 3);
    assert_eq!(trial.distributions.len(), 3);
}

/// Every value a suggest returns lies in the support it was asked for, across
/// every distribution kind and both scales.
#[test]
fn every_suggested_value_is_in_its_support() {
    let study = support::study(StudyConfig::new("supports").with_seed(13));
    for _ in 0..16 {
        let mut ctx = study.ask().unwrap().unwrap();
        let linear = ctx.suggest_f64("f", -2.0..=3.5, Scale::Linear).unwrap();
        let logarithmic = ctx.suggest_f64("l", 1e-5..=1e-1, Scale::Log).unwrap();
        let integer = ctx.suggest_int("i", -4..=9, Scale::Linear).unwrap();
        let log_integer = ctx.suggest_int("g", 1..=512, Scale::Log).unwrap();
        let choice = ctx.suggest_cat("c", &["a", "b", "c"]).unwrap();
        let _ = ctx.suggest_bool("t").unwrap();
        assert!((-2.0..=3.5).contains(&linear), "{linear}");
        assert!((1e-5..=1e-1).contains(&logarithmic), "{logarithmic}");
        assert!((-4..=9).contains(&integer), "{integer}");
        assert!((1..=512).contains(&log_integer), "{log_integer}");
        assert!(choice < 3, "{choice}");
        study.tell(ctx, linear.into()).unwrap();
    }
}
