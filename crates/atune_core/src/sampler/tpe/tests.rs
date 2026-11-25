//! TPE's correctness oracle.
//!
//! The point of this module is not "TPE compiles" — it is that TPE **searches
//! better than random**, that the reason it does is pinned by focused tests
//! (the split, the density-ratio direction, the argmax), that the constant
//! liar is really wired through the loop, and that a torn-down study resumes
//! identically. The heavy tests run sequentially with a fixed seed, so they are
//! deterministic computations rather than statistical flukes.

#![expect(
    clippy::cast_precision_loss,
    clippy::needless_pass_by_value,
    reason = "tests average small counts and take spaces by value for readability"
)]
#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

use super::super::joint::{DimSpec, JointParzen};
use super::super::motpe;
use super::super::parzen::Bandwidth;
use super::{Draw, Observation, ParamEstimator, Tpe};
use crate::clock::ManualClock;
use crate::error::Result;
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::objective::{Outcome, TrialCtx};
use crate::pareto::ViolationRank;
use crate::sampler::{Random, Sampler};
use crate::space::{Assignment, Distribution, Open, ParamSpec, ParamValue, Scale, SpaceSchema};
use crate::storage::MemStorage;
use crate::study::{Budget, Direction, Study, StudyConfig};
#[cfg(feature = "system")]
use crate::test_support::TempDir;
use crate::trial::{FrozenTrial, TrialMeta, TrialState};
use crate::view::StudyView;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use std::f64::consts;
use std::sync::Arc;

const STUDY: StudyId = StudyId::new(1);

fn violation_rank(values: &[f64]) -> ViolationRank {
    ViolationRank::from_constraints(values)
}

/// The earlier default sampler: [`Tpe::new`] with the six promoted modelling
/// settings (multivariate, discrete kernels, log scoring, linear split,
/// Optuna bandwidths, sharpening) turned off, which reproduces its seeded
/// output bit for bit.
const fn legacy() -> Tpe {
    Tpe::new()
        .with_multivariate(false)
        .with_discrete_kernels(false)
        .with_log_scoring(false)
        .with_linear_split(false)
        .with_optuna_bandwidth(false)
        .with_sharpening(false)
}

// ------------------------------------------------------------- construction

fn meta(number: u64, seed: u64) -> TrialMeta {
    TrialMeta::new_with_study_seed(TrialId::new(number + 1), TrialNumber::new(number), seed)
}

/// A completed trial recording a single float parameter and an objective.
fn completed(number: u64, name: &str, dist: &Distribution, x: f64, objective: f64) -> FrozenTrial {
    let mut trial = FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
    trial.state = TrialState::Complete;
    trial.params.insert(name, ParamValue::F64(x));
    trial.distributions.insert(name.to_owned(), dist.clone());
    trial.values = Some(vec![objective]);
    trial
}

/// A running trial recording a single float parameter and no objective yet.
fn running(number: u64, name: &str, dist: &Distribution, x: f64) -> FrozenTrial {
    let mut trial = FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
    trial.state = TrialState::Running;
    trial.params.insert(name, ParamValue::F64(x));
    trial.distributions.insert(name.to_owned(), dist.clone());
    trial
}

// ================================================================= UNIT: split

/// The good/bad split must put the **best** trials in the good set, and both
/// sets must be non-empty once there are at least two trials.
#[test]
fn split_point_grows_sub_linearly_and_keeps_both_sets_nonempty() {
    // ceil(0.25 * sqrt(n)), clamped to [1, n-1].
    assert_eq!(super::split_point(0, 0.25), 0);
    assert_eq!(super::split_point(1, 0.25), 1);
    assert_eq!(
        super::split_point(2, 0.25),
        1,
        "sqrt(2)*0.25≈0.35 -> ceil 1"
    );
    assert_eq!(super::split_point(16, 0.25), 1, "sqrt(16)*0.25 = 1");
    assert_eq!(
        super::split_point(100, 0.25),
        3,
        "sqrt(100)*0.25 = 2.5 -> 3"
    );
    assert_eq!(super::split_point(400, 0.25), 5, "sqrt(400)*0.25 = 5");
    // Sub-linear: doubling n does not double n_good.
    assert!(super::split_point(200, 0.25) < 2 * super::split_point(100, 0.25));
    // Always leaves at least one bad trial.
    for n in 2..500 {
        let g = super::split_point(n, 0.25);
        assert!(g >= 1 && g < n, "n={n} g={g}");
    }
}

/// The sub-linear split is the *uncapped* form of Optuna's
/// `hyperopt_default_gamma`, `min(ceil(0.25·√n), 25)`: atune's earlier
/// default, which every `with_*(false)` builder restores bit for bit,
/// never had the cap. The two agree while `ceil(gamma·√n) ≤ 25`, that is up to
/// `n = (25 / gamma)²`: 10,000 ranked observations at the default `gamma`,
/// 625 at `gamma = 1`.
#[test]
fn split_point_is_hyperopt_default_gamma_without_its_cap() {
    assert_eq!(super::split_point(10_000, 0.25), 25, "0.25·√10,000 = 25");
    assert_eq!(
        super::split_point(10_001, 0.25),
        26,
        "Optuna caps this at 25"
    );
    assert_eq!(super::split_point(1_000_000, 0.25), 250);
    assert_eq!(super::split_point(625, 1.0), 25);
    assert_eq!(
        super::split_point(626, 1.0),
        26,
        "Optuna's rule has no factor"
    );
    // Below the cap, the integer form of `ceil(0.25·√n)`: the least `k` with
    // `16·k² ≥ n`.
    for n in 2..=10_000_usize {
        let mut k = 0;
        while 16 * k * k < n {
            k += 1;
        }
        assert_eq!(super::split_point(n, 0.25), k.clamp(1, n - 1), "n={n}");
    }
}

/// The linear split, on by default, is Optuna's `default_gamma`,
/// `min(ceil(0.1·n), 25)`, clamped like the `gamma` rule so both sets stay
/// non-empty.
#[test]
fn linear_split_point_is_optunas_capped_tenth() {
    assert_eq!(super::linear_split_point(0), 0);
    assert_eq!(super::linear_split_point(1), 1);
    assert_eq!(super::linear_split_point(2), 1, "ceil(0.2) = 1");
    assert_eq!(super::linear_split_point(10), 1, "ceil(1.0) = 1");
    assert_eq!(super::linear_split_point(11), 2, "ceil(1.1) = 2");
    assert_eq!(super::linear_split_point(100), 10);
    assert_eq!(super::linear_split_point(241), 25, "ceil(24.1) = 25");
    assert_eq!(super::linear_split_point(250), 25);
    assert_eq!(super::linear_split_point(100_000), 25, "the cap");
    for n in 2..1000 {
        let g = super::linear_split_point(n);
        assert!(g >= 1 && g < n, "n={n} g={g}");
        assert_eq!(g, n.div_ceil(10).min(25), "n={n}");
    }
}

/// Every `gamma` a caller can hand [`Tpe::with_gamma`] keeps both sets
/// non-empty — the invariant the whole acquisition rests on.
///
/// `with_gamma` takes a bare `f64` and its documentation promises the value is
/// "clamped into `(0, 1]`". `f64::clamp` propagates `NaN`, and `NaN as usize`
/// is `0`, so a `NaN` used to produce an **empty good set**: `l(x)` would be
/// its prior alone while `g(x)` held every observation, and maximizing
/// `log l − log g` would search away from everything learned so far — a
/// sampler that still runs, still returns values in support, and quietly
/// optimizes backwards.
#[test]
fn no_gamma_a_caller_can_pass_collapses_the_split() {
    for gamma in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        -1.0,
        1.0,
        1e300,
        f64::MIN_POSITIVE,
    ] {
        for n in [2_usize, 3, 10, 100, 499] {
            let g = super::split_point(n, gamma);
            assert!(
                g >= 1 && g < n,
                "gamma={gamma} n={n} produced g={g}: one of the two sets is empty"
            );
        }
    }
}

/// Infallible builders retain their public shape, but invalid configuration is
/// refused at every fallible sampler entry point before any model or draw work.
#[test]
fn invalid_tpe_configuration_is_rejected_at_use() {
    let space = sphere_space();
    let view = StudyView::new(STUDY, vec![Direction::Minimize], Some(space.clone()));
    let trial = meta(0, 42);
    let dist = Distribution::try_new_with_float(-5.0, 5.0).unwrap();

    for sampler in [
        Tpe::new().with_gamma(f64::NAN),
        Tpe::new().with_gamma(0.0),
        Tpe::new().with_gamma(1.5),
        Tpe::new().with_prior_weight(f64::INFINITY),
        Tpe::new().with_prior_weight(0.0),
    ] {
        let _ = sampler.infer_relative_space(&view).unwrap_err();
        let _ = sampler.sample_relative(&view, &trial, &space).unwrap_err();
        let _ = sampler
            .sample_independent(&view, &trial, "x", &dist)
            .unwrap_err();
    }

    // Zero is normalized by the existing infallible candidate builder, and a
    // deliberately huge count remains accepted because startup sampling does
    // not allocate or iterate over candidates.
    let normalized = Tpe::new().with_ei_candidates(0);
    normalized.sample_relative(&view, &trial, &space).unwrap();
    let intentional = Tpe::new().with_ei_candidates(usize::MAX);
    intentional.sample_relative(&view, &trial, &space).unwrap();
}

/// The direction normalization: minimize keeps the value, maximize flips it, so
/// "smaller loss is better" holds for both.
#[test]
fn loss_normalization_respects_direction() {
    assert_eq!(super::normalize_loss(3.0, Direction::Minimize), 3.0);
    assert_eq!(super::normalize_loss(3.0, Direction::Maximize), -3.0);
    // A better maximize value is a smaller loss.
    assert!(
        super::normalize_loss(10.0, Direction::Maximize)
            < super::normalize_loss(2.0, Direction::Maximize)
    );
}

// ================================================================ UNIT: weights

/// The recency ramp: flat ones below 25, then a rising ramp with the newest 25
/// pinned at full weight — Optuna's `default_weights`.
#[test]
fn recency_weights_ramp_up_towards_the_present() {
    assert_eq!(super::recency_weights(0), [] as [f64; 0]);
    assert_eq!(super::recency_weights(5), vec![1.0; 5]);
    assert_eq!(super::recency_weights(24), vec![1.0; 24]);

    let w = super::recency_weights(60);
    assert_eq!(w.len(), 60);
    // Non-decreasing (older trials weigh no more than newer ones).
    for pair in w.windows(2) {
        assert!(pair[1] >= pair[0] - 1e-12, "weights must not decrease");
    }
    // The oldest starts near 1/n; the newest 25 are exactly 1.
    assert!((w[0] - 1.0 / 60.0).abs() < 1e-12, "oldest weight is 1/n");
    for &recent in &w[35..] {
        assert_eq!(recent, 1.0, "the newest 25 are held at full weight");
    }
}

// ============================================================ UNIT: density ratio

/// THE SIGN TEST. The acquisition is `log l − log g` with the **good** density
/// in the numerator: a point that looks like the good trials must score higher
/// than one that looks like the bad trials. A flipped ratio would reverse this
/// while still running — the classic silent TPE bug.
#[test]
fn density_ratio_prefers_the_good_region_not_the_bad_one() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    // Good trials cluster near 0.2, bad ones near 0.8.
    let good: Vec<(Draw, f64)> = (0..20).map(|_| (Draw::Unit(0.2), 1.0)).collect();
    let bad: Vec<(Draw, f64)> = (0..20).map(|_| (Draw::Unit(0.8), 1.0)).collect();
    let estimator = ParamEstimator::new(&dist, &good, &bad, 1.0, 0.01);

    let score_good_region = estimator.score(Draw::Unit(0.2));
    let score_bad_region = estimator.score(Draw::Unit(0.8));
    assert!(
        score_good_region > score_bad_region,
        "the good region ({score_good_region}) must outscore the bad ({score_bad_region})"
    );
    // And it is strictly positive where the good density dominates.
    assert!(score_good_region > 0.0, "good region should have l > g");
    assert!(score_bad_region < 0.0, "bad region should have g > l");
}

/// The categorical acquisition points at the category the good trials chose.
#[test]
fn categorical_density_ratio_prefers_the_good_category() {
    let dist = Distribution::try_new_with_categorical_labels(["a", "b", "c"]).unwrap();
    // Good trials chose category 0; bad trials chose category 2.
    let good: Vec<(Draw, f64)> = (0..10).map(|_| (Draw::Cat(0), 1.0)).collect();
    let bad: Vec<(Draw, f64)> = (0..10).map(|_| (Draw::Cat(2), 1.0)).collect();
    let estimator = ParamEstimator::new(&dist, &good, &bad, 1.0, 0.01);
    assert!(estimator.score(Draw::Cat(0)) > estimator.score(Draw::Cat(2)));
}

// ============================================================ UNIT: model + argmax

/// The whole per-group pipeline — split, weight, build, sample candidates, pick
/// the argmax — must land the sample near the region the good trials occupy.
/// A wrong split or a flipped argmax would land it near the bad region instead.
#[test]
fn model_group_samples_near_the_good_region() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let name = "x";
    // 40 observations: objective is minimized near x = 0.25, worst near x = 0.9.
    let mut obs = Vec::new();
    for k in 0..40_u64 {
        let x = f64::from(u32::try_from(k).unwrap()) / 40.0;
        let objective = (x - 0.25).powi(2);
        obs.push(Observation {
            number: k,
            loss: objective,
            losses: vec![objective],
            violation: ViolationRank::ZERO,
            coords: BTreeMap::from([(name.to_owned(), Draw::Unit(x))]),
            pending: false,
            moved: false,
        });
    }
    let tpe = Tpe::new().with_ei_candidates(64);
    let params = [(name, &dist)];
    let values = tpe.model_group(&params, obs, &meta(1000, 7)).unwrap();
    let x = values[0].1.as_f64().unwrap();
    assert!(
        (x - 0.25).abs() < 0.25,
        "argmax should sit near the good region 0.25, got {x}"
    );
    assert!(x < 0.6, "and nowhere near the bad region 0.9");
}

// ============================================================ UNIT: decomposition

/// Group decomposition partitions parameters by which trials recorded them:
/// parameters that always co-occur share a group, others split off.
#[test]
fn decompose_partitions_parameters_by_co_occurrence() {
    let f = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);

    // Trials 0,1 record {a, b}; trials 2,3 record {a, c}. So `a` appears in all
    // four, `b` only in 0,1, `c` only in 2,3.
    let with = |number: u64, names: &[&str]| {
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = TrialState::Complete;
        trial.values = Some(vec![0.0]);
        for name in names {
            trial.params.insert(*name, ParamValue::F64(0.5));
            trial.distributions.insert((*name).to_owned(), f.clone());
        }
        trial
    };
    view.upsert(with(0, &["a", "b"]));
    view.upsert(with(1, &["a", "b"]));
    view.upsert(with(2, &["a", "c"]));
    view.upsert(with(3, &["a", "c"]));

    let params = [("a", &f), ("b", &f), ("c", &f)];
    let groups = super::decompose(&params, &view);
    // `a` (in all trials) is alone; `b` (trials 0,1) and `c` (trials 2,3) each
    // form their own group.
    assert_eq!(groups.len(), 3, "three distinct co-occurrence signatures");
    assert!(groups.contains(&vec!["a".to_owned()]), "a is its own group");
    assert!(groups.contains(&vec!["b".to_owned()]));
    assert!(groups.contains(&vec!["c".to_owned()]));

    // When every trial records both, they share one group.
    let mut view2 = StudyView::new(STUDY, vec![Direction::Minimize], None);
    view2.upsert(with(0, &["a", "b"]));
    view2.upsert(with(1, &["a", "b"]));
    let groups2 = super::decompose(&[("a", &f), ("b", &f)], &view2);
    let [group] = groups2.as_slice() else {
        panic!("co-occurring parameters share a group");
    };
    assert_eq!(group, &vec!["a".to_owned(), "b".to_owned()]);
}

// ===================================================== PENDING AWARENESS / LIAR

/// THE CONSTANT-LIAR TEST, with real pending trials in the view. Imputing the
/// running trials with the worst objective must **repel** the next sample from
/// where the workers are already looking. Proven by sampling the same trial
/// with and without the pending trials present and showing the sample moves.
#[test]
fn constant_liar_repels_the_sample_from_pending_trials() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();

    // History: objective = x, minimized, so the good region is small x. Without
    // any pending trial, TPE proposes a small x.
    let mut base = StudyView::new(STUDY, vec![Direction::Minimize], Some(space.clone()));
    for k in 0..30_u64 {
        let x = f64::from(u32::try_from(k).unwrap()) / 30.0;
        base.upsert(completed(k, "x", &dist, x, x));
    }

    // Engage TPE immediately (skip the startup phase) so the history above is
    // what drives the sample.
    let tpe = Tpe::new().with_startup_trials(0).with_ei_candidates(64);
    let probe = meta(1000, 42);

    let without = tpe
        .sample_relative(&base, &probe, &space)
        .unwrap()
        .get("x")
        .and_then(ParamValue::as_f64)
        .unwrap();

    // Now flood the good region (small x) with running trials.
    let mut crowded = base.clone();
    for k in 0..15_u64 {
        crowded.upsert(running(100 + k, "x", &dist, 0.03));
    }
    let with = tpe
        .sample_relative(&crowded, &probe, &space)
        .unwrap()
        .get("x")
        .and_then(ParamValue::as_f64)
        .unwrap();

    assert_ne!(with, without, "the liar must change the sample");
    assert!(
        with > without,
        "the liar must repel the sample away from the crowded region \
         (with = {with}, without = {without})"
    );

    // With the liar disabled, the pending trials are invisible and the sample
    // is unchanged — the control that proves the effect is the liar.
    let no_liar = tpe.with_constant_liar(false);
    let ignored = no_liar
        .sample_relative(&crowded, &probe, &space)
        .unwrap()
        .get("x")
        .and_then(ParamValue::as_f64)
        .unwrap();
    assert_eq!(
        ignored, without,
        "with the liar off, pending trials are ignored"
    );
}

// ===================================================== SUPPORT / SHAPE (loop-free)

fn sampled_support_study(space: SpaceSchema) -> Study {
    let study = Study::builder()
        .sampler(Arc::new(Tpe::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(60))
        .create(StudyConfig::new("support").with_seed(7).with_space(space))
        .unwrap();
    study
        .optimize(|ctx| {
            let cont = ctx.suggest_f64("cont", -2.5..=6.0, Scale::Linear)?;
            ctx.suggest_f64("log", 1e-5..=1e-1, Scale::Log)?;
            // The stepped grid has no `suggest_f64` sugar, so ask for it with the
            // exact distribution the space declares.
            ctx.suggest(
                "step",
                &Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0)?,
            )?;
            ctx.suggest_int("ints", -7..=7, Scale::Linear)?;
            ctx.suggest_int("intlog", 1..=1024, Scale::Log)?;
            ctx.suggest_cat("cat", &["adam", "sgd", "rms"])?;
            ctx.suggest_bool("flag")?;
            Ok(cont.into())
        })
        .unwrap();
    study
}

/// Every value TPE proposes lies in its declared support — for every kind,
/// including log and stepped — well past the startup phase.
#[test]
fn every_sampled_value_is_in_support_for_every_kind() {
    let space = mixed_space();

    // A real study of 60 trials, so the sampler is well past startup and every
    // group has data; then assert support on every trial's parameters.
    let study = sampled_support_study(space.clone());

    let view = study.view().unwrap();
    assert_eq!(view.completed().count(), 60);
    for trial in view.all() {
        for spec in &space {
            if let Some(value) = trial.params.get(spec.name()) {
                assert!(
                    spec.distribution().contains(value),
                    "trial {}: {} = {value:?} outside {:?}",
                    trial.number.get(),
                    spec.name(),
                    spec.distribution()
                );
            }
        }
    }
}

/// The independent fallback path is exercised and stays in support: a
/// define-by-run objective that suggests a parameter with no static space runs
/// through `sample_independent`, uniform at first then TPE once it has data.
#[test]
fn independent_path_is_covered_and_in_support() {
    let study = Study::builder()
        .sampler(Arc::new(Tpe::new().with_startup_trials(5)))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(40))
        .create(StudyConfig::new("dbr").with_seed(3)) // no declared space
        .unwrap();
    study
        .optimize(|ctx| {
            // Define-by-run: no static schema, so this goes through the
            // independent path.
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            Ok(((x - 0.3) * (x - 0.3)).into())
        })
        .unwrap();

    let view = study.view().unwrap();
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    for trial in view.all() {
        if let Some(value) = trial.params.get("x") {
            assert!(dist.contains(value), "{value:?} out of support");
        }
    }
    // It should still learn: the best is near 0.3.
    let best = view.best().unwrap();
    assert!(
        best.single_objective_value().unwrap() < 0.02,
        "TPE found the well"
    );
}

// ===================================================== DETERMINISM & RESUME

/// The map from trial number to sampled parameters, read back from storage.
fn param_map(study: &Study) -> BTreeMap<u64, Assignment> {
    study
        .view()
        .unwrap()
        .all()
        .map(|trial| (trial.number.get(), trial.params.clone()))
        .collect()
}

fn sphere_space() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
    ])
    .unwrap()
}

fn sphere(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let x = ctx.suggest_f64("x", -5.0..=5.0, Scale::Linear)?;
    let y = ctx.suggest_f64("y", -5.0..=5.0, Scale::Linear)?;
    Ok((x * x + y * y).into())
}

fn tpe_sphere_study(seed: u64, trials: u64) -> Study {
    Study::builder()
        .sampler(Arc::new(Tpe::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(trials))
        .create(
            StudyConfig::new("determinism")
                .with_seed(seed)
                .with_space(sphere_space()),
        )
        .unwrap()
}

/// SINGLE-WORKER DETERMINISM: one worker, a fixed seed, an empty queue — the
/// whole trace is reproducible, and a different seed moves it.
#[test]
fn single_worker_runs_are_reproducible() {
    let a = tpe_sphere_study(1234, 40);
    a.optimize(sphere).unwrap();
    let b = tpe_sphere_study(1234, 40);
    b.optimize(sphere).unwrap();
    assert_eq!(param_map(&a), param_map(&b), "same seed -> same trace");

    let c = tpe_sphere_study(1235, 40);
    c.optimize(sphere).unwrap();
    assert_ne!(param_map(&a), param_map(&c), "the seed must matter");
}

/// STATE AS DATA: a study torn down and resumed against the *same* storage
/// continues **identically** to one that ran uninterrupted, because TPE holds
/// no hidden state — it rebuilds everything from the replayed history.
#[test]
fn a_resumed_study_continues_identically_through_memstorage() {
    use crate::storage::MemStorage;

    // Reference: one handle runs all 40 trials.
    let reference = tpe_sphere_study(99, 40);
    reference.optimize(sphere).unwrap();
    let reference_map = param_map(&reference);

    // Split: run 20 trials, drop the handle, reopen against the same storage
    // with a fresh TPE, run 20 more.
    let storage = Arc::new(MemStorage::new());
    let first = Study::builder()
        .storage(Arc::<MemStorage>::clone(&storage))
        .sampler(Arc::new(Tpe::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(20))
        .create(
            StudyConfig::new("determinism")
                .with_seed(99)
                .with_space(sphere_space()),
        )
        .unwrap();
    let id = first.id();
    first.optimize(sphere).unwrap();
    drop(first);

    let resumed = Study::builder()
        .storage(storage)
        .sampler(Arc::new(Tpe::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(40))
        .load(id)
        .unwrap();
    resumed.optimize(sphere).unwrap();

    assert_eq!(
        param_map(&resumed),
        reference_map,
        "the resumed study must reproduce the uninterrupted one exactly"
    );
}

/// The same resume proof, but through the on-disk journal — a genuinely new
/// storage object opened on the same file, i.e. the cross-process path.
///
/// This asserts **reopen determinism**: two independent tear-down-and-resume
/// runs of the same study reconstruct TPE identically and continue to the same
/// trace. That is the property that proves TPE keeps no hidden state — the
/// resumed sampler rebuilds everything from the replayed journal.
///
/// It is deliberately *not* compared against a study that ran uninterrupted:
/// [`JournalStorage`](crate::storage::JournalStorage) does not round-trip an
/// `f64` bit-exactly on reopen (its `serde_json` parse is off by up to one ULP,
/// because the `float_roundtrip` feature is not enabled), so a history-dependent
/// sampler resumed from disk can diverge by that ULP from a never-closed run.
/// The exact-storage version of this proof is
/// [`a_resumed_study_continues_identically_through_memstorage`].
#[cfg(feature = "system")]
#[test]
fn a_journal_reopen_reconstructs_tpe_deterministically() {
    use crate::storage::JournalStorage;

    // Run the whole tear-down-and-resume procedure on a fresh journal: 20
    // trials, drop *everything*, reopen the file, load, run 20 more.
    let split_run = |tag: &str| -> BTreeMap<u64, Assignment> {
        let dir = TempDir::new(&format!("tpe-{tag}"));
        let id = {
            let first = Study::builder()
                .storage(Arc::new(
                    JournalStorage::try_new(dir.join("study.jsonl")).unwrap(),
                ))
                .sampler(Arc::new(Tpe::new()))
                .clock(Arc::new(ManualClock::new(0)))
                .budget(Budget::new_with_trials(20))
                .create(
                    StudyConfig::new("journal")
                        .with_seed(7)
                        .with_space(sphere_space()),
                )
                .unwrap();
            let id = first.id();
            first.optimize(sphere).unwrap();
            id
        };
        let resumed = Study::builder()
            .storage(Arc::new(
                JournalStorage::try_new(dir.join("study.jsonl")).unwrap(),
            ))
            .sampler(Arc::new(Tpe::new()))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(40))
            .load(id)
            .unwrap();
        resumed.optimize(sphere).unwrap();
        param_map(&resumed)
    };

    let first = split_run("resume-a");
    let second = split_run("resume-b");
    assert_eq!(first.len(), 40, "the resumed study ran all 40 trials");
    assert_eq!(
        first, second,
        "two journal reopens must reconstruct TPE to the same trace"
    );
}

/// PARALLELISM DOES NOT CORRUPT STATE: TPE holds none, so a multi-worker run
/// completes cleanly and every value is in support. Determinism is *not*
/// promised here (history-dependent), only integrity.
#[cfg(feature = "system")]
#[test]
fn parallelism_does_not_corrupt_the_sampler() {
    let study = Study::builder()
        .sampler(Arc::new(Tpe::new()))
        .parallelism(4)
        .budget(Budget::new_with_trials(80))
        .create(
            StudyConfig::new("parallel")
                .with_seed(5)
                .with_space(sphere_space()),
        )
        .unwrap();
    study.optimize(sphere).unwrap();

    let view = study.view().unwrap();
    assert_eq!(view.completed().count(), 80, "every trial finished");
    let dist = Distribution::try_new_with_float(-5.0, 5.0).unwrap();
    for trial in view.all() {
        for name in ["x", "y"] {
            if let Some(value) = trial.params.get(name) {
                assert!(dist.contains(value), "{name} = {value:?} out of support");
            }
        }
    }
    let best = view.best().unwrap().single_objective_value().unwrap();
    assert!(best.is_finite() && best >= 0.0, "sphere is non-negative");
}

// ===================================================== THE QUALITY ORACLE

/// Runs `objective` for `trials` sequential, fixed-seed trials with `sampler`
/// and returns the best objective value found.
fn best_value(
    sampler: Arc<dyn Sampler>,
    space: SpaceSchema,
    seed: u64,
    trials: u64,
    objective: impl Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Send + Sync,
) -> f64 {
    let study = Study::builder()
        .sampler(sampler)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(trials))
        .create(StudyConfig::new("bench").with_seed(seed).with_space(space))
        .unwrap();
    study.optimize(objective).unwrap();
    study
        .best_trial()
        .unwrap()
        .unwrap()
        .single_objective_value()
        .unwrap()
}

/// Asserts that TPE reaches a materially better best value than Random search
/// on the same problem, budget and seeds — averaged, and on every seed.
fn assert_tpe_beats_random(
    label: &str,
    space: SpaceSchema,
    trials: u64,
    factor: f64,
    objective: impl Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Copy + Send + Sync,
) {
    let seeds = [1_u64, 7, 42];
    let mut tpe_sum = 0.0;
    let mut random_sum = 0.0;
    for seed in seeds {
        let tpe = best_value(Arc::new(Tpe::new()), space.clone(), seed, trials, objective);
        let random = best_value(
            Arc::new(Random::new()),
            space.clone(),
            seed,
            trials,
            objective,
        );
        println!("[{label}] seed {seed}: TPE = {tpe:.6}, Random = {random:.6}");
        // TPE must beat Random on every seed (not merely on average).
        assert!(
            tpe < random,
            "[{label}] seed {seed}: TPE ({tpe}) did not beat Random ({random})"
        );
        tpe_sum += tpe;
        random_sum += random;
    }
    let tpe_avg = tpe_sum / seeds.len() as f64;
    let random_avg = random_sum / seeds.len() as f64;
    println!(
        "[{label}] mean TPE = {tpe_avg:.6}, mean Random = {random_avg:.6} (factor {:.2})",
        random_avg / tpe_avg.max(1e-12)
    );
    assert!(
        tpe_avg * factor < random_avg,
        "[{label}] TPE mean ({tpe_avg}) must beat Random mean ({random_avg}) by at least {factor}x"
    );
}

/// SPHERE — the smooth convex bowl. TPE should crush random here.
#[test]
fn tpe_beats_random_on_sphere() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(-5.12, 5.12).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(-5.12, 5.12).unwrap()).unwrap(),
    ])
    .unwrap();
    assert_tpe_beats_random("sphere", space, 150, 30.0, |ctx| {
        let x = ctx.suggest_f64("x", -5.12..=5.12, Scale::Linear)?;
        let y = ctx.suggest_f64("y", -5.12..=5.12, Scale::Linear)?;
        Ok((x * x + y * y).into())
    });
}

/// RASTRIGIN — highly multimodal. TPE still finds a deeper basin than random.
#[test]
fn tpe_beats_random_on_rastrigin() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(-5.12, 5.12).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(-5.12, 5.12).unwrap()).unwrap(),
    ])
    .unwrap();
    assert_tpe_beats_random("rastrigin", space, 200, 3.0, |ctx| {
        let x = ctx.suggest_f64("x", -5.12..=5.12, Scale::Linear)?;
        let y = ctx.suggest_f64("y", -5.12..=5.12, Scale::Linear)?;
        let term = |v: f64| v.mul_add(v, -10.0 * (consts::TAU * v).cos());
        Ok((20.0 + term(x) + term(y)).into())
    });
}

/// BOOTH — a quadratic with a strong x–y interaction, minimized at (1, 3). This
/// is the one that catches a per-parameter model that ignores correlation.
#[test]
fn tpe_beats_random_on_booth() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(-10.0, 10.0).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(-10.0, 10.0).unwrap()).unwrap(),
    ])
    .unwrap();
    assert_tpe_beats_random("booth", space, 200, 30.0, |ctx| {
        let x = ctx.suggest_f64("x", -10.0..=10.0, Scale::Linear)?;
        let y = ctx.suggest_f64("y", -10.0..=10.0, Scale::Linear)?;
        let a = x + 2.0 * y - 7.0;
        let b = 2.0 * x + y - 5.0;
        Ok((a * a + b * b).into())
    });
}

// ============================================================ SEAM housekeeping

#[test]
fn tpe_is_object_safe_and_stateless() {
    let sampler: Arc<dyn Sampler> = Arc::new(Tpe::new());
    let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
    assert!(sampler.infer_relative_space(&view).unwrap().is_empty());
    assert!(sampler.state().unwrap().is_none(), "TPE persists nothing");
    sampler.reseed(123); // a documented no-op
    assert!(sampler.state().unwrap().is_none());
}

/// During startup TPE is exactly the uniform Random draw — same bits.
#[test]
fn startup_phase_matches_random_bit_for_bit() {
    let space = sphere_space();
    let tpe = Tpe::new(); // 10 startup trials
    let view = StudyView::new(STUDY, vec![Direction::Minimize], Some(space.clone()));
    let random = Random::new();
    // With no history, every trial is in startup and must equal Random.
    for number in 0..5_u64 {
        let m = meta(number, 42);
        let tpe_draw = tpe.sample_relative(&view, &m, &space).unwrap();
        let random_draw = random.sample_relative(&view, &m, &space).unwrap();
        assert_eq!(tpe_draw, random_draw, "startup must be uniform random");
    }
}

/// With constraints on, the good set is drawn from feasible observations even
/// when violating ones score better: the objective is best at `x = 0.25`, but
/// only `x ≥ 0.5` is feasible, so the proposal lands in the feasible region.
#[test]
fn a_feasibility_first_split_samples_the_feasible_region() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let name = "x";
    let observations = |tpe: &Tpe| {
        (0..40_u64)
            .map(|k| {
                let x = f64::from(u32::try_from(k).unwrap()) / 40.0;
                Observation {
                    number: k,
                    loss: (x - 0.25).powi(2),
                    losses: vec![(x - 0.25).powi(2)],
                    violation: if tpe.constraints() {
                        violation_rank(&[(0.5 - x).max(0.0)])
                    } else {
                        ViolationRank::ZERO
                    },
                    coords: BTreeMap::from([(name.to_owned(), Draw::Unit(x))]),
                    pending: false,
                    moved: false,
                }
            })
            .collect::<Vec<_>>()
    };
    let params = [(name, &dist)];
    let propose = |tpe: Tpe| {
        tpe.model_group(&params, observations(&tpe), &meta(1000, 7))
            .unwrap()[0]
            .1
            .as_f64()
            .unwrap()
    };
    let blind = propose(Tpe::new().with_ei_candidates(64));
    let aware = propose(Tpe::new().with_ei_candidates(64).with_constraints(true));
    assert!(
        blind < 0.5,
        "the objective-only split chases x = 0.25, got {blind}"
    );
    assert!(
        aware >= 0.5,
        "the feasibility-first split stays feasible, got {aware}"
    );
}

/// Constraint-aware TPE needs the constraint values on its ask-time view, and
/// only it asks for them.
#[test]
fn only_constraint_aware_tpe_reads_constraints() {
    assert!(!Tpe::new().reads_constraints());
    assert!(!Tpe::new().constraints());
    assert!(Tpe::new().with_constraints(true).reads_constraints());
    assert!(!Random::new().reads_constraints());
}

/// End to end: the study attaches recorded constraints to the view TPE is
/// asked with, so the constraint-aware sampler concentrates its post-startup
/// trials at the constrained optimum `x = 0.5` while the objective-only one
/// keeps chasing the infeasible optimum `x = 0.25`.
#[test]
fn a_constraint_aware_study_concentrates_on_the_constrained_optimum() {
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 1.0).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let near_the_boundary = |tpe: Tpe| {
        let study = Study::builder()
            .sampler(Arc::new(tpe))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(60))
            .create(
                StudyConfig::new("constrained")
                    .with_seed(11)
                    .with_space(space.clone()),
            )
            .unwrap();
        study
            .optimize(|ctx| {
                let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
                ctx.record_constraints(&[0.5 - x])?;
                Ok(((x - 0.25) * (x - 0.25)).into())
            })
            .unwrap();
        study
            .view()
            .unwrap()
            .completed()
            .filter(|trial| trial.number.get() >= 20)
            .filter_map(|trial| trial.params.get("x").and_then(ParamValue::as_f64))
            .filter(|x| (x - 0.5).abs() < 0.1)
            .count()
    };
    let blind = near_the_boundary(Tpe::new());
    let aware = near_the_boundary(Tpe::new().with_constraints(true));
    assert!(
        aware >= 20,
        "constraint-aware TPE: {aware} of 40 near x = 0.5"
    );
    assert!(
        blind <= 10,
        "objective-only TPE: {blind} of 40 near x = 0.5"
    );
}

/// A loaded study hydrates the trials it starts from as well as the ones it
/// later syncs, and only for a sampler that reads constraints.
#[test]
fn a_loaded_study_hydrates_constraints_only_for_a_sampler_that_reads_them() {
    let storage = Arc::new(MemStorage::new());
    let first = Study::builder()
        .storage(Arc::<MemStorage>::clone(&storage))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(5))
        .create(
            StudyConfig::new("resume")
                .with_seed(3)
                .with_space(sphere_space()),
        )
        .unwrap();
    let id = first.id();
    first
        .optimize(|ctx| {
            let x = ctx.suggest_f64("x", -5.0..=5.0, Scale::Linear)?;
            let y = ctx.suggest_f64("y", -5.0..=5.0, Scale::Linear)?;
            ctx.record_constraints(&[x])?;
            Ok(x.mul_add(x, y * y).into())
        })
        .unwrap();
    drop(first);

    let constraint_rows = |tpe: Tpe| {
        let loaded = Study::builder()
            .storage(Arc::<MemStorage>::clone(&storage))
            .sampler(Arc::new(tpe))
            .clock(Arc::new(ManualClock::new(0)))
            .load(id)
            .unwrap();
        loaded
            .view()
            .unwrap()
            .completed()
            .filter(|trial| trial.constraints.len() == 1)
            .count()
    };
    assert_eq!(constraint_rows(Tpe::new()), 0);
    assert_eq!(constraint_rows(Tpe::new().with_constraints(true)), 5);
}

// ============================================================ OPT-IN SETTINGS

/// The space every opt-in setting is exercised on: every numeric kind,
/// including log, stepped, integer and log-integer, plus a categorical and a
/// boolean.
fn mixed_space() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("cont", Distribution::try_new_with_float(-2.5, 6.0).unwrap()).unwrap(),
        ParamSpec::try_new(
            "log",
            Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "step",
            Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("ints", Distribution::try_new_with_int(-7, 7).unwrap()).unwrap(),
        ParamSpec::try_new(
            "intlog",
            Distribution::try_new_with_log_int(1, 1024).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "cat",
            Distribution::try_new_with_categorical_labels(["adam", "sgd", "rms"]).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("flag", Distribution::new_with_boolean()).unwrap(),
    ])
    .unwrap()
}

/// A deterministic objective over [`mixed_space`] that every parameter moves.
fn mixed_objective(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let (cont, log, step) = mixed_continuous_samples(ctx)?;
    let (ints, intlog, cat, flag) = mixed_discrete_samples(ctx)?;
    let mut value = (cont - 1.0).powi(2) + (log.log10() + 3.0).powi(2) + (step - 6.0).powi(2) / 9.0;
    value += (ints as f64 - 2.0).powi(2) / 4.0 + ((intlog as f64).log2() - 5.0).powi(2) / 4.0;
    value += if cat == 1 { 0.0 } else { 1.0 };
    value += if flag { 0.0 } else { 0.5 };
    Ok(value.into())
}

fn mixed_continuous_samples(ctx: &mut TrialCtx<'_>) -> Result<(f64, f64, f64)> {
    let cont = ctx.suggest_f64("cont", -2.5..=6.0, Scale::Linear)?;
    let log = ctx.suggest_f64("log", 1e-5..=1e-1, Scale::Log)?;
    let step = ctx
        .suggest(
            "step",
            &Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0)?,
        )?
        .as_f64()
        .unwrap_or(0.0);
    Ok((cont, log, step))
}

fn mixed_discrete_samples(ctx: &mut TrialCtx<'_>) -> Result<(i64, i64, usize, bool)> {
    let ints = ctx.suggest_int("ints", -7..=7, Scale::Linear)?;
    let intlog = ctx.suggest_int("intlog", 1..=1024, Scale::Log)?;
    let cat = ctx.suggest_cat("cat", &["adam", "sgd", "rms"])?;
    let flag = ctx.suggest_bool("flag")?;
    Ok((ints, intlog, cat, flag))
}

/// Runs `sampler` on [`mixed_space`] for `trials` sequential trials.
fn mixed_study(sampler: Tpe, seed: u64, trials: u64) -> Study {
    let study = Study::builder()
        .sampler(Arc::new(sampler))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(trials))
        .create(
            StudyConfig::new("opt-in")
                .with_seed(seed)
                .with_space(mixed_space()),
        )
        .unwrap();
    study.optimize(mixed_objective).unwrap();
    study
}

/// An FNV-1a digest of every sampled value's exact bits, in trial order.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn trace_digest(map: &BTreeMap<u64, Assignment>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (number, assignment) in map {
        eat(&number.to_le_bytes());
        for spec in &mixed_space() {
            eat(spec.name().as_bytes());
            match assignment.get(spec.name()) {
                Some(ParamValue::F64(v)) => eat(&v.to_bits().to_le_bytes()),
                Some(ParamValue::I64(v)) => eat(&v.to_le_bytes()),
                Some(ParamValue::Cat(v)) => eat(&v.to_le_bytes()),
                Some(ParamValue::Bool(v)) => eat(&[u8::from(*v)]),
                None => eat(b"-"),
            }
        }
    }
    hash
}

/// THE DEFAULT-OUTPUT PIN. The seeded default trace over every parameter
/// kind, captured once when the six modelling settings were promoted to
/// defaults (the 300-trial pin is [`the_sharpened_seeded_trace_is_pinned`]).
/// A change here changes every default TPE study's seeded output and needs its
/// own decision; regenerating the digest is not a repair. Reblessed once, by
/// when TPE's `Φ`, `ln Φ` and `ln φ` moved onto the shared FDLIBM-based
/// `crate::special` (was `0x3371_e22a_81b1_f12a`).
///
/// Pinned on Linux x86-64 only: the trace runs through the platform's `exp`
/// and `ln`, which other C libraries may round differently in the last bit.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn the_default_seeded_trace_is_pinned() {
    let digest = trace_digest(&param_map(&mixed_study(Tpe::new(), 7, 40)));
    assert_eq!(digest, 0x0ba6_4190_d333_14ad, "got {digest:#018x}");
}

/// THE EARLIER DEFAULT'S PIN. With the six promoted settings turned off, the
/// trace is the one the default sampler produced before the opt-in kernels
/// existed: the digest was captured from an earlier source revision, before any of them
/// was written, and pinned the default until the promotion. It proves the
/// earlier default stays reachable bit for bit; regenerating it is not a
/// repair. Reblessed once when TPE's `Φ`, `ln Φ` and `ln φ`
/// moved onto the shared FDLIBM-based `crate::special` (was
/// `0xb17c_b523_674f_127b`, the earlier implementation's bits); the settings are unchanged.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn the_earlier_default_seeded_trace_is_pinned() {
    let digest = trace_digest(&param_map(&mixed_study(legacy(), 7, 40)));
    assert_eq!(digest, 0x5045_a3ef_a962_9627, "got {digest:#018x}");
}

/// Longer seeded traces, captured from an earlier source revision before the compact
/// marginal path and the view's scalar blocks existed: 300 trials cross the
/// view's 128-row block boundary, so these pin that the faster path is the
/// same sampler for the earlier default (then `Tpe::new()`), every opt-in
/// then available, and the multivariate model, each spelled from
/// [`legacy`]. Regenerating a digest is not a repair. Reblessed once
/// when TPE's `Φ`, `ln Φ` and `ln φ` moved onto the shared FDLIBM-based
/// `crate::special` (were `0xbf06_d310_6936_8505`, `0x4ab5_f75b_775d_b7c3` and
/// `0x2479_c23b_e868_8fee`).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn seeded_traces_past_the_view_block_boundary_are_pinned() {
    let every_opt_in = legacy()
        .with_constant_liar(true)
        .with_constraints(true)
        .with_discrete_kernels(true)
        .with_log_scoring(true)
        .with_hssp(true)
        .with_linear_split(true)
        .with_optuna_bandwidth(true);
    for (sampler, pinned) in [
        (legacy(), 0x7755_3e49_6445_1ea3_u64),
        (every_opt_in, 0x75ac_0f8a_bbe0_ce91),
        (legacy().with_multivariate(true), 0x011c_f0ae_424d_7641),
    ] {
        let digest = trace_digest(&param_map(&mixed_study(sampler, 7, 300)));
        assert_eq!(digest, pinned, "got {digest:#018x}");
    }
}

/// The configuration with five Optuna settings plus sharpening,
/// captured when sharpening was introduced and benchmarked: 300 trials cross
/// the 30-observation switch and the view's block boundary. It is the default
/// configuration since the promotion, so this is also the default's 300-trial
/// pin. Regenerating the digest is not a repair. Reblessed once
/// when TPE's `Φ`, `ln Φ` and `ln φ` moved onto the shared FDLIBM-based
/// `crate::special` (was `0x2a0b_585e_5fe9_28c2`).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn the_sharpened_seeded_trace_is_pinned() {
    let sharpened = legacy()
        .with_multivariate(true)
        .with_discrete_kernels(true)
        .with_log_scoring(true)
        .with_linear_split(true)
        .with_optuna_bandwidth(true)
        .with_sharpening(true);
    assert_eq!(sharpened, Tpe::new());
    for sampler in [sharpened, Tpe::new()] {
        let digest = trace_digest(&param_map(&mixed_study(sampler, 7, 300)));
        assert_eq!(digest, 0x022f_3313_1ab7_ca8b, "got {digest:#018x}");
    }
}

/// Building the sampler with the six promoted settings explicitly on is the
/// default sampler, and with them explicitly off it is not: equal
/// configuration, and the same seeded trace bit for bit through both the
/// relative and the define-by-run independent path, against a different
/// trace for the earlier default.
#[test]
fn promoted_settings_explicitly_on_are_the_default() {
    let on = legacy()
        .with_multivariate(true)
        .with_discrete_kernels(true)
        .with_log_scoring(true)
        .with_linear_split(true)
        .with_optuna_bandwidth(true)
        .with_sharpening(true);
    assert_eq!(on, Tpe::new());
    let default = Tpe::new();
    assert!(default.multivariate() && default.discrete_kernels() && default.log_scoring());
    assert!(default.linear_split() && default.optuna_bandwidth() && default.sharpening());
    assert!(!default.constraints() && !default.hssp());
    assert_ne!(legacy(), Tpe::new());
    assert_eq!(Tpe::default(), Tpe::new());
    assert_eq!(
        param_map(&mixed_study(Tpe::new(), 7, 40)),
        param_map(&mixed_study(on, 7, 40))
    );
    assert_eq!(
        param_map(&define_by_run_study(Tpe::new(), 3, 30)),
        param_map(&define_by_run_study(on, 3, 30))
    );
    assert_ne!(
        param_map(&mixed_study(Tpe::new(), 7, 40)),
        param_map(&mixed_study(legacy(), 7, 40))
    );
    assert_ne!(
        param_map(&define_by_run_study(Tpe::new(), 3, 30)),
        param_map(&define_by_run_study(legacy(), 3, 30))
    );
}

/// Sharpening is on by default, does nothing without the multivariate kernel,
/// and with it changes the trace deterministically while every value stays
/// in its support.
#[test]
fn sharpening_acts_only_with_the_multivariate_kernel() {
    assert_eq!(legacy().with_sharpening(false), legacy());
    assert!(Tpe::new().sharpening());
    assert_eq!(
        param_map(&mixed_study(legacy().with_sharpening(true), 7, 40)),
        param_map(&mixed_study(legacy(), 7, 40))
    );
    assert_eq!(
        param_map(&mixed_study(Tpe::new().with_multivariate(false), 7, 40)),
        param_map(&mixed_study(
            Tpe::new().with_multivariate(false).with_sharpening(false),
            7,
            40
        ))
    );
    let joint = legacy().with_multivariate(true);
    let sharp = joint.with_sharpening(true);
    let trace = param_map(&mixed_study(sharp, 7, 60));
    assert_eq!(trace, param_map(&mixed_study(sharp, 7, 60)));
    assert_ne!(trace, param_map(&mixed_study(joint, 7, 60)));
    for (number, assignment) in &trace {
        for spec in &mixed_space() {
            let value = assignment.get(spec.name()).unwrap();
            assert!(
                spec.distribution().contains(value),
                "trial {number}: {} = {value:?} outside its support",
                spec.name()
            );
        }
    }
}

/// Sharpening stands aside once any observation drew from a different
/// distribution: one moved observation makes the decision the unsharpened one.
#[test]
fn sharpening_stands_aside_once_the_space_moved() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let observations = |moved_at: Option<u64>| -> Vec<Observation> {
        (0..40_u64)
            .map(|k| {
                let x = f64::from(u32::try_from(k).unwrap()) / 40.0;
                let objective = (x - 0.25).powi(2);
                Observation {
                    number: k,
                    loss: objective,
                    losses: vec![objective],
                    violation: ViolationRank::ZERO,
                    coords: BTreeMap::from([("x".to_owned(), Draw::Unit(x))]),
                    pending: false,
                    moved: moved_at == Some(k),
                }
            })
            .collect()
    };
    let params = [("x", &dist)];
    let decide = |tpe: Tpe, moved_at: Option<u64>| {
        tpe.model_group(&params, observations(moved_at), &meta(1000, 7))
            .unwrap()
    };
    let unsharpened = decide(Tpe::new().with_sharpening(false), None);
    assert_ne!(decide(Tpe::new(), None), unsharpened);
    assert_eq!(decide(Tpe::new(), Some(3)), unsharpened);
}

/// Joint candidate ties retain the first candidate, matching the strict
/// argmax used by the marginal path.
#[test]
fn joint_candidates_keep_the_first_draw_on_a_score_tie() {
    let specs = [DimSpec::Continuous];
    let rows = [(vec![Draw::Unit(0.5)], 1.0)];
    let estimator = JointParzen::new(&specs, &rows, 1.0, Bandwidth::Floor(0.1));
    let mut expected_rng = ChaCha8Rng::seed_from_u64(42);
    let first = estimator.sample(&mut expected_rng);
    let last = estimator.sample(&mut expected_rng);
    let unit_bits = |draws: &[Draw]| match draws {
        [Draw::Unit(value)] => value.to_bits(),
        _ => panic!("expected one continuous draw, got {draws:?}"),
    };
    assert_ne!(
        unit_bits(&first),
        unit_bits(&last),
        "the seeded candidate draws must differ"
    );

    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let (_, chosen) = Tpe::new()
        .with_ei_candidates(2)
        .joint_candidates(&estimator, &estimator, false, None, &mut rng)
        .unwrap();

    assert_eq!(
        unit_bits(&chosen),
        unit_bits(&first),
        "equal scores keep the first candidate"
    );
}

/// The default TPE carries a one-parameter open range to an optimum far
/// outside its seed, as the `open_range` example promises: sharpening alone
/// would creep toward it and leave the range stalled at `[0, 80]`.
#[test]
fn the_default_grows_an_open_range_to_a_distant_optimum() {
    for seed in [1, 2, 3, 7] {
        let study = Study::builder()
            .sampler(Arc::new(Tpe::new()))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(120))
            .create(StudyConfig::new("open-range").with_seed(seed))
            .unwrap();
        study
            .optimize(|ctx| {
                let x = ctx.suggest_open_f64(
                    "x",
                    Open::new_with_linear(0.0..=10.0).up().limit(..=200.0),
                )?;
                Ok(Outcome::from((x - 100.0) * (x - 100.0)))
            })
            .unwrap();
        let best = study.best_trial().unwrap().unwrap();
        let value = best.single_objective_value().unwrap();
        assert!(value < 1.0, "seed {seed}: best f = {value}");
    }
}

/// A define-by-run study (no declared space), so every parameter goes through
/// [`Sampler::sample_independent`].
fn define_by_run_study(sampler: Tpe, seed: u64, trials: u64) -> Study {
    let study = Study::builder()
        .sampler(Arc::new(sampler.with_startup_trials(5)))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(trials))
        .create(StudyConfig::new("dbr-opt-in").with_seed(seed))
        .unwrap();
    study.optimize(mixed_objective).unwrap();
    study
}

/// Every promoted setting, alone on the earlier default and together, is
/// deterministic for a seed, keeps every value in its support on both
/// sampling paths, and — except log scoring, which changes nothing where
/// nothing underflows — changes the earlier default's trace.
#[test]
fn each_opt_in_setting_is_deterministic_and_stays_in_support() {
    let configurations = [
        ("multivariate", legacy().with_multivariate(true), true),
        ("discrete", legacy().with_discrete_kernels(true), true),
        ("log", legacy().with_log_scoring(true), false),
        ("linear", legacy().with_linear_split(true), true),
        ("bandwidth", legacy().with_optuna_bandwidth(true), true),
        (
            "all",
            legacy()
                .with_multivariate(true)
                .with_discrete_kernels(true)
                .with_log_scoring(true)
                .with_linear_split(true)
                .with_optuna_bandwidth(true),
            true,
        ),
        ("default", Tpe::new(), true),
    ];
    let default = param_map(&mixed_study(legacy(), 7, 40));
    let space = mixed_space();
    for (label, tpe, moves) in configurations {
        for (first, second) in [
            (mixed_study(tpe, 7, 40), mixed_study(tpe, 7, 40)),
            (
                define_by_run_study(tpe, 3, 30),
                define_by_run_study(tpe, 3, 30),
            ),
        ] {
            let trace = param_map(&first);
            assert_eq!(trace, param_map(&second), "[{label}] same seed, same trace");
            for (number, assignment) in &trace {
                for spec in &space {
                    let value = assignment.get(spec.name()).unwrap();
                    assert!(
                        spec.distribution().contains(value),
                        "[{label}] trial {number}: {} = {value:?} outside its support",
                        spec.name()
                    );
                }
            }
        }
        let trace = param_map(&mixed_study(tpe, 7, 40));
        if moves {
            assert_ne!(trace, default, "[{label}] the setting must matter");
        }
    }
}

/// The constant liar still repels the sample from pending trials with every
/// opt-in setting on: running trials enter the joint mixtures' bad set.
#[test]
fn constant_liar_repels_under_the_opt_in_kernels() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
    let mut base = StudyView::new(STUDY, vec![Direction::Minimize], Some(space.clone()));
    for k in 0..30_u64 {
        let x = f64::from(u32::try_from(k).unwrap()) / 30.0;
        base.upsert(completed(k, "x", &dist, x, x));
    }
    let mut crowded = base.clone();
    for k in 0..15_u64 {
        crowded.upsert(running(100 + k, "x", &dist, 0.03));
    }
    let tpe = Tpe::new()
        .with_startup_trials(0)
        .with_ei_candidates(64)
        .with_multivariate(true)
        .with_discrete_kernels(true)
        .with_log_scoring(true);
    let probe = meta(1000, 42);
    let x_of = |tpe: Tpe, view: &StudyView| {
        tpe.sample_relative(view, &probe, &space)
            .unwrap()
            .get("x")
            .and_then(ParamValue::as_f64)
            .unwrap()
    };
    let without = x_of(tpe, &base);
    let with = x_of(tpe, &crowded);
    assert!(with > without, "with = {with}, without = {without}");
    assert_eq!(x_of(tpe.with_constant_liar(false), &crowded), without);
}

/// The two-dimensional liar under the multivariate kernel: running trials
/// enter the bad mixture of product kernels as joint rows, so crowding the
/// good corner moves the joint proposal away from it.
#[test]
fn constant_liar_repels_the_joint_proposal_in_two_dimensions() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("x", dist.clone()).unwrap(),
        ParamSpec::try_new("y", dist.clone()).unwrap(),
    ])
    .unwrap();
    // A trial at `(x, y)`: complete with `objective`, or running without one.
    let at = |number: u64, x: f64, y: f64, objective: Option<f64>| {
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = if objective.is_some() {
            TrialState::Complete
        } else {
            TrialState::Running
        };
        for (name, value) in [("x", x), ("y", y)] {
            trial.params.insert(name, ParamValue::F64(value));
            trial.distributions.insert(name.to_owned(), dist.clone());
        }
        trial.values = objective.map(|value| vec![value]);
        trial
    };

    // History: objective `x + y` on a 6 × 6 grid, so the good corner is the
    // origin. The crowded view floods that corner with running trials.
    let mut base = StudyView::new(STUDY, vec![Direction::Minimize], Some(space.clone()));
    for i in 0..6_u32 {
        for j in 0..6_u32 {
            let (x, y) = (f64::from(i) / 6.0, f64::from(j) / 6.0);
            base.upsert(at(u64::from(6 * i + j), x, y, Some(x + y)));
        }
    }
    let mut crowded = base.clone();
    for k in 0..15_u64 {
        crowded.upsert(at(100 + k, 0.03, 0.03, None));
    }

    let tpe = Tpe::new()
        .with_startup_trials(0)
        .with_ei_candidates(64)
        .with_multivariate(true);
    let probe = meta(1000, 42);
    let xy_of = |tpe: Tpe, view: &StudyView| {
        let sampled = tpe.sample_relative(view, &probe, &space).unwrap();
        let coordinate = |name| sampled.get(name).and_then(ParamValue::as_f64).unwrap();
        (coordinate("x"), coordinate("y"))
    };
    let from_crowd = |(x, y): (f64, f64)| (x - 0.03).hypot(y - 0.03);

    let without = xy_of(tpe, &base);
    let with = xy_of(tpe, &crowded);
    assert_ne!(with, without, "the liar must change the joint sample");
    assert!(
        from_crowd(with) > from_crowd(without),
        "the liar must repel the joint sample from the crowd \
         (with = {with:?}, without = {without:?})"
    );
    // The controls: with the liar off the running trials are invisible, and
    // the crowded proposal is the joint kernel's, not the marginals'.
    assert_eq!(xy_of(tpe.with_constant_liar(false), &crowded), without);
    assert_ne!(
        xy_of(tpe.with_multivariate(false), &crowded),
        with,
        "the multivariate kernel must produce the crowded proposal"
    );
}

/// Log-space scoring equals the linear score wherever the linear sum is
/// representable above its floor, for both default estimator kinds and the
/// discrete kernels.
#[test]
fn log_scoring_equals_linear_scoring_where_nothing_underflows() {
    let float = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let good: Vec<(Draw, f64)> = (0..12)
        .map(|k| (Draw::Unit(0.2 + 0.01 * f64::from(k)), 1.0))
        .collect();
    let bad: Vec<(Draw, f64)> = (0..30)
        .map(|k| (Draw::Unit(f64::from(k) / 30.0), 1.0))
        .collect();
    let numeric = ParamEstimator::new(&float, &good, &bad, 1.0, 0.02);
    let ints = Distribution::try_new_with_int(0, 20).unwrap();
    let discrete = ParamEstimator::new_with_bandwidth_and_discrete_kernels(
        &ints, &good, &bad, 1.0, 0.02, true,
    );
    for k in 0..=20 {
        let x = f64::from(k) / 20.0;
        for estimator in [&numeric, &discrete] {
            let linear = estimator.score_with(Draw::Unit(x), false);
            let log = estimator.score_with(Draw::Unit(x), true);
            assert!((linear - log).abs() < 1e-12, "x = {x}: {linear} vs {log}");
        }
    }
    let cat = Distribution::try_new_with_categorical_labels(["a", "b", "c"]).unwrap();
    let good = [
        (Draw::Cat(0), 1.0),
        (Draw::Cat(0), 1.0),
        (Draw::Cat(1), 1.0),
    ];
    let bad = [(Draw::Cat(2), 1.0), (Draw::Cat(1), 1.0)];
    for estimator in [
        ParamEstimator::new(&cat, &good, &bad, 1.0, 0.02),
        ParamEstimator::new_with_bandwidth_and_discrete_kernels(&cat, &good, &bad, 1.0, 0.02, true),
    ] {
        for c in 0..3 {
            let linear = estimator.score_with(Draw::Cat(c), false);
            let log = estimator.score_with(Draw::Cat(c), true);
            assert!((linear - log).abs() < 1e-12, "c = {c}: {linear} vs {log}");
        }
    }
}

/// Log scoring changes the sampler's proposal where the linear mixture hits
/// its floor. The bad trials pack the middle of the interval at the bandwidth
/// floor and the prior weight is tiny, so a candidate drawn near the good
/// trials at the top of the interval sits many bandwidths from every bad
/// component: the linear `g(x)` is floored to one constant for all of them and
/// the argmax reduces to the peak of `l(x)`, while the log-space `g(x)` keeps
/// falling away from the bad trials and pushes the argmax further from them.
/// With the default prior weight the broad prior keeps `g(x)` above the floor
/// and the two arms propose the same value — the control that pins the
/// difference on the floor.
#[test]
fn log_scoring_moves_the_proposal_where_the_linear_mixture_floors() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
    // 28 bad trials 0.005 apart on [0.43, 0.565], and the two best at 0.9 and
    // 0.95: with 30 observations the bandwidth floor is 1/30.
    let mut view = StudyView::new(STUDY, vec![Direction::Minimize], Some(space.clone()));
    for k in 0..28_u64 {
        let x = 0.005f64.mul_add(k as f64, 0.43);
        view.upsert(completed(k, "x", &dist, x, 1.0 + x));
    }
    view.upsert(completed(28, "x", &dist, 0.9, 0.0));
    view.upsert(completed(29, "x", &dist, 0.95, 0.0));

    let probe = meta(1000, 42);
    let x_of = |tpe: Tpe| {
        tpe.with_startup_trials(0)
            .with_ei_candidates(64)
            .sample_relative(&view, &probe, &space)
            .unwrap()
            .get("x")
            .and_then(ParamValue::as_f64)
            .unwrap()
    };

    let tiny = legacy().with_prior_weight(1e-30);
    let linear = x_of(tiny);
    let log = x_of(tiny.with_log_scoring(true));
    assert_ne!(log, linear, "log scoring must change the floored argmax");
    assert!(
        log > linear && linear > 0.8,
        "log scoring must push the proposal further from the bad trials \
         (log = {log}, linear = {linear})"
    );

    let broad = legacy();
    assert_eq!(
        x_of(broad.with_log_scoring(true)),
        x_of(broad),
        "with nothing floored the two scorings agree"
    );
}

/// Discrete kernels score a grid point by its mass, so a good set piled on
/// one integer makes that integer — not merely its neighbourhood — the
/// argmax, and the sign is the default's: good beats bad.
#[test]
fn discrete_kernels_prefer_the_good_grid_point() {
    let ints = Distribution::try_new_with_int(0, 10).unwrap();
    let at = |v: i64| Draw::Unit(ints.to_unit(&ParamValue::I64(v)).unwrap());
    let good: Vec<(Draw, f64)> = (0..10).map(|_| (at(3), 1.0)).collect();
    let bad: Vec<(Draw, f64)> = (0..10).map(|_| (at(8), 1.0)).collect();
    let estimator = ParamEstimator::new_with_bandwidth_and_discrete_kernels(
        &ints, &good, &bad, 1.0, 0.01, true,
    );
    let scores: Vec<f64> = (0..=10)
        .map(|v| estimator.score_with(at(v), true))
        .collect();
    let best = (0..=10_usize)
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        .unwrap();
    assert_eq!(best, 3, "scores {scores:?}");
    assert!(scores[3] > 0.0 && scores[8] < 0.0);
}

/// THE MULTIVARIATE ORACLE. On a narrow diagonal valley, `(x − y)² +
/// 0.01·(x + y − 4)²`, one mixture of product kernels follows the valley
/// where a product of per-parameter marginals rates the off-diagonal corners
/// of the good trials' box as highly as the diagonal. Over 64 fixed seeds,
/// with the same split for both arms, multivariate TPE must find the better
/// best value on a clear majority of seeds and on the geometric mean.
///
/// Both arms use `gamma = 1` (`n_good = ceil(√n)`), so the good set holds
/// several trials. Under the default `gamma = 0.25` it holds one or two, a
/// mixture of one or two product kernels is no better than their marginals,
/// and the measured win rate at 50 trials is about 40% (25 of 64): the setting
/// is not a free improvement on the sub-linear split alone, which is one
/// reason it was promoted only with the linear split and the other settings.
/// Both arms start from the earlier default ([`legacy`]) so only the kernel
/// differs. Measured here: 50 of 64 wins, mean `ln best` −4.16 against −2.94.
#[test]
fn multivariate_follows_a_correlated_valley() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
    ])
    .unwrap();
    let valley = |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let x = ctx.suggest_f64("x", -5.0..=5.0, Scale::Linear)?;
        let y = ctx.suggest_f64("y", -5.0..=5.0, Scale::Linear)?;
        Ok(0.01f64
            .mul_add((x + y - 4.0).powi(2), (x - y).powi(2))
            .into())
    };
    let base = legacy().with_gamma(1.0);
    let mut wins = 0_u32;
    let (mut ln_marginal, mut ln_joint) = (0.0, 0.0);
    for seed in 0..64_u64 {
        let marginal = best_value(Arc::new(base), space.clone(), seed, 50, valley);
        let joint = best_value(
            Arc::new(base.with_multivariate(true)),
            space.clone(),
            seed,
            50,
            valley,
        );
        if joint < marginal {
            wins += 1;
        }
        ln_marginal += marginal.max(1e-300).ln();
        ln_joint += joint.max(1e-300).ln();
    }
    println!(
        "[valley] multivariate wins {wins}/64; mean ln best {:.3} (joint) vs {:.3} (marginal)",
        ln_joint / 64.0,
        ln_marginal / 64.0
    );
    assert!(wins >= 40, "multivariate won only {wins} of 64 seeds");
    assert!(
        ln_joint < ln_marginal - 0.5,
        "multivariate's geometric-mean best ({ln_joint}) must beat the marginal product's ({ln_marginal})"
    );
}

/// MOTPE's partial nondomination front is cut by HSSP, with Optuna 5's
/// componentwise 10% reference and uniform good-set weights. The default
/// setting remains off, so multi-objective sampling keeps its historical
/// uniform fallback.
#[test]
fn motpe_splits_a_partial_front_with_hssp() {
    let make = |number: u64, losses: Vec<f64>, pending: bool| Observation {
        number,
        loss: losses[0],
        losses,
        violation: ViolationRank::ZERO,
        coords: BTreeMap::new(),
        pending,
        moved: false,
    };
    let observations = vec![
        make(0, vec![1.0, 3.0], false),
        make(1, vec![2.0, 2.0], false),
        make(2, vec![3.0, 1.0], false),
        make(3, vec![4.0, 4.0], false),
        make(4, vec![0.0, 0.0], true),
    ];
    assert!(!Tpe::new().hssp());
    let (good, bad) = motpe::split_multi_objective(observations, 2).unwrap();
    assert_eq!(
        good.iter().map(|obs| obs.number).collect::<Vec<_>>(),
        [0, 1]
    );
    assert_eq!(
        bad.iter().map(|obs| obs.number).collect::<Vec<_>>(),
        [2, 3, 4],
        "pending observations stay in the bad set even with optimistic liar values"
    );
    let reference = motpe::motpe_reference(&[vec![1.0, 3.0], vec![2.0, 2.0], vec![3.0, 1.0]], 2);
    assert!((reference[0] - 3.3).abs() < 1e-12);
    assert!((reference[1] - 3.3).abs() < 1e-12);
    // A negative worst loss moves toward zero: ten percent of its magnitude.
    let reference = motpe::motpe_reference(&[vec![-2.0], vec![-3.0]], 1);
    assert!((reference[0] + 1.8).abs() < 1e-12, "{reference:?}");
}

/// a finite loss whose ten-percent margin overflows (`f64::MAX / 1.05`)
/// must still give HSSP a finite reference point. The tell used to succeed and
/// the next ask to fail with "reference point must be finite".
#[test]
fn hssp_accepts_a_finite_loss_near_f64_max() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
    let study = Study::builder()
        .sampler(Arc::new(Tpe::new().with_hssp(true).with_startup_trials(0)))
        .clock(Arc::new(ManualClock::new(0)))
        .create(
            StudyConfig::new("hssp-overflow")
                .with_directions([Direction::Minimize, Direction::Minimize])
                .unwrap()
                .with_space(space)
                .with_seed(7),
        )
        .unwrap();
    // One mutually nondominated front of four rows; the linear split's good
    // set takes one of them, so the front is partial and HSSP runs.
    let huge = f64::MAX / 1.05;
    assert!(huge.is_finite() && (1.1 * huge).is_infinite());
    for values in [
        vec![huge, 0.0],
        vec![1.0, 2.0],
        vec![2.0, 1.0],
        vec![0.0, 3.0],
    ] {
        let ctx = study.ask().unwrap().expect("unbounded budget");
        study.tell(ctx, Outcome::from(values)).unwrap();
    }
    let mut ctx = study
        .ask()
        .expect("the ask after a finite near-f64::MAX loss must succeed")
        .expect("unbounded budget");
    let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap();
    assert!(dist.contains(&ParamValue::F64(x)), "x={x} out of support");
}

/// **A pending row never enters the good set.** The constant liar imputes a
/// running trial at the worst observed loss and violation, which ties it with
/// the worst completed rows; counting those pending rows into the split size
/// made the good set larger than the completed rows could fill, so a tied
/// pending row was ranked into it. The split now counts completed rows only
/// and ranks every pending row after them — even one whose imputed loss
/// compares lower (`-0.0` against `+0.0`).
#[test]
fn tied_pending_rows_never_enter_the_good_set() {
    let make = |number: u64, loss: f64, violation: &[f64], pending: bool| Observation {
        number,
        loss,
        losses: Vec::new(),
        violation: violation_rank(violation),
        coords: BTreeMap::new(),
        pending,
        moved: false,
    };
    let numbers = |rows: &[Observation]| rows.iter().map(|obs| obs.number).collect::<Vec<_>>();

    // One completed row and nineteen pending rows tied with it.
    let mut tied = vec![make(0, 1.0, &[], false)];
    tied.extend((1..20).map(|number| make(number, 1.0, &[], true)));
    // Two completed rows and three pending rows tied on violation and loss,
    // one of them with the negative zero the liar can carry.
    let constrained = vec![
        make(0, 0.0, &[2.0], false),
        make(1, 0.0, &[2.0], false),
        make(2, -0.0, &[2.0], true),
        make(3, 0.0, &[2.0], true),
        make(4, 0.0, &[2.0], true),
    ];
    let settings = [
        Tpe::new(),
        Tpe::new().with_linear_split(false).with_gamma(1.0),
        legacy().with_gamma(1.0),
    ];
    for tpe in settings {
        for rows in [&tied, &constrained] {
            let completed = rows.iter().filter(|obs| !obs.pending).count();
            let (good, bad) = tpe.split_good_bad(rows.clone()).unwrap();
            assert!(
                good.iter().all(|obs| !obs.pending),
                "a pending row entered the good set: {:?}",
                numbers(&good)
            );
            assert_eq!(good.len() + bad.len(), rows.len());
            let expected = if tpe.linear_split {
                super::linear_split_point(completed)
            } else {
                super::split_point(completed, tpe.gamma)
            };
            assert_eq!(good.len(), expected, "n_good counts completed rows only");
            assert!(
                bad.iter()
                    .rev()
                    .take(rows.len() - completed)
                    .all(|obs| obs.pending),
                "pending rows rank after every completed row: {:?}",
                numbers(&bad)
            );
        }
    }
}

/// A seeded two-objective view with a fully co-occurring float parameter.
fn motpe_view(dist: &Distribution, space: &SpaceSchema) -> StudyView {
    let mut view = StudyView::new(
        STUDY,
        vec![Direction::Minimize, Direction::Minimize],
        Some(space.clone()),
    );
    for number in 0..20_u64 {
        let x = (number as f64) / 20.0;
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = TrialState::Complete;
        trial.values = Some(vec![x, 1.0 - x]);
        trial.params.insert("x", ParamValue::F64(x));
        trial.distributions.insert("x".to_owned(), dist.clone());
        view.upsert(trial);
    }
    view
}

/// The public builder routes a multi-objective `StudyView` through MOTPE rather
/// than the default random fallback, and still returns a supported parameter
/// that differs from the fallback's.
#[test]
fn motpe_samples_from_a_multi_objective_view() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
    let view = motpe_view(&dist, &space);
    let tpe = Tpe::new()
        .with_hssp(true)
        .with_startup_trials(0)
        .with_gamma(0.5)
        .with_ei_candidates(32);
    let sampled = tpe.sample_relative(&view, &meta(100, 5), &space).unwrap();
    let value = sampled.get("x").and_then(ParamValue::as_f64).unwrap();
    assert!((0.0..=1.0).contains(&value), "MOTPE returned x={value}");
    let fallback = Tpe::new()
        .with_startup_trials(0)
        .with_gamma(0.5)
        .with_ei_candidates(32)
        .sample_relative(&view, &meta(100, 5), &space)
        .unwrap();
    assert_ne!(sampled, fallback, "HSSP must replace the fallback's draw");
}

/// Independent multi-objective sampling uses the uniform fallback unless HSSP
/// is enabled.
#[test]
fn motpe_independent_sampling_is_opt_in() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
    let view = motpe_view(&dist, &space);
    let trial = meta(100, 5);
    let fallback = Random::new()
        .sample_independent(&view, &trial, "x", &dist)
        .unwrap();

    let disabled = Tpe::new()
        .sample_independent(&view, &trial, "x", &dist)
        .unwrap();
    assert_eq!(disabled, fallback, "HSSP is disabled by default");

    let enabled = Tpe::new()
        .with_hssp(true)
        .with_startup_trials(0)
        .sample_independent(&view, &trial, "x", &dist)
        .unwrap();
    assert_ne!(enabled, fallback, "enabled HSSP models the objective front");
}

/// Independent MOTPE startup counts completed observations only and begins
/// modelling as soon as that count reaches its configured threshold.
#[test]
fn motpe_independent_startup_counts_completed_observations() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
    let view_with = |completed: usize, pending: usize| {
        let mut view = StudyView::new(
            STUDY,
            vec![Direction::Minimize, Direction::Minimize],
            Some(space.clone()),
        );
        for number in 0..completed + pending {
            let x = f64::from(u32::try_from(number).unwrap()) / 20.0;
            let trial_number = u64::try_from(number).unwrap();
            let mut trial = FrozenTrial::new(
                TrialId::new(trial_number + 1),
                TrialNumber::new(trial_number),
                STUDY,
                0,
            );
            if number < completed {
                trial.state = TrialState::Complete;
                trial.values = Some(vec![x, 1.0 - x]);
            } else {
                trial.state = TrialState::Running;
            }
            trial.params.insert("x", ParamValue::F64(x));
            trial.distributions.insert("x".to_owned(), dist.clone());
            view.upsert(trial);
        }
        view
    };
    let sampler = Tpe::new()
        .with_hssp(true)
        .with_startup_trials(10)
        .with_ei_candidates(64);
    let uniform = |view: &StudyView, seed| {
        Random::new()
            .sample_independent(view, &meta(100, seed), "x", &dist)
            .unwrap()
    };
    let sample = |view: &StudyView, seed| {
        sampler
            .sample_independent(view, &meta(100, seed), "x", &dist)
            .unwrap()
    };

    let below_threshold = view_with(9, 1);
    for seed in [0, 1, 2, 5, 7, 42] {
        assert_eq!(
            sample(&below_threshold, seed),
            uniform(&below_threshold, seed),
            "a pending observation does not count toward startup (seed={seed})"
        );
    }

    let at_threshold = view_with(10, 1);
    assert!(
        [0, 1, 2, 5, 7, 42]
            .into_iter()
            .any(|seed| sample(&at_threshold, seed) != uniform(&at_threshold, seed)),
        "HSSP starts at the configured completed-trial count"
    );
    // On x86_64 Linux, this fixed ten-completion front, pending row, and seed
    // select this exact unit draw with 64 HSSP candidates. libm goldens are
    // target-specific, as in `motpe_seeded_proposals_are_pinned`.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    assert_eq!(
        sample(&at_threshold, 0).as_f64().unwrap().to_bits(),
        0x3fe9_2bda_068e_73ea,
        "the configured completed-trial count enters the pinned HSSP model"
    );
}

/// The linear split sizes the HSSP good set too, and does not read `gamma`:
/// over 20 observations it takes `ceil(0.1·20) = 2` where `gamma = 0.5`'s
/// sub-linear rule takes `ceil(0.5·√20) = 3`.
#[test]
fn motpe_takes_its_good_set_size_from_the_linear_split() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
    let view = motpe_view(&dist, &space);
    let sample = |tpe: Tpe| {
        tpe.with_hssp(true)
            .with_startup_trials(0)
            .with_ei_candidates(32)
            .sample_relative(&view, &meta(100, 5), &space)
            .unwrap()
    };
    let linear = sample(Tpe::new().with_gamma(0.5));
    assert_eq!(
        linear,
        sample(Tpe::new().with_linear_split(true).with_gamma(0.9)),
        "the linear split (the default) must not read gamma"
    );
    assert_ne!(
        linear,
        sample(Tpe::new().with_linear_split(false).with_gamma(0.5))
    );
}

/// The opt-in flag's explicit false form preserves default seeded samples in
/// multi-objective studies.
#[test]
fn motpe_disabled_matches_default_seeded_output() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
    let view = motpe_view(&dist, &space);
    let trial = meta(100, 5);
    let default = Tpe::new().sample_relative(&view, &trial, &space).unwrap();
    let explicitly_disabled = Tpe::new()
        .with_hssp(false)
        .sample_relative(&view, &trial, &space)
        .unwrap();
    assert_eq!(default, explicitly_disabled);
}

/// MOTPE repeats the same seeded proposal sequence as histories grow, across
/// separate sampler instances and independently rebuilt views.
#[test]
fn motpe_is_deterministic_across_repeated_sequences() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
    let run = || {
        let mut view = motpe_view(&dist, &space);
        let tpe = Tpe::new()
            .with_hssp(true)
            .with_startup_trials(0)
            .with_gamma(0.5)
            .with_ei_candidates(32);
        let mut sequence = Vec::new();
        for offset in 0..6_u64 {
            let number = 100 + offset;
            let sampled = tpe
                .sample_relative(&view, &meta(number, 5), &space)
                .unwrap();
            let x = sampled.get("x").and_then(ParamValue::as_f64).unwrap();
            sequence.push(sampled);

            let trial_number = 20 + offset;
            let mut trial = FrozenTrial::new(
                TrialId::new(trial_number + 1),
                TrialNumber::new(trial_number),
                STUDY,
                0,
            );
            trial.state = TrialState::Complete;
            trial.values = Some(vec![x, 1.0 - x]);
            trial.params.insert("x", ParamValue::F64(x));
            trial.distributions.insert("x".to_owned(), dist.clone());
            view.upsert(trial);
        }
        sequence
    };

    assert_eq!(run(), run());
}

/// When constraint reading is enabled, MOTPE keeps feasible trials ahead of
/// every infeasible trial, then fills any remaining good slots by violation.
#[test]
fn motpe_preserves_feasibility_first_ordering() {
    let make = |number: u64, losses: Vec<f64>, violation: &[f64]| Observation {
        number,
        loss: losses[0],
        losses,
        violation: violation_rank(violation),
        coords: BTreeMap::new(),
        pending: false,
        moved: false,
    };
    let observations = vec![
        make(0, vec![3.0, 3.0], &[]),
        make(1, vec![0.0, 0.0], &[0.5]),
        make(2, vec![2.0, 2.0], &[0.25]),
        make(3, vec![1.0, 1.0], &[0.8]),
    ];
    let (good, bad) = motpe::split_multi_objective(observations, 2).unwrap();
    assert_eq!(
        good.iter().map(|obs| obs.number).collect::<Vec<_>>(),
        [0, 2]
    );
    assert_eq!(bad.iter().map(|obs| obs.number).collect::<Vec<_>>(), [1, 3]);
}

/// a NaN constraint is infeasible and ranks after every finite
/// violation, so once the feasible and finite-violation trials run out it
/// fills the good set in trial order, rather than falling outside both the
/// feasible and the infeasible set and leaving the good set short.
#[test]
fn motpe_ranks_a_nan_violation_after_every_finite_one() {
    let make = |number: u64, losses: Vec<f64>, violation: &[f64]| Observation {
        number,
        loss: losses[0],
        losses,
        violation: violation_rank(violation),
        coords: BTreeMap::new(),
        pending: false,
        moved: false,
    };
    let observations = vec![
        make(0, vec![3.0, 3.0], &[]),
        make(1, vec![0.0, 0.0], &[f64::NAN]),
        make(2, vec![2.0, 2.0], &[0.25]),
        make(3, vec![1.0, 1.0], &[f64::NAN]),
    ];
    let (good, bad) = motpe::split_multi_objective(observations, 3).unwrap();
    assert_eq!(
        good.iter().map(|obs| obs.number).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(bad.iter().map(|obs| obs.number).collect::<Vec<_>>(), [3]);
}

/// Finite constraint vectors whose naive totals overflow keep their order in
/// the gathered TPE rows, the cached scalar history, and the constant liar.
#[test]
fn tpe_preserves_extreme_constraint_order_across_general_and_scalar_paths() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
    let mut view = StudyView::new(STUDY, vec![Direction::Minimize], Some(space));
    let constraints = [[1.1e308, 1.1e308], [1.0e308, 1.0e308]];
    for (number, (x, objective, constraint)) in
        [(0.1, -10.0, constraints[0]), (0.9, 10.0, constraints[1])]
            .into_iter()
            .enumerate()
    {
        let number = number as u64;
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = TrialState::Complete;
        trial.values = Some(vec![objective]);
        trial.constraints = constraint.to_vec();
        trial.params.insert("x", ParamValue::F64(x));
        trial.distributions.insert("x".to_owned(), dist.clone());
        view.upsert(trial);
    }
    let mut pending = FrozenTrial::new(TrialId::new(3), TrialNumber::new(2), STUDY, 0);
    pending.state = TrialState::Running;
    pending.params.insert("x", ParamValue::F64(0.5));
    pending.distributions.insert("x".to_owned(), dist.clone());
    view.upsert(pending);

    let tpe = Tpe::new()
        .with_constraints(true)
        .with_multivariate(false)
        .with_constant_liar(true)
        .with_startup_trials(0)
        .with_gamma(0.5)
        .with_ei_candidates(32);
    let params = [("x", &dist)];
    let rows = tpe.gather(&view, Direction::Minimize, &params);
    let (good, bad) = tpe.split_good_bad(rows.clone()).unwrap();
    assert_eq!(good.iter().map(|row| row.number).collect::<Vec<_>>(), [1]);
    assert_eq!(
        bad.iter().map(|row| row.number).collect::<Vec<_>>(),
        [0, 2],
        "the high violation wins over its better objective and earlier number; liar stays last"
    );

    let low = violation_rank(&constraints[1]);
    let high = violation_rank(&constraints[0]);
    assert!(low < high);
    assert_eq!(rows[0].violation, high);
    assert_eq!(rows[1].violation, low);
    assert_eq!(rows[2].violation, high, "liar inherits the worst rank");
    let history: Vec<_> = view
        .scalar_float_history("x")
        .map(|(_, _, _, violation, _)| violation)
        .collect();
    assert_eq!(history, [high, low, ViolationRank::ZERO]);

    let meta = meta(100, 7);
    let general = tpe.model_group(&params, rows, &meta).unwrap()[0].1;
    let scalar = tpe
        .sample_single(&view, Direction::Minimize, &meta, "x", &dist)
        .unwrap();
    assert_eq!(
        scalar, general,
        "fast scalar history must match general gathering"
    );
}

/// The scalar path gathers what the general path gathers, for float (from the
/// view's cached history), integer and categorical parameters alike: a
/// non-finite objective is skipped, a trial without the parameter still raises
/// the constant liar's maxima (so running trials join even when no finished
/// trial has the parameter), and a running trial without the parameter adds no
/// row. Both paths then sample the same value.
#[test]
fn scalar_path_matches_general_gathering_for_every_parameter_kind() {
    type Row = (Option<u32>, f64, TrialState);
    /// A distribution and how a row's index becomes one of its values.
    type Case<'dist> = (&'dist Distribution, fn(u32) -> ParamValue);
    let mixed: &[Row] = &[
        (Some(1), 4.0, TrialState::Complete),
        (Some(7), 1.0, TrialState::Complete),
        (Some(3), f64::NAN, TrialState::Complete),
        (None, 50.0, TrialState::Complete),
        (Some(5), 2.5, TrialState::Pruned),
        (Some(2), 3.0, TrialState::Complete),
        (Some(8), 0.5, TrialState::Complete),
        (Some(6), 0.0, TrialState::Running),
        (None, 0.0, TrialState::Running),
    ];
    let only_pending: &[Row] = &[
        (None, 1.0, TrialState::Complete),
        (Some(3), 0.0, TrialState::Running),
        (Some(6), 0.0, TrialState::Running),
    ];
    let float = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let int = Distribution::try_new_with_int(0, 9).unwrap();
    let cat = Distribution::try_new_with_categorical_labels(["a", "b", "c", "d"]).unwrap();
    let cases: [Case<'_>; 3] = [
        (&float, |i| ParamValue::F64(f64::from(i) / 10.0)),
        (&int, |i| ParamValue::I64(i64::from(i))),
        (&cat, |i| ParamValue::Cat(i % 4)),
    ];
    let scenarios: [(&[Row], &[u64], f64); 2] = [
        (mixed, &[0, 1, 4, 5, 6, 7], 50.0),
        (only_pending, &[1, 2], 1.0),
    ];
    let runs = cases
        .into_iter()
        .flat_map(|case| scenarios.into_iter().map(move |scenario| (case, scenario)));
    for ((dist, value), (rows, numbers, liar_loss)) in runs {
        let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], Some(space));
        for (number, &(x, objective, state)) in rows.iter().enumerate() {
            let number = number as u64;
            let mut trial =
                FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
            trial.state = state;
            if state != TrialState::Running {
                trial.values = Some(vec![objective]);
                trial.constraints = vec![(number % 3) as f64 - 1.0];
            }
            if let Some(x) = x {
                trial.params.insert("x", value(x));
                trial.distributions.insert("x".to_owned(), dist.clone());
            }
            view.upsert(trial);
        }
        let tpe = Tpe::new()
            .with_constraints(true)
            .with_multivariate(false)
            .with_constant_liar(true)
            .with_startup_trials(0)
            .with_gamma(0.5)
            .with_ei_candidates(32);
        let params = [("x", dist)];
        for seed in 0..16 {
            let meta = meta(100, seed);
            let general: Vec<_> = tpe
                .gather(&view, Direction::Minimize, &params)
                .into_iter()
                .filter(|row| row.coords.contains_key("x"))
                .collect();
            assert_eq!(
                general.iter().map(|row| row.number).collect::<Vec<_>>(),
                numbers
            );
            assert_eq!(
                general.last().unwrap().loss,
                liar_loss,
                "the liar takes the parameterless worst"
            );
            let general = tpe.model_group(&params, general, &meta).unwrap()[0].1;
            let scalar = tpe
                .sample_single(&view, Direction::Minimize, &meta, "x", dist)
                .unwrap();
            assert_eq!(scalar, general, "seed {seed}");
        }
    }
}

/// MOTPE orders infeasible finite vectors by their exact rank even when both
/// displayed `f64` totals overflow, independently of trial and objective order.
#[test]
fn motpe_preserves_extreme_constraint_order() {
    let mut view = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Minimize], None);
    for (number, (values, constraints)) in [
        (vec![-10.0, -10.0], vec![1.1e308, 1.1e308]),
        (vec![10.0, 10.0], vec![1.0e308, 1.0e308]),
    ]
    .into_iter()
    .enumerate()
    {
        let number = number as u64;
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = TrialState::Complete;
        trial.values = Some(values);
        trial.constraints = constraints;
        view.upsert(trial);
    }
    let tpe = Tpe::new().with_constraints(true);
    let rows = tpe.gather_multi(&view, &[]);
    let (good, bad) = motpe::split_multi_objective(rows, 1).unwrap();
    assert_eq!(good.iter().map(|row| row.number).collect::<Vec<_>>(), [1]);
    assert_eq!(bad.iter().map(|row| row.number).collect::<Vec<_>>(), [0]);
}

/// MOTPE's boundary selection reaches the exact WFG path through HSSP above
/// three objectives and remains stable on repeated splits.
#[test]
fn motpe_boundary_selection_supports_more_than_three_objectives() {
    let rows = [
        vec![1.0, 4.0, 4.0, 4.0],
        vec![4.0, 1.0, 4.0, 4.0],
        vec![4.0, 4.0, 1.0, 4.0],
        vec![4.0, 4.0, 4.0, 1.0],
        vec![2.0, 2.0, 2.0, 2.0],
    ];
    let make = |number: u64, losses: Vec<f64>| Observation {
        number,
        loss: losses[0],
        losses,
        violation: ViolationRank::ZERO,
        coords: BTreeMap::new(),
        pending: false,
        moved: false,
    };
    let observations: Vec<_> = rows
        .iter()
        .cloned()
        .enumerate()
        .map(|(number, row)| make(number as u64, row))
        .collect();
    let first = motpe::split_multi_objective(observations.clone(), 2).unwrap();
    let second = motpe::split_multi_objective(observations, 2).unwrap();
    assert_eq!(
        first.0.iter().map(|obs| obs.number).collect::<Vec<_>>(),
        second.0.iter().map(|obs| obs.number).collect::<Vec<_>>()
    );
    assert_eq!(first.0.len(), 2);
    assert_eq!(first.1.len(), 3);
}

/// THE MOTPE SELECTION ORACLE, through the sampler's `with_hssp` gate, on a
/// four-objective partial front with a hand-derived HSSP cut.
///
/// The front is `A = (2, 2, 2, 2)` (trial 5), `C = (1.99, 2.01, 2.01, 2.01)`
/// (trial 0), `D = (1.5, 3, 3, 3)` (trial 6) and the four unit corners
/// `(1, 4, 4, 4)`… (trials 1–4); thirteen dominated trials follow. Twenty
/// trials at `gamma = 0.25` give two good slots, so the seven-point front is
/// cut by HSSP against the reference `4.4` in every objective. `A` has the
/// largest box (`2.4⁴ ≈ 33.18`); after it, `C` adds only `0.01 · 2.39³ ≈
/// 0.137`, a corner `0.064`, and `D` adds `2.9 · 1.4³ − 2.4 · 1.4³ = 1.372`.
/// HSSP therefore picks `{A, D}` = trials `{5, 6}`, while the two largest
/// boxes `{A, C}` or the two lowest front trial numbers `{0, 1}` are the
/// plausible wrong cuts.
///
/// The good set's weights are uniform and two recency weights are both `1`,
/// so the MOTPE proposal equals bit for bit the single-objective proposal on
/// the same trials whose objective makes `{5, 6}` the best two. With the flag
/// off the study is drawn uniformly, exactly as [`Random`] draws it.
#[test]
fn motpe_hssp_cuts_a_four_objective_front_through_the_sampler() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
    let mut rows = vec![
        (0.15, vec![1.99, 2.01, 2.01, 2.01]),
        (0.1, vec![1.0, 4.0, 4.0, 4.0]),
        (0.2, vec![4.0, 1.0, 4.0, 4.0]),
        (0.25, vec![4.0, 4.0, 1.0, 4.0]),
        (0.3, vec![4.0, 4.0, 4.0, 1.0]),
        (0.8, vec![2.0, 2.0, 2.0, 2.0]),
        (0.85, vec![1.5, 3.0, 3.0, 3.0]),
    ];
    for k in 0..13_u32 {
        let worse = 0.1f64.mul_add(f64::from(k), 5.0);
        rows.push((0.025f64.mul_add(f64::from(k), 0.35), vec![worse; 4]));
    }
    // A view over `rows`, recording `values(number, losses)` as each trial's
    // objective vector.
    let view_of = |directions: usize, values: &dyn Fn(u64, &[f64]) -> Vec<f64>| {
        let mut view = StudyView::new(
            STUDY,
            vec![Direction::Minimize; directions],
            Some(space.clone()),
        );
        for (number, (x, losses)) in (0_u64..).zip(&rows) {
            let mut trial =
                FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
            trial.state = TrialState::Complete;
            trial.values = Some(values(number, losses));
            trial.params.insert("x", ParamValue::F64(*x));
            trial.distributions.insert("x".to_owned(), dist.clone());
            view.upsert(trial);
        }
        view
    };
    let front = view_of(4, &|_, losses| losses.to_vec());
    let best_two = |good: [u64; 2]| {
        view_of(1, &move |number, _| {
            vec![if good.contains(&number) { 0.0 } else { 1.0 }]
        })
    };

    let probe = meta(1000, 42);
    let tpe = Tpe::new().with_ei_candidates(64);
    let sample = |tpe: Tpe, view: &StudyView| tpe.sample_relative(view, &probe, &space).unwrap();

    let hssp = sample(tpe.with_hssp(true), &front);
    assert_eq!(
        hssp,
        sample(tpe, &best_two([5, 6])),
        "HSSP must cut the front to the hand-derived {{A, D}}"
    );
    for wrong in [[0, 5], [0, 1]] {
        assert_ne!(
            hssp,
            sample(tpe, &best_two(wrong)),
            "the oracle must tell {{A, D}} from {wrong:?}"
        );
    }

    let off = sample(tpe, &front);
    assert_eq!(
        off,
        Random::new()
            .sample_relative(&front, &probe, &space)
            .unwrap()
    );
    assert_ne!(hssp, off, "the flag must route the study through HSSP");
}

/// A seeded MOTPE history: `n` completed rows with `m` objectives on a
/// coarse grid (so fronts hold ties and exact duplicates), every seventh row
/// infeasible, and two pending liar rows that must never enter the good set.
fn motpe_seeded_rows(n: u64, m: usize) -> Vec<Observation> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ (m as u64);
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        f64::from(u32::try_from(state >> 60).unwrap()) / 4.0
    };
    (0..n + 2)
        .map(|number| {
            let losses: Vec<f64> = (0..m).map(|_| next()).collect();
            let violation = if number % 7 == 3 {
                ViolationRank::from_constraints(&[
                    f64::from(u32::try_from(number % 5).unwrap()) + 1.0
                ])
            } else {
                ViolationRank::ZERO
            };
            Observation {
                number,
                loss: losses[0],
                losses,
                violation,
                coords: BTreeMap::new(),
                pending: number >= n,
                moved: false,
            }
        })
        .collect()
}

/// the MOTPE good set on seeded histories, pinned on the full-ranking
/// implementation before the ranking learned to stop at the fronts the split
/// needs. The two-objective fronts end at 4, 8, 13, 20, 24, … rows and the
/// three-objective ones at 10, 21, 30, …, so the sizes cut inside a front
/// (HSSP), land on a front boundary (8), take every one of the 51 feasible
/// rows, and spill into the infeasible rows.
/// Each case lists the good set, or (`true`) the completed rows it leaves out.
#[test]
fn motpe_seeded_good_sets_are_pinned() {
    let cases: [(usize, usize, bool, &[u64]); 24] = [
        (2, 1, false, &[14]),
        (2, 2, false, &[14, 21]),
        (2, 3, false, &[2, 14, 21]),
        (2, 5, false, &[2, 8, 13, 14, 21]),
        (2, 8, false, &[2, 7, 8, 13, 14, 21, 35, 56]),
        (2, 12, false, &[2, 7, 8, 13, 14, 21, 29, 33, 35, 37, 54, 56]),
        (
            2,
            25,
            true,
            &[
                0, 1, 3, 4, 9, 10, 11, 15, 16, 17, 18, 20, 22, 24, 25, 26, 27, 30, 31, 32, 38, 39,
                40, 43, 44, 45, 46, 47, 50, 51, 52, 55, 57, 58, 59,
            ],
        ),
        (
            2,
            40,
            true,
            &[
                0, 1, 3, 10, 11, 16, 17, 18, 22, 24, 26, 30, 31, 32, 38, 45, 50, 52, 57, 59,
            ],
        ),
        (2, 51, true, &[3, 10, 17, 24, 31, 38, 45, 52, 59]),
        (2, 52, true, &[3, 17, 24, 31, 38, 45, 52, 59]),
        (2, 55, true, &[3, 24, 38, 52, 59]),
        (2, 59, true, &[59]),
        (3, 1, false, &[57]),
        (3, 2, false, &[47, 57]),
        (3, 3, false, &[34, 47, 57]),
        (3, 5, false, &[16, 34, 37, 47, 57]),
        (3, 8, false, &[7, 16, 18, 32, 34, 37, 47, 57]),
        (
            3,
            12,
            false,
            &[4, 7, 16, 18, 19, 28, 32, 34, 37, 47, 49, 57],
        ),
        (
            3,
            25,
            true,
            &[
                0, 1, 2, 3, 5, 6, 8, 9, 10, 12, 13, 14, 15, 17, 20, 21, 24, 25, 27, 30, 31, 33, 35,
                36, 38, 42, 43, 45, 48, 50, 51, 52, 53, 58, 59,
            ],
        ),
        (
            3,
            40,
            true,
            &[
                2, 3, 9, 10, 12, 14, 17, 24, 27, 30, 31, 33, 35, 36, 38, 45, 48, 52, 53, 59,
            ],
        ),
        (3, 51, true, &[3, 10, 17, 24, 31, 38, 45, 52, 59]),
        (3, 52, true, &[3, 17, 24, 31, 38, 45, 52, 59]),
        (3, 55, true, &[3, 24, 38, 52, 59]),
        (3, 59, true, &[59]),
    ];
    for (m, n_good, complement, expected) in cases {
        let (good, bad) = motpe::split_multi_objective(motpe_seeded_rows(60, m), n_good).unwrap();
        assert_eq!((good.len(), bad.len()), (n_good, 62 - n_good));
        assert!(bad.iter().rev().take(2).all(|obs| obs.pending));
        let numbers: Vec<u64> = if complement {
            (0..60)
                .filter(|number| good.iter().all(|obs| obs.number != *number))
                .collect()
        } else {
            good.iter().map(|obs| obs.number).collect()
        };
        assert_eq!(numbers, expected, "m={m} n_good={n_good}");
    }
}

/// seeded MOTPE proposals over a 300-trial two- and three-objective
/// history, joint and independent, pinned bit for bit on the full-ranking
/// implementation. x86_64-gated like the other TPE digests (libm results).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn motpe_seeded_proposals_are_pinned() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new("x", dist.clone()).unwrap()]).unwrap();
    let mut bits = Vec::new();
    for m in [2, 3] {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize; m], Some(space.clone()));
        let completed = motpe_seeded_rows(300, m)
            .into_iter()
            .filter(|row| !row.pending);
        for row in completed {
            let number = row.number;
            let mut trial =
                FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
            trial.state = TrialState::Complete;
            trial.values = Some(row.losses);
            let x = f64::from(u32::try_from((number * 37) % 101).unwrap()) / 100.0;
            trial.params.insert("x", ParamValue::F64(x));
            trial.distributions.insert("x".to_owned(), dist.clone());
            view.upsert(trial);
        }
        for seed in [0, 7] {
            let probe = meta(300, seed);
            let joint = Tpe::new()
                .with_hssp(true)
                .sample_relative(&view, &probe, &space)
                .unwrap();
            let independent = Tpe::new()
                .with_hssp(true)
                .with_multivariate(false)
                .sample_independent(&view, &probe, "x", &dist)
                .unwrap();
            for value in [joint.get("x").copied().unwrap(), independent] {
                bits.push(value.as_f64().unwrap().to_bits());
            }
        }
    }
    assert_eq!(
        bits,
        [
            0x3fe8_1aa6_5f78_eb07,
            0x3fe8_1aa6_5f78_eb07,
            0x3fe7_ffb3_1746_075a,
            0x3fe9_85e5_a0e3_5592,
            0x3f53_590a_d30b_af44,
            0x3f78_d7fb_d8b3_8ae7,
            0x3f52_f996_49ec_fbcf,
            0x3f97_f231_0840_38cc,
        ],
        "got {bits:#x?}"
    );
}

/// the MOTPE ranking stops at the fewest leading fronts that hold the
/// requested count, and gives every covered point exactly its full
/// nondomination rank, for one to four objectives, ties, duplicates and
/// incomparable (`NaN`) rows.
#[test]
fn motpe_leading_ranks_match_the_full_sort_on_the_fronts_they_cover() {
    use crate::pareto::{self, Point};
    for m in 1..=4 {
        let mut rows: Vec<Vec<f64>> = motpe_seeded_rows(40, m)
            .into_iter()
            .map(|row| row.losses)
            .collect();
        rows[5][0] = f64::NAN;
        rows[17] = rows[9].clone();
        let points: Vec<Point<'_>> = rows
            .iter()
            .map(|row| Point::new_with_unconstrained(row))
            .collect();
        let directions = vec![Direction::Minimize; m];
        let full = pareto::non_domination_ranks(&points, &directions);
        let last = *full.iter().max().unwrap();
        assert_eq!(full[5], last, "NaN ranks last");
        for needed in 0..=points.len() + 1 {
            let fronts = (0..=last)
                .find(|&k| needed <= full.iter().filter(|&&rank| rank < k).count())
                .unwrap_or(last + 1);
            let expected: Vec<usize> = full
                .iter()
                .map(|&rank| if rank < fronts { rank } else { usize::MAX })
                .collect();
            assert_eq!(
                motpe::leading_ranks(&points, &directions, needed),
                expected,
                "m={m} needed={needed}"
            );
        }
    }
}
