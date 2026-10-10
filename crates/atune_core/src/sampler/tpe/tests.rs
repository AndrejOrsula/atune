//! TPE's correctness oracle.
//!
//! The point of this module is not "TPE compiles" — it is that TPE **searches
//! better than random**, that the reason it does is pinned by focused tests
//! (the split, the density-ratio direction, the argmax), that the constant
//! liar is really wired through the loop, and that a torn-down study resumes
//! identically. The heavy tests run sequentially with a fixed seed, so they are
//! deterministic computations rather than statistical flukes.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::needless_pass_by_value,
    reason = "tests may panic, compare exact constants, average small counts, and take spaces by value for readability"
)]

use super::{
    Draw, Obs, ParamEstimator, Tpe, decompose, normalize_loss, recency_weights, split_point,
};
use crate::clock::ManualClock;
use crate::error::Result;
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::objective::{Outcome, TrialCtx};
use crate::sampler::{Random, Sampler};
use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, Scale, SpaceSchema};
use crate::study::{Budget, Direction, Study, StudyConfig, StudyView};
use crate::trial::{FrozenTrial, TrialMeta, TrialState};
use std::collections::BTreeMap;
use std::sync::Arc;

const STUDY: StudyId = StudyId::new(1);

// ------------------------------------------------------------- construction

fn meta(number: u64, seed: u64) -> TrialMeta {
    TrialMeta::derive(TrialId::new(number + 1), TrialNumber::new(number), seed)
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
    assert_eq!(split_point(0, 0.25), 0);
    assert_eq!(split_point(1, 0.25), 1);
    assert_eq!(split_point(2, 0.25), 1, "sqrt(2)*0.25≈0.35 -> ceil 1");
    assert_eq!(split_point(16, 0.25), 1, "sqrt(16)*0.25 = 1");
    assert_eq!(split_point(100, 0.25), 3, "sqrt(100)*0.25 = 2.5 -> 3");
    assert_eq!(split_point(400, 0.25), 5, "sqrt(400)*0.25 = 5");
    // Sub-linear: doubling n does not double n_good.
    assert!(split_point(200, 0.25) < 2 * split_point(100, 0.25));
    // Always leaves at least one bad trial.
    for n in 2..500 {
        let g = split_point(n, 0.25);
        assert!(g >= 1 && g < n, "n={n} g={g}");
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
            let g = split_point(n, gamma);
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
    let dist = Distribution::float(-5.0, 5.0).unwrap();

    for sampler in [
        Tpe::new().with_gamma(f64::NAN),
        Tpe::new().with_gamma(0.0),
        Tpe::new().with_gamma(1.5),
        Tpe::new().with_prior_weight(f64::INFINITY),
        Tpe::new().with_prior_weight(0.0),
    ] {
        assert!(sampler.infer_relative_space(&view).is_err());
        assert!(sampler.sample_relative(&view, &trial, &space).is_err());
        assert!(
            sampler
                .sample_independent(&view, &trial, "x", &dist)
                .is_err()
        );
    }

    // Zero is normalized by the existing infallible candidate builder, and a
    // deliberately huge count remains accepted because startup sampling does
    // not allocate or iterate over candidates.
    let normalized = Tpe::new().with_ei_candidates(0);
    assert!(normalized.sample_relative(&view, &trial, &space).is_ok());
    let intentional = Tpe::new().with_ei_candidates(usize::MAX);
    assert!(intentional.sample_relative(&view, &trial, &space).is_ok());
}

/// The direction normalization: minimize keeps the value, maximize flips it, so
/// "smaller loss is better" holds for both.
#[test]
fn loss_normalization_respects_direction() {
    assert_eq!(normalize_loss(3.0, Direction::Minimize), 3.0);
    assert_eq!(normalize_loss(3.0, Direction::Maximize), -3.0);
    // A better maximize value is a smaller loss.
    assert!(normalize_loss(10.0, Direction::Maximize) < normalize_loss(2.0, Direction::Maximize));
}

// ================================================================ UNIT: weights

/// The recency ramp: flat ones below 25, then a rising ramp with the newest 25
/// pinned at full weight — Optuna's `default_weights`.
#[test]
fn recency_weights_ramp_up_towards_the_present() {
    assert_eq!(recency_weights(0), [] as [f64; 0]);
    assert_eq!(recency_weights(5), vec![1.0; 5]);
    assert_eq!(recency_weights(24), vec![1.0; 24]);

    let w = recency_weights(60);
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
    let dist = Distribution::float(0.0, 1.0).unwrap();
    // Good trials cluster near 0.2, bad ones near 0.8.
    let good: Vec<(Draw, f64)> = (0..20).map(|_| (Draw::Unit(0.2), 1.0)).collect();
    let bad: Vec<(Draw, f64)> = (0..20).map(|_| (Draw::Unit(0.8), 1.0)).collect();
    let estimator = ParamEstimator::build(&dist, &good, &bad, 1.0, 0.01);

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
    let dist = Distribution::cat_labels(["a", "b", "c"]).unwrap();
    // Good trials chose category 0; bad trials chose category 2.
    let good: Vec<(Draw, f64)> = (0..10).map(|_| (Draw::Cat(0), 1.0)).collect();
    let bad: Vec<(Draw, f64)> = (0..10).map(|_| (Draw::Cat(2), 1.0)).collect();
    let estimator = ParamEstimator::build(&dist, &good, &bad, 1.0, 0.01);
    assert!(estimator.score(Draw::Cat(0)) > estimator.score(Draw::Cat(2)));
}

// ============================================================ UNIT: model + argmax

/// The whole per-group pipeline — split, weight, build, sample candidates, pick
/// the argmax — must land the sample near the region the good trials occupy.
/// A wrong split or a flipped argmax would land it near the bad region instead.
#[test]
fn model_group_samples_near_the_good_region() {
    let dist = Distribution::float(0.0, 1.0).unwrap();
    let name = "x";
    // 40 observations: objective is minimized near x = 0.25, worst near x = 0.9.
    let mut obs = Vec::new();
    for k in 0..40_u64 {
        let x = f64::from(u32::try_from(k).unwrap()) / 40.0;
        let objective = (x - 0.25).powi(2);
        obs.push(Obs {
            number: k,
            loss: objective,
            violation: 0.0,
            coords: [(name.to_owned(), Draw::Unit(x))].into_iter().collect(),
            pending: false,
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
    let f = Distribution::float(0.0, 1.0).unwrap();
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
    let groups = decompose(&params, &view);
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
    let groups2 = decompose(&[("a", &f), ("b", &f)], &view2);
    assert_eq!(groups2.len(), 1, "co-occurring parameters share a group");
    assert_eq!(groups2[0], vec!["a".to_owned(), "b".to_owned()]);
}

// ===================================================== PENDING AWARENESS / LIAR

/// THE CONSTANT-LIAR TEST, with real pending trials in the view. Imputing the
/// running trials with the worst objective must **repel** the next sample from
/// where the workers are already looking. Proven by sampling the same trial
/// with and without the pending trials present and showing the sample moves.
#[test]
fn constant_liar_repels_the_sample_from_pending_trials() {
    let dist = Distribution::float(0.0, 1.0).unwrap();
    let space = SpaceSchema::new([ParamSpec::new("x", dist.clone()).unwrap()]).unwrap();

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

/// Every value TPE proposes lies in its declared support — for every kind,
/// including log and stepped — well past the startup phase.
#[test]
fn every_sampled_value_is_in_support_for_every_kind() {
    let space = SpaceSchema::new([
        ParamSpec::new("cont", Distribution::float(-2.5, 6.0).unwrap()).unwrap(),
        ParamSpec::new("log", Distribution::float_log(1e-5, 1e-1).unwrap()).unwrap(),
        ParamSpec::new("step", Distribution::float_step(0.0, 11.0, 3.0).unwrap()).unwrap(),
        ParamSpec::new("ints", Distribution::int(-7, 7).unwrap()).unwrap(),
        ParamSpec::new("intlog", Distribution::int_log(1, 1024).unwrap()).unwrap(),
        ParamSpec::new(
            "cat",
            Distribution::cat_labels(["adam", "sgd", "rms"]).unwrap(),
        )
        .unwrap(),
        ParamSpec::new("flag", Distribution::boolean()).unwrap(),
    ])
    .unwrap();

    // A real study of 60 trials, so the sampler is well past startup and every
    // group has data; then assert support on every trial's parameters.
    let study = Study::builder()
        .sampler(Arc::new(Tpe::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(60))
        .create(
            StudyConfig::new("support")
                .with_seed(7)
                .with_space(space.clone()),
        )
        .unwrap();
    study
        .optimize(|ctx| {
            let cont = ctx.suggest_f64("cont", -2.5..=6.0, Scale::Linear)?;
            ctx.suggest_f64("log", 1e-5..=1e-1, Scale::Log)?;
            // The stepped grid has no `suggest_f64` sugar, so ask for it with the
            // exact distribution the space declares.
            ctx.suggest("step", &Distribution::float_step(0.0, 11.0, 3.0)?)?;
            ctx.suggest_int("ints", -7..=7, Scale::Linear)?;
            ctx.suggest_int("intlog", 1..=1024, Scale::Log)?;
            ctx.suggest_cat("cat", &["adam", "sgd", "rms"])?;
            ctx.suggest_bool("flag")?;
            Ok(cont.into())
        })
        .unwrap();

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
        .budget(Budget::trials(40))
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
    let dist = Distribution::float(0.0, 1.0).unwrap();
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
    SpaceSchema::new([
        ParamSpec::new("x", Distribution::float(-5.0, 5.0).unwrap()).unwrap(),
        ParamSpec::new("y", Distribution::float(-5.0, 5.0).unwrap()).unwrap(),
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
        .budget(Budget::trials(trials))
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
        .storage(storage.clone())
        .sampler(Arc::new(Tpe::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(20))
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
        .budget(Budget::trials(40))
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

    struct TempDir {
        path: std::path::PathBuf,
    }
    impl TempDir {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "atune-tpe-{tag}-{}-{:?}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
        fn file(&self) -> std::path::PathBuf {
            self.path.join("study.jsonl")
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    // Run the whole tear-down-and-resume procedure on a fresh journal: 20
    // trials, drop *everything*, reopen the file, load, run 20 more.
    let split_run = |tag: &str| -> BTreeMap<u64, Assignment> {
        let dir = TempDir::new(tag);
        let id = {
            let first = Study::builder()
                .storage(Arc::new(JournalStorage::open(dir.file()).unwrap()))
                .sampler(Arc::new(Tpe::new()))
                .clock(Arc::new(ManualClock::new(0)))
                .budget(Budget::trials(20))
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
            .storage(Arc::new(JournalStorage::open(dir.file()).unwrap()))
            .sampler(Arc::new(Tpe::new()))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(40))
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
        .budget(Budget::trials(80))
        .create(
            StudyConfig::new("parallel")
                .with_seed(5)
                .with_space(sphere_space()),
        )
        .unwrap();
    study.optimize(sphere).unwrap();

    let view = study.view().unwrap();
    assert_eq!(view.completed().count(), 80, "every trial finished");
    let dist = Distribution::float(-5.0, 5.0).unwrap();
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
        .budget(Budget::trials(trials))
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
    let space = SpaceSchema::new([
        ParamSpec::new("x", Distribution::float(-5.12, 5.12).unwrap()).unwrap(),
        ParamSpec::new("y", Distribution::float(-5.12, 5.12).unwrap()).unwrap(),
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
    let space = SpaceSchema::new([
        ParamSpec::new("x", Distribution::float(-5.12, 5.12).unwrap()).unwrap(),
        ParamSpec::new("y", Distribution::float(-5.12, 5.12).unwrap()).unwrap(),
    ])
    .unwrap();
    assert_tpe_beats_random("rastrigin", space, 200, 3.0, |ctx| {
        let x = ctx.suggest_f64("x", -5.12..=5.12, Scale::Linear)?;
        let y = ctx.suggest_f64("y", -5.12..=5.12, Scale::Linear)?;
        let term = |v: f64| v.mul_add(v, -10.0 * (std::f64::consts::TAU * v).cos());
        Ok((20.0 + term(x) + term(y)).into())
    });
}

/// BOOTH — a quadratic with a strong x–y interaction, minimized at (1, 3). This
/// is the one that catches a per-parameter model that ignores correlation.
#[test]
fn tpe_beats_random_on_booth() {
    let space = SpaceSchema::new([
        ParamSpec::new("x", Distribution::float(-10.0, 10.0).unwrap()).unwrap(),
        ParamSpec::new("y", Distribution::float(-10.0, 10.0).unwrap()).unwrap(),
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
    let dist = Distribution::float(0.0, 1.0).unwrap();
    let name = "x";
    let observations = |tpe: &Tpe| {
        (0..40_u64)
            .map(|k| {
                let x = f64::from(u32::try_from(k).unwrap()) / 40.0;
                Obs {
                    number: k,
                    loss: (x - 0.25).powi(2),
                    violation: if tpe.constraints() {
                        (0.5 - x).max(0.0)
                    } else {
                        0.0
                    },
                    coords: [(name.to_owned(), Draw::Unit(x))].into_iter().collect(),
                    pending: false,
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
    let space =
        SpaceSchema::new([ParamSpec::new("x", Distribution::float(0.0, 1.0).unwrap()).unwrap()])
            .unwrap();
    let near_the_boundary = |tpe: Tpe| {
        let study = Study::builder()
            .sampler(Arc::new(tpe))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(60))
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
    let storage = Arc::new(crate::storage::MemStorage::new());
    let first = Study::builder()
        .storage(storage.clone())
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(5))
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
            .storage(storage.clone())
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
