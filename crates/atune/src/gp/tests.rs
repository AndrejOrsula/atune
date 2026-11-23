//! In-crate goldens and behavioural tests for GP-EI.
//!
//! The exact numerical goldens for the pieces — [`logei`](super::logei),
//! [`kernel`](super::kernel) and the [`linalg`](super::linalg) Cholesky — live
//! in those submodules, where they can reach the private items; the
//! [`erfcx`](super::erfcx) golden lives with the shared implementation in
//! `atune_core::special`. This file pins the two things only the assembled
//! module can show: the **GP posterior** against a hand/`mpmath`-computed
//! kernel-algebra reference, and the
//! **sampler behaviour** (determinism, the warmup fallback, define-by-run, and
//! `contains` for every kind).
// Design provenance: the exact-golden discipline — `docs/project/contributing.md#numerical-validation`.

#![expect(
    clippy::excessive_precision,
    reason = "tests pin full-precision reference constants"
)]
#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

use super::acquisition::Axes;
use super::{Gp, GpEi, Kernel, OPTUNA_CANDIDATES, OPTUNA_STARTUP_TRIALS, Posterior, acquisition};
use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::sampler;
use atune_core::sampler::{Qmc, Random, Sampler};
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};
use rand::TryRng;
use std::collections::BTreeSet;
use std::convert::Infallible;
use std::sync::Arc;

const STUDY: StudyId = StudyId::new(1);

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol + tol * want.abs(),
        "{what}: got {got:.18e}, want {want:.18e}, |diff| {:.3e}",
        (got - want).abs()
    );
}

/// THE GP POSTERIOR GOLDEN.
///
/// A small hand-computable case with **fixed** hyperparameters (bypassing the
/// median heuristic via [`Gp::try_new_with_hyperparameters`]), asserting the posterior
/// `μ(x*)` and `σ²(x*)` against a 50-digit `mpmath` evaluation of the exact
/// kernel algebra `μ = k*ᵀK⁻¹y`, `σ² = k(x*,x*) − k*ᵀK⁻¹k*`. This pins the
/// Cholesky solve: a sign error in `α`, a transposed solve, or a wrong `k*`
/// reddens it. The asymmetric test points (`x* = 0.25`, `0.7`) are what catch a
/// sign error — the symmetric midpoint `μ(0.5) = 0` would not.
#[test]
fn gp_posterior_matches_the_kernel_algebra() {
    // Two 1-D points X = {0, 1}, targets y = {-1, +1}, ℓ = 1, σ_f² = 1,
    // σ_n² = 1e-6.
    let gp =
        Gp::try_new_with_hyperparameters(&[vec![0.0], vec![1.0]], &[-1.0, 1.0], 1.0, 1.0, 1e-6)
            .unwrap();

    // (x*, μ, σ²) from mpmath at 50 dps.
    let cases: &[(f64, f64, f64)] = &[
        (0.25, -0.578_378_436_884_229_25, 0.052_318_013_737_718_58),
        (0.5, 0.0, 0.098_869_284_749_035_94),
        (0.7, 0.470_629_028_754_453_59, 0.067_116_464_574_308_48),
    ];
    for &(x, mean, variance) in cases {
        let Posterior {
            mean: got_mean,
            variance: got_var,
        } = gp.posterior(&[x]);
        close(got_mean, mean, 1e-9, &format!("μ({x})"));
        close(got_var, variance, 1e-9, &format!("σ²({x})"));
    }

    // A 3-point asymmetric case with non-trivial hyperparameters: X = {0.1, 0.5,
    // 0.9}, y = {1, -2, 0.5}, ℓ = 0.3, σ_f² = 2, σ_n² = 1e-4.
    let gp3 = Gp::try_new_with_hyperparameters(
        &[vec![0.1], vec![0.5], vec![0.9]],
        &[1.0, -2.0, 0.5],
        0.3,
        2.0,
        1e-4,
    )
    .unwrap();
    for &(x, mean, variance) in &[
        (0.2, 0.315_743_824_741_453_23, 0.225_422_091_342_324_79),
        (0.6, -1.722_022_419_648_313_5, 0.214_075_182_478_855_43),
    ] {
        let Posterior {
            mean: got_mean,
            variance: got_var,
        } = gp3.posterior(&[x]);
        close(got_mean, mean, 1e-9, &format!("3pt μ({x})"));
        close(got_var, variance, 1e-9, &format!("3pt σ²({x})"));
    }
}

/// THE STANDARDIZED-FRAME GOLDEN.
///
/// Every *other* posterior/logEI golden builds the GP through
/// [`Gp::try_new_with_hyperparameters`], which pins `target_mean = 0` and
/// `target_std = 1` — so the standardize / un-standardize round-trip is an
/// identity no-op and is never actually exercised. This golden closes that gap:
/// it fits a real [`Gp::try_new`] on **non-zero-mean, non-unit-scale** targets
/// (`y = [10, 12, 8, 11]`, so `target_mean = 10.25` and
/// `target_std = √(35/16) ≈ 1.479`), then pins three things a 60-dps `mpmath`
/// reference computes *independently* from the documented equations:
///
/// 1. `fit` **standardizes** — `z = (y − mean)/std` are the GP's real targets;
/// 2. `posterior` **un-standardizes** — `μ_obj = μ_std·std + mean` and
///    `σ²_obj = σ²_std·std²`, back in the objective's own units; and
/// 3. `log_ei` compares the incumbent `best` to `μ` in the **same standardized
///    frame** — `u = (min(z) − μ_std)/σ_std`, never a frame-mixed quantity.
///
/// The reference values are reachable only if all three hold: `μ_obj ≈ 12.48`
/// needs the `+10.25` un-standardization, and `log_ei ≈ −792.5` / `−5.21` need
/// `best` and `μ` in one and the same standardized frame. Injecting the classic
/// frame error — using the un-standardized [`Gp::posterior`] inside
/// [`Gp::log_ei`] instead of the standardized path, so an un-standardized
/// `μ ≈ 12.48` is compared against a standardized `best = min(z) ≈ −1.52` —
/// reddens the `log_ei` cases.
#[test]
fn fit_standardizes_and_posterior_and_acquisition_share_the_frame() {
    // ℓ = median pairwise distance of {0.1, 0.4, 0.6, 0.9} = 0.4; σ_f² = 1,
    // σ_n² = 1e-6; mean = 10.25, std = √(35/16) ≈ 1.479019945774904.
    let gp = Gp::try_new(
        &[vec![0.1], vec![0.4], vec![0.6], vec![0.9]],
        &[10.0, 12.0, 8.0, 11.0],
    )
    .unwrap();

    // (x*, un-standardized μ, un-standardized σ²) from mpmath at 60 dps: these
    // pin the standardize-fit-then-un-standardize round-trip (μ ≈ 12.48 is far
    // outside the standardized frame, so it can only be the un-standardized
    // value).
    let posterior_cases: &[(f64, f64, f64)] = &[
        (0.35, 12.480_861_729_988_603_8, 0.012_843_150_517_185_608_8),
        (0.75, 8.368_815_756_899_847_34, 0.063_851_138_215_616_857_2),
    ];
    for &(x, mean, variance) in posterior_cases {
        let Posterior {
            mean: got_mean,
            variance: got_var,
        } = gp.posterior(&[x]);
        close(got_mean, mean, 1e-9, &format!("fit μ({x})"));
        close(got_var, variance, 1e-9, &format!("fit σ²({x})"));
    }

    // logEI evaluated in the standardized frame (minimize): u = (min(z) −
    // μ_std)/σ_std, log_ei = ln σ_std + log_h(u), from mpmath at 60 dps. The
    // deep-tail case (x* = 0.35, u ≈ −39.5) also drives the erfcx middle branch.
    let logei_cases: &[(f64, f64)] = &[
        (0.35, -792.510_812_383_196_913),
        (0.75, -5.205_388_268_569_167_2),
    ];
    for &(x, want) in logei_cases {
        close(
            gp.log_ei(&[x], Direction::Minimize),
            want,
            1e-9,
            &format!("fit log_ei({x})"),
        );
    }
}

/// Finite targets with an unrepresentable squared spread must not produce an
/// accepted GP whose posterior is poisoned. Both fit paths share normalization.
#[test]
fn extreme_target_spread_is_finite_or_refused_by_both_fit_paths() {
    let inputs = [vec![0.5], vec![0.5]];
    let targets = [-1e308, 1e308];

    for fit in [
        Gp::try_new(&inputs, &targets),
        Gp::try_new_with_mle(&inputs, &targets, 17),
    ] {
        match fit {
            Ok(gp) => {
                assert!(gp.alpha.iter().all(|value| value.is_finite()));
                let Posterior { mean, variance } = gp.posterior(&[0.5]);
                assert!(mean.is_finite(), "accepted GP has finite mean: {mean}");
                assert!(
                    variance.is_finite(),
                    "accepted GP has finite variance: {variance}"
                );
            }
            Err(super::Error::Sampler(_)) => {}
            Err(error) => panic!("unexpected GP fit error: {error}"),
        }
    }
}

/// Large finite constants have representable zero variance and must retain their
/// objective scale instead of overflowing while computing the mean.
#[test]
fn large_constant_targets_remain_finite_in_both_fit_paths() {
    let inputs = [vec![0.25], vec![0.75]];
    let targets = [1e308, 1e308];

    for fit in [
        Gp::try_new(&inputs, &targets),
        Gp::try_new_with_mle(&inputs, &targets, 17),
    ] {
        let gp = fit.expect("a finite constant target has representable variance");
        let Posterior { mean, variance } = gp.posterior(&[0.5]);
        assert!(mean.is_finite(), "accepted GP has finite mean: {mean}");
        assert!(
            variance.is_finite(),
            "accepted GP has finite variance: {variance}"
        );
        assert_eq!(mean, 1e308, "constant objective scale is preserved");
    }
}

/// Every public GP training constructor rejects rows with inconsistent
/// dimensions instead of letting the kernel compare only their shared prefix.
#[test]
fn public_constructors_reject_ragged_training_inputs() {
    let inputs = [vec![0.0], vec![0.5, 0.75]];
    let targets = [0.0, 1.0];

    let _ = Gp::try_new(&inputs, &targets).expect_err("fit");
    let _ = Gp::try_new_with_mle(&inputs, &targets, 17).expect_err("fit_mle");

    let _ = Gp::try_new_with_hyperparameters(&inputs, &targets, 0.5, 1.0, 1e-6)
        .expect_err("with_hyperparameters");

    let _ =
        Gp::try_new_with_map(&inputs, &targets, &[], /* ard */ false).expect_err("fit_map control");
}

/// The internal model boundary must account for signal amplitude when it checks
/// whether inverse scaling can produce a finite posterior variance. This is a
/// model-boundary case, not evidence that public MLE fitting selects this
/// amplitude for any particular dataset.
#[test]
fn inverse_variance_bound_includes_signal_amplitude() {
    let inputs = vec![vec![0.0], vec![1.0]];
    let targets = vec![-0.5, 0.5];
    let build = |target_std| {
        Gp::try_new_with_kernel(
            inputs.clone(),
            targets.clone(),
            Kernel::new(0.5, 1e3),
            0.1,
            0.0,
            target_std,
        )
    };

    match build(1e154) {
        Err(super::Error::Sampler(_)) => {}
        Ok(gp) => {
            let Posterior { mean, variance } = gp.posterior(&[0.5]);
            assert!(mean.is_finite(), "accepted model has finite mean: {mean}");
            assert!(
                variance.is_finite(),
                "accepted model has finite unit-midpoint variance: {variance}"
            );
        }
        Err(error) => panic!("unexpected build error: {error}"),
    }

    let gp = build(1e150).expect("nearby inverse variance remains representable");
    let Posterior { mean, variance } = gp.posterior(&[0.5]);
    assert!(mean.is_finite(), "control model has finite mean: {mean}");
    assert!(
        variance.is_finite(),
        "control model has finite unit-midpoint variance: {variance}"
    );
    assert!(
        !(variance * 1e8).is_finite(),
        "the same unit-space query would overflow at the refused target scale"
    );
}

/// The posterior interpolates the training data (small noise ⇒ near-exact),
/// and the variance collapses at a training point and grows away from it — a
/// structural sanity check that the mean/variance are not swapped.
#[test]
fn posterior_interpolates_and_variance_collapses_at_data() {
    let gp =
        Gp::try_new_with_hyperparameters(&[vec![0.2], vec![0.8]], &[3.0, -1.0], 0.5, 1.0, 1e-8)
            .unwrap();
    let Posterior {
        mean: mean_at_data,
        variance: var_at_data,
    } = gp.posterior(&[0.2]);
    close(mean_at_data, 3.0, 1e-3, "μ at a training point ≈ y");
    assert!(
        var_at_data < 1e-6,
        "variance collapses at data: {var_at_data}"
    );

    let Posterior {
        variance: var_away, ..
    } = gp.posterior(&[0.5]);
    assert!(var_away > var_at_data, "variance grows away from data");
}

/// The posterior names its moments: the mean is the interpolated target and
/// the variance the non-negative uncertainty, never the other way round.
#[test]
fn posterior_names_its_mean_and_variance() {
    let gp =
        Gp::try_new_with_hyperparameters(&[vec![0.2], vec![0.8]], &[3.0, -1.0], 0.5, 1.0, 1e-8)
            .unwrap();
    let Posterior { mean, variance } = gp.posterior(&[0.8]);
    close(
        mean,
        -1.0,
        1e-3,
        "the mean recovers the target at a training point",
    );
    assert!(
        (0.0..1e-6).contains(&variance),
        "the variance collapses at data: {variance}"
    );
}

fn unit_bowl_space() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
    ])
    .unwrap()
}

fn view(space: Option<SpaceSchema>) -> StudyView {
    StudyView::new(STUDY, vec![Direction::Minimize], space)
}

fn meta(seed: u64, number: u64) -> TrialMeta {
    TrialMeta::new_with_study_seed(TrialId::new(number + 1), TrialNumber::new(number), seed)
}

/// A sphere over the 2-D space, for generating plausible completed trials.
fn sphere(params: &Assignment) -> f64 {
    ["x", "y"]
        .iter()
        .filter_map(|name| params.get(name).and_then(ParamValue::as_f64))
        .map(|v| v * v)
        .sum()
}

/// Builds a view with `n` completed trials whose params come from Qmc and whose
/// objective is the sphere.
fn populated_view(space: &SpaceSchema, n: u64) -> StudyView {
    let mut view = view(Some(space.clone()));
    let qmc = Qmc::new();
    for number in 0..n {
        let params = qmc.sample_relative(&view, &meta(0, number), space).unwrap();
        let value = sphere(&params);
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = TrialState::Complete;
        for spec in space {
            trial
                .distributions
                .insert(spec.name().to_owned(), spec.distribution().clone());
        }
        trial.params = params;
        trial.values = Some(vec![value]);
        view.upsert(trial);
    }
    view
}

/// Single-worker determinism: the same seed and history give a bit-identical
/// proposal, and a different seed moves it (the acquisition RNG is keyed on the
/// trial seed).
#[test]
fn same_seed_and_history_reproduce_the_proposal() {
    let space = unit_bowl_space();
    let view = populated_view(&space, 20);
    let gp = GpEi::new().with_candidates(128);

    let a = gp.sample_relative(&view, &meta(42, 20), &space).unwrap();
    let b = gp.sample_relative(&view, &meta(42, 20), &space).unwrap();
    assert_eq!(a, b, "same seed + history must reproduce the proposal");

    // A fresh sampler instance agrees too (stateless-by-recomputation).
    let c = GpEi::new()
        .with_candidates(128)
        .sample_relative(&view, &meta(42, 20), &space)
        .unwrap();
    assert_eq!(a, c, "the sampler carries no hidden state");

    let d = gp.sample_relative(&view, &meta(43, 20), &space).unwrap();
    assert_ne!(a, d, "a different trial seed must move the candidate set");

    // The proposal is always in support.
    for spec in &space {
        assert!(
            spec.distribution().contains(a.get(spec.name()).unwrap()),
            "{} out of support",
            spec.name()
        );
    }

    // State is absent (stateless).
    assert!(gp.state().unwrap().is_none());
}

/// With Optuna's search off, below the warmup floor the sampler draws exactly
/// what the sorted-axis [`Qmc`] would — the documented startup behaviour of
/// that configuration.
#[test]
fn below_the_warmup_floor_it_draws_from_qmc() {
    let space = unit_bowl_space();
    let gp = GpEi::new().with_optuna_search(false); // warmup = max(5, 2*2) = 5
    assert_eq!(gp.warmup(2), 5);

    // Only 3 completed trials: below the floor of 5.
    let view = populated_view(&space, 3);
    let got = gp.sample_relative(&view, &meta(7, 3), &space).unwrap();
    let want = Qmc::new()
        .with_schema_order(false)
        .sample_relative(&view, &meta(7, 3), &space)
        .unwrap();
    assert_eq!(got, want, "warmup must delegate to Qmc verbatim");
}

/// Above the warmup floor the GP is fit and the proposal is *not* the Qmc draw
/// (the model has taken over).
#[test]
fn above_the_warmup_floor_the_gp_drives() {
    let space = unit_bowl_space();
    let view = populated_view(&space, 24);
    let gp = GpEi::new().with_candidates(256);
    let got = gp.sample_relative(&view, &meta(7, 24), &space).unwrap();
    let qmc = Qmc::new()
        .sample_relative(&view, &meta(7, 24), &space)
        .unwrap();
    assert_ne!(got, qmc, "past warmup the GP acquisition, not Qmc, decides");
    for spec in &space {
        assert!(spec.distribution().contains(got.get(spec.name()).unwrap()));
    }
}

/// The Optuna-style mode makes exactly ten independent startup suggestions,
/// then switches to a fitted GP proposal.
#[test]
fn optuna_search_has_ten_independent_startup_trials() {
    assert_eq!(OPTUNA_STARTUP_TRIALS, 10);
    let space = unit_bowl_space();
    let gp = GpEi::new().with_ard(true).with_optuna_search(true);
    let random = Random::new();
    let startup_trials = u64::try_from(OPTUNA_STARTUP_TRIALS).unwrap();

    let before_startup = populated_view(&space, startup_trials - 1);
    let startup = gp
        .sample_relative(&before_startup, &meta(91, 9), &space)
        .unwrap();
    assert_eq!(
        startup,
        random
            .sample_relative(&before_startup, &meta(91, 9), &space)
            .unwrap()
    );

    let mut pruned_history = populated_view(&space, startup_trials);
    let mut pruned = pruned_history.get(TrialNumber::new(9)).unwrap().clone();
    pruned.state = TrialState::Pruned;
    pruned_history.upsert(pruned);
    let still_starting = gp
        .sample_relative(&pruned_history, &meta(91, 10), &space)
        .unwrap();
    assert_eq!(
        still_starting,
        random
            .sample_relative(&pruned_history, &meta(91, 10), &space)
            .unwrap(),
        "pruned trials do not count toward Optuna's completed-trial startup"
    );

    let after_startup = populated_view(&space, startup_trials);
    let modeled = gp
        .sample_relative(&after_startup, &meta(91, 10), &space)
        .unwrap();
    assert_ne!(
        modeled,
        random
            .sample_relative(&after_startup, &meta(91, 10), &space)
            .unwrap(),
        "the GP search must take over after ten completed trials"
    );
}

/// The Optuna-style path evaluates a 2048-point Sobol set, reproducible from
/// its seed and shifted by a different seed.
#[test]
fn optuna_search_uses_2048_deterministic_sobol_candidates() {
    assert_eq!(OPTUNA_CANDIDATES, 2048);
    let space = unit_bowl_space();
    let study = view(Some(space.clone()));
    let axes = Axes::new(&space, /* mixed */ false);
    let first = acquisition::optuna_candidates(&study, &space, &axes, space.len(), 7).unwrap();
    let replay = acquisition::optuna_candidates(&study, &space, &axes, space.len(), 7).unwrap();
    let shifted = acquisition::optuna_candidates(&study, &space, &axes, space.len(), 8).unwrap();
    assert_eq!(first.len(), OPTUNA_CANDIDATES);
    assert_eq!(first, replay);
    assert_ne!(first, shifted);

    // Each Sobol dimension retains its one-dimensional stratification.
    for axis in 0..space.len() {
        let mut cells: Vec<_> = first
            .iter()
            .map(|point| (point[axis] * 2048.0).floor())
            .collect();
        cells.sort_by(f64::total_cmp);
        assert_eq!(cells, (0..2048).map(f64::from).collect::<Vec<_>>());
    }

    // Without mixed-space search, candidate coordinates stay continuous even
    // for integer distributions. Generating through those distributions would
    // collapse the design to only two values on this axis.
    let discrete = SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_int(0, 1).unwrap()).unwrap(),
        ParamSpec::try_new(
            "y",
            Distribution::try_new_with_log_float(1e-8, 1e8).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();
    let candidates = acquisition::optuna_candidates(
        &study,
        &discrete,
        &Axes::new(&discrete, /* mixed */ false),
        discrete.len(),
        7,
    )
    .unwrap();
    assert_eq!(candidates, first);
}

/// Optuna's local search changes the proposal relative to the legacy seeded
/// random-candidate and coordinate-refinement path, while remaining repeatable.
#[test]
fn optuna_search_changes_proposal_and_is_deterministic() {
    let space = unit_bowl_space();
    let study = populated_view(&space, 20);
    let legacy = GpEi::new()
        .with_ard(true)
        .with_optuna_search(false)
        .sample_relative(&study, &meta(717, 20), &space)
        .unwrap();
    let search = GpEi::new().with_ard(true).with_optuna_search(true);
    let actual = search
        .sample_relative(&study, &meta(717, 20), &space)
        .unwrap();
    let replay = search
        .sample_relative(&study, &meta(717, 20), &space)
        .unwrap();
    assert_ne!(actual, legacy);
    assert_eq!(actual, replay);
}

/// Explicitly on is the default, bit for bit, alone and beside every other
/// model-depth setting; explicitly off is the earlier default and proposes
/// differently.
#[test]
fn optuna_search_on_is_the_default_bit_for_bit() {
    let space = unit_bowl_space();
    let study = populated_view(&space, 20);
    let bits = |point: &Assignment| {
        point
            .iter()
            .map(|(name, value)| (name.clone(), value.as_f64().map(f64::to_bits)))
            .collect::<Vec<_>>()
    };
    for ard in [false, true] {
        for pending in [false, true] {
            let base = GpEi::new().with_ard(ard).with_pending_points(pending);
            let default = base
                .clone()
                .sample_relative(&study, &meta(717, 20), &space)
                .unwrap();
            let on = base
                .clone()
                .with_optuna_search(true)
                .sample_relative(&study, &meta(717, 20), &space)
                .unwrap();
            assert_eq!(bits(&default), bits(&on), "ard={ard} pending={pending}");
            let off = base
                .with_optuna_search(false)
                .sample_relative(&study, &meta(717, 20), &space)
                .unwrap();
            assert_ne!(bits(&default), bits(&off), "ard={ard} pending={pending}");
        }
    }
}

/// The search composes with the other model-depth settings: each
/// combination proposes an in-bounds point and replays it exactly.
#[test]
fn optuna_search_composes_with_the_other_model_depth_settings() {
    let space = unit_bowl_space();
    let study = populated_view(&space, 20);
    for flags in 0..8_u32 {
        let sampler = GpEi::new()
            .with_optuna_search(true)
            .with_ard(flags & 1 != 0)
            .with_mixed_space(flags & 2 != 0)
            .with_pending_points(flags & 4 != 0);
        let point = sampler
            .sample_relative(&study, &meta(717, 20), &space)
            .unwrap();
        for spec in &space {
            let value = point.get(spec.name()).and_then(ParamValue::as_f64).unwrap();
            assert!(
                spec.distribution().contains(&ParamValue::F64(value)),
                "flags={flags}"
            );
        }
        assert_eq!(
            point,
            sampler
                .sample_relative(&study, &meta(717, 20), &space)
                .unwrap(),
            "flags={flags}"
        );
    }
}

#[test]
fn optuna_candidates_vary_uniform_fallback_axes() {
    let dimensions = sampler::SOBOL_DIMENSIONS + 1;
    let space = SpaceSchema::try_new((0..dimensions).map(|axis| {
        ParamSpec::try_new(
            format!("p{axis}"),
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()
    }))
    .unwrap();
    let study = view(Some(space.clone()));
    let points = acquisition::optuna_candidates(
        &study,
        &space,
        &Axes::new(&space, /* mixed */ false),
        dimensions,
        7,
    )
    .unwrap();
    let fallback = dimensions - 1;
    assert!(
        points
            .iter()
            .skip(1)
            .any(|point| point[fallback].to_bits() != points[0][fallback].to_bits())
    );
    assert_eq!(
        points,
        acquisition::optuna_candidates(
            &study,
            &space,
            &Axes::new(&space, /* mixed */ false),
            dimensions,
            7
        )
        .unwrap()
    );
}

/// A define-by-run study (no declared space) yields an empty relative space and
/// routes each parameter through the independent uniform fallback without a
/// panic.
#[test]
fn define_by_run_falls_back_to_independent_draws() {
    let gp = GpEi::new();
    let view = view(None);
    let relative = gp.infer_relative_space(&view).unwrap();
    assert!(
        relative.is_empty(),
        "no declared space ⇒ empty relative space"
    );

    let assignment = gp
        .sample_relative(&view, &meta(3, 0), &SpaceSchema::new())
        .unwrap();
    assert!(assignment.is_empty());

    // The independent fallback is the uniform draw, in support.
    let dist = Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap();
    let value = gp
        .sample_independent(&view, &meta(3, 0), "lr", &dist)
        .unwrap();
    assert!(dist.contains(&value));
}

/// A multi-objective study is not modeled by scalar EI and falls back to the
/// space-filling draw rather than fabricating an acquisition.
#[test]
fn multi_objective_falls_back_without_panicking() {
    let space = unit_bowl_space();
    let mut multi = StudyView::new(
        STUDY,
        vec![Direction::Minimize, Direction::Maximize],
        Some(space.clone()),
    );
    // Give it enough completed trials that a single-objective GP would fit.
    for number in 0..24 {
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = TrialState::Complete;
        for spec in &space {
            trial
                .distributions
                .insert(spec.name().to_owned(), spec.distribution().clone());
            trial
                .params
                .insert(spec.name(), spec.distribution().from_unit(0.5).unwrap());
        }
        trial.values = Some(vec![1.0, 2.0]);
        multi.upsert(trial);
    }
    let got = GpEi::new()
        .sample_relative(&multi, &meta(1, 24), &space)
        .unwrap();
    let want = Qmc::new()
        .sample_relative(&multi, &meta(1, 24), &space)
        .unwrap();
    assert_eq!(got, want, "multi-objective must fall back to Qmc");
}

/// Every kind — log, stepped, int, categorical, boolean — stays in support when
/// GP-EI drives it through the one unit-space kernel.
#[test]
fn every_kind_is_in_support_when_the_gp_drives() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new(
            "lr",
            Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "step",
            Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("layers", Distribution::try_new_with_int(1, 8).unwrap()).unwrap(),
        ParamSpec::try_new(
            "opt",
            Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("amp", Distribution::new_with_boolean()).unwrap(),
    ])
    .unwrap();

    // Fill enough completed trials to pass the 2*d floor.
    let mut view = view(Some(space.clone()));
    let qmc = Qmc::new();
    for number in 0..24 {
        let params = qmc
            .sample_relative(&view, &meta(0, number), &space)
            .unwrap();
        // A cheap objective over the unit encodings.
        let value: f64 = space
            .iter()
            .filter_map(|spec| spec.distribution().to_unit(params.get(spec.name())?).ok())
            .sum();
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = TrialState::Complete;
        for spec in &space {
            trial
                .distributions
                .insert(spec.name().to_owned(), spec.distribution().clone());
        }
        trial.params = params;
        trial.values = Some(vec![value]);
        view.upsert(trial);
    }

    let assignment = GpEi::new()
        .with_candidates(128)
        .sample_relative(&view, &meta(9, 24), &space)
        .unwrap();
    assert_eq!(assignment.len(), space.len(), "binds exactly the space");
    for spec in &space {
        assert!(
            spec.distribution()
                .contains(assignment.get(spec.name()).unwrap()),
            "{} = {:?} out of support",
            spec.name(),
            assignment.get(spec.name())
        );
    }
}

/// The sampler is usable behind a trait object (object-safety of the seam).
#[test]
fn usable_behind_a_trait_object() {
    let sampler: Arc<dyn Sampler> = Arc::new(GpEi::new());
    let space = unit_bowl_space();
    let view = populated_view(&space, 12);
    let assignment = sampler
        .sample_relative(&view, &meta(1, 12), &space)
        .unwrap();
    assert_eq!(assignment.len(), 2);
}

/// Half-step padding is restricted to the Optuna acquisition path and shared
/// by observed inputs, Sobol snapping, legal choices and the final decoding.
#[test]
fn optuna_search_pads_and_rounds_numeric_grids() {
    let distributions = [
        Distribution::try_new_with_int(-5, 1).unwrap(),
        Distribution::try_new_with_stepped_float(-2.0, 2.0, 0.5).unwrap(),
        Distribution::try_new_with_log_int(1, 9).unwrap(),
        Distribution::try_new_with_int(3, 3).unwrap(),
        Distribution::try_new_with_int(i64::MAX - 4, i64::MAX).unwrap(),
    ];
    let space = SpaceSchema::try_new(
        distributions
            .iter()
            .enumerate()
            .map(|(i, d)| ParamSpec::try_new(format!("p{i}"), d.clone()).unwrap()),
    )
    .unwrap();
    let optuna = Axes::new_with_optuna(&space);
    let legacy = Axes::new(&space, /* mixed */ true);
    for (axis, dist) in distributions.iter().enumerate() {
        for value in dist.grid_values().unwrap() {
            let coord = optuna.normalize(axis, &value).unwrap();
            assert_eq!(optuna.decode(axis, coord).unwrap(), value);
            assert_eq!(
                legacy.normalize(axis, &value).unwrap(),
                dist.to_unit(&value).unwrap()
            );
        }
        for u in [0.0, 0.125, 0.5, 0.875, 1.0] {
            assert!(dist.contains(&optuna.decode(axis, u).unwrap()));
        }
    }
    close(
        optuna.normalize(0, &ParamValue::I64(-5)).unwrap(),
        0.5 / 7.0,
        1e-14,
        "integer low padding",
    );
    close(
        optuna.normalize(0, &ParamValue::I64(1)).unwrap(),
        6.5 / 7.0,
        1e-14,
        "integer high padding",
    );
    close(
        optuna.normalize(1, &ParamValue::F64(0.0)).unwrap(),
        0.5,
        1e-14,
        "step centre",
    );
    let expected = (3.0_f64.ln() - 0.5_f64.ln()) / (9.5_f64.ln() - 0.5_f64.ln());
    close(
        optuna.normalize(2, &ParamValue::I64(3)).unwrap(),
        expected,
        1e-14,
        "padding before logarithm",
    );
    assert_eq!(optuna.normalize(3, &ParamValue::I64(3)).unwrap(), 0.5);
}

/// Controlled draws independently pin the exponential probabilities, the
/// best candidate, sampling without replacement, and reserved warm starts.
#[test]
fn optuna_search_roulette_uses_ei_weights_without_replacement() {
    use super::acquisition;
    struct FixedRng {
        calls: usize,
    }
    impl TryRng for FixedRng {
        type Error = Infallible;
        fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
            self.calls += 1;
            Ok(7_u64 << 61) // random::<f64>() = 7/8.
        }
        fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
            Ok(0)
        }
        fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
            dst.fill(0);
            Ok(())
        }
    }
    // exp(logEI) = [16, 4, 2, 1]. Remove 16; draw 7/8 of 7
    // selects weight 1. Remove it; draw 7/8 of 6 selects weight 2.
    let scores = [16.0_f64.ln(), 4.0_f64.ln(), 2.0_f64.ln(), 0.0];
    let mut rng = FixedRng { calls: 0 };
    assert_eq!(
        acquisition::optuna_start_indices(&scores, 7, &mut rng),
        vec![0, 3, 2]
    );
    assert_eq!(
        rng.calls, 3,
        "duplicate batch draw is consumed before resampling"
    );
    let mut rng = FixedRng { calls: 0 };
    assert_eq!(
        acquisition::optuna_start_indices(&[0.0, -1000.0, f64::NEG_INFINITY], 1, &mut rng),
        vec![0]
    );
    assert_eq!(
        rng.calls, 0,
        "underflow must reduce starts without invalid draws"
    );
    assert_eq!(
        acquisition::optuna_start_indices(&[0.0, 0.0], 9, &mut rng),
        vec![0],
        "first tie wins"
    );
    assert_eq!(
        acquisition::optuna_start_indices(&[-0.0, 0.0], 9, &mut rng),
        vec![0],
        "signed zeros tie"
    );
    // exp(-745) is subnormal but vanishes after dividing by mass 2.
    // NumPy counts nonzero probabilities after this normalization.
    let mut rng = FixedRng { calls: 0 };
    assert_eq!(
        acquisition::optuna_start_indices(&[0.0, 0.0, 0.0, -745.0], 0, &mut rng),
        vec![0, 2, 1]
    );
}

/// The assembled sampler used to return its unrefined continuous incumbent
/// dozens of times. This trace exercises selection, fitting and refinement.
#[test]
fn optuna_search_does_not_replay_the_continuous_incumbent() {
    let space = SpaceSchema::try_new((0..8).map(|i| {
        ParamSpec::try_new(
            format!("p{i}"),
            Distribution::try_new_with_float(-5.12, 2.12).unwrap(),
        )
        .unwrap()
    }))
    .unwrap();
    let mut history = view(Some(space.clone()));
    let sampler = GpEi::new().with_ard(true).with_optuna_search(true);
    let mut seen = BTreeSet::new();
    let mut repeats = 0;
    for number in 0..60 {
        let params = sampler
            .sample_relative(&history, &meta(20_260_725, number), &space)
            .unwrap();
        let point: Vec<f64> = space
            .iter()
            .map(|spec| params.get(spec.name()).unwrap().as_f64().unwrap())
            .collect();
        if !seen.insert(point.iter().map(|x| x.to_bits()).collect::<Vec<_>>()) {
            repeats += 1;
        }
        let mut trial = FrozenTrial::new(
            TrialId::new(number + 1),
            TrialNumber::new(number),
            STUDY,
            20_260_725,
        );
        trial.state = TrialState::Complete;
        trial.params = params;
        trial.values = Some(vec![point.iter().map(|x| x * x).sum()]);
        for spec in &space {
            trial
                .distributions
                .insert(spec.name().to_owned(), spec.distribution().clone());
        }
        history.upsert(trial.clone());
        sampler.after_trial(&history, &trial).unwrap();
    }
    assert!(
        repeats <= 2,
        "continuous incumbent replayed {repeats} times"
    );
}

/// A standardized posterior maps back to the objective's units: the mean
/// scales and shifts, the variance scales by the square of the deviation.
#[test]
fn a_standardized_posterior_maps_back_to_objective_units() {
    let standardized = Posterior {
        mean: 1.5,
        variance: 0.25,
    };
    assert_eq!(
        standardized.unstandardized(10.0, 4.0),
        Posterior {
            mean: 16.0,
            variance: 4.0,
        }
    );
    assert_eq!(
        standardized.unstandardized(-2.0, 1.0),
        Posterior {
            mean: -0.5,
            variance: 0.25,
        }
    );
}
