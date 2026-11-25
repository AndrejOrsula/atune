//! CMA-ES unit tests.
//!
//! What is tested here is the algorithm and its guards: the constants and the
//! update equations on hand-computed generations, the eigendecomposition on
//! matrices whose spectrum is known by inspection, the validity of every
//! sampled configuration on a space covering every distribution kind, the
//! mixed-space split, and the two traps the DEHB review left behind
//! (non-finite floats in a state blob, a restore that does not validate its
//! shape). The headline state-seam acceptance test — a study torn down and
//! resumed through **storage** reproducing a never-closed run bit for bit —
//! lives in `tests/cmaes_state_seam.rs`, where it can drive both `MemStorage`
//! and `JournalStorage`.
//!
//! The load-bearing test in this file is
//! [`the_update_equations_match_a_hand_computed_multi_generation_golden`]: four
//! full generations checked entry by entry against the update equations
//! recomputed longhand here. Everything else in the file tests one generation
//! (where `C = I` makes half the algorithm invisible) or an aggregate, and the
//! CMA-ES review demonstrated that a suite of those alone lets genuine equation
//! errors through — see that test's own documentation for which ones, and for
//! the injection results that show it catches them.

#![expect(clippy::float_cmp, reason = "tests compare exact constants")]

use super::linalg::{self, MAX_CONDITION};
use super::{
    Cmaes, CmaesState, Config, Constants, MAX_DIMENSION, MAX_POPULATION, MIN_POPULATION,
    STATE_KIND, STATE_VERSION, Settings, helpers,
};
use crate::cmaes::state::Scored;
use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::sampler::Sampler;
use atune_core::seed;
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune_core::storage::StateBlob;
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};
use std::f64::consts;
use std::thread;

// ---- helpers ------------------------------------------------------------

/// The earlier default sampler: [`Cmaes::new`] without Optuna
/// initialization, the configuration these white-box tests and their
/// hand-computed goldens were written for, bit for bit.
fn legacy() -> Cmaes {
    Cmaes::new().with_optuna_init(false)
}

/// A two-parameter continuous space — the workhorse.
fn bowl_space() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
    ])
    .unwrap()
}

/// A space covering **every** distribution kind, including the awkward ones.
/// Two of them (`lr`, `plain`) are continuous and therefore CMA-ES-driven; the
/// rest are drawn independently.
fn mixed_space() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new(
            "lr",
            Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "plain",
            Distribution::try_new_with_float(-2.0, 7.5).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "stepped",
            Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "hidden",
            Distribution::try_new_with_log_int(16, 512).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("epochs", Distribution::try_new_with_int(1, 16).unwrap()).unwrap(),
        ParamSpec::try_new(
            "stepped_int",
            Distribution::try_new_with_stepped_int(0, 100, 7).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "opt",
            Distribution::try_new_with_categorical_labels(["adam", "sgd", "rmsprop"]).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("amp", Distribution::new_with_boolean()).unwrap(),
        ParamSpec::try_new(
            "pinned",
            Distribution::try_new_with_float(1.5, 1.5).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap()
}

/// A bare view for direct (loop-free) sampler calls.
fn view(space: Option<SpaceSchema>) -> StudyView {
    StudyView::new(StudyId::new(1), vec![Direction::Minimize], space)
}

/// Trial metadata for trial `n` under study seed `seed`.
fn meta(n: u64, seed: u64) -> TrialMeta {
    TrialMeta::new_with_study_seed(TrialId::new(100 + n), TrialNumber::new(n), seed)
}

/// A finished trial record for trial `n` carrying `params` and `value`.
fn finished(n: u64, params: Assignment, value: f64) -> FrozenTrial {
    let mut trial = FrozenTrial::new(
        TrialId::new(100 + n),
        TrialNumber::new(n),
        StudyId::new(1),
        0,
    );
    trial.state = TrialState::Complete;
    trial.params = params;
    trial.values = Some(vec![value]);
    trial
}

/// Samples trial `n` and immediately tells `value` back; returns the assignment.
fn round(
    cmaes: &Cmaes,
    v: &StudyView,
    space: &SpaceSchema,
    n: u64,
    seed: u64,
    value: f64,
) -> Assignment {
    let assignment = cmaes.sample_relative(v, &meta(n, seed), space).unwrap();
    cmaes
        .after_trial(v, &finished(n, assignment.clone(), value))
        .unwrap();
    assignment
}

/// The value of parameter `name` as an `f64`.
fn f(a: &Assignment, name: &str) -> f64 {
    a.get(name).and_then(ParamValue::as_f64).unwrap()
}

/// A small count as an `f64`, exactly — the same lossless route the sampler
/// itself takes, so the reference arithmetic below carries no cast lint and no
/// precision question.
fn as_f64(n: usize) -> f64 {
    f64::from(u16::try_from(n).unwrap())
}

// ---- constants ----------------------------------------------------------

/// `λ = 4 + ⌊3 ln d⌋`, clamped into the documented band.
#[test]
fn the_default_population_is_the_standard_formula() {
    assert_eq!(super::default_population_size(1), 4);
    assert_eq!(super::default_population_size(2), 6); // 3 ln 2 = 2.079
    assert_eq!(super::default_population_size(3), 7); // 3 ln 3 = 3.296
    assert_eq!(super::default_population_size(10), 10); // 3 ln 10 = 6.908
    assert_eq!(super::default_population_size(20), 12); // 3 ln 20 = 8.987
    assert_eq!(super::default_population_size(64), 16); // 3 ln 64 = 12.476
    // Degenerate input is clamped, never a panic or a zero population.
    assert_eq!(super::default_population_size(0), 4);
    assert!(super::default_population_size(usize::MAX) <= MAX_POPULATION);
}

/// The learning rates are the tabulated ones, recomputed here by hand for
/// `d = 2, λ = 6` (the default for a two-parameter space).
#[test]
fn the_learning_rates_are_the_tabulated_ones() {
    let c = Constants::new(2, 6);
    // Weights: w'_i = ln(3.5) − ln i for i = 1..3, normalized.
    let raw: Vec<f64> = (1_u16..=3)
        .map(|i| 3.5_f64.ln() - f64::from(i).ln())
        .collect();
    let sum: f64 = raw.iter().sum();
    let normalized = raw.iter().map(|w| w / sum);
    for (got, want) in c.weights.iter().zip(normalized) {
        assert!((got - want).abs() < 1e-15, "{got} vs {want}");
    }
    assert!((c.weights.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    assert_eq!(c.weights.len(), 3, "mu = floor(6/2)");

    let mu_eff = 1.0 / c.weights.iter().map(|w| w * w).sum::<f64>();
    assert!((c.mu_eff - mu_eff).abs() < 1e-12);

    let n = 2.0_f64;
    assert!((c.c_sigma - (mu_eff + 2.0) / (n + mu_eff + 5.0)).abs() < 1e-15);
    assert!(
        (c.d_sigma
            - (1.0 + c.c_sigma + 2.0 * (((mu_eff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0)))
        .abs()
            < 1e-15
    );
    assert!((c.c_c - (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)).abs() < 1e-15);
    assert!((c.c_1 - 2.0 / ((n + 1.3).powi(2) + mu_eff)).abs() < 1e-15);
    let c_mu_want =
        (1.0 - c.c_1).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0).powi(2) + mu_eff));
    assert!((c.c_mu - c_mu_want).abs() < 1e-15);
    assert!((c.chi_n - n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))).abs() < 1e-15);
}

/// `λ = 2` is the smallest legal population: one parent, one weight, `μ_eff = 1`,
/// and therefore no rank-μ term. It must be finite, not a division by zero.
#[test]
fn the_smallest_population_is_finite_and_has_no_rank_mu_term() {
    let c = Constants::new(1, MIN_POPULATION);
    assert_eq!(c.weights, vec![1.0]);
    assert!((c.mu_eff - 1.0).abs() < 1e-15);
    // mu_eff − 2 + 1/mu_eff = 0, so the rank-mu rate vanishes exactly.
    assert_eq!(c.c_mu, 0.0);
    // sqrt((mu_eff − 1)/(n+1)) − 1 = −1 < 0, so the damping keeps its floor.
    assert!((c.d_sigma - (1.0 + c.c_sigma)).abs() < 1e-15);
    for value in [c.c_sigma, c.d_sigma, c.c_c, c.c_1, c.c_mu, c.chi_n] {
        assert!(value.is_finite(), "{value} must be finite");
    }
}

/// Damping rises above its floor when the effective parent count is large
/// enough for the path-length correction to be positive.
#[test]
fn damping_includes_positive_path_length_correction() {
    let constants = Constants::new(2, MAX_POPULATION);
    assert!(constants.mu_eff > 4.0);
    assert!(constants.d_sigma > 1.0 + constants.c_sigma);
}

/// The full-CMA rank-mu rate cannot consume more than the covariance decay
/// budget, even when the unconstrained rank-mu rate is larger than that budget.
#[test]
fn full_cma_learning_rate_preserves_covariance_decay() {
    let constants = Constants::new(1, MAX_POPULATION);
    let covariance_decay = 1.0 - constants.c_1 - constants.c_mu;
    assert!(constants.c_mu > 0.0);
    assert!(covariance_decay >= 0.0, "decay was {covariance_decay}");
}

/// Active CMA-ES reserves positive covariance decay for its negative weights.
#[test]
fn active_learning_rate_reserves_negative_weight_headroom() {
    let constants = Constants::new_with_settings(
        1,
        MAX_POPULATION,
        Settings {
            active: true,
            ..Settings::default()
        },
    );
    let covariance_decay = 1.0 - constants.c_1 - constants.c_mu;
    assert!(covariance_decay >= 1e-8, "decay was {covariance_decay}");
}

/// The separable learning-rate cap prevents negative covariance decay. A
/// large population makes the cap bind, so omitting the subtraction changes
/// the observable rate.
#[test]
fn separable_learning_rate_keeps_covariance_decay_positive() {
    let separable = Constants::new_with_settings(
        20,
        MAX_POPULATION,
        Settings {
            separable: true,
            ..Settings::default()
        },
    );
    assert!(1.0 - separable.c_1 - separable.c_mu >= 0.0);
    assert!(separable.c_mu > 0.0);
}

/// The maximum legal population keeps the normalized weights finite and sums
/// them to one.
#[test]
fn maximum_population_recombination_weights_are_normalized() {
    let constants = Constants::new(20, MAX_POPULATION);
    assert_eq!(constants.weights.len(), MAX_POPULATION / 2);
    assert!(
        constants
            .weights
            .iter()
            .all(|weight| weight.is_finite() && *weight > 0.0)
    );
    assert!((constants.weights.iter().sum::<f64>() - 1.0).abs() < 1e-14);
}

/// Margin correction uses a strict tail threshold and moves a low-edge mean
/// toward the support to preserve the lower-tail margin.
#[test]
fn margin_edge_correction_observes_strict_threshold_and_edge_side() {
    let threshold = super::margin::norm_cdf(-1.0);
    let unchanged = super::margin::correct(1.0, 1.0, 1.0, threshold, (0.0, 0.0));
    assert_eq!(
        unchanged,
        super::margin::Corrected {
            mean: 1.0,
            scale: 1.0
        }
    );

    // The mean is three standard deviations below the support, so its
    // probability of crossing into the support is below alpha. Correction
    // moves it inward to one 90th-percentile standard deviation below zero.
    let corrected = super::margin::correct(-3.0, 1.0, 1.0, 0.1, (0.0, 0.0));
    assert!((corrected.mean + 1.281_551_565_544_600_4).abs() < 1e-8);
    assert_eq!(corrected.scale, 1.0);
}

/// Margin correction applies the tail redistribution before converting the
/// corrected probabilities back into an axis mean and scale.
#[test]
fn margin_interior_correction_redistributes_tail_probability() {
    let mean = 0.2;
    let base_sd = 0.2;
    let alpha = 0.2;
    let low_limit = 0.0;
    let up_limit = 1.0;
    let got = super::margin::correct(mean, base_sd, 1.0, alpha, (low_limit, up_limit));
    // Independent hand calculation: the corrected tails are 0.1513253791
    // and 0.1, whose upper quantiles are 1.0307655901 and 1.2815515655.
    // Solving the interval endpoints gives these mean and scale values.
    assert!((got.mean - 0.445_771_717_6).abs() < 1e-8, "{got:?}");
    assert!((got.scale - 2.162_333_133_2).abs() < 1e-8, "{got:?}");
    assert_ne!(got, super::margin::Corrected { mean, scale: 1.0 });
}

/// The upper tail cap keeps an almost-half corrected probability below 0.5,
/// where the upper quantile remains positive and the solved mean stays above
/// the lower cell boundary.
#[test]
fn margin_interior_correction_caps_a_corrected_tail_below_one_half() {
    // alpha = 1/(64 dimensions × 64 offspring), the smallest value emitted by
    // `CmaesState::apply_margin` for legal dimensions and populations. The
    // interior redistribution floors one tail at alpha/2. Since the original
    // middle probability is 0.5, its other corrected tail is
    // 0.5 - alpha/4 = 0.49993896484375. Independent normal quantiles are
    // q(0.49993896484375) = 0.000152992449 and q(alpha/2) = 3.668329285;
    // solving the interval endpoints gives the values below.
    let corrected = super::margin::correct(0.25, 0.05, 1.0, 1.0 / 4096.0, (0.25, 0.75));
    assert!(
        (corrected.mean - 0.250_020_852_281_3).abs() < 1e-9,
        "{corrected:?}"
    );
    assert!(
        (corrected.scale - 2.725_922_941_3).abs() < 1e-8,
        "{corrected:?}"
    );
}

/// Degenerate tail redistribution returns the input unchanged when its
/// denominator is non-positive; a nearby ordinary correction is a control.
#[test]
fn margin_interior_correction_rejects_non_positive_denominator() {
    let unchanged = super::margin::Corrected {
        mean: 1.0,
        scale: 1.0,
    };
    let negative = super::margin::correct(1.0, 1.0, 1.0, 0.98, (0.0, 1.0));
    assert_eq!(negative, unchanged);
    let corrected = super::margin::correct(0.2, 0.2, 1.0, 0.2, (0.0, 1.0));
    assert!(
        (corrected.mean - 0.445_771_717_6).abs() < 1e-8,
        "{corrected:?}"
    );
    assert!(
        (corrected.scale - 2.162_333_133_2).abs() < 1e-8,
        "{corrected:?}"
    );
}

/// The lazy-update rule is the standard one, and it evaluates to "every
/// generation" across the whole admissible range at the default `λ`.
///
/// This is the honest measurement, not the expected story: `1/(10·d·(c₁+c_μ))`
/// only exceeds 1 when `c₁ + c_μ` is small relative to `1/d`, and the default
/// `λ = 4 + ⌊3 ln d⌋` grows `μ_eff` fast enough to keep it at 1 for every
/// dimension this sampler admits (the cap is [`MAX_DIMENSION`]). It does bite
/// where the formula says it should — a large space searched with the smallest
/// population — which is what the second half asserts. The rule is implemented
/// rather than hard-coded to 1 because it is the standard formulation and
/// because the dimension cap is a policy, not a law.
#[test]
fn the_lazy_eigendecomposition_rule_is_the_standard_one() {
    for dim in [1_usize, 2, 5, 10, 20, MAX_DIMENSION] {
        let c = Constants::new(dim, super::default_population_size(dim));
        assert_eq!(
            c.eigen_interval, 1,
            "the default population decomposes every generation (d = {dim})"
        );
    }
    // A large space with the smallest population: c_mu vanishes, c_1 is O(1/d²),
    // and the rule genuinely postpones the O(d³) decomposition.
    let sparse = Constants::new(MAX_DIMENSION, MIN_POPULATION);
    assert!(
        sparse.eigen_interval > 1,
        "d = {MAX_DIMENSION}, lambda = {MIN_POPULATION} must postpone, got {}",
        sparse.eigen_interval
    );
    // …and it is exactly floor(1/(10·d·(c1+cmu))).
    let n = f64::from(u16::try_from(MAX_DIMENSION).unwrap());
    let want = (1.0 / (10.0 * n * (sparse.c_1 + sparse.c_mu))).floor();
    assert_eq!(
        super::state::interval_from_rate(1.0 / want),
        sparse.eigen_interval
    );
    assert!(
        (f64::from(u32::try_from(sparse.eigen_interval).unwrap()) - want).abs() < 1e-9,
        "{} vs {want}",
        sparse.eigen_interval
    );
}

// ---- the normal deviates ------------------------------------------------

/// Box–Muller on hand-computed inputs.
#[test]
fn box_muller_is_the_hand_computed_transform() {
    // u1 = 1 → r = sqrt(-2 ln 1) = 0 → both deviates exactly zero.
    assert_eq!(super::box_muller(1.0, 0.37), (0.0, 0.0));
    // r = 1 at u1 = e^(-1/2). u2 = 0 → (cos 0, sin 0) = (1, 0).
    let (z0, z1) = super::box_muller((-0.5_f64).exp(), 0.0);
    assert!((z0 - 1.0).abs() < 1e-12 && z1.abs() < 1e-12);
    // u2 = 1/4 → angle = π/2 → (cos, sin) = (0, 1).
    let (z0, z1) = super::box_muller((-0.5_f64).exp(), 0.25);
    assert!(z0.abs() < 1e-12 && (z1 - 1.0).abs() < 1e-12);
    // u2 = 1/2 → angle = π → (−1, 0).
    let (z0, z1) = super::box_muller((-0.5_f64).exp(), 0.5);
    assert!((z0 + 1.0).abs() < 1e-12 && z1.abs() < 1e-12);
}

/// The deviates are finite, reproducible from the seed, and statistically what
/// they claim to be.
#[test]
fn the_normal_stream_is_standard_and_reproducible() {
    let mut rng = seed::rng_from_seed(seed::seed_for_name(7, "cmaes"));
    let sample = helpers::standard_normals(&mut rng, 20_000);
    assert!(sample.iter().all(|z| z.is_finite()));
    let mean = sample.iter().sum::<f64>() / 20_000.0;
    let var = sample.iter().map(|z| (z - mean) * (z - mean)).sum::<f64>() / 20_000.0;
    assert!(mean.abs() < 0.03, "mean {mean}");
    assert!((var - 1.0).abs() < 0.05, "variance {var}");

    let mut a = seed::rng_from_seed(seed::seed_for_name(7, "cmaes"));
    let mut b = seed::rng_from_seed(seed::seed_for_name(7, "cmaes"));
    assert_eq!(
        helpers::standard_normals(&mut a, 9),
        helpers::standard_normals(&mut b, 9)
    );
    // An odd length discards the second deviate of the last pair, so the first
    // `n` of a longer draw are the same numbers.
    let mut c = seed::rng_from_seed(seed::seed_for_name(7, "cmaes"));
    let long = helpers::standard_normals(&mut c, 10);
    let mut d = seed::rng_from_seed(seed::seed_for_name(7, "cmaes"));
    let short = helpers::standard_normals(&mut d, 9);
    assert_eq!(&long[..9], &*short);
}

// ---- the eigendecomposition ---------------------------------------------

/// A known covariance gives the known `B` and `D`.
#[test]
fn a_known_covariance_gives_the_known_basis_and_scales() {
    // C = [[2, 1], [1, 2]] has eigenvalues 1 and 3 with eigenvectors
    // (1, −1)/√2 and (1, 1)/√2.
    let cov = vec![2.0, 1.0, 1.0, 2.0];
    let e = linalg::decompose(&cov, 2).unwrap();
    assert!(e.repaired.is_none(), "a healthy spectrum is left alone");
    assert!((e.scales[0] - 1.0_f64.sqrt()).abs() < 1e-12);
    assert!((e.scales[1] - 3.0_f64.sqrt()).abs() < 1e-12);
    let root_half = consts::FRAC_1_SQRT_2;
    // Column 0 is ±(1, −1)/√2, column 1 is ±(1, 1)/√2 (sign is arbitrary).
    assert!((linalg::at(&e.basis, 2, 0, 0).abs() - root_half).abs() < 1e-12);
    assert!(
        (linalg::at(&e.basis, 2, 0, 0) + linalg::at(&e.basis, 2, 1, 0)).abs() < 1e-12,
        "the first eigenvector's components are opposite"
    );
    assert!(
        (linalg::at(&e.basis, 2, 0, 1) - linalg::at(&e.basis, 2, 1, 1)).abs() < 1e-12,
        "the second eigenvector's components are equal"
    );

    // A diagonal matrix decomposes to its own diagonal.
    let e = linalg::decompose(&[4.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 9.0], 3).unwrap();
    let mut scales = e.scales.clone();
    scales.sort_by(f64::total_cmp);
    assert!((scales[0] - 1.0).abs() < 1e-12);
    assert!((scales[1] - 2.0).abs() < 1e-12);
    assert!((scales[2] - 3.0).abs() < 1e-12);

    // The basis is orthonormal: BᵀB = I.
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = (0..3)
                .map(|k| linalg::at(&e.basis, 3, k, i) * linalg::at(&e.basis, 3, k, j))
                .sum();
            let want = f64::from(u8::from(i == j));
            assert!((dot - want).abs() < 1e-12, "B^T B[{i}][{j}] = {dot}");
        }
    }

    // C^(-1/2) squares back to C^(-1): for the diagonal case that is 1/λ.
    let inv = linalg::inv_sqrt(&e.basis, &e.scales, 3);
    let squared: Vec<f64> = (0..3)
        .flat_map(|i| {
            let inv = &inv;
            (0..3).map(move |j| {
                (0..3)
                    .map(|k| linalg::at(inv, 3, i, k) * linalg::at(inv, 3, k, j))
                    .sum::<f64>()
            })
        })
        .collect();
    assert!((squared[0] - 0.25).abs() < 1e-12);
    assert!((squared[4] - 1.0).abs() < 1e-12);
    assert!((squared[8] - 1.0 / 9.0).abs() < 1e-12);
}

/// A singular covariance is repaired, not refused, and never yields a `NaN`.
#[test]
fn a_singular_covariance_is_floored_not_refused() {
    // C = [[1, 1], [1, 1]] has eigenvalues 0 and 2.
    let e = linalg::decompose(&[1.0, 1.0, 1.0, 1.0], 2).unwrap();
    assert!(linalg::all_finite(&e.scales) && e.scales.iter().all(|s| *s > 0.0));
    let smallest = e.scales.iter().copied().fold(f64::INFINITY, f64::min);
    let largest = e.scales.iter().copied().fold(0.0_f64, f64::max);
    // Floored at lambda_max / MAX_CONDITION, i.e. sqrt of that in scale terms.
    assert!((smallest * smallest - 2.0 / MAX_CONDITION).abs() < 1e-20);
    assert!((largest * largest - 2.0).abs() < 1e-12);
    let repaired = e.repaired.expect("flooring must write the covariance back");
    assert!(linalg::all_finite(&repaired));
    // The repaired matrix is still (numerically) the original one.
    for (got, want) in repaired.iter().zip([1.0, 1.0, 1.0, 1.0]) {
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    }
    // And the inverse square root it implies is finite, which is the point.
    assert!(linalg::all_finite(&linalg::inv_sqrt(
        &e.basis, &e.scales, 2
    )));
}

/// Degenerate inputs are `None` — the caller's cue to reset — never a panic.
#[test]
fn a_hopeless_covariance_is_none_not_a_panic() {
    assert!(linalg::decompose(&[], 0).is_none(), "zero dimensions");
    assert!(linalg::decompose(&[1.0, 0.0], 2).is_none(), "wrong length");
    assert!(
        linalg::decompose(&[f64::NAN, 0.0, 0.0, 1.0], 2).is_none(),
        "a NaN entry"
    );
    assert!(
        linalg::decompose(&[f64::INFINITY, 0.0, 0.0, 1.0], 2).is_none(),
        "an infinite entry"
    );
    assert!(
        linalg::decompose(&[0.0, 0.0, 0.0, 0.0], 2).is_none(),
        "a collapsed spectrum has no direction to sample along"
    );
    // A 1x1 matrix is the smallest legal case and must work.
    let e = linalg::decompose(&[7.0], 1).unwrap();
    assert!((e.scales[0] - 7.0_f64.sqrt()).abs() < 1e-12);
    assert_eq!(e.basis.len(), 1);
}

/// Symmetrization is exact and idempotent.
#[test]
fn symmetrization_averages_the_triangles() {
    let mut m = vec![1.0, 3.0, 5.0, 2.0];
    linalg::symmetrize(&mut m, 2);
    assert_eq!(m, vec![1.0, 4.0, 4.0, 2.0]);
    let once = m.clone();
    linalg::symmetrize(&mut m, 2);
    assert_eq!(m, once);
}

// ---- the update equations ----------------------------------------------

/// The mean update is exactly the weighted recombination `Σ wᵢ xᵢ`.
///
/// Hand-computable: with `c_m = 1` and `Σ wᵢ = 1`, `m + σ·Σ wᵢ (xᵢ − m)/σ`
/// telescopes to `Σ wᵢ xᵢ` regardless of `σ` and `m`. Driven through one full
/// generation on a 1-D space so the arithmetic is checkable by eye.
#[test]
fn the_mean_becomes_the_weighted_average_of_the_parents() {
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 1.0).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let v = view(Some(space.clone()));
    // lambda = 4 for d = 1 -> mu = 2.
    let cmaes = legacy();
    let mut points = Vec::new();
    for n in 0..4_u64 {
        let a = cmaes.sample_relative(&v, &meta(n, 99), &space).unwrap();
        points.push(f(&a, "x"));
        // Loss ranks the offspring in draw order: trial 0 best.
        cmaes
            .after_trial(&v, &finished(n, a, f64::from(u32::try_from(n).unwrap())))
            .unwrap();
    }
    assert_eq!(
        cmaes.generation().unwrap(),
        1,
        "four offspring close one generation"
    );

    let constants = Constants::new(1, 4);
    let want: f64 = constants
        .weights
        .iter()
        .zip(&points)
        .map(|(w, x)| w * x)
        .sum();
    let mean = cmaes.mean().unwrap().unwrap();
    assert!(
        (mean[0] - want).abs() < 1e-12,
        "mean {} vs weighted average {want}",
        mean[0]
    );
}

/// The step size follows cumulative step-size adaptation exactly.
///
/// The first generation is fully hand-computable: `C = I` so `C^(−1/2)·y_w =
/// y_w`, `p_σ` starts at zero, so `p_σ = √(c_σ(2−c_σ)μ_eff)·y_w` and
/// `σ' = σ₀·exp((c_σ/d_σ)(‖p_σ‖/χ_d − 1))`.
#[test]
fn the_step_size_follows_cumulative_step_size_adaptation() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
    ])
    .unwrap();
    let v = view(Some(space.clone()));
    let cmaes = legacy();
    let sigma0 = cmaes.initial_sigma();

    let mut points = Vec::new();
    for n in 0..6_u64 {
        let a = cmaes.sample_relative(&v, &meta(n, 4242), &space).unwrap();
        points.push([f(&a, "x"), f(&a, "y")]);
        cmaes
            .after_trial(&v, &finished(n, a, f64::from(u32::try_from(n).unwrap())))
            .unwrap();
    }
    assert_eq!(cmaes.generation().unwrap(), 1);

    let c = Constants::new(2, 6);
    // y_i = (x_i − 0.5)/sigma0, ranked by loss = trial number (already sorted).
    let mut y_w = [0.0_f64; 2];
    for (k, w) in c.weights.iter().enumerate() {
        for i in 0..2 {
            y_w[i] += w * (points[k][i] - 0.5) / sigma0;
        }
    }
    let gain = (c.c_sigma * (2.0 - c.c_sigma) * c.mu_eff).sqrt();
    let p_sigma = [gain * y_w[0], gain * y_w[1]];
    let norm = p_sigma[0].hypot(p_sigma[1]);
    let want = sigma0 * ((c.c_sigma / c.d_sigma) * ((norm / c.chi_n) - 1.0)).exp();
    let got = cmaes.sigma().unwrap().unwrap();
    assert!(
        (got - want).abs() < 1e-12,
        "sigma {got} vs hand-computed {want}"
    );

    // And the mean moved to the weighted average, as above.
    let mean = cmaes.mean().unwrap().unwrap();
    for i in 0..2 {
        let want: f64 = c.weights.iter().zip(&points).map(|(w, p)| w * p[i]).sum();
        assert!((mean[i] - want).abs() < 1e-12);
    }
}

/// The covariance actually adapts: after enough generations on an anisotropic
/// bowl, `C` is no longer the identity and its axis ratio has grown.
#[test]
fn the_covariance_learns_the_landscape() {
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let cmaes = legacy();
    // f = 100 x^2 + y^2: a valley 10x longer in y than in x.
    for n in 0..120_u64 {
        let a = cmaes.sample_relative(&v, &meta(n, 2026), &space).unwrap();
        let (x, y) = (f(&a, "x"), f(&a, "y"));
        let value = 100.0_f64.mul_add(x * x, y * y);
        cmaes.after_trial(&v, &finished(n, a, value)).unwrap();
    }
    assert!(
        cmaes.generation().unwrap() >= 15,
        "the search must have advanced"
    );
    let cov = cmaes.covariance().unwrap().unwrap();
    assert!(cov.iter().flatten().all(|v| v.is_finite()));
    assert!(
        cov[1][1] > cov[0][0],
        "the long axis (y) must carry more variance: C = {cov:?}"
    );
    assert_eq!(
        cmaes.covariance_resets().unwrap(),
        0,
        "a healthy search never resets"
    );
    // And it is actually finding the optimum at the origin.
    let mean = cmaes.mean().unwrap().unwrap();
    let x_at_mean = space
        .distribution("x")
        .unwrap()
        .from_unit(mean[0])
        .unwrap()
        .as_f64()
        .unwrap();
    assert!(x_at_mean.abs() < 0.5, "mean x drifted to {x_at_mean}");
}

// ---- the multi-generation golden -----------------------------------------
//
// Everything above this line tests the *first* generation (where `C = I` makes
// the whitening a no-op) or an aggregate property ("the covariance adapts",
// "CMA-ES beats random"). A review proved that is not enough: three genuine
// equation errors — among them replacing `C^(-1/2)·y_w` with `y_w` in the
// step-size path, i.e. deleting the whitening that *is* the metric of cumulative
// step-size adaptation — left every unit test and every oracle gate green,
// because a subtly-wrong CMA-ES still optimizes plausibly. Aggregate quality
// gates structurally cannot catch that; only an exact multi-generation golden
// can.
//
// So the block below re-derives the whole update — constants, weights,
// recombination, both evolution paths, the Heaviside step, the rank-one and
// rank-mu covariance terms and cumulative step-size adaptation — **longhand and
// independently**, including `C^(-1/2)` in closed form rather than through
// `linalg`, and compares it against the live state after every one of four
// generations. Nothing here calls the production update.

/// The CMA-ES constants, re-derived here from the tabulated formulas.
///
/// Deliberately **not** [`Constants::new`]: a golden whose reference is computed
/// by the code under test proves only that the code equals itself.
#[derive(Debug, Clone)]
struct HandConstants {
    /// `w_i`, `μ` of them, summing to 1.
    weights: Vec<f64>,
    /// `μ_eff = 1 / Σ w_i²`.
    mu_eff: f64,
    /// `c_σ`.
    c_sigma: f64,
    /// `d_σ`.
    d_sigma: f64,
    /// `c_c`.
    c_c: f64,
    /// `c₁`.
    c_1: f64,
    /// `c_μ`.
    c_mu: f64,
    /// `χ_d = E‖N(0, I)‖`.
    chi_n: f64,
}

impl HandConstants {
    /// Hansen (2016), Table 1, written out.
    fn new(dim: usize, lambda: usize) -> Self {
        let n = as_f64(dim);
        let mu = (lambda / 2).max(1);
        // w'_i = ln((λ+1)/2) − ln i, i = 1..=μ, normalized so Σ w_i = 1.
        let raw: Vec<f64> = (1..=mu)
            .map(|i| f64::midpoint(as_f64(lambda), 1.0).ln() - as_f64(i).ln())
            .collect();
        let sum: f64 = raw.iter().sum();
        let weights: Vec<f64> = raw.iter().map(|w| w / sum).collect();
        let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
        let c_sigma = (mu_eff + 2.0) / (n + mu_eff + 5.0);
        let d_sigma = 1.0 + c_sigma + 2.0 * (((mu_eff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0);
        let c_c = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n);
        let c_1 = 2.0 / ((n + 1.3) * (n + 1.3) + mu_eff);
        let c_mu = (1.0 - c_1)
            .min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) * (n + 2.0) + mu_eff))
            .max(0.0);
        let chi_n = n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));
        Self {
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
            chi_n,
        }
    }

    /// Ros & Hansen's separable equations, derived independently of `Constants`.
    fn new_with_separable(dim: usize, lambda: usize) -> Self {
        let n = as_f64(dim);
        let mu = (lambda / 2).max(1);
        let raw: Vec<f64> = (1..=mu)
            .map(|i| as_f64(mu + 1).ln() - as_f64(i).ln())
            .collect();
        let sum: f64 = raw.iter().sum();
        let weights: Vec<f64> = raw.iter().map(|w| w / sum).collect();
        let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
        let c_sigma = (mu_eff + 2.0) / (n + mu_eff + 3.0);
        let d_sigma = 1.0 + c_sigma + 2.0 * (((mu_eff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0);
        let c_c = 4.0 / (n + 4.0);
        let c_1 = 2.0 / ((n + 1.3) * (n + 1.3) + mu_eff);
        let c_mu_full = 2.0 / mu_eff / (n + 2.0_f64.sqrt()).powi(2)
            + (1.0 - 1.0 / mu_eff)
                * 1.0_f64.min((2.0 * mu_eff - 1.0) / ((n + 2.0).powi(2) + mu_eff));
        let c_mu = (c_mu_full * (n + 2.0) / 3.0).min(1.0 - c_1);
        let chi_n = n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));
        Self {
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
            chi_n,
        }
    }
}

/// `C^(−1/2)` for a 1×1 or 2×2 symmetric positive-definite matrix, in **closed
/// form** — never through `linalg`, which is the code this golden is checking.
///
/// For 2×2, with `s = √(det C)` and `t = √(tr C + 2s)`, the principal square
/// root is `√C = (C + sI)/t`; inverting that (and using
/// `det(C + sI) = s·t²`) gives
///
/// ```text
/// C^(−1/2) = [[d + s, −b], [−b, a + s]] / (s·t)     for C = [[a, b], [b, d]]
/// ```
///
/// which is checked against the identity (`C = I ⇒ C^(−1/2) = I`) and a diagonal
/// case in [`the_closed_form_inverse_square_root_is_the_real_one`].
fn inv_sqrt_analytic(cov: &[Vec<f64>]) -> Vec<Vec<f64>> {
    match cov.len() {
        1 => vec![vec![1.0 / cov[0][0].sqrt()]],
        2 => {
            assert!(
                (cov[0][1] - cov[1][0]).abs() < 1e-15,
                "the reference covariance must be symmetric"
            );
            let (top_left, off, bottom_right) = (cov[0][0], cov[0][1], cov[1][1]);
            let det_root = top_left.mul_add(bottom_right, -(off * off)).sqrt();
            let trace_root = (top_left + bottom_right + 2.0 * det_root).sqrt();
            let scale = det_root * trace_root;
            vec![
                vec![(bottom_right + det_root) / scale, -off / scale],
                vec![-off / scale, (top_left + det_root) / scale],
            ]
        }
        other => panic!("the closed form covers 1 and 2 dimensions, not {other}"),
    }
}

/// The two eigenvalues of a symmetric 2×2 (or the single entry of a 1×1) —
/// used only to assert that the golden's covariance never gets near the
/// spectrum floor, so `linalg`'s repair path is provably inert on this fixture.
fn spectrum(cov: &[Vec<f64>]) -> (f64, f64) {
    let rows: Vec<&[f64]> = cov.iter().map(Vec::as_slice).collect();
    match rows.as_slice() {
        [[entry]] => (*entry, *entry),
        [[top_left, off], [_, bottom_right]] => {
            let trace = top_left + bottom_right;
            let difference = top_left - bottom_right;
            let gap = difference.mul_add(difference, 4.0 * off * off).sqrt();
            (0.5 * (trace - gap), 0.5 * (trace + gap))
        }
        other => panic!(
            "the spectrum covers 1×1 and 2×2 matrices, not {} rows",
            other.len()
        ),
    }
}

/// A relative-or-absolute comparison, tight enough that any equation error is a
/// failure and loose enough that the closed-form `C^(−1/2)` may disagree with
/// `faer`'s eigen-based one in the last few ULPs.
///
/// `1e-11` is eleven orders of magnitude below the smallest divergence any of
/// the injected equation errors produces (the mildest moved a quantity by ~1 %),
/// and four orders above the accumulated round-off measured over four
/// generations.
fn assert_close(got: f64, want: f64, what: &str) {
    let tolerance = 1e-11 * want.abs().max(1.0);
    assert!(
        (got - want).abs() <= tolerance,
        "{what}: got {got:.17e}, hand-computed {want:.17e} \
         (|delta| = {:.3e}, tolerance {tolerance:.3e})",
        (got - want).abs()
    );
}

/// The hand-computed CMA-ES state: everything the update equations touch.
#[derive(Debug, Clone, PartialEq)]
struct Reference {
    /// The number of driven dimensions.
    dim: usize,
    /// `m`.
    mean: Vec<f64>,
    /// `σ`.
    sigma: f64,
    /// `C`, as `dim` rows.
    cov: Vec<Vec<f64>>,
    /// `p_σ`.
    p_sigma: Vec<f64>,
    /// `p_c`.
    p_c: Vec<f64>,
    /// The number of completed generations.
    generation: u64,
}

/// What one hand-computed generation produced, for the assertions that need to
/// see inside it (the Heaviside branch) rather than only its result.
#[derive(Debug, Clone)]
struct Advance {
    /// The Heaviside step actually taken, `1.0` or `0.0`.
    h_sigma: f64,
    /// `δ_h = (1 − h_σ)·c_c·(2 − c_c)`, the restored variance.
    delta_h: f64,
    /// `‖p_σ‖ / √(1 − (1−c_σ)^(2(g+1)))`, the quantity the Heaviside test
    /// compares against its threshold.
    heaviside_ratio: f64,
    /// The Heaviside threshold `(1.4 + 2/(d+1))·χ_d`.
    heaviside_threshold: f64,
    /// The `p_c` this same generation would have produced with `h_σ ≡ 1`.
    p_c_with_h_one: Vec<f64>,
    /// The `C` this same generation would have produced with `δ_h ≡ 0`, i.e.
    /// with the Heaviside variance restoration deleted.
    cov_without_delta_h: Vec<Vec<f64>>,
}

impl Reference {
    /// The starting distribution: mean at the centre of the box, `C = I`, both
    /// paths at zero — what `ensure_initialised` sets up.
    fn new(dim: usize, sigma0: f64) -> Self {
        Self {
            dim,
            mean: vec![0.5; dim],
            sigma: sigma0,
            cov: (0..dim)
                .map(|i| {
                    (0..dim)
                        .map(|j| f64::from(u8::from(i == j)))
                        .collect::<Vec<f64>>()
                })
                .collect(),
            p_sigma: vec![0.0; dim],
            p_c: vec![0.0; dim],
            generation: 0,
        }
    }

    /// One generation of the documented update, written out longhand.
    ///
    /// `members` is `(x, loss)` per offspring in **arrival** order; the ranking
    /// happens here, because "rank by loss, stable" is itself one of the
    /// equations being pinned.
    fn advance(&mut self, k: &HandConstants, members: &[(Vec<f64>, f64)]) -> Advance {
        self.advance_with_hsigma_generation_offset(k, members, 0)
    }

    /// The pinned `cmaes::SepCMA.tell` increments its generation before its
    /// `h_sigma` test, adding one exponent generation relative to the historical
    /// atune path.
    fn advance_sep_cma(&mut self, k: &HandConstants, members: &[(Vec<f64>, f64)]) -> Advance {
        self.advance_with_hsigma_generation_offset(k, members, 1)
    }

    fn advance_with_hsigma_generation_offset(
        &mut self,
        k: &HandConstants,
        members: &[(Vec<f64>, f64)],
        generation_offset: u64,
    ) -> Advance {
        let dim = self.dim;
        let n = as_f64(dim);

        // Rank: smaller loss first, ties keeping arrival order.
        let mut ranked = members.to_vec();
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1));

        // y_i = (x_i − m)/σ, against the mean the offspring were drawn from.
        let steps: Vec<Vec<f64>> = ranked
            .iter()
            .map(|(x, _)| {
                (0..dim)
                    .map(|i| (x[i] - self.mean[i]) / self.sigma)
                    .collect()
            })
            .collect();

        // y_w = Σ_{i<μ} w_i y_i.
        let mut y_w = vec![0.0; dim];
        for (rank, weight) in k.weights.iter().enumerate() {
            for i in 0..dim {
                y_w[i] += weight * steps[rank][i];
            }
        }

        // m ← m + c_m·σ·y_w, with c_m = 1.
        let new_mean: Vec<f64> = (0..dim)
            .map(|i| self.mean[i] + self.sigma * y_w[i])
            .collect();

        // p_σ ← (1−c_σ)·p_σ + √(c_σ(2−c_σ)μ_eff)·C^(−1/2)·y_w.
        //
        // The whitening uses the covariance the offspring were drawn from,
        // which is this reference's current `C` — the sampler's cached
        // decomposition is refreshed every generation at these sizes, so the two
        // describe the same matrix.
        let inverse_root = inv_sqrt_analytic(&self.cov);
        let whitened: Vec<f64> = (0..dim)
            .map(|i| (0..dim).map(|j| inverse_root[i][j] * y_w[j]).sum())
            .collect();
        let sigma_gain = (k.c_sigma * (2.0 - k.c_sigma) * k.mu_eff).sqrt();
        let p_sigma: Vec<f64> = (0..dim)
            .map(|i| (1.0 - k.c_sigma) * self.p_sigma[i] + sigma_gain * whitened[i])
            .collect();
        let p_sigma_norm = p_sigma.iter().map(|v| v * v).sum::<f64>().sqrt();

        // h_σ = 1 iff ‖p_σ‖/√(1−(1−c_σ)^(2(g+1))) < (1.4 + 2/(d+1))·χ_d.
        let exponent = i32::try_from(2 * (self.generation + 1 + generation_offset)).unwrap();
        let correction = (1.0 - (1.0 - k.c_sigma).powi(exponent)).sqrt();
        let heaviside_ratio = p_sigma_norm / correction;
        let heaviside_threshold = (1.4 + 2.0 / (n + 1.0)) * k.chi_n;
        assert!(
            (heaviside_ratio - heaviside_threshold).abs() > 1e-6 * heaviside_threshold,
            "the fixture sits on the Heaviside boundary ({heaviside_ratio} vs \
             {heaviside_threshold}), where round-off could decide the branch"
        );
        let h_sigma = f64::from(u8::from(heaviside_ratio < heaviside_threshold));

        // p_c ← (1−c_c)·p_c + h_σ·√(c_c(2−c_c)μ_eff)·y_w.
        let path_gain = (k.c_c * (2.0 - k.c_c) * k.mu_eff).sqrt();
        let p_c: Vec<f64> = (0..dim)
            .map(|i| (1.0 - k.c_c) * self.p_c[i] + h_sigma * path_gain * y_w[i])
            .collect();
        let p_c_with_h_one: Vec<f64> = (0..dim)
            .map(|i| (1.0 - k.c_c) * self.p_c[i] + path_gain * y_w[i])
            .collect();

        // C ← (1 + c₁·δ_h − c₁ − c_μ)·C + c₁·p_c p_cᵀ + c_μ·Σ w_i y_i y_iᵀ.
        let delta_h = (1.0 - h_sigma) * k.c_c * (2.0 - k.c_c);
        let cov = self.covariance(k, &steps, &p_c, delta_h);
        let cov_without_delta_h = self.covariance(k, &steps, &p_c, 0.0);

        // σ ← σ·exp((c_σ/d_σ)(‖p_σ‖/χ_d − 1)).
        let sigma = self.sigma * ((k.c_sigma / k.d_sigma) * ((p_sigma_norm / k.chi_n) - 1.0)).exp();

        assert_guards_are_inert(&new_mean, sigma, &cov);

        self.mean = new_mean;
        self.sigma = sigma;
        self.cov = cov;
        self.p_sigma = p_sigma;
        self.p_c = p_c;
        self.generation += 1;

        Advance {
            h_sigma,
            delta_h,
            heaviside_ratio,
            heaviside_threshold,
            p_c_with_h_one,
            cov_without_delta_h,
        }
    }

    /// The rank-one + rank-μ covariance update, at a given `δ_h`.
    ///
    /// Taking `δ_h` as a parameter is what lets the caller build both the real
    /// update and the counterfactual one with the Heaviside variance
    /// restoration deleted, from the same arithmetic.
    fn covariance(
        &self,
        k: &HandConstants,
        steps: &[Vec<f64>],
        p_c: &[f64],
        delta_h: f64,
    ) -> Vec<Vec<f64>> {
        let dim = self.dim;
        let decay = 1.0 + k.c_1 * delta_h - k.c_1 - k.c_mu;
        let raw: Vec<Vec<f64>> = (0..dim)
            .map(|i| {
                (0..dim)
                    .map(|j| {
                        let rank_mu: f64 = k
                            .weights
                            .iter()
                            .enumerate()
                            .map(|(rank, w)| w * steps[rank][i] * steps[rank][j])
                            .sum();
                        decay * self.cov[i][j] + k.c_1 * p_c[i] * p_c[j] + k.c_mu * rank_mu
                    })
                    .collect()
            })
            .collect();
        // The sampler symmetrizes before the decomposition; the same averaging
        // here keeps the two comparable to the last ULP.
        (0..dim)
            .map(|i| {
                (0..dim)
                    .map(|j| f64::midpoint(raw[i][j], raw[j][i]))
                    .collect()
            })
            .collect()
    }

    /// Asserts that a live sampler state is this reference, entry by entry.
    fn assert_matches(&self, state: &CmaesState, label: &str) {
        assert_eq!(state.generation, self.generation, "{label}: generation");
        assert_close(state.sigma, self.sigma, &format!("{label}: sigma"));
        for (i, want) in self.mean.iter().enumerate() {
            assert_close(state.mean[i], *want, &format!("{label}: mean[{i}]"));
        }
        for (i, want) in self.p_sigma.iter().enumerate() {
            assert_close(state.p_sigma[i], *want, &format!("{label}: p_sigma[{i}]"));
        }
        for (i, want) in self.p_c.iter().enumerate() {
            assert_close(state.p_c[i], *want, &format!("{label}: p_c[{i}]"));
        }
        for i in 0..self.dim {
            for j in 0..self.dim {
                assert_close(
                    linalg::at(&state.cov, self.dim, i, j),
                    self.cov[i][j],
                    &format!("{label}: C[{i}][{j}]"),
                );
            }
        }
    }
}

/// The sampler's `sanitize` clamps the mean into the box and `σ` into its guard
/// band, and `refresh_decomposition` repairs a covariance whose spectrum has
/// collapsed. All three are asserted **inert** on the golden's fixture, so the
/// golden pins the update equations rather than the guards that follow them.
fn assert_guards_are_inert(mean: &[f64], sigma: f64, cov: &[Vec<f64>]) {
    assert!(
        mean.iter().all(|m| (0.0..=1.0).contains(m)),
        "the fixture drove the mean out of the box: {mean:?}"
    );
    assert!(
        (1e-12..=1e3).contains(&sigma),
        "the fixture drove sigma out of its guard band: {sigma}"
    );
    let (smallest, largest) = spectrum(cov);
    assert!(
        smallest > 0.0 && largest / smallest < 1e6,
        "the fixture drove the covariance near the spectrum floor \
         ({smallest} .. {largest}), where the repair path would fire"
    );
}

/// The two-parameter unit square: `from_unit` is the identity on it, so the
/// value a trial records **is** the unit coordinate the sampler drew — which is
/// what lets the golden reconstruct the update from the trial record alone.
fn unit_square() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
    ])
    .unwrap()
}

/// A fixed, deterministic objective over the unit square.
fn golden_loss(x: &[f64]) -> f64 {
    let dx = x[0] - 0.23;
    let dy = x[1] - 0.71;
    dx.mul_add(dx, 4.0 * dy * dy)
}

/// The closed-form `C^(−1/2)` the golden uses really is one — checked against
/// cases whose answer is known by inspection, so a wrong reference cannot make
/// a wrong sampler look right.
#[test]
fn the_closed_form_inverse_square_root_is_the_real_one() {
    // C = I.
    let identity = inv_sqrt_analytic(&[vec![1.0, 0.0], vec![0.0, 1.0]]);
    assert!((identity[0][0] - 1.0).abs() < 1e-15 && identity[0][1].abs() < 1e-15);
    assert!((identity[1][1] - 1.0).abs() < 1e-15 && identity[1][0].abs() < 1e-15);

    // C = diag(4, 9) ⇒ C^(−1/2) = diag(1/2, 1/3).
    let diagonal = inv_sqrt_analytic(&[vec![4.0, 0.0], vec![0.0, 9.0]]);
    assert!((diagonal[0][0] - 0.5).abs() < 1e-15);
    assert!((diagonal[1][1] - 1.0 / 3.0).abs() < 1e-15);

    // A genuinely correlated matrix: squaring C^(−1/2) must give C^(−1).
    let cov = vec![vec![2.0, 0.6], vec![0.6, 1.25]];
    let root = inv_sqrt_analytic(&cov);
    let determinant = 2.0 * 1.25 - 0.6 * 0.6;
    let inverse = [
        [1.25 / determinant, -0.6 / determinant],
        [-0.6 / determinant, 2.0 / determinant],
    ];
    // …and it agrees with the sampler's eigen-based one on a healthy matrix,
    // which is why the golden's tolerance can be as tight as it is.
    let decomposition = linalg::decompose(&[2.0, 0.6, 0.6, 1.25], 2).unwrap();
    let through_faer = linalg::inv_sqrt(&decomposition.basis, &decomposition.scales, 2);
    for (i, row) in root.iter().enumerate() {
        for (j, entry) in row.iter().enumerate() {
            let squared: f64 = (0..2).map(|k| root[i][k] * root[k][j]).sum();
            assert!(
                (squared - inverse[i][j]).abs() < 1e-14,
                "(C^-1/2)^2 [{i}][{j}] = {squared} vs C^-1 = {}",
                inverse[i][j]
            );
            assert!(
                (linalg::at(&through_faer, 2, i, j) - entry).abs() < 1e-14,
                "closed form and eigen form disagree at [{i}][{j}]"
            );
        }
    }
}

/// **The golden.** Four full generations of the real sampler, every one checked
/// against the update equations recomputed longhand in this test body.
///
/// `mean`, `sigma`, `p_sigma`, `p_c` and **every entry of `C`** are compared
/// after each generation. The reference computes its own constants, its own
/// ranking, its own `C^(−1/2)` (closed form, [`inv_sqrt_analytic`]) and its own
/// covariance update; it never calls the production update, so agreement is
/// evidence about the algorithm rather than about the code agreeing with itself.
///
/// **Verified to bite, by doing it.** Four deliberate equation errors were
/// injected into `advance_generation`, one at a time, and each turned this test
/// red. The last two columns are what *else* went red — i.e. what the rest of
/// the suite would have caught on its own:
///
/// | Injected error | This test fails at | Other unit tests | Oracle gates |
/// |---|---|---|---|
/// | `C^(−1/2)·y_w` → `y_w` in the `p_σ` update (**the whitening deleted**) | `generation 1: sigma` | 36/36 green | 11/11 green |
/// | rank-one term uses `p_σ` in place of `p_c` | `generation 0: C[0][0]` | 35/36 green | 11/11 green |
/// | `y_i` recomputed against the **new** mean instead of the old one | `generation 0: C[0][0]` | 36/36 green | 10/11 |
/// | the offspring ranking deleted (arrival order kept) | `generation 0: sigma` | 34/36 | — |
///
/// The first is the one the CMA-ES review found, and the first two rows are the
/// whole argument for this test's existence: they are genuine algorithmic
/// errors — the first deletes the entire metric of cumulative step-size
/// adaptation — and the complete pre-existing suite, unit tests *and* all eleven
/// benchmark-oracle quality gates, stayed green under both. A subtly-wrong
/// CMA-ES still optimizes plausibly, so aggregate quality gates structurally
/// cannot catch one; only an exact multi-generation golden can.
#[test]
fn the_update_equations_match_a_hand_computed_multi_generation_golden() {
    const SEED: u64 = 20_260_721;
    const GENERATIONS: u64 = 4;

    let space = unit_square();
    let v = view(Some(space.clone()));
    let cmaes = legacy();

    let lambda = super::default_population_size(2);
    assert_eq!(lambda, 6, "the golden is written for lambda = 6, mu = 3");
    let k = HandConstants::new(2, lambda);
    let mut reference = Reference::new(2, cmaes.initial_sigma());

    let mut trial = 0_u64;
    let mut whitening_departure = 0.0_f64;
    for generation in 0..GENERATIONS {
        // How far the matrix that whitens *this* generation's `y_w` is from the
        // identity. While it is the identity, `C^(-1/2)·y_w` and `y_w` are the
        // same vector and the golden cannot see the whitening at all.
        let inverse_root = inv_sqrt_analytic(&reference.cov);
        for (i, row) in inverse_root.iter().enumerate() {
            for (j, entry) in row.iter().enumerate() {
                let identity = f64::from(u8::from(i == j));
                whitening_departure = whitening_departure.max((entry - identity).abs());
            }
        }

        let mut members = Vec::new();
        for _ in 0..lambda {
            let assignment = cmaes
                .sample_relative(&v, &meta(trial, SEED), &space)
                .unwrap();
            let x = vec![f(&assignment, "x"), f(&assignment, "y")];
            let loss = golden_loss(&x);
            cmaes
                .after_trial(&v, &finished(trial, assignment, loss))
                .unwrap();
            members.push((x, loss));
            trial += 1;
        }
        assert_eq!(
            cmaes.generation().unwrap(),
            generation + 1,
            "lambda offspring must close exactly one generation"
        );

        reference.advance(&k, &members);
        let state = cmaes.state.lock().unwrap();
        reference.assert_matches(&state, &format!("generation {generation}"));
    }

    assert_eq!(
        cmaes.covariance_resets().unwrap(),
        0,
        "the golden fixture must never take the degeneracy recovery"
    );
    // The golden is only a test *of the whitening* if the whitening matrix
    // actually departs from the identity while it runs. Measured: 0.156, i.e.
    // an entry of `C^(-1/2)` that is 16 % away from the identity's, which is
    // why deleting the whitening moves `sigma` by 1.1 % at generation 1 —
    // eight orders of magnitude above this test's tolerance.
    assert!(
        whitening_departure > 0.1,
        "C^(-1/2) never left the identity (max departure {whitening_departure}), so \
         deleting the whitening would not change a single asserted number"
    );
}

/// The remaining equation the golden does not reach: the **draw** itself,
/// `x = m + σ·B·D·z`.
///
/// `B` and `D` come from an eigendecomposition whose eigenvector signs and
/// ordering are arbitrary, so the drawn point cannot be predicted entry by
/// entry. What *is* invariant is the Mahalanobis identity: since `C = B D² Bᵀ`,
///
/// ```text
/// ((x − m)/σ)ᵀ · C^(−1) · ((x − m)/σ) = (BDz)ᵀ (BD²Bᵀ)^(−1) (BDz) = zᵀz
/// ```
///
/// for **any** valid decomposition. Asserting it pins that the offspring is a
/// draw from `N(m, σ²C)` — a dropped `σ`, a `B` used without `D`, `C` used in
/// place of `B·D`, or a transposed basis all break it — using only `z`, which
/// this file already golden-tests independently
/// ([`box_muller_is_the_hand_computed_transform`]).
#[test]
fn the_offspring_is_a_draw_from_the_learned_distribution() {
    const SEED: u64 = 771;

    let space = unit_square();
    let v = view(Some(space.clone()));
    let cmaes = legacy();
    let mut checked = 0_usize;

    for trial in 0..48_u64 {
        let assignment = cmaes
            .sample_relative(&v, &meta(trial, SEED), &space)
            .unwrap();
        let x = [f(&assignment, "x"), f(&assignment, "y")];

        {
            let state = cmaes.state.lock().unwrap();
            // The clamp into the box is not part of the transform, so a clamped
            // coordinate is skipped rather than asserted about.
            let clamped = x.iter().any(|c| *c == 0.0 || *c == 1.0);
            if !clamped {
                let mut rng = seed::rng_from_seed(seed::seed_for_name(
                    meta(trial, SEED).sampler_seed,
                    "cmaes",
                ));
                let z = helpers::standard_normals(&mut rng, 2);
                let step: Vec<f64> = (0..2)
                    .map(|i| (x[i] - state.mean[i]) / state.sigma)
                    .collect();
                // C^(-1) through the closed-form C^(-1/2), squared — again not
                // through `linalg`.
                let cov: Vec<Vec<f64>> = (0..2)
                    .map(|i| (0..2).map(|j| linalg::at(&state.cov, 2, i, j)).collect())
                    .collect();
                let root = inv_sqrt_analytic(&cov);
                let whitened: Vec<f64> = (0..2)
                    .map(|i| (0..2).map(|j| root[i][j] * step[j]).sum())
                    .collect();
                let mahalanobis: f64 = whitened.iter().map(|w| w * w).sum();
                let want: f64 = z.iter().map(|v| v * v).sum();
                assert!(
                    (mahalanobis - want).abs() <= 1e-9 * want.max(1.0),
                    "trial {trial}: (x-m)/sigma has Mahalanobis length {mahalanobis} \
                     under C, but the drawn z has length {want} — the offspring is not \
                     a draw from N(m, sigma^2 C)"
                );
                checked += 1;
            }
        }

        cmaes
            .after_trial(&v, &finished(trial, assignment, golden_loss(&x)))
            .unwrap();
    }
    assert!(
        checked >= 40,
        "only {checked} of 48 offspring were unclamped; the invariant barely ran"
    );
    assert!(
        cmaes.generation().unwrap() >= 7,
        "the covariance must have adapted"
    );
}

/// **The `h_σ = 0` branch, driven into existence and pinned.**
///
/// A counter over the oracle's fixtures found the Heaviside step firing zero
/// times in 240 generations on the headline fixture and once in 839 across the
/// others — and forcing `h_σ ≡ 1` reproduced every number the oracle prints. The
/// branch and the `δ_h` variance restoration it turns on were therefore
/// documented as load-bearing and never actually exercised.
///
/// It fires when the step-size path is longer than a converging search would
/// produce, which needs a generation whose weighted step is several σ long. That
/// is rare under a healthy draw (hence the measurement above) but perfectly
/// reachable: here the best of two offspring sits `2.45σ` above the mean, which
/// is a `z ≈ 2.45` draw — about 0.7 % of them. The state is driven directly so
/// the fixture is exact rather than seed-hunted.
///
/// Both halves are asserted: that the branch **fires** (`p_c` takes the pure
/// decay, measurably different from what `h_σ = 1` would give) and that `δ_h`
/// **enters the covariance correctly** (`C` matches the hand-computed update
/// including `δ_h`, and differs from the same update with `δ_h ≡ 0`).
///
/// Verified to bite, and verified to be the **only** thing that does: forcing
/// `h_σ ≡ 1` and, separately, deleting `δ_h ≡ 0` each turn this test red while
/// all 36 other unit tests stay green — which is exactly the measurement that
/// made the branch worth a test in the first place.
#[test]
fn the_heaviside_branch_fires_and_restores_the_lost_variance() {
    let mut state = CmaesState::default();
    state.ensure_initialised(
        &Config {
            sigma0: 0.2,
            lambda: Some(MIN_POPULATION),
            ..Config::default()
        },
        &["x".to_owned()],
    );
    // A non-zero covariance path, so the two Heaviside branches disagree about
    // `p_c` and not only about `C` — with `p_c = 0` the `h_σ = 0` branch would
    // leave it at zero either way.
    state.p_c = vec![0.4];

    let mut reference = Reference::new(1, 0.2);
    reference.p_c = vec![0.4];
    let k = HandConstants::new(1, MIN_POPULATION);

    // Two offspring; the better one is 2.45 sigma above the mean.
    let members = vec![(vec![0.99], 0.0), (vec![0.51], 1.0)];
    for (x, loss) in &members {
        state.admit(*loss, x.clone());
    }
    assert_eq!(state.generation, 1, "two offspring close a generation");

    let advance = reference.advance(&k, &members);
    assert_eq!(
        advance.h_sigma, 0.0,
        "the fixture must reach the h_sigma = 0 regime (ratio {} vs threshold {})",
        advance.heaviside_ratio, advance.heaviside_threshold
    );
    assert!(
        advance.heaviside_ratio > 1.2 * advance.heaviside_threshold,
        "…and reach it with room to spare, got {} vs {}",
        advance.heaviside_ratio,
        advance.heaviside_threshold
    );
    assert!(
        advance.delta_h > 0.0,
        "delta_h must be the restored variance"
    );

    // The whole update, including the branch, matches the hand computation.
    reference.assert_matches(&state, "the h_sigma = 0 generation");

    // …and it is genuinely the h_sigma = 0 update, not one both branches share.
    assert!(
        (advance.p_c_with_h_one[0] - state.p_c[0]).abs() > 1.0,
        "p_c would be {} under h_sigma = 1 but is {}; the assertion above would \
         pass either way",
        advance.p_c_with_h_one[0],
        state.p_c[0]
    );
    let live_cov = linalg::at(&state.cov, 1, 0, 0);
    assert!(
        (advance.cov_without_delta_h[0][0] - live_cov).abs() > 0.1,
        "C would be {} with delta_h deleted but is {}; the assertion above would \
         pass either way",
        advance.cov_without_delta_h[0][0],
        live_cov
    );
    assert!(state.sigma > 0.2, "a long path must grow the step size");
}

/// The sep-CMA path length correction is independently checked over several
/// generations, including a first step where the generation offset changes hσ.
#[test]
fn separable_multi_step_h_sigma_matches_hand_equations() {
    let dim = 2;
    let lambda = 4;
    let mut state = CmaesState::default();
    state.ensure_initialised(
        &Config {
            sigma0: super::DEFAULT_INITIAL_SIGMA,
            sigma0_override: true,
            lambda: Some(lambda),
            settings: Settings {
                separable: true,
                optuna_init: true,
                ..Settings::default()
            },
            ..Config::default()
        },
        &["x".to_owned(), "y".to_owned()],
    );
    let mut reference = Reference::new(dim, super::DEFAULT_INITIAL_SIGMA);
    let constants = HandConstants::new_with_separable(dim, lambda);
    let offsets = [[1.48, 1.48], [1.48, 1.48], [0.4, -0.6], [-0.3, 0.2]];
    // Reference: cmaes 0.13.0 `SepCMA(mean=[.5,.5], sigma=.2,
    // bounds=[[0,1],[0,1]], population_size=4)` with these four ranked points
    // passed to `tell` for 12 generations. `_sepcma.py` yields h_sigma = 1
    // in all 12; at generation 1 the historical atune exponent gives 0.
    let expected_h_sigma = [1.0; 12];
    // Independent cmaes 0.13.0 output from that same `tell` sequence. These
    // values also pin step-size adaptation beyond merely testing the branch.
    let expected_sigma = [
        0.276_377_138_822_502_8,
        0.343_953_943_681_072_1,
        0.312_531_070_360_591_13,
        0.246_408_918_298_123_53,
        0.182_228_087_196_980_7,
        0.130_927_309_721_749_68,
        0.092_850_862_318_638_93,
        0.065_461_879_159_605_44,
        0.046_029_804_224_647_725,
        0.032_327_351_158_500_72,
        0.022_691_680_783_188_607,
        0.015_924_193_212_682_288,
    ];

    for (generation, &expected) in expected_h_sigma.iter().enumerate() {
        let members: Vec<(Vec<f64>, f64)> = offsets
            .iter()
            .enumerate()
            .map(|(rank, offset)| {
                let x: Vec<f64> = (0..dim)
                    .map(|i| (reference.mean[i] + reference.sigma * offset[i]).clamp(0.0, 1.0))
                    .collect();
                (x, as_f64(rank))
            })
            .collect();
        if generation == 0 {
            // Mutation oracle: remove the SepCMA generation offset and the
            // independently computed first h_sigma switches to zero.
            let mut historical = Reference::new(dim, super::DEFAULT_INITIAL_SIGMA);
            assert_eq!(historical.advance(&constants, &members).h_sigma, 0.0);
        }
        let advance = reference.advance_sep_cma(&constants, &members);
        assert_eq!(advance.h_sigma, expected);
        for (x, loss) in &members {
            state.admit(*loss, x.clone());
        }
        assert_eq!(
            state.generation, reference.generation,
            "generation {generation}"
        );
        for i in 0..dim {
            assert_close(state.p_sigma[i], reference.p_sigma[i], "separable p_sigma");
            assert_close(state.p_c[i], reference.p_c[i], "separable p_c");
            assert_close(state.mean[i], reference.mean[i], "separable mean");
            assert_close(
                linalg::at(&state.cov, dim, i, i),
                reference.cov[i][i],
                "separable C diagonal",
            );
        }
        assert_close(state.sigma, reference.sigma, "separable sigma");
        assert_close(
            state.sigma,
            expected_sigma[generation],
            "cmaes SepCMA sigma",
        );
        assert!(state.cov.iter().all(|value| value.is_finite()));
        // The independently written reference uses a full covariance helper;
        // sep-CMA's contract zeroes its off-diagonals after each update.
        for (i, row) in reference.cov.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                if i != j {
                    *value = 0.0;
                }
            }
        }
    }
}

/// Optuna's extra h-sigma generation applies only to separable CMA-ES. With
/// identical offspring, toggling Optuna initialization alone must not change
/// an ordinary full-covariance update.
#[test]
fn optuna_h_sigma_offset_is_separable_only() {
    let mut ordinary = CmaesState::default();
    let mut optuna = CmaesState::default();
    for (state, optuna_init) in [(&mut ordinary, false), (&mut optuna, true)] {
        state.ensure_initialised(
            &Config {
                sigma0: super::DEFAULT_INITIAL_SIGMA,
                sigma0_override: true,
                lambda: Some(4),
                settings: Settings {
                    optuna_init,
                    ..Settings::default()
                },
                ..Config::default()
            },
            &["x".to_owned(), "y".to_owned()],
        );
    }

    // Pick a weighted step between the exponent-2 and exponent-4 h-sigma
    // thresholds, so an accidental Optuna offset changes the update.
    let constants = Constants::new(2, 4);
    let threshold = (1.4 + 2.0 / 3.0) * constants.chi_n;
    let correction_2 = (1.0 - (1.0 - constants.c_sigma).powi(2)).sqrt();
    let correction_4 = (1.0 - (1.0 - constants.c_sigma).powi(4)).sqrt();
    let sigma_gain = (constants.c_sigma * (2.0 - constants.c_sigma) * constants.mu_eff).sqrt();
    let weighted_step = threshold * f64::midpoint(correction_2, correction_4) / sigma_gain;
    let parent = 0.5 + super::DEFAULT_INITIAL_SIGMA * weighted_step;
    for (rank, point) in [[parent, 0.5], [parent, 0.5], [0.1, 0.9], [0.9, 0.1]]
        .into_iter()
        .enumerate()
    {
        let loss = f64::from(u32::try_from(rank).unwrap());
        ordinary.admit(loss, point.to_vec());
        optuna.admit(loss, point.to_vec());
    }
    optuna.settings.optuna_init = false;
    assert_eq!(ordinary, optuna);
}

/// One-dimensional `SepCMA` is disabled, so its h-sigma generation offset must
/// remain off even when both Optuna and separable settings are requested.
#[test]
fn one_dimensional_optuna_separable_keeps_the_full_cma_h_sigma_rule() {
    let mut ordinary = CmaesState::default();
    let mut one_dimensional_separable = CmaesState::default();
    for (state, settings) in [
        (&mut ordinary, Settings::default()),
        (
            &mut one_dimensional_separable,
            Settings {
                optuna_init: true,
                separable: true,
                ..Settings::default()
            },
        ),
    ] {
        state.ensure_initialised(
            &Config {
                sigma0: super::DEFAULT_INITIAL_SIGMA,
                sigma0_override: true,
                lambda: Some(4),
                settings,
                ..Config::default()
            },
            &["x".to_owned()],
        );
    }

    let constants = Constants::new(1, 4);
    let threshold = (1.4 + 2.0 / 2.0) * constants.chi_n;
    let correction_2 = (1.0 - (1.0 - constants.c_sigma).powi(2)).sqrt();
    let correction_4 = (1.0 - (1.0 - constants.c_sigma).powi(4)).sqrt();
    let sigma_gain = (constants.c_sigma * (2.0 - constants.c_sigma) * constants.mu_eff).sqrt();
    let weighted_step = threshold * f64::midpoint(correction_2, correction_4) / sigma_gain;
    let parent = 0.5 + super::DEFAULT_INITIAL_SIGMA * weighted_step;
    for (rank, point) in [parent, parent, 0.1, 0.9].into_iter().enumerate() {
        let loss = f64::from(u32::try_from(rank).unwrap());
        ordinary.admit(loss, vec![point]);
        one_dimensional_separable.admit(loss, vec![point]);
    }
    one_dimensional_separable.settings = ordinary.settings;
    assert_eq!(ordinary, one_dimensional_separable);
}

/// The ordinary path keeps the historical exponent in dimensions above one,
/// where the `h_sigma = 0` branch restores lost covariance variance.
#[test]
fn ordinary_h_sigma_uses_the_historical_exponent_in_multiple_dimensions() {
    let mut state = CmaesState::default();
    state.ensure_initialised(
        &Config {
            sigma0: 0.2,
            lambda: Some(MIN_POPULATION),
            ..Config::default()
        },
        &["x".to_owned(), "y".to_owned()],
    );
    state.p_c = vec![0.4, 0.4];
    let constants = Constants::new(2, MIN_POPULATION);
    let threshold = (1.4 + 2.0 / 3.0) * constants.chi_n;
    let correction_2 = (1.0 - (1.0 - constants.c_sigma).powi(2)).sqrt();
    let correction_4 = (1.0 - (1.0 - constants.c_sigma).powi(4)).sqrt();
    let sigma_gain = (constants.c_sigma * (2.0 - constants.c_sigma) * constants.mu_eff).sqrt();
    let step = threshold * f64::midpoint(correction_2, correction_4) / sigma_gain / consts::SQRT_2;
    let parent = 0.5 + 0.2 * step;
    for (loss, point) in [(0.0, vec![parent, parent]), (1.0, vec![0.51, 0.51])] {
        state.admit(loss, point);
    }
    let decay_only = (1.0 - constants.c_c) * 0.4;
    assert!(
        (state.p_c[0] - decay_only).abs() < 1e-12,
        "p_c = {:?}",
        state.p_c
    );
    assert!(
        (state.p_c[1] - decay_only).abs() < 1e-12,
        "p_c = {:?}",
        state.p_c
    );
}

/// The h-sigma threshold is strict: an exactly boundary-length path takes the
/// zero branch and restores variance.
#[test]
fn ordinary_h_sigma_threshold_is_strict() {
    let mut base = CmaesState::default();
    base.ensure_initialised(
        &Config {
            sigma0: 0.2,
            lambda: Some(MIN_POPULATION),
            ..Config::default()
        },
        &["x".to_owned(), "y".to_owned()],
    );
    let constants = Constants::new(2, MIN_POPULATION);
    let correction = (1.0 - (1.0 - constants.c_sigma).powi(2)).sqrt();
    let threshold = (1.4 + 2.0 / 3.0) * constants.chi_n;
    let boundary_norm = threshold * correction;
    let initial_path = boundary_norm / (1.0 - constants.c_sigma);
    let center = initial_path.to_bits();
    let mut found_boundary = false;

    for distance in 0..=4096_u64 {
        for bits in [
            center.saturating_sub(distance),
            center.saturating_add(distance),
        ] {
            let mut state = base.clone();
            state.p_sigma[0] = f64::from_bits(bits);
            state.admit(0.0, vec![0.5, 0.5]);
            state.admit(1.0, vec![0.5, 0.5]);
            if state.p_sigma[0] / correction == threshold {
                let decay_with_restoration = 1.0
                    + constants.c_1 * constants.c_c * (2.0 - constants.c_c)
                    - constants.c_1
                    - constants.c_mu;
                assert!((state.cov[0] - decay_with_restoration).abs() < 1e-12);
                found_boundary = true;
                break;
            }
        }
        if found_boundary {
            break;
        }
    }
    assert!(
        found_boundary,
        "could not construct an exact h-sigma boundary"
    );
}

// ---- every sampled configuration is legal --------------------------------

/// Every generated value satisfies `Distribution::contains` for every kind.
#[test]
fn every_generated_config_is_inside_its_declared_support() {
    let space = mixed_space();
    let v = view(Some(space.clone()));
    let cmaes = legacy();
    for n in 0..200_u64 {
        let assignment = round(
            &cmaes,
            &v,
            &space,
            n,
            31,
            f64::from(u32::try_from(n % 11).unwrap()),
        );
        assert_eq!(assignment.len(), space.len());
        for spec in &space {
            let value = assignment
                .get(spec.name())
                .unwrap_or_else(|| panic!("{} unassigned", spec.name()));
            assert!(
                spec.distribution().contains(value),
                "{} = {value:?} escaped {:?}",
                spec.name(),
                spec.distribution()
            );
        }
    }
    // Even at an extreme step size, where every offspring is clamped.
    let wild = legacy().with_initial_sigma(1e3);
    for n in 0..30_u64 {
        let assignment = round(&wild, &v, &space, n, 5, 1.0);
        for spec in &space {
            assert!(
                spec.distribution()
                    .contains(assignment.get(spec.name()).unwrap())
            );
        }
    }
}

// ---- the mixed-space decision -------------------------------------------

/// CMA-ES drives exactly the continuous dimensions and nothing else.
#[test]
fn only_the_continuous_dimensions_are_driven() {
    assert!(super::is_continuous(
        &Distribution::try_new_with_float(0.0, 1.0).unwrap()
    ));
    assert!(super::is_continuous(
        &Distribution::try_new_with_log_float(1e-3, 1.0).unwrap()
    ));
    assert!(!super::is_continuous(
        &Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap()
    ));
    assert!(!super::is_continuous(
        &Distribution::try_new_with_int(1, 16).unwrap()
    ));
    assert!(!super::is_continuous(
        &Distribution::try_new_with_log_int(16, 512).unwrap()
    ));
    assert!(!super::is_continuous(
        &Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap()
    ));
    assert!(!super::is_continuous(&Distribution::new_with_boolean()));
    // A degenerate `low == high` float is a fixed value, not a dimension.
    assert!(!super::is_continuous(
        &Distribution::try_new_with_float(1.5, 1.5).unwrap()
    ));

    let space = mixed_space();
    let v = view(Some(space.clone()));
    let cmaes = legacy();
    round(&cmaes, &v, &space, 0, 3, 1.0);
    assert_eq!(
        cmaes.driven().unwrap(),
        vec!["lr".to_owned(), "plain".to_owned()]
    );
    assert_eq!(
        cmaes.population_size().unwrap(),
        Some(super::default_population_size(2))
    );
    assert_eq!(cmaes.covariance().unwrap().unwrap().len(), 2);
}

/// The discrete parameters are the **independent** draw, keyed on
/// `(sampler seed, name)` — identical to what `sample_independent` produces, so
/// the two entry points cannot disagree.
#[test]
fn the_discrete_parameters_are_the_independent_draw() {
    let space = mixed_space();
    let v = view(Some(space.clone()));
    let cmaes = legacy();
    let m = meta(9, 77);
    let assignment = cmaes.sample_relative(&v, &m, &space).unwrap();
    for spec in &space {
        if super::is_continuous(spec.distribution()) {
            continue;
        }
        let independent = cmaes
            .sample_independent(&v, &m, spec.name(), spec.distribution())
            .unwrap();
        assert_eq!(
            assignment.get(spec.name()),
            Some(&independent),
            "{} must be the independent draw",
            spec.name()
        );
    }
}

/// A `Float` whose **span** overflows to `+∞` is not a continuous dimension,
/// and a study that declares one runs to completion instead of aborting.
///
/// `float(-1e308, 1e308)` validates and has finite bounds, but `high - low` is
/// `+∞`. The core transform now interpolates without forming that span and is
/// total, but CMA-ES conservatively excludes an axis whose finite scale it
/// cannot represent. Before the safe transform, driving it could feed a NaN
/// into the assignment when `draw_offspring` clamped to coordinate `0.0`.
#[test]
fn a_float_whose_span_overflows_is_not_driven_and_does_not_abort_a_study() {
    use crate::Random;
    use atune_core::clock::ManualClock;
    use atune_core::objective::{Outcome, TrialCtx};
    use atune_core::storage::{MemStorage, Storage};
    use atune_core::study::{Budget, Study, StudyConfig};
    use std::sync::Arc;

    let huge = || Distribution::try_new_with_float(-1e308, 1e308).unwrap();
    // The distribution is perfectly valid, and both of its bounds are finite.
    huge().validate().unwrap();
    let Distribution::Float { low, high, .. } = huge() else {
        panic!("float(..) must build a Float")
    };
    assert!(
        low.is_finite() && high.is_finite() && (high - low).is_infinite(),
        "finite bounds, infinite span — the case a bounds-only check misses"
    );
    // The public transform is total after boundary hardening, including the exact
    // coordinate `draw_offspring` clamps to.
    assert_eq!(huge().from_unit(0.5).unwrap(), ParamValue::F64(0.0));
    assert_eq!(huge().from_unit(0.0).unwrap(), ParamValue::F64(-1e308));
    assert!(
        !super::is_continuous(&huge()),
        "CMA-ES still requires a representable finite span"
    );
    // A log float can never trip the guard: both bounds are finite and
    // positive, so `high - low < high` is finite by construction.
    assert!(super::is_continuous(
        &Distribution::try_new_with_log_float(1e-300, 1e300).unwrap()
    ));

    // A space made only of such floats is the same clean refusal an
    // all-discrete space gets — not a NaN, and not a silent random search.
    let alone = SpaceSchema::try_new([ParamSpec::try_new("w", huge()).unwrap()]).unwrap();
    let err = legacy()
        .sample_relative(&view(Some(alone.clone())), &meta(0, 1), &alone)
        .unwrap_err();
    assert!(err.to_string().contains("no continuous dimension"), "{err}");

    // Alongside a usable dimension it is simply drawn independently, and every
    // value it produces is inside its declared support.
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("w", huge()).unwrap(),
        ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
    ])
    .unwrap();
    let v = view(Some(space.clone()));
    // A wild step size clamps almost every offspring onto a box bound, which is
    // what used to produce the coordinate `0.0`.
    let cmaes = legacy().with_initial_sigma(1e3);
    for n in 0..60_u64 {
        let assignment = round(
            &cmaes,
            &v,
            &space,
            n,
            9,
            f64::from(u32::try_from(n % 5).unwrap()),
        );
        for spec in &space {
            assert!(
                spec.distribution()
                    .contains(assignment.get(spec.name()).unwrap()),
                "{} escaped its support",
                spec.name()
            );
        }
    }
    assert_eq!(cmaes.driven().unwrap(), vec!["x".to_owned()]);

    // …and the reviewer's end-to-end repro: a real study over that space now
    // finishes its budget instead of failing with `sampled F64(NaN)`.
    for sampler in [
        Arc::new(legacy().with_initial_sigma(1e3)) as Arc<dyn Sampler>,
        Arc::new(Random::new()) as Arc<dyn Sampler>,
    ] {
        let study = Study::builder()
            .storage(Arc::new(MemStorage::new()) as Arc<dyn Storage>)
            .sampler(sampler)
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(64))
            .create(
                StudyConfig::new("overflowing-span")
                    .with_seed(4)
                    .with_space(space.clone()),
            )
            .unwrap();
        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> atune_core::Result<Outcome> {
                let w = ctx
                    .suggest("w", &Distribution::try_new_with_float(-1e308, 1e308)?)?
                    .as_f64()
                    .unwrap();
                let x = ctx
                    .suggest("x", &Distribution::try_new_with_float(0.0, 1.0)?)?
                    .as_f64()
                    .unwrap();
                Ok(w.mul_add(1e-308, x).into())
            })
            .unwrap();
        assert_eq!(study.view().unwrap().len(), 64);
    }
}

/// A space CMA-ES cannot handle is refused, loudly and by name.
#[test]
fn an_all_discrete_space_is_a_clean_error() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new(
            "opt",
            Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("epochs", Distribution::try_new_with_int(1, 16).unwrap()).unwrap(),
        ParamSpec::try_new("amp", Distribution::new_with_boolean()).unwrap(),
    ])
    .unwrap();
    let v = view(Some(space.clone()));
    let err = legacy()
        .sample_relative(&v, &meta(0, 1), &space)
        .unwrap_err();
    let text = err.to_string();
    assert!(text.contains("no continuous dimension"), "{text}");
    assert!(text.contains("Tpe"), "the message must name an alternative");
}

/// Beyond the dimension cap the sampler refuses rather than building an
/// unbounded state blob.
#[test]
fn too_many_dimensions_is_a_clean_error() {
    let specs: Vec<ParamSpec> = (0..=MAX_DIMENSION)
        .map(|i| {
            ParamSpec::try_new(
                format!("p{i}"),
                Distribution::try_new_with_float(0.0, 1.0).unwrap(),
            )
            .unwrap()
        })
        .collect();
    let space = SpaceSchema::try_new(specs).unwrap();
    let v = view(Some(space.clone()));
    let err = legacy()
        .sample_relative(&v, &meta(0, 1), &space)
        .unwrap_err();
    assert!(err.to_string().contains("continuous dimensions"), "{err}");

    // Exactly at the cap it works.
    let specs: Vec<ParamSpec> = (0..MAX_DIMENSION)
        .map(|i| {
            ParamSpec::try_new(
                format!("p{i}"),
                Distribution::try_new_with_float(0.0, 1.0).unwrap(),
            )
            .unwrap()
        })
        .collect();
    let space = SpaceSchema::try_new(specs).unwrap();
    let v = view(Some(space.clone()));
    let cmaes = legacy();
    assert_eq!(
        cmaes
            .sample_relative(&v, &meta(0, 1), &space)
            .unwrap()
            .len(),
        MAX_DIMENSION
    );
}

/// A define-by-run study (no declared space) is **not** an error: the relative
/// space is empty and every parameter goes through the independent fallback.
#[test]
fn a_define_by_run_study_falls_back_to_independent_draws() {
    let v = view(None);
    let cmaes = legacy();
    let space = cmaes.infer_relative_space(&v).unwrap();
    assert!(space.is_empty());
    assert!(
        cmaes
            .sample_relative(&v, &meta(0, 1), &space)
            .unwrap()
            .is_empty()
    );
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let value = cmaes
        .sample_independent(&v, &meta(0, 1), "x", &dist)
        .unwrap();
    assert!(dist.contains(&value));
    assert!(cmaes.driven().unwrap().is_empty(), "nothing was driven");
}

// ---- trap 1: non-finite floats never reach the state blob ----------------

/// An infinite or `NaN` objective is refused and the **decoded** state stays
/// finite and structurally sane.
///
/// This is the DEHB-review trap in its sharpest form: a non-finite `f64` serializes to
/// JSON `null`, so a single `±∞` reaching the covariance would come back from a
/// reopen as a decode failure or a silently different search. The assertion is
/// on the decoded state, not on the absence of a substring.
#[test]
fn a_non_finite_objective_is_refused_and_the_state_stays_finite() {
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let cmaes = legacy();

    for n in 0..60_u64 {
        let value = match n % 3 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            _ => f64::NEG_INFINITY,
        };
        round(&cmaes, &v, &space, n, 8, value);
    }
    // Nothing was ever admitted, so no generation closed.
    assert_eq!(cmaes.generation().unwrap(), 0);

    let blob = cmaes.state().unwrap().unwrap();
    // Round-trip through JSON text exactly as storage does, then decode.
    let text = serde_json::to_string(&blob).unwrap();
    assert!(
        !text.contains("null"),
        "a non-finite float would appear as JSON null: {text}"
    );
    let parsed: StateBlob = serde_json::from_str(&text).unwrap();
    let decoded: CmaesState = parsed.decode().unwrap();
    assert!(decoded.sigma.is_finite() && decoded.sigma > 0.0);
    assert!(linalg::all_finite(&decoded.mean));
    assert!(linalg::all_finite(&decoded.cov));
    assert!(linalg::all_finite(&decoded.basis));
    assert!(linalg::all_finite(&decoded.scales));
    assert!(linalg::all_finite(&decoded.p_sigma));
    assert!(linalg::all_finite(&decoded.p_c));
    assert!(decoded.population.is_empty(), "nothing scored");
    // And the restored sampler is usable: it validates and keeps sampling.
    let fresh = legacy();
    fresh.restore_state(&parsed).unwrap();
    let a = fresh.sample_relative(&v, &meta(60, 8), &space).unwrap();
    assert!(
        space
            .distribution("x")
            .unwrap()
            .contains(a.get("x").unwrap())
    );

    // A *mixture* of finite and non-finite results also stays finite: the finite
    // ones drive the search, the others are simply not admitted.
    let mixed = legacy();
    for n in 0..90_u64 {
        let value = if n % 4 == 0 {
            f64::INFINITY
        } else {
            f64::from(u32::try_from(n % 7).unwrap())
        };
        round(&mixed, &v, &space, n, 12, value);
    }
    assert!(
        mixed.generation().unwrap() > 0,
        "the finite results closed a generation"
    );
    let text = serde_json::to_string(&mixed.state().unwrap().unwrap()).unwrap();
    assert!(!text.contains("null"), "{text}");
    let decoded: CmaesState = serde_json::from_str::<StateBlob>(&text)
        .unwrap()
        .decode()
        .unwrap();
    assert!(linalg::all_finite(&decoded.cov) && linalg::all_finite(&decoded.p_c));
    assert!(decoded.sigma.is_finite() && decoded.sigma > 0.0);
}

/// The sanitizer is the structural half of the guard: hand it a poisoned state
/// and every persisted field comes back finite.
#[test]
fn the_sanitizer_scrubs_a_poisoned_state() {
    let mut state = CmaesState::default();
    state.ensure_initialised(
        &Config {
            sigma0: 0.2,
            lambda: None,
            ..Config::default()
        },
        &["x".to_owned(), "y".to_owned()],
    );
    state.sigma = f64::NAN;
    state.mean = vec![f64::INFINITY, 2.0];
    state.p_c = vec![f64::NAN, 0.0];
    state.p_sigma = vec![0.0, f64::NEG_INFINITY];
    state.cov = vec![f64::NAN, 0.0, 0.0, 1.0];
    state.scales = vec![0.0, f64::NAN];
    state.population = vec![Scored {
        loss: f64::NAN,
        x: vec![0.1, 0.2],
    }];
    state.sanitize();

    assert!(state.sigma.is_finite() && state.sigma > 0.0);
    assert!(linalg::all_finite(&state.mean));
    assert!(state.mean.iter().all(|m| (0.0..=1.0).contains(m)));
    assert!(linalg::all_finite(&state.p_c) && linalg::all_finite(&state.p_sigma));
    assert!(linalg::all_finite(&state.cov) && linalg::all_finite(&state.basis));
    assert!(linalg::all_finite(&state.scales) && state.scales.iter().all(|s| *s > 0.0));
    assert!(
        state.population.is_empty(),
        "a NaN loss cannot be a fitness"
    );
    assert!(state.resets >= 1, "the covariance reset is counted");
}

/// The decomposition sanitizer repairs its own cache even when covariance is
/// healthy, and rebuilds an invalid inverse square root from a valid basis.
#[test]
fn the_decomposition_sanitizer_repairs_bad_scales_and_inverse_root() {
    let mut state = CmaesState::default();
    state.ensure_initialised(
        &Config {
            sigma0: 0.2,
            lambda: None,
            ..Config::default()
        },
        &["x".to_owned(), "y".to_owned()],
    );
    state.scales[0] = 0.0;
    state.sanitize();
    assert_eq!(state.basis, linalg::identity(2));
    assert_eq!(state.scales, vec![1.0, 1.0]);
    assert_eq!(state.inv_sqrt, linalg::identity(2));

    state.basis.truncate(3);
    state.sanitize();
    assert_eq!(state.basis, linalg::identity(2));
    assert_eq!(state.scales, vec![1.0, 1.0]);

    state.basis[0] = f64::NAN;
    state.sanitize();
    assert_eq!(state.basis, linalg::identity(2));

    state.scales.truncate(1);
    state.sanitize();
    assert_eq!(state.scales, vec![1.0, 1.0]);

    state.scales[0] = f64::NAN;
    state.sanitize();
    assert_eq!(state.scales, vec![1.0, 1.0]);

    state.basis = vec![0.0, -1.0, 1.0, 0.0];
    state.scales = vec![2.0, 4.0];
    state.inv_sqrt.truncate(1);
    state.sanitize();
    assert_eq!(state.basis, vec![0.0, -1.0, 1.0, 0.0]);
    assert_eq!(state.scales, vec![2.0, 4.0]);
    assert_eq!(
        state.inv_sqrt,
        linalg::inv_sqrt(&state.basis, &state.scales, 2)
    );

    state.inv_sqrt[0] = f64::INFINITY;
    state.sanitize();
    assert_eq!(
        state.inv_sqrt,
        linalg::inv_sqrt(&state.basis, &state.scales, 2)
    );
}

// ---- trap 2: a restore validates its shape -------------------------------

/// A blob from another producer, another version, or another *space* is a clean
/// `Err` — never a panic, never a silent adoption.
#[test]
fn a_mismatched_restore_is_a_clean_error() {
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let cmaes = legacy();
    for n in 0..12_u64 {
        round(
            &cmaes,
            &v,
            &space,
            n,
            5,
            f64::from(u32::try_from(n).unwrap()),
        );
    }
    let blob = cmaes.state().unwrap().unwrap();

    // Wrong producer / wrong version.
    let foreign = StateBlob::new("dehb", 2, blob.data.clone());
    let err = legacy().restore_state(&foreign).unwrap_err();
    assert!(err.to_string().contains("cannot restore"), "{err}");
    let old = StateBlob::new(STATE_KIND, STATE_VERSION + 1, blob.data.clone());
    let _ = legacy().restore_state(&old).unwrap_err();

    // A different space: same dimension, different parameter names. The restore
    // itself cannot see the space, so the rejection lands at the first sample —
    // and it is an error, not an out-of-bounds panic.
    let renamed = SpaceSchema::try_new([
        ParamSpec::try_new("a", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
        ParamSpec::try_new("b", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
    ])
    .unwrap();
    let resumed = legacy();
    resumed.restore_state(&blob).unwrap();
    let err = resumed
        .sample_relative(&view(Some(renamed.clone())), &meta(12, 5), &renamed)
        .unwrap_err();
    assert!(err.to_string().contains("different search space"), "{err}");

    // A different *dimension* is caught the same way.
    let wider = SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
        ParamSpec::try_new("z", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
    ])
    .unwrap();
    let resumed = legacy();
    resumed.restore_state(&blob).unwrap();

    let _ = resumed
        .sample_relative(&view(Some(wider.clone())), &meta(12, 5), &wider)
        .unwrap_err();

    // A blob saved under a different population size is refused at restore, by
    // the sampler that was explicitly configured for another one.
    let configured = legacy().with_population_size(MIN_POPULATION);
    let err = configured.restore_state(&blob).unwrap_err();
    assert!(err.to_string().contains("population size"), "{err}");
}

/// A named way of corrupting one field of an otherwise valid state.
type Corruption = (&'static str, Box<dyn Fn(&mut CmaesState)>);

/// One way to break each field of an otherwise valid state, paired with the
/// substring the rejection must name.
fn corruptions() -> Vec<Corruption> {
    vec![
        ("dimension", Box::new(|s: &mut CmaesState| s.dim = 0)),
        (
            "dimension",
            Box::new(|s: &mut CmaesState| s.dim = MAX_DIMENSION + 1),
        ),
        (
            "driven parameter name",
            Box::new(|s: &mut CmaesState| {
                s.driven.pop();
            }),
        ),
        (
            "population size",
            Box::new(|s: &mut CmaesState| s.lambda = 0),
        ),
        // The `initialised` flag used to short-circuit **every** check below
        // it, so a blob that lied about it went completely unvalidated — and
        // `restore_state` then sized an O(dim^2) allocation and an O(dim^3)
        // loop from its unchecked `dim`.
        (
            "uninitialised state must be blank",
            Box::new(|s: &mut CmaesState| s.initialised = false),
        ),
        (
            "dimension",
            Box::new(|s: &mut CmaesState| {
                s.initialised = false;
                s.dim = 3_000_000_000;
            }),
        ),
        // A stamp from the future freezes the lazy eigendecomposition: the
        // saturating `generation - eigen_generation` stays below the interval,
        // so `B`, `D` and `C^(-1/2)` stop tracking `C`.
        (
            "cached eigendecomposition",
            Box::new(|s: &mut CmaesState| s.eigen_generation = u64::MAX),
        ),
        (
            "parent count",
            Box::new(|s: &mut CmaesState| s.mu = s.lambda),
        ),
        ("step size", Box::new(|s: &mut CmaesState| s.sigma = 0.0)),
        ("mean has", Box::new(|s: &mut CmaesState| s.mean.push(0.5))),
        (
            "covariance has",
            Box::new(|s: &mut CmaesState| s.cov.truncate(3)),
        ),
        (
            "basis has",
            Box::new(|s: &mut CmaesState| s.basis.push(0.0)),
        ),
        (
            "axis scale",
            Box::new(|s: &mut CmaesState| {
                if let Some(first) = s.scales.first_mut() {
                    *first = 0.0;
                }
            }),
        ),
        (
            "scored offspring",
            Box::new(|s: &mut CmaesState| {
                s.population = vec![
                    Scored {
                        loss: 1.0,
                        x: vec![0.5, 0.5],
                    };
                    s.lambda + 1
                ];
            }),
        ),
        (
            "in-flight offspring is malformed",
            Box::new(|s: &mut CmaesState| {
                s.pending.insert(
                    999,
                    super::state::Offspring {
                        generation: s.generation,
                        x: vec![0.5],
                    },
                );
            }),
        ),
    ]
}

/// A structurally corrupt blob is a clean `Err`, and every corruption is named.
#[test]
fn a_corrupt_blob_is_rejected_field_by_field() {
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let cmaes = legacy();
    for n in 0..12_u64 {
        round(
            &cmaes,
            &v,
            &space,
            n,
            5,
            f64::from(u32::try_from(n).unwrap()),
        );
    }
    let good: CmaesState = cmaes.state().unwrap().unwrap().decode().unwrap();

    for (needle, corrupt) in corruptions() {
        let mut broken = good.clone();
        corrupt(&mut broken);
        let blob = StateBlob::encode(STATE_KIND, STATE_VERSION, &broken).unwrap();
        let Err(err) = legacy().restore_state(&blob) else {
            panic!("corruption '{needle}' must be refused");
        };
        assert!(
            err.to_string().contains(needle),
            "expected '{needle}' in: {err}"
        );
    }

    // A blob whose floats are JSON `null` (what a persisted non-finite becomes)
    // fails to decode rather than restoring garbage.
    let mut data = serde_json::to_value(&good).unwrap();
    data["sigma"] = serde_json::Value::Null;
    let blob = StateBlob::new(STATE_KIND, STATE_VERSION, data);
    let _ = legacy().restore_state(&blob).unwrap_err();
}

/// An uninitialised blob must be blank in every field, the covariance reset
/// counter included: the first sample's `initialise` rebuilds the distribution
/// but keeps `resets`, so a "blank" blob with a forged count would surface it
/// through `covariance_resets` as recoveries that never happened.
#[test]
fn a_blank_blob_with_a_forged_reset_count_is_refused() {
    let blank = CmaesState::default();
    let blob = StateBlob::encode(STATE_KIND, STATE_VERSION, &blank).unwrap();
    let fresh = legacy();
    fresh.restore_state(&blob).unwrap();
    assert_eq!(fresh.covariance_resets().unwrap(), 0);

    let forged = CmaesState {
        resets: 7,
        ..CmaesState::default()
    };
    let blob = StateBlob::encode(STATE_KIND, STATE_VERSION, &forged).unwrap();
    let err = legacy().restore_state(&blob).unwrap_err();
    assert!(
        err.to_string()
            .contains("uninitialised state must be blank"),
        "{err}"
    );
}

// ---- the state round-trip ------------------------------------------------

/// A restored sampler draws the identical next offspring, bit for bit.
#[test]
fn a_restored_sampler_draws_the_identical_next_offspring() {
    let space = mixed_space();
    let v = view(Some(space.clone()));

    let original = legacy();
    for n in 0..40_u64 {
        round(
            &original,
            &v,
            &space,
            n,
            4242,
            f64::from(u32::try_from(n % 7).unwrap()).mul_add(0.517_3, -1.25),
        );
    }
    assert!(
        original.generation().unwrap() > 0,
        "the state must be non-trivial"
    );

    let blob = original.state().unwrap().unwrap();
    let text = serde_json::to_string(&blob).unwrap();
    let parsed: StateBlob = serde_json::from_str(&text).unwrap();
    let resumed = legacy();
    resumed.restore_state(&parsed).unwrap();

    let a = original
        .sample_relative(&v, &meta(40, 4242), &space)
        .unwrap();
    let b = resumed
        .sample_relative(&v, &meta(40, 4242), &space)
        .unwrap();
    assert_eq!(a, b, "a restored CMA-ES must continue identically");

    // The whole live state agrees, including the derived `C^(-1/2)`.
    let left = original.state.lock().unwrap().clone();
    let right = resumed.state.lock().unwrap().clone();
    assert_eq!(left, right);
    assert_eq!(left.inv_sqrt, right.inv_sqrt, "C^(-1/2) is rebuilt exactly");

    // decode -> encode is a fixed point: what storage writes is what it reads.
    let decoded: CmaesState = parsed.decode().unwrap();
    let re_encoded = StateBlob::encode(STATE_KIND, STATE_VERSION, &decoded).unwrap();
    assert_eq!(re_encoded, blob);
}

// ---- interaction with the study loop's suggest-priority chain -------------

/// A template trial's fitness never lands on an offspring nobody evaluated.
///
/// This is DEHB's poisoned-population bug, checked for CMA-ES: the study loop
/// samples **every** trial, and only afterwards overrides the drawn value for a
/// template-fixed parameter. Here the record simply disagrees with the drawn
/// offspring, and the offspring must be dropped rather than scored.
#[test]
fn a_trial_that_evaluated_other_parameters_is_not_scored() {
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let cmaes = legacy();

    for n in 0..6_u64 {
        // Sample normally, then report a record carrying *different* values —
        // exactly what an enqueued/forked template does.
        let _drawn = cmaes.sample_relative(&v, &meta(n, 17), &space).unwrap();
        let mut tampered = Assignment::new();
        tampered.insert("x", ParamValue::F64(1.25));
        tampered.insert("y", ParamValue::F64(-2.5));
        cmaes.after_trial(&v, &finished(n, tampered, 0.5)).unwrap();
    }
    assert_eq!(cmaes.generation().unwrap(), 0, "no offspring may be scored");
    let state = cmaes.state.lock().unwrap();
    assert_eq!(state.population, [] as [Scored; 0]);
    assert!(state.pending.is_empty(), "every job is still released");
}

/// A trial that ends without a usable value still releases its offspring, so
/// the pending map — and therefore the state blob — cannot grow without bound.
#[test]
fn an_unusable_trial_still_releases_its_offspring() {
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let cmaes = legacy();
    for n in 0..50_u64 {
        let a = cmaes.sample_relative(&v, &meta(n, 21), &space).unwrap();
        let mut trial = finished(n, a, 0.0);
        trial.state = TrialState::Failed;
        trial.values = None;
        cmaes.after_trial(&v, &trial).unwrap();
    }
    let state = cmaes.state.lock().unwrap();
    assert!(state.pending.is_empty(), "{} leaked", state.pending.len());
    assert_eq!(state.population, [] as [Scored; 0]);
}

/// At the in-flight cap the sampler refuses the draw rather than forgetting an
/// older one: an evicted offspring is a trial whose result could never rejoin
/// its generation, and the search would keep answering while learning less.
#[test]
fn the_in_flight_cap_is_typed_backpressure_rather_than_eviction() {
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let cmaes = legacy();
    // Fill the map directly: sampling 4096 offspring here would only be a
    // slower way to reach the same state.
    {
        let mut state = cmaes.state.lock().unwrap();
        state.ensure_initialised(&cmaes.config, &["x".to_owned(), "y".to_owned()]);
        for n in 0..u64::try_from(super::MAX_PENDING).unwrap() {
            let offspring = state.draw_offspring(&mut seed::rng_from_seed(n));
            state.record_pending(n, offspring).unwrap();
        }
    }

    let refused = cmaes
        .sample_relative(
            &v,
            &meta(u64::try_from(super::MAX_PENDING).unwrap(), 21),
            &space,
        )
        .unwrap_err();
    assert!(
        matches!(refused, atune_core::Error::Backpressure(_)),
        "the cap must be typed, not silent: {refused:?}"
    );

    let state = cmaes.state.lock().unwrap();
    assert_eq!(state.pending.len(), super::MAX_PENDING);
    assert!(
        state.pending.contains_key(&0),
        "the oldest offspring must survive the refusal"
    );
}

/// A multi-objective study contributes nothing (CMA-ES has no single loss) and
/// still leaks nothing.
#[test]
fn a_multi_objective_study_is_ignored_without_leaking() {
    let space = bowl_space();
    let v = StudyView::new(
        StudyId::new(1),
        vec![Direction::Minimize, Direction::Maximize],
        Some(space.clone()),
    );
    let cmaes = legacy();
    for n in 0..20_u64 {
        let a = cmaes.sample_relative(&v, &meta(n, 4), &space).unwrap();
        let mut trial = finished(n, a, 0.0);
        trial.values = Some(vec![1.0, 2.0]);
        cmaes.after_trial(&v, &trial).unwrap();
    }
    let state = cmaes.state.lock().unwrap();
    assert!(state.pending.is_empty() && state.population.is_empty());
}

/// A maximizing study ranks the *largest* value best.
#[test]
fn the_direction_flips_the_ranking() {
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 1.0).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let maximize = StudyView::new(
        StudyId::new(1),
        vec![Direction::Maximize],
        Some(space.clone()),
    );
    let minimize = view(Some(space.clone()));

    // Two samplers, identical draws, opposite directions and mirrored values:
    // the resulting means must agree.
    let up = legacy();
    let down = legacy();
    for n in 0..4_u64 {
        let a = up.sample_relative(&maximize, &meta(n, 61), &space).unwrap();
        let b = down
            .sample_relative(&minimize, &meta(n, 61), &space)
            .unwrap();
        assert_eq!(a, b, "the draw itself does not depend on direction");
        let value = f64::from(u32::try_from(n).unwrap());
        up.after_trial(&maximize, &finished(n, a, -value)).unwrap();
        down.after_trial(&minimize, &finished(n, b, value)).unwrap();
    }
    assert_eq!(up.mean().unwrap(), down.mean().unwrap());
    assert_eq!(up.sigma().unwrap(), down.sigma().unwrap());
}

// ---- degenerate cases ----------------------------------------------------

/// `d = 1` and `λ = 2` — the smallest search there is — runs cleanly.
#[test]
fn the_smallest_search_is_clean() {
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 1.0).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let v = view(Some(space.clone()));
    let cmaes = legacy().with_population_size(MIN_POPULATION);
    for n in 0..40_u64 {
        let drawn = cmaes.sample_relative(&v, &meta(n, 13), &space).unwrap();
        let x = f(&drawn, "x");
        assert!(
            space
                .distribution("x")
                .unwrap()
                .contains(drawn.get("x").unwrap())
        );
        cmaes
            .after_trial(&v, &finished(n, drawn, (x - 0.3) * (x - 0.3)))
            .unwrap();
    }
    assert_eq!(cmaes.population_size().unwrap(), Some(2));
    assert_eq!(
        cmaes.generation().unwrap(),
        20,
        "two offspring per generation"
    );
    let state = cmaes.state.lock().unwrap();
    assert!(linalg::all_finite(&state.cov) && linalg::all_finite(&state.mean));
    assert!(state.sigma.is_finite() && state.sigma > 0.0);
}

/// All-equal fitnesses are a flat landscape: no ranking information, but the
/// state must stay finite and the ordering deterministic.
#[test]
fn an_all_equal_generation_is_clean_and_deterministic() {
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let run = || {
        let cmaes = legacy();
        for n in 0..60_u64 {
            round(&cmaes, &v, &space, n, 99, 7.0);
        }
        (
            cmaes.mean().unwrap().unwrap(),
            cmaes.sigma().unwrap().unwrap(),
            cmaes.covariance().unwrap().unwrap(),
            cmaes.generation().unwrap(),
        )
    };
    let first = run();
    let second = run();
    assert_eq!(first, second, "a flat landscape must still be reproducible");
    assert!(first.1.is_finite() && first.1 > 0.0);
    assert!(first.2.iter().flatten().all(|v| v.is_finite()));
    assert!(first.0.iter().all(|m| (0.0..=1.0).contains(m)));
}

/// A covariance that has collapsed entirely triggers the documented reset —
/// counted, finite afterwards, and not a panic.
#[test]
fn a_collapsed_covariance_resets_cleanly() {
    let mut state = CmaesState::default();
    state.ensure_initialised(
        &Config {
            sigma0: 0.2,
            lambda: None,
            ..Config::default()
        },
        &["x".to_owned(), "y".to_owned()],
    );
    state.cov = vec![0.0; 4];
    state.refresh_decomposition();
    assert_eq!(state.resets, 1, "the reset is counted");
    assert_eq!(state.cov, linalg::identity(2));
    assert_eq!(state.scales, vec![1.0, 1.0]);
    assert!(linalg::all_finite(&state.inv_sqrt));
    assert_eq!(state.p_c, vec![0.0, 0.0]);

    // A merely ill-conditioned one is repaired, not reset.
    state.cov = vec![1.0, 1.0, 1.0, 1.0];
    state.refresh_decomposition();
    assert_eq!(state.resets, 1, "flooring is not a reset");
    assert!(state.scales.iter().all(|s| *s > 0.0));
    assert!(linalg::all_finite(&state.cov));
}

/// Single-worker CMA-ES with a fixed seed is reproducible, and it is genuinely
/// evolving (a constant sampler would make every other test vacuous).
#[test]
fn a_single_worker_run_is_reproducible_and_non_constant() {
    let space = mixed_space();
    let v = view(Some(space.clone()));
    let trace = || {
        let cmaes = legacy();
        (0..48_u64)
            .map(|n| {
                let drawn = cmaes.sample_relative(&v, &meta(n, 2026), &space).unwrap();
                let (lr, plain) = (f(&drawn, "lr"), f(&drawn, "plain"));
                let value = lr.mul_add(1e3, plain * plain);
                cmaes.after_trial(&v, &finished(n, drawn, value)).unwrap();
                (lr, plain)
            })
            .collect::<Vec<_>>()
    };
    let first = trace();
    assert_eq!(first, trace(), "a fixed seed must reproduce the run");
    assert!(
        first.iter().any(|p| *p != first[0]),
        "CMA-ES must not collapse to one configuration"
    );
}

// ---- a sanity guard on quality (the full oracle is in atune_bench) --------

/// CMA-ES beats uniform random search on a smooth 5-D bowl, at matched budget,
/// on **every** seed of a sweep — and by a wide margin.
///
/// This is a sanity guard, not the benchmark oracle (the scheduled kurobako
/// suite is its own artifact): its job is to catch an implementation that runs, stays finite,
/// persists correctly and optimizes nothing.
///
/// # The thresholds, and the sweep they come from
///
/// Measured over **4096 seeds** of this exact fixture (200 trials, seeds
/// `0..4096`), reported as the *worst value any prefix* `0..n`, `n ≥ 16`, would
/// show — because widening this test's seed set is exactly what taking a longer
/// prefix means:
///
/// | Quantity | seeds `0..16` (the gate) | `0..64` | `0..4096` | worst prefix |
/// |---|---|---|---|---|
/// | CMA-ES beats random outright | 16/16 | 64/64 | **4096/4096** | `1.0000` |
/// | …by ≥10× | 16/16 | 64/64 | 4090/4096 (`0.9985`) | `0.9931` (at `n = 145`) |
/// | …by ≥3× | 16/16 | 64/64 | **4096/4096** | `1.0000` |
/// | worst-seed ratio | 73.7× | 41.7× | 4.81× (seed 1518) | 4.81× |
/// | median ratio | 517× | 279× | 321× | 271× (at `n = 74`) |
///
/// So the gates below are an outright per-seed win (universal on 4096 seeds), a
/// ≥10× **rate** of 90 % (worst measured prefix 99.3 %, worst 16-seed window
/// 93.75 %), a worst-seed floor of 3× (measured minimum 4.81×, and 4096/4096
/// clear 3×) and a **median** floor of 100× (measured minimum 271×).
///
/// The previous version of this test asserted a hard per-seed `worst_ratio >
/// 10.0` and a docstring claiming a 64-seed sweep made that unflippable. It did
/// not: seed 144 gives 9.54× and seed 1518 gives 4.81×, so widening the seed set
/// *did* turn the gate red. That is the third time this shape of defect has been
/// caught here (PBT, DEHB, now CMA-ES) — a margin has to be
/// stated as the property the measured distribution actually has.
#[test]
fn cmaes_beats_random_on_a_smooth_bowl() {
    use crate::Random;
    use atune_core::clock::ManualClock;
    use atune_core::objective::{Outcome, TrialCtx};
    use atune_core::storage::{MemStorage, Storage};
    use atune_core::study::{Budget, Study, StudyConfig};
    use std::sync::Arc;

    /// A 5-D bowl centred at 1.0 in every coordinate.
    fn bowl_5d() -> SpaceSchema {
        SpaceSchema::try_new((0..5).map(|i| {
            ParamSpec::try_new(
                format!("x{i}"),
                Distribution::try_new_with_float(-5.0, 5.0).unwrap(),
            )
            .unwrap()
        }))
        .unwrap()
    }

    fn best_of(sampler: Arc<dyn Sampler>, seed: u64) -> f64 {
        let study = Study::builder()
            .storage(Arc::new(MemStorage::new()) as Arc<dyn Storage>)
            .sampler(sampler)
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(200))
            .create(
                StudyConfig::new("quality")
                    .with_seed(seed)
                    .with_space(bowl_5d()),
            )
            .unwrap();
        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> atune_core::Result<Outcome> {
                let mut acc = 0.0;
                for i in 0..5 {
                    let v = ctx
                        .suggest(
                            &format!("x{i}"),
                            &Distribution::try_new_with_float(-5.0, 5.0)?,
                        )?
                        .as_f64()
                        .unwrap();
                    acc += (v - 1.0) * (v - 1.0);
                }
                Ok(acc.into())
            })
            .unwrap();
        study
            .best_trial()
            .unwrap()
            .unwrap()
            .single_objective_value()
            .unwrap()
    }

    const SEEDS: u64 = 16;

    let mut ratios = Vec::new();
    for seed in 0..SEEDS {
        let cmaes = best_of(Arc::new(legacy()), seed);
        let random = best_of(Arc::new(Random::new()), seed);
        assert!(cmaes.is_finite() && cmaes > 0.0, "seed {seed}: {cmaes}");
        // Measured 4096/4096 — the one claim on this fixture that really is
        // universal, and therefore the one asserted per seed.
        assert!(
            cmaes < random,
            "seed {seed}: CMA-ES {cmaes} did not beat Random {random}"
        );
        ratios.push(random / cmaes);
    }

    let order_of_magnitude = ratios.iter().filter(|r| **r >= 10.0).count();
    let rate = as_f64(order_of_magnitude) / as_f64(ratios.len());
    assert!(
        rate >= 0.90,
        "CMA-ES beat random by an order of magnitude on only {order_of_magnitude}/{} seeds \
         ({rate:.3}); the worst measured prefix of a 4096-seed sweep was 0.993 and the worst \
         16-seed window 0.938",
        ratios.len()
    );

    let worst = ratios.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        worst > 3.0,
        "the worst-seed margin collapsed to {worst}x; every one of 4096 measured seeds \
         cleared 3x and the smallest ratio anywhere in that sweep was 4.81x"
    );

    ratios.sort_by(f64::total_cmp);
    let median = f64::midpoint(ratios[ratios.len() / 2 - 1], ratios[ratios.len() / 2]);
    assert!(
        median > 100.0,
        "the median margin collapsed to {median}x; the smallest median any prefix of the \
         4096-seed sweep showed was 271x"
    );
}

/// A poisoned state is reported by every public getter and trial callback.
#[test]
fn poisoned_state_is_reported_by_getters_and_after_trial() {
    use atune_core::error::Error;

    let cmaes = legacy();
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let _state = cmaes.state.lock().unwrap();
                panic!("poison CMA-ES state for regression test");
            })
            .join()
            .unwrap_err();
    });

    assert!(matches!(cmaes.generation(), Err(Error::Sampler(_))));
    assert!(matches!(cmaes.sigma(), Err(Error::Sampler(_))));
    assert!(matches!(cmaes.mean(), Err(Error::Sampler(_))));
    assert!(matches!(cmaes.covariance(), Err(Error::Sampler(_))));
    assert!(matches!(cmaes.population_size(), Err(Error::Sampler(_))));
    assert!(matches!(cmaes.driven(), Err(Error::Sampler(_))));
    assert!(matches!(cmaes.covariance_resets(), Err(Error::Sampler(_))));
    assert!(matches!(
        cmaes.after_trial(&view(None), &finished(0, Assignment::new(), 0.0)),
        Err(Error::Sampler(message)) if message.contains("poisoned")
    ));
}
