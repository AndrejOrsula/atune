//! The GP-EI oracle: prove [`GpEi`](atune::sampler::GpEi) is a correct
//! model-based optimizer, and prove the numerically-hard pieces it rests on —
//! the in-house [`erfcx`](atune::gp::erfcx), the stable
//! [`logEI`](atune::gp::log_h), and the [Cholesky](atune::gp::Gp) posterior —
//! against exact references (`docs/project/contributing.md#numerical-validation`).
//!
//! # The two kinds of claim
//!
//! - **Exact goldens.** `erfcx`, `log_h` and the GP posterior are pinned
//!   to 50-/60-digit `mpmath` references (equivalently `scipy.special`), computed
//!   *independently* of the production code. These are hard equalities to a
//!   tolerance; injecting the classic errors reddens them. (The full error-injection
//!   suites live in the module's own unit tests; this file re-asserts the headline
//!   values so the oracle is self-contained.)
//! - **Quality is a distribution, not a seed.** "GP-EI beats random" is a
//!   **win-rate** over a seed sweep, asserted with real headroom below the measured
//!   value, and the mean margin is printed, not asserted per-seed.
//!
//! # Which configuration the quality claims measure
//!
//! The win-rates and means below were measured on GP-EI's earlier default
//! search (a QMC warmup, a seeded random candidate set, coordinate refinement),
//! which is what the candidate-count and warmup knobs drive, so those arms set
//! `with_optuna_search(false)` explicitly. The default Optuna search is pinned
//! by the sampler's own tests.
//!
//! # Feature isolation
//!
//! GP-EI pulls `faer`, and it lives in the `atune` **facade**, never in
//! `atune_core`. That `atune_core` gains no `faer` edge in any feature
//! combination is a gate command, not a unit test:
//! `cargo tree -p atune_core --all-features | grep -c faer` is `0`, and the wasm
//! and `--no-default-features` gates stay green.

#![expect(
    clippy::excessive_precision,
    reason = "an integration test pins full-precision reference constants"
)]
#![allow(
    clippy::float_cmp,
    reason = "an integration test compares exact constants"
)]

use atune::gp::{Gp, HyperFit};
use atune::sampler::{GpEi, Random};
use atune::study::Direction;
use atune_bench::Problem;

/// The seeds every quality claim is checked over — a wide sweep, so the win-rate
/// is a real distribution and the asserted threshold sits with headroom below the
/// measured value (see [`gp_ei_beats_random_on_an_off_grid_bowl`] and
/// [`gp_fit_beats_pure_qmc_on_the_off_grid_bowl`]).
const SEEDS: std::ops::Range<u64> = 0..64;

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol + tol * want.abs(),
        "{what}: got {got:.18e}, want {want:.18e}, |diff| {:.3e}",
        (got - want).abs()
    );
}

/// THE erfcx GOLDEN: the scaled complementary error function against a
/// 50-dps `mpmath` reference, spanning the direct branch (x ≤ 20) and the
/// asymptotic-series branch (x ≥ 30).
#[test]
fn erfcx_golden() {
    let cases: &[(f64, f64)] = &[
        (0.0, 1.0),
        (1.0, 0.427_583_576_155_807_00),
        (5.0, 0.110_704_637_733_068_63),
        (20.0, 0.028_174_348_741_051_319),
        (30.0, 0.018_795_888_861_416_751),
        (100.0, 0.005_641_613_782_989_433),
    ];
    for &(x, want) in cases {
        close(
            atune::gp::erfcx(x),
            want,
            1e-10,
            &format!("atune::gp::erfcx({x})"),
        );
    }
    // Finite where the naive exp(x²)·erfc(x) overflows.
    assert!((30.0_f64 * 30.0).exp().is_infinite() && atune::gp::erfcx(30.0).is_finite());
}

/// THE logEI GOLDEN: `atune::gp::log_h(u)` across all three branches against a
/// 60-dps `mpmath` reference, and the mandate demonstrated — naive `EI`
/// underflows to exactly 0 at `u ≈ -1000` while logEI stays finite.
#[test]
fn logei_golden_and_the_underflow_mandate() {
    // Safe / middle(erfcx) / deep-tail branches.
    let cases: &[(f64, f64)] = &[
        (1.0, 0.080_026_218_849_306_94),    // safe
        (-1.0, -2.485_121_025_712_641_3),   // middle (u = -1)
        (-5.0, -16.744_301_162_660_990),    // middle (erfcx)
        (-1000.0, -500_014.734_452_091_16), // deep tail, still finite
    ];
    for &(u, want) in cases {
        close(
            atune::gp::log_h(u),
            want,
            1e-9,
            &format!("atune::gp::log_h({u})"),
        );
    }

    // The mandate: at u ≈ -1000 the naive EI kernel φ(u)+u·Φ(u) underflows to
    // exactly 0 in f64, so ln(EI) = -∞, while log_ei is finite.
    let u = -1000.0_f64;
    let phi = (-0.5 * u * u - 0.918_938_533_204_672_7).exp();
    let cdf = 0.5 * libm_erfc(-u / std::f64::consts::SQRT_2);
    assert_eq!(phi + u * cdf, 0.0, "naive EI kernel must underflow to 0");
    let lei = atune::gp::log_ei(1000.0, 1.0, 0.0, Direction::Minimize); // u = (0-1000)/1
    assert!(lei.is_finite());
    close(
        lei,
        -500_014.734_452_091_16,
        1e-9,
        "atune::gp::log_ei(-1000)",
    );
}

/// `erfc` via the same FDLIBM routine the crate uses, for the underflow demo.
fn libm_erfc(x: f64) -> f64 {
    // libm is a transitive dependency of the `importance`/`gp` features; reach
    // it through the standard identity erfc(x) = 1 - erf(x) is *not* accurate in
    // the tail, so use the crate's own erfcx to reconstruct erfc(x) = atune::gp::erfcx(x)·e^{-x²}.
    atune::gp::erfcx(x) * (-x * x).exp()
}

/// THE GP POSTERIOR GOLDEN: a hand-computable 2-point case with fixed
/// hyperparameters (bypassing the median heuristic), posterior `μ`/`σ²` against
/// a 50-dps `mpmath` evaluation of `μ = k*ᵀK⁻¹y`, `σ² = k(x*,x*) − k*ᵀK⁻¹k*`.
/// The asymmetric test points are what pin the Cholesky sign.
#[test]
fn gp_posterior_golden() {
    let gp =
        Gp::try_new_with_hyperparameters(&[vec![0.0], vec![1.0]], &[-1.0, 1.0], 1.0, 1.0, 1e-6)
            .unwrap();
    let cases: &[(f64, f64, f64)] = &[
        (0.25, -0.578_378_436_884_229_25, 0.052_318_013_737_718_58),
        (0.5, 0.0, 0.098_869_284_749_035_94),
        (0.7, 0.470_629_028_754_453_59, 0.067_116_464_574_308_48),
    ];
    for &(x, mean, variance) in cases {
        let (got_mean, got_var) = gp.posterior(&[x]);
        close(got_mean, mean, 1e-9, &format!("μ({x})"));
        close(got_var, variance, 1e-9, &format!("σ²({x})"));
    }
}

/// THE HEADLINE: GP-EI beats uniform random on a smooth bowl whose
/// optimum is **off the Sobol grid**, on a strong majority of seeds and by a
/// large aggregate margin. The win-rate is asserted with headroom; the margin
/// is printed, not asserted per-seed.
///
/// The problem is [`shifted_sphere`](Problem::new_with_shifted_sphere), **not** the
/// centered [`sphere`](Problem::new_with_sphere), and that choice is the whole point. The
/// centered sphere's optimum `x = 0` sits *exactly* on Sobol warmup node #1
/// (unit `(0.5, 0.5) → (0, 0)`, value `0`), so `best = 0` is recorded during the
/// warmup phase for **every** seed, before the GP is ever fit — and a
/// beats-random assertion then passes even if the acquisition were a constant or
/// returned the incumbent, validating nothing. (`problem.rs::shifted_sphere`
/// documents exactly this "lucky exact hit" trap.) The shifted optimum lands at
/// unit `(0.6205, 0.2710)`, which no low-index Sobol point hits — the best of
/// the first eight warmup points only reaches `≈ 1.80` — so closing the gap to
/// `0` is the logEI acquisition's work, not the warmup draw's. That the *fit* is
/// what does it is proved airtight by the companion differential test
/// [`gp_fit_beats_pure_qmc_on_the_off_grid_bowl`].
///
/// Measured over `0..64` at 40 trials: GP-EI wins **64/64** vs Random, mean best
/// `0.0006` vs Random's `0.735` (~1170×). The `≥ 0.90` rate sits well below the
/// observed `1.000`.
///
/// This is a claim about the *heuristic* GP-EI, so it pins
/// [`HyperFit::MedianHeuristic`](atune::gp::HyperFit) explicitly — both to keep
/// the measured numbers above exactly reproducible and because the marginal-
/// likelihood path (the default) is exercised, and asserted to *beat* this
/// heuristic, by [`gp_mle_beats_median_heuristic_on_the_anisotropic_bowl`].
#[test]
fn gp_ei_beats_random_on_an_off_grid_bowl() {
    const BUDGET: usize = 40;
    let problem = Problem::new_with_shifted_sphere(2);

    let mut wins = 0_u32;
    let mut gp_sum = 0.0;
    let mut rand_sum = 0.0;
    let mut gp_reached = 0_u32;
    for seed in SEEDS {
        let gp = atune_bench::optimize(
            &GpEi::new()
                .with_optuna_search(false)
                .with_candidates(256)
                .with_hyperparameter_fit(HyperFit::MedianHeuristic),
            &problem,
            seed,
            BUDGET,
        )
        .unwrap()
        .final_best();
        let rnd = atune_bench::optimize(&Random::new(), &problem, seed, BUDGET)
            .unwrap()
            .final_best();
        if gp < rnd {
            wins += 1;
        }
        // The shifted-sphere optimum is 0; "near the optimum" is a small
        // absolute floor a 40-trial GP comfortably reaches on this 2-D bowl —
        // and, crucially, a floor no Sobol warmup point lands on.
        if gp < 0.1 {
            gp_reached += 1;
        }
        gp_sum += gp;
        rand_sum += rnd;
    }

    let total = u32::try_from(SEEDS.count()).unwrap_or(u32::MAX);
    let rate = f64::from(wins) / f64::from(total);
    let gp_mean = gp_sum / f64::from(total);
    let rand_mean = rand_sum / f64::from(total);
    println!(
        "GP-EI vs Random on shifted_sphere(2), {BUDGET} trials, {total} seeds: \
         win-rate {wins}/{total} = {rate:.3}; \
         means GP {gp_mean:.5} vs Random {rand_mean:.5} ({:.1}x); \
         GP reached <0.1 on {gp_reached}/{total}",
        rand_mean / gp_mean.max(1e-12)
    );

    // Measured win-rate on this off-grid fixture is 1.000 over 0..64; assert a
    // rate with real headroom below it.
    assert!(
        rate >= 0.90,
        "GP-EI should beat Random on an off-grid bowl on nearly every seed, got {rate:.3}"
    );
    // It reaches near the off-grid optimum on essentially every seed (the model,
    // not the warmup, gets there).
    assert!(
        gp_reached >= total - 3,
        "GP-EI should reach near the off-grid optimum, got {gp_reached}/{total}"
    );
    // The aggregate is decisively better.
    assert!(
        gp_mean * 5.0 < rand_mean,
        "GP-EI's mean best {gp_mean} should be well below Random's {rand_mean}"
    );
}

/// THE DIFFERENTIAL: the GP **fit** — not the warmup draws — is what
/// wins. This is the test that makes the beats-random headline non-vacuous.
///
/// On the same off-grid problem and budget, (a) GP-EI with its normal warmup
/// floor is compared against (b) GP-EI whose warmup floor is set *above* the
/// budget, so it never fits a GP and draws the space-filling [`Qmc`] sequence
/// for the entire run. The two share an identical warmup prefix; the only
/// difference is that after the floor (a) hands control to the logEI acquisition
/// while (b) keeps drawing Sobol. If the acquisition did nothing the two would
/// tie — so a materially better best for (a) is direct evidence that the GP fit
/// plus the logEI acquisition, not the quasi-random draws, is responsible for
/// the win. A tie here would be a real defect (an inert acquisition), not a soft
/// failure.
///
/// The pure-Qmc arm is asserted bit-identical to a standalone [`Qmc`] run, which
/// also pins that `with_warmup(BUDGET + 1)` genuinely disables the fit.
///
/// Measured over `0..64` at 40 trials: GP-fit mean best `0.0006` vs pure-Qmc
/// `1.567` (~2500×), GP-fit wins **64/64**.
#[test]
fn gp_fit_beats_pure_qmc_on_the_off_grid_bowl() {
    use atune::sampler::Qmc;
    const BUDGET: usize = 40;
    let problem = Problem::new_with_shifted_sphere(2);

    let mut wins = 0_u32;
    let mut fit_sum = 0.0;
    let mut qmc_sum = 0.0;
    for seed in SEEDS {
        let fit = atune_bench::optimize(
            &GpEi::new()
                .with_optuna_search(false)
                .with_candidates(256)
                .with_hyperparameter_fit(HyperFit::MedianHeuristic),
            &problem,
            seed,
            BUDGET,
        )
        .unwrap()
        .final_best();
        // A warmup floor above the budget ⇒ the GP is never fit; the whole run
        // is the space-filling Qmc draw.
        let pure_qmc = atune_bench::optimize(
            &GpEi::new()
                .with_optuna_search(false)
                .with_candidates(256)
                .with_hyperparameter_fit(HyperFit::MedianHeuristic)
                .with_warmup(BUDGET + 1),
            &problem,
            seed,
            BUDGET,
        )
        .unwrap()
        .final_best();
        // That arm must be exactly the standalone Qmc sequence — proof the fit
        // really is disabled, so any GP-fit advantage is the acquisition's doing.
        let qmc =
            atune_bench::optimize(&Qmc::new().with_schema_order(false), &problem, seed, BUDGET)
                .unwrap()
                .final_best();
        assert_eq!(
            pure_qmc, qmc,
            "warmup above budget must reduce GP-EI to the Qmc draw (seed {seed})"
        );
        if fit < pure_qmc {
            wins += 1;
        }
        fit_sum += fit;
        qmc_sum += pure_qmc;
    }

    let total = u32::try_from(SEEDS.count()).unwrap_or(u32::MAX);
    let rate = f64::from(wins) / f64::from(total);
    let fit_mean = fit_sum / f64::from(total);
    let qmc_mean = qmc_sum / f64::from(total);
    println!(
        "GP-fit vs pure-Qmc on shifted_sphere(2), {BUDGET} trials, {total} seeds: \
         fit-win-rate {wins}/{total} = {rate:.3}; \
         means fit {fit_mean:.5} vs pure-Qmc {qmc_mean:.5} ({:.1}x)",
        qmc_mean / fit_mean.max(1e-12)
    );

    // The fit must beat pure-Qmc on nearly every seed and by a wide aggregate
    // margin; a tie would mean the acquisition is inert.
    assert!(
        rate >= 0.90,
        "the GP fit should beat pure-Qmc on nearly every seed, got {rate:.3}"
    );
    assert!(
        fit_mean * 5.0 < qmc_mean,
        "the GP fit's mean best {fit_mean} must be materially below pure-Qmc's {qmc_mean}"
    );
}

/// Determinism: a single-worker run is a pure function of `(seed, budget)`; the
/// same inputs give a bit-identical best-value curve — over every seed in the
/// sweep, and for a fresh sampler instance (stateless-by-recomputation).
///
/// Note the *absence* of a "different seed ⇒ different curve" assertion: on a
/// smooth convex bowl the logEI acquisition converges to the same unique optimum
/// regardless of its candidate seed, so the trajectory is legitimately
/// seed-independent here. That the seed *is* wired (a different history yields a
/// different proposal) is pinned at the proposal level by the module's own
/// `same_seed_and_history_reproduce_the_proposal` unit test.
#[test]
fn a_run_is_reproducible() {
    let problem = Problem::new_with_sphere(2);
    for seed in [0, 7, 13] {
        // The heuristic path (fast); the MLE default's reproducibility — including
        // its seeded multi-start — is pinned by
        // [`gp_mle_default_run_is_reproducible`].
        let sampler = GpEi::new()
            .with_optuna_search(false)
            .with_candidates(128)
            .with_hyperparameter_fit(HyperFit::MedianHeuristic);
        let a = atune_bench::optimize(&sampler, &problem, seed, 40).unwrap();
        let b = atune_bench::optimize(&sampler, &problem, seed, 40).unwrap();
        assert_eq!(
            a, b,
            "GP-EI single-worker runs must be reproducible (seed {seed})"
        );
    }
}

/// The warmup floor is exercised: with Optuna's search off and a budget below
/// the floor the GP never fits, so GP-EI's curve equals the sorted-name Qmc
/// fallback's exactly.
#[test]
fn below_warmup_gp_ei_equals_qmc() {
    use atune::sampler::Qmc;
    let problem = Problem::new_with_sphere(3); // floor = max(5, 2*3) = 6
    // A budget of 5 stays entirely under the warmup floor.
    let gp = atune_bench::optimize(&GpEi::new().with_optuna_search(false), &problem, 3, 5).unwrap();
    let qmc = atune_bench::optimize(&Qmc::new().with_schema_order(false), &problem, 3, 5).unwrap();
    assert_eq!(gp, qmc, "below the warmup floor GP-EI must be the Qmc draw");
}

/// THE MLE ABLATION: marginal-likelihood fitting
/// ([`HyperFit::Mle`](atune::gp::HyperFit), the default) **materially beats** the
/// median heuristic ([`HyperFit::MedianHeuristic`]) on an objective whose
/// scale genuinely punishes a single fixed lengthscale.
///
/// # Why this objective, and not a plain bowl
///
/// The problem is [`ill_scaled_ellipsoid`](Problem::new_with_ill_scaled_ellipsoid), a
/// convex bowl whose per-axis curvature spans a factor of `100`. On an
/// **isotropic** bowl (the [`shifted_sphere`](Problem::new_with_shifted_sphere) above) the
/// median-heuristic lengthscale is already near-optimal, so fitting has nothing
/// to gain — measured directly, MLE and the heuristic tie there, and forcing a
/// "win" would be the vacuous-oracle mistake. The **anisotropy** is what
/// gives the fit something to do: the median heuristic's one lengthscale (`≈ 0.5`
/// in unit space, the same for every axis) is a poor compromise for a surface
/// that correlates over very different lengths along each axis, whereas the MLE
/// adapts `(ℓ, σ_f², σ_n²)` to the data. The optimum is shifted **off** the Sobol
/// grid (alternating `+1.234/−2.345`), so — exactly as the headline test — no
/// warmup node lands on it and closing the gap is the model's work.
///
/// # What is asserted, and what is only printed
///
/// A win-*rate* over a seed sweep with headroom below the measured value, never
/// per-seed dominance. At `budget = 22` (few enough trials that the
/// heuristic has not recovered from its bad lengthscale, which sharpens the
/// contrast), over 32 seeds the fit wins on **32/32** with mean best `≈ 0.022` vs
/// the heuristic's `≈ 3.15` (~142×), reaching `<0.1` on 31/32. The `≥ 0.85` rate
/// and the `10×` margin sit well below that; the means are printed.
///
/// The definitive wide-sweep numbers (0..64 at budget 40: MLE `0.00184` vs
/// heuristic `0.13401`, ~73×, win **62/64**) live in the `#[ignore]`d
/// [`gp_mle_ablation_full_sweep`], which prints the full distribution.
///
/// **Non-vacuity (the regression-bite).** Crippling the fitter to return its
/// first (heuristic) start without maximizing the likelihood collapses this
/// ablation exactly — the arms become bit-identical (MLE `= 0.134 =` heuristic,
/// win `0/64`), verified during development — so the win is the optimizer's doing,
/// not the wiring's.
#[test]
fn gp_mle_beats_median_heuristic_on_the_anisotropic_bowl() {
    const BUDGET: usize = 22;
    const SWEEP: std::ops::Range<u64> = 0..32;
    let problem = Problem::new_with_ill_scaled_ellipsoid(2);

    let mut wins = 0_u32;
    let mut mle_sum = 0.0;
    let mut heur_sum = 0.0;
    let mut mle_reached = 0_u32;
    for seed in SWEEP {
        let mle = atune_bench::optimize(
            &GpEi::new()
                .with_optuna_search(false)
                .with_candidates(96)
                .with_hyperparameter_fit(HyperFit::Mle),
            &problem,
            seed,
            BUDGET,
        )
        .unwrap()
        .final_best();
        let heur = atune_bench::optimize(
            &GpEi::new()
                .with_optuna_search(false)
                .with_candidates(96)
                .with_hyperparameter_fit(HyperFit::MedianHeuristic),
            &problem,
            seed,
            BUDGET,
        )
        .unwrap()
        .final_best();
        if mle < heur {
            wins += 1;
        }
        if mle < 0.1 {
            mle_reached += 1;
        }
        mle_sum += mle;
        heur_sum += heur;
    }

    let total = u32::try_from(SWEEP.count()).unwrap_or(u32::MAX);
    let rate = f64::from(wins) / f64::from(total);
    let mle_mean = mle_sum / f64::from(total);
    let heur_mean = heur_sum / f64::from(total);
    println!(
        "GP hyperparameter ablation on ill_scaled_ellipsoid(2), {BUDGET} trials, {total} seeds: \
         MLE-win {wins}/{total} = {rate:.3}; \
         means MLE {mle_mean:.5} vs Heuristic {heur_mean:.5} ({:.1}x); \
         MLE reached <0.1 on {mle_reached}/{total}",
        heur_mean / mle_mean.max(1e-12)
    );

    // The fit beats the heuristic on nearly every seed (measured 32/32); assert a
    // rate with real headroom below it.
    assert!(
        rate >= 0.85,
        "MLE should beat the median heuristic on the anisotropic bowl on nearly \
         every seed, got {rate:.3}"
    );
    // And by a wide aggregate margin (measured ~100×); a tie would mean the fit is
    // inert on a surface built to reward it.
    assert!(
        mle_mean * 10.0 < heur_mean,
        "MLE mean best {mle_mean} must be materially below the heuristic's {heur_mean}"
    );
    // MLE reaches near the optimum on essentially every seed.
    assert!(
        mle_reached >= total - total / 5,
        "MLE should reach near the optimum, got {mle_reached}/{total}"
    );
}

/// DETERMINISM of the MLE default: a single-worker run — *including* the
/// seeded multi-start of the hyperparameter fit — is a pure function of
/// `(seed, budget)`, so a repeat gives a bit-identical best-value curve. Kept
/// small (the MLE fit is not cheap) but on the **default** `GpEi::new()`, so it
/// covers the fit's own randomness that the heuristic path does not have.
#[test]
fn gp_mle_default_run_is_reproducible() {
    let problem = Problem::new_with_ill_scaled_ellipsoid(2);
    for seed in [1_u64, 8] {
        let a =
            atune_bench::optimize(&GpEi::new().with_candidates(96), &problem, seed, 20).unwrap();
        let b =
            atune_bench::optimize(&GpEi::new().with_candidates(96), &problem, seed, 20).unwrap();
        assert_eq!(
            a, b,
            "the MLE-default GP-EI run must be reproducible (seed {seed})"
        );
    }
    // The default really is the MLE path.
    assert_eq!(GpEi::new().hyperparameter_fit(), HyperFit::Mle);
}

/// The definitive seed-sweep distribution for the MLE ablation: the full `0..64`
/// sweep at `budget = 40`, printing both arms' means and the win-rate. `#[ignore]`d
/// because the MLE fit over 64×40 trials is too slow for the standard gate — the
/// fast [`gp_mle_beats_median_heuristic_on_the_anisotropic_bowl`] carries the
/// asserted claim, and this one is the human-run confirmation.
///
/// Measured (2026-07-24): MLE mean best **0.00184** vs heuristic **0.13401**
/// (~73×), MLE wins **62/64**, MLE reaches `<0.1` on **64/64** (heuristic 32/64).
/// The `≥ 0.85` rate has real headroom below the observed `0.969`.
#[test]
#[ignore = "slow: MLE fit over 64×40 trials; the fast sibling carries the CI claim"]
fn gp_mle_ablation_full_sweep() {
    const BUDGET: usize = 40;
    let problem = Problem::new_with_ill_scaled_ellipsoid(2);

    let mut wins = 0_u32;
    let mut mle_sum = 0.0;
    let mut heur_sum = 0.0;
    let mut mle_reached = 0_u32;
    for seed in SEEDS {
        let mle = atune_bench::optimize(
            &GpEi::new()
                .with_optuna_search(false)
                .with_candidates(256)
                .with_hyperparameter_fit(HyperFit::Mle),
            &problem,
            seed,
            BUDGET,
        )
        .unwrap()
        .final_best();
        let heur = atune_bench::optimize(
            &GpEi::new()
                .with_optuna_search(false)
                .with_candidates(256)
                .with_hyperparameter_fit(HyperFit::MedianHeuristic),
            &problem,
            seed,
            BUDGET,
        )
        .unwrap()
        .final_best();
        if mle < heur {
            wins += 1;
        }
        if mle < 0.1 {
            mle_reached += 1;
        }
        mle_sum += mle;
        heur_sum += heur;
    }

    let total = u32::try_from(SEEDS.count()).unwrap_or(u32::MAX);
    let rate = f64::from(wins) / f64::from(total);
    let mle_mean = mle_sum / f64::from(total);
    let heur_mean = heur_sum / f64::from(total);
    println!(
        "GP hyperparameter full ablation on ill_scaled_ellipsoid(2), {BUDGET} trials, {total} seeds: \
         MLE-win {wins}/{total} = {rate:.3}; \
         means MLE {mle_mean:.5} vs Heuristic {heur_mean:.5} ({:.1}x); \
         MLE reached <0.1 on {mle_reached}/{total}",
        heur_mean / mle_mean.max(1e-12)
    );
    assert!(rate >= 0.85, "MLE win-rate {rate:.3} regressed");
    assert!(
        mle_mean * 10.0 < heur_mean,
        "MLE aggregate margin regressed"
    );
}
