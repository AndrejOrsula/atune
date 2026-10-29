//! The PB2 oracle: prove [`Pb2`](atune::scheduler::Pb2) is a correct
//! time-varying GP-bandit, and prove it **genuinely beats a random-perturbation
//! PBT** where its time-awareness pays — not by the population machinery alone
//! (`docs/project/contributing.md#numerical-validation`).
//!
//! # The two kinds of claim
//!
//! - **Exact goldens.** The TV kernel `temporal · matern52`, the TV-GP
//!   posterior mean/variance, and the GP-UCB acquisition are pinned to an
//!   INDEPENDENT 60-dps `mpmath` reference (the Cholesky solve done in `mpmath`).
//!   A sign/exponent slip in the temporal forgetting factor or a Cholesky misuse
//!   reddens one. (The error-injection detail lives in the module's own unit
//!   tests; this file re-asserts the headline values so the oracle is
//!   self-contained.)
//! - **Quality is a distribution, not a seed.** "PB2 beats random PBT" is a **mean
//!   margin and a win-rate** over a wide seed sweep, on a problem where modelling
//!   `(time, hyperparameter) → improvement` matters — a **non-stationary**
//!   objective whose optimum drifts *fast*. The **regression-bite** — replace the
//!   GP-UCB explore step with the random perturbation
//!   (<code>[Pb2::with_gp_exploit]\(false)</code>) and the win collapses to PBT's level —
//!   proves the win is the GP-bandit's doing, not the fork/checkpoint plumbing's.
//!
//! # The honest boundary of the claim
//!
//! Time-awareness only pays when the optimum genuinely **moves fast** relative to a
//! blind perturbation's reach. On the *slow*-drift default
//! [`ScheduleProblem`](atune_bench::pbt_bench::ScheduleProblem) the GP and the
//! blind control are statistically indistinguishable (measured, and asserted
//! below): with a slowly-drifting optimum, a coin-flipped local step plus selection
//! tracks it just as well, so the model buys nothing. This oracle therefore runs on
//! the **fast-drift** [`drift_problem`](atune_bench::pb2_bench::drift_problem), and
//! says so plainly rather than cherry-picking a problem and hiding the boundary.
//!
//! # Determinism honesty
//!
//! Single-worker + fixed seed → the whole run replays bit-for-bit on a platform.
//! The reward and log-scaled sampler use `libm` transcendentals, and bit-exactness
//! is a per-platform property (`docs/concepts/determinism.md`), so the headline
//! quality claims are asserted as **margins and win-rates with tolerance**, robust
//! to a last-ULP wobble — the same stance the PBT oracle takes.

#![expect(
    clippy::excessive_precision,
    clippy::cast_precision_loss,
    reason = "an integration test pins full-precision reference constants and casts small counts"
)]
#![allow(
    clippy::float_cmp,
    reason = "an integration test compares exact constants"
)]

use atune::pb2::{TvGp, TvKernel};
use atune_bench::pbt_bench::ScheduleProblem;

/// The seeds every quality claim is checked over — a wide sweep, so the mean
/// margin and win-rate are a real distribution with headroom below the asserted
/// thresholds.
const SEEDS: std::ops::RangeInclusive<u64> = 1..=32;

/// The matched trial budget for every arm.
const BUDGET: u64 = 120;

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol + tol * want.abs(),
        "{what}: got {got:.18e}, want {want:.18e}, |diff| {:.3e}",
        (got - want).abs()
    );
}

// ============================================================== 1. exact goldens

/// THE TV-kernel GOLDEN: `temporal(|Δt|, ε) · matern52(‖Δθ‖, ℓ, σ_f²)` at a fixed
/// point, against the independent `mpmath` reference. A temporal-factor sign or
/// exponent slip reddens it.
#[test]
fn tv_kernel_golden() {
    // t=0, θ=[0.2], t'=1, θ'=[0.5], ε=0.1, ℓ=0.3, σ_f²=1.5 → 0.7456566889884167272.
    let k = TvKernel::new(0.1, 0.3, 1.5);
    close(
        k.eval(0.0, &[0.2], 1.0, &[0.5]),
        0.745_656_688_988_416_727_2,
        1e-9,
        "tv kernel",
    );
}

/// THE TV-GP posterior and GP-UCB GOLDENS: a three-point fit with explicit
/// hyperparameters (no standardization), asserted at an interpolation query against
/// the `mpmath` reference (Cholesky solve in `mpmath`).
#[test]
fn tv_gp_posterior_and_ucb_golden() {
    // (t, θ, y): (0,[0.2],1.0), (1,[0.8],-0.5), (2,[0.5],0.3); ε=0.2, ℓ=0.4,
    // σ_f²=1.0, σ_n²=1e-6.
    let gp = TvGp::try_new_with_hyperparameters(
        &[0.0, 1.0, 2.0],
        &[vec![0.2], vec![0.8], vec![0.5]],
        &[1.0, -0.5, 0.3],
        0.2,
        0.4,
        1.0,
        1e-6,
    )
    .unwrap();

    // Interpolation query (t=1.5, θ=0.35): mean 0.65785731462410857507,
    // variance 0.15029881443130252661.
    let (mean, var) = gp.posterior(1.5, &[0.35]);
    close(mean, 0.657_857_314_624_108_575_07, 1e-9, "posterior mean");
    close(var, 0.150_298_814_431_302_526_61, 1e-9, "posterior var");

    // GP-UCB μ + 2σ at that query: 1.4332251355486102558.
    close(
        gp.ucb(&gp, 1.5, &[0.35], 2.0),
        1.433_225_135_548_610_255_8,
        1e-9,
        "ucb (β=2)",
    );
}

// ============================================================== 2. the ablation

/// One arm's mean best-progress and, for the GP arm, its per-seed win over another
/// arm, over the seed sweep.
struct Arm {
    mean: f64,
    values: Vec<f64>,
}

/// Runs a scheduler `run` over the sweep and records per-seed best-progress.
fn sweep(run: impl Fn(u64) -> f64) -> Arm {
    let values: Vec<f64> = SEEDS.map(run).collect();
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    Arm { mean, values }
}

/// The headline. On the fast-drift non-stationary problem, PB2's GP-UCB
/// explore step beats a random-perturbation PBT by a real **mean margin** and on a
/// **large majority** of seeds — and the win is the GP's doing, proven by the
/// regression-bite: PB2 with the GP turned off collapses to PBT's level.
#[test]
fn pb2_beats_random_pbt_because_of_the_gp_bandit() {
    let problem = atune_bench::pb2_bench::drift_problem();
    let gp = atune_bench::pb2_bench::tuned_pb2().unwrap();
    let control = atune_bench::pb2_bench::control_pb2().unwrap(); // PB2 with the GP-UCB step OFF
    let pbt = atune_bench::pbt_bench::tuned_pbt().unwrap();

    let gp_arm = sweep(|seed| {
        atune_bench::pb2_bench::run_pb2(&problem, &gp, BUDGET, seed)
            .unwrap()
            .best_progress
    });
    let control_arm = sweep(|seed| {
        atune_bench::pb2_bench::run_pb2(&problem, &control, BUDGET, seed)
            .unwrap()
            .best_progress
    });
    let pbt_arm = sweep(|seed| {
        atune_bench::pbt_bench::run_pbt(&problem, &pbt, BUDGET, seed)
            .unwrap()
            .best_progress
    });

    let gp_wins = gp_arm
        .values
        .iter()
        .zip(&control_arm.values)
        .filter(|(g, c)| g > c)
        .count();

    // Report both arms' true means (quality is a distribution).
    println!(
        "PB2 ablation (fast-drift, budget {BUDGET}, {} seeds): GP mean {:.2}, control(GP-off) mean \
         {:.2}, PBT mean {:.2}; GP beats control on {gp_wins}/{} seeds",
        gp_arm.values.len(),
        gp_arm.mean,
        control_arm.mean,
        pbt_arm.mean,
        gp_arm.values.len()
    );

    // (a) The problem is genuinely schedule-dependent (else the whole test is
    // vacuous): the ideal tracking schedule dwarfs the best fixed hyperparameter.
    let (_, best_fixed) = problem.best_fixed(400, 1);
    let ideal = problem.ideal_schedule_total(1);
    assert!(
        ideal > best_fixed + 40.0,
        "the drift problem must be schedule-dependent: ideal {ideal:.2} vs best fixed \
         {best_fixed:.2}"
    );

    // (b) The GP arm beats the blind-perturbation control by a real mean margin.
    let margin = gp_arm.mean - control_arm.mean;
    assert!(
        margin >= 4.0,
        "PB2's GP-UCB explore step ({:.2}) must beat the random-perturbation control ({:.2}) by a \
         real margin, got {margin:.2}",
        gp_arm.mean,
        control_arm.mean
    );

    // (c) ...on a large majority of seeds (a distribution, not one lucky seed).
    assert!(
        gp_wins >= 20,
        "the GP arm should win on the large majority of the {} seeds, won only {gp_wins}",
        gp_arm.values.len()
    );

    // (d) THE REGRESSION-BITE: turning the GP off collapses PB2 to PBT's level —
    // the control (PB2 machinery + random perturbation) and real PBT land in the
    // same band, both far below the GP arm. This is what proves the win is the
    // GP-bandit's doing, not the population/fork/checkpoint plumbing's.
    assert!(
        (control_arm.mean - pbt_arm.mean).abs() < 4.0,
        "the GP-off control ({:.2}) must collapse to PBT's level ({:.2}) — same machinery, blind \
         perturbation",
        control_arm.mean,
        pbt_arm.mean
    );
    assert!(
        gp_arm.mean > control_arm.mean + 4.0 && gp_arm.mean > pbt_arm.mean + 3.0,
        "the GP arm must stand clear of both the control and PBT"
    );
}

/// The honest boundary: on the *slow*-drift default problem the GP buys nothing
/// (the optimum barely moves, so a blind step tracks it just as well). Asserting
/// the *absence* of a large advantage here proves the fast-drift win is a genuine
/// property of the regime, not a cherry-picked fixture or a coding artefact that
/// would inflate PB2 everywhere.
#[test]
fn on_slow_drift_the_gp_advantage_vanishes() {
    let problem = ScheduleProblem::default(); // slow drift
    let gp = atune_bench::pb2_bench::tuned_pb2().unwrap();
    let control = atune_bench::pb2_bench::control_pb2().unwrap();

    let gp_arm = sweep(|seed| {
        atune_bench::pb2_bench::run_pb2(&problem, &gp, BUDGET, seed)
            .unwrap()
            .best_progress
    });
    let control_arm = sweep(|seed| {
        atune_bench::pb2_bench::run_pb2(&problem, &control, BUDGET, seed)
            .unwrap()
            .best_progress
    });

    println!(
        "PB2 slow-drift boundary (budget {BUDGET}): GP mean {:.2}, control mean {:.2}, |Δ| {:.2}",
        gp_arm.mean,
        control_arm.mean,
        (gp_arm.mean - control_arm.mean).abs()
    );

    assert!(
        (gp_arm.mean - control_arm.mean).abs() < 3.0,
        "on slow drift the GP and the blind control must be within noise (|Δ| < 3.0), got GP {:.2} \
         vs control {:.2} — the fast-drift win is regime-specific, not universal",
        gp_arm.mean,
        control_arm.mean
    );
}

// ======================================================= 3. determinism is pinned

/// Single-worker PB2 with a fixed seed replays the entire run: the same winner, the
/// same lineage and the same discovered schedule — bit-for-bit on this platform.
#[test]
fn pb2_is_deterministic_same_seed() {
    let problem = atune_bench::pb2_bench::drift_problem();
    let pb2 = atune_bench::pb2_bench::tuned_pb2().unwrap();
    let first = atune_bench::pb2_bench::run_pb2(&problem, &pb2, BUDGET, 3).unwrap();
    let second = atune_bench::pb2_bench::run_pb2(&problem, &pb2, BUDGET, 3).unwrap();
    assert_eq!(first, second, "single-worker PB2 must be reproducible");
    assert_eq!(first.best_number, second.best_number, "same winner");
    assert_eq!(
        first.best_progress, second.best_progress,
        "same winning value"
    );
    assert_eq!(
        first.winning_chain(),
        second.winning_chain(),
        "same lineage"
    );
    assert_eq!(
        first.discovered_schedule, second.discovered_schedule,
        "same discovered schedule"
    );
}

/// PB2 forks repeatedly and assembles a full schedule through the real loop — the
/// end-to-end fork/checkpoint path is exercised, not mocked.
#[test]
fn pb2_forks_and_assembles_a_schedule() {
    let problem = atune_bench::pb2_bench::drift_problem();
    let report = atune_bench::pb2_bench::run_pb2(
        &problem,
        &atune_bench::pb2_bench::tuned_pb2().unwrap(),
        BUDGET,
        3,
    )
    .unwrap();
    assert_eq!(report.members.len(), usize::try_from(BUDGET).unwrap());
    assert!(
        report.forks >= 20,
        "PB2 must fork repeatedly, got {}",
        report.forks
    );
    // A deep multi-segment schedule is assembled through the fork/checkpoint path
    // (a lineage trains most of the 8 segments; the exact deepest depends on the
    // seeded trajectory, so this asserts "deep", not "exactly full").
    assert!(
        report.max_depth >= problem.segments - 2,
        "a lineage must train a deep schedule (>= {} of {} segments), got depth {}",
        problem.segments - 2,
        problem.segments,
        report.max_depth
    );
    // The winner is a fork (an exploit child), and every chain link is a real
    // parent.
    let chain = report.winning_chain();
    assert_eq!(*chain.last().unwrap(), report.best_number);
    assert!(
        chain.len() >= 2,
        "the winning lineage is a non-trivial chain"
    );
}

/// The opt-in model fixes, measured on the fast-drift problem beside the
/// tuned default. This records each setting's mean and win count against the
/// default; it asserts determinism and finiteness, not a quality ranking —
/// whether a fix helps needs broader evaluation, and this toy
/// problem's reward is noiseless, so the noise and start-fitness fixes have
/// little to act on here.
#[test]
fn d104_fixes_are_measured_on_the_drift_problem() {
    let problem = atune_bench::pb2_bench::drift_problem();
    let base = atune_bench::pb2_bench::tuned_pb2().unwrap();
    let base_arm = sweep(|seed| {
        atune_bench::pb2_bench::run_pb2(&problem, &base, BUDGET, seed)
            .unwrap()
            .best_progress
    });
    let arms = [
        ("estimated_noise", base.clone().with_estimated_noise(true)),
        ("round_time", base.clone().with_round_time(true)),
        ("segments", base.clone().with_segments(true)),
        (
            "segments+start",
            base.clone().with_segments(true).with_start_fitness(true),
        ),
        (
            "sibling_diversity",
            base.clone().with_sibling_diversity(true),
        ),
        ("trust_region_0.2", base.clone().with_trust_region(0.2)),
        (
            "all",
            base.with_estimated_noise(true)
                .with_round_time(true)
                .with_segments(true)
                .with_start_fitness(true)
                .with_sibling_diversity(true)
                .with_trust_region(0.2),
        ),
    ];
    println!(
        "PB2 arms (fast-drift, budget {BUDGET}): default mean {:.2}",
        base_arm.mean
    );
    for (name, pb2) in arms {
        let arm = sweep(|seed| {
            atune_bench::pb2_bench::run_pb2(&problem, &pb2, BUDGET, seed)
                .unwrap()
                .best_progress
        });
        let wins = arm
            .values
            .iter()
            .zip(&base_arm.values)
            .filter(|(a, b)| a > b)
            .count();
        println!(
            "  {name:18} mean {:.2}, beats default on {wins}/{} seeds",
            arm.mean,
            arm.values.len()
        );
        assert!(arm.values.iter().all(|v| v.is_finite()), "{name}: finite");
        let again = atune_bench::pb2_bench::run_pb2(&problem, &pb2, BUDGET, 7)
            .unwrap()
            .best_progress;
        assert_eq!(
            again.to_bits(),
            atune_bench::pb2_bench::run_pb2(&problem, &pb2, BUDGET, 7)
                .unwrap()
                .best_progress
                .to_bits(),
            "{name}: single-worker runs replay bit for bit"
        );
    }
}
