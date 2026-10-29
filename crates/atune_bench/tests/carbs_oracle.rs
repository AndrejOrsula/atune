//! The CARBS oracle: prove [`Carbs`](atune::sampler::Carbs) is a correct
//! cost-aware Bayesian optimizer, and prove it **genuinely beats a cost-blind
//! baseline** where cost-awareness pays — not by the GP alone
//! (`docs/project/contributing.md#numerical-validation`).
//!
//! # The two kinds of claim
//!
//! - **Exact goldens.** The analytic Expected Improvement, the log-cost
//!   transform, the per-cost baseline GP posterior, and the baseline-lookup-feeding-
//!   EI chain are pinned to an INDEPENDENT 60-dps `mpmath` reference (the Cholesky
//!   solve done in `mpmath`). A wrong `z`, a dropped `σφ(z)` term, or a Cholesky
//!   misuse reddens one.
//! - **Quality is a distribution, not a seed.** "CARBS beats a cost-blind baseline"
//!   is a **mean margin and a win-rate** over a wide seed sweep, on a problem where
//!   **cost varies across the space and cost-awareness pays** — a bowl whose loss
//!   is bought down by a resource knob that also makes each evaluation more
//!   expensive, so the global optimum is the *most expensive* corner. The metric is
//!   the best loss reached **within a cost cap** (performance-per-cost).
//!   The **regression-bite** — turn cost-awareness off
//!   (<code>[Carbs::with_cost_aware]\(false)</code>) and the advantage collapses to the
//!   cost-blind level — proves the win is the cost model's doing, not the GP's.
//!
//! # Feature isolation
//!
//! CARBS pulls `faer` (through the shared `gp` core) and lives in the `atune`
//! **facade**, never in `atune_core`. That `atune_core` gains no `faer` edge in any
//! feature combination is a gate command, not a unit test:
//! `cargo tree -p atune_core --all-features | grep -c faer` is `0`.

#![expect(
    clippy::unwrap_used,
    clippy::excessive_precision,
    clippy::cast_precision_loss,
    reason = "an integration test may unwrap, pins full-precision reference constants, and casts small counts"
)]
#![allow(
    clippy::float_cmp,
    reason = "an integration test compares exact constants"
)]

use atune::gp::Gp;
use atune::sampler::{Carbs, GpEi, HyperFit, Random, Sampler};
use atune_bench::CostProblem;
use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::space::{Assignment, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialState};

/// The seeds every quality claim is checked over — a wide sweep, so the mean
/// margin and win-rate are a real distribution with headroom below the asserted
/// thresholds.
const SEEDS: std::ops::Range<u64> = 0..32;

/// The matched trial budget for every arm.
const BUDGET: usize = 48;

/// The candidates-per-origin every CARBS arm uses (kept modest so the sweep is fast).
const CANDIDATES: usize = 16;

/// The synthetic study id every harness view uses.
const STUDY: StudyId = StudyId::new(0);

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol + tol * want.abs(),
        "{what}: got {got:.18e}, want {want:.18e}, |diff| {:.3e}",
        (got - want).abs()
    );
}

// ============================================================== 1. exact goldens

/// THE ANALYTIC EI GOLDEN: `σ·(φ(z) + z·Φ(z))` against a 60-dps `mpmath`
/// reference. A wrong `z` or a dropped `σφ(z)` term reddens it.
#[test]
fn expected_improvement_golden() {
    // z = (1.5 - 1.0)/0.5 = 1.0.
    close(
        atune::carbs::expected_improvement(1.5, 0.5, 1.0, 0.0),
        0.541_657_735_293_843_149_19,
        1e-12,
        "EI(z=1)",
    );
    // z = (2.0 - 1.0 - 0.25)/0.8 = 0.9375 — the exploration bias is not optional.
    close(
        atune::carbs::expected_improvement(2.0, 0.8, 1.0, 0.25),
        0.824_971_091_966_981_002_37,
        1e-12,
        "EI(bias)",
    );
    // A known point (σ = 0) has no expected improvement.
    assert_eq!(atune::carbs::expected_improvement(2.0, 0.0, 1.0, 0.0), 0.0);
}

/// THE LOG-COST TRANSFORM GOLDEN: CARBS models `log(cost)`, guarding the
/// non-positive costs that have no place on the axis.
#[test]
fn log_cost_golden() {
    close(
        atune::carbs::log_cost(std::f64::consts::E).unwrap(),
        1.0,
        1e-15,
        "ln e",
    );
    close(
        atune::carbs::log_cost(20.0).unwrap(),
        2.995_732_273_553_990_993_4,
        1e-12,
        "ln 20",
    );
    assert_eq!(atune::carbs::log_cost(0.0), None);
    assert_eq!(atune::carbs::log_cost(-1.0), None);
}

/// THE PER-COST BASELINE-GP GOLDEN: the 1-D baseline `log-cost → oriented
/// performance` posterior at an interpolation query, against a 60-dps `mpmath`
/// Cholesky solve. This surrogate's value becomes `best_mu` in the acquisition.
#[test]
fn baseline_gp_posterior_golden() {
    let baseline = Gp::try_new_with_hyperparameters(
        &[vec![0.0], vec![1.0], vec![2.0]],
        &[0.5, 1.2, 1.5],
        0.7,
        1.0,
        1e-6,
    )
    .unwrap();
    let (mean, var) = baseline.posterior(&[1.5]);
    close(mean, 1.420_641_066_775_470_835, 1e-9, "baseline μ@1.5");
    close(var, 0.251_029_608_320_456_187_07, 1e-9, "baseline σ²@1.5");
}

/// THE CHAIN GOLDEN: the baseline lookup feeding EI at one candidate —
/// `best_mu = baseline(predicted log-cost)`, then `EI(perf μ, perf σ, best_mu)` —
/// the exact acquisition computation, against the independent reference.
#[test]
fn baseline_lookup_feeding_ei_golden() {
    let baseline = Gp::try_new_with_hyperparameters(
        &[vec![0.0], vec![1.0], vec![2.0]],
        &[0.5, 1.2, 1.5],
        0.7,
        1.0,
        1e-6,
    )
    .unwrap();
    let best_mu = baseline.posterior(&[1.5]).0; // predicted log-cost 1.5
    close(
        atune::carbs::expected_improvement(1.8, 0.4, best_mu, 0.0),
        0.416_091_016_792_769_173_35,
        1e-9,
        "chained EI",
    );
}

// ======================================================= harness

/// Records a completed **two-objective** `(perf, cost)` trial into `view`.
fn record_two_obj(
    view: &mut StudyView,
    schema: &SpaceSchema,
    number: u64,
    params: Assignment,
    perf: f64,
    cost: f64,
) {
    let mut trial = FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
    trial.state = TrialState::Complete;
    for spec in schema {
        trial
            .distributions
            .insert(spec.name().to_owned(), spec.distribution().clone());
    }
    trial.params = params;
    trial.values = Some(vec![perf, cost]);
    view.upsert(trial);
}

/// Runs a sampler on the two-objective cost problem and returns each trial's
/// `(perf, cost)`.
fn run_two_obj(
    sampler: &dyn Sampler,
    problem: &CostProblem,
    seed: u64,
    budget: usize,
) -> Vec<(f64, f64)> {
    let schema = problem.schema().unwrap();
    let mut view = StudyView::new(
        STUDY,
        vec![Direction::Minimize, Direction::Minimize],
        Some(schema.clone()),
    );
    let mut records = Vec::with_capacity(budget);
    for n in 0..budget {
        let number = u64::try_from(n).unwrap();
        let params = atune_bench::harness::suggest(sampler, &view, seed, number).unwrap();
        let (perf, cost) = problem.eval(&params);
        records.push((perf, cost));
        record_two_obj(&mut view, &schema, number, params, perf, cost);
    }
    records
}

/// Runs a **single-objective** sampler on performance only (cost-blind by
/// construction — the study never sees the cost), reconstructing each trial's cost
/// from its parameters for the metric. This is the "plain GP-EI on perf only"
/// baseline the ablation compares against.
fn run_perf_only(
    sampler: &dyn Sampler,
    problem: &CostProblem,
    seed: u64,
    budget: usize,
) -> Vec<(f64, f64)> {
    let schema = problem.schema().unwrap();
    let mut view = StudyView::new(STUDY, vec![Direction::Minimize], Some(schema.clone()));
    let mut records = Vec::with_capacity(budget);
    for n in 0..budget {
        let number = u64::try_from(n).unwrap();
        let params = atune_bench::harness::suggest(sampler, &view, seed, number).unwrap();
        let (perf, cost) = problem.eval(&params);
        records.push((perf, cost));
        atune_bench::harness::record(
            &mut view,
            &schema,
            number,
            params,
            TrialState::Complete,
            Some(perf),
        );
    }
    records
}

/// The cost-aware CARBS arm.
fn cost_aware() -> Carbs {
    Carbs::new()
        .with_candidates(CANDIDATES)
        .with_hyperparameter_fit(HyperFit::MedianHeuristic)
}

/// The cost-blind CARBS arm (the regression-bite): identical machinery, cost model off.
fn cost_blind() -> Carbs {
    cost_aware().with_cost_aware(false)
}

/// The mean over the seed sweep of an arm's capped-best-perf (lower is better).
fn sweep(problem: &CostProblem, run: impl Fn(u64) -> Vec<(f64, f64)>) -> (f64, Vec<f64>) {
    let values: Vec<f64> = SEEDS
        .map(|seed| problem.capped_best_perf(&run(seed)))
        .collect();
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (mean, values)
}

// ============================================================== 2. the ablation

/// THE HEADLINE. On the cost-varying resource bowl, cost-aware CARBS reaches
/// a materially better performance-per-cost (best loss under the cost cap) than the
/// cost-blind arm — and the win is the cost model's doing, proven by the
/// regression-bite: turning cost-awareness off collapses CARBS to the cost-blind
/// GP-EI level.
///
/// Both arms' true means are reported (quality is a distribution); the win is
/// asserted with headroom below the measured value.
#[test]
fn carbs_beats_the_cost_blind_baseline_because_of_cost_awareness() {
    let problem = CostProblem::new_with_resource_bowl(2);

    let (aware_mean, aware_values) = sweep(&problem, |seed| {
        run_two_obj(&cost_aware(), &problem, seed, BUDGET)
    });
    let (blind_mean, blind_values) = sweep(&problem, |seed| {
        run_two_obj(&cost_blind(), &problem, seed, BUDGET)
    });
    let (gpei_mean, gpei_values) = sweep(&problem, |seed| {
        run_perf_only(
            &GpEi::new()
                .with_optuna_search(false)
                .with_candidates(128)
                .with_hyperparameter_fit(HyperFit::MedianHeuristic),
            &problem,
            seed,
            BUDGET,
        )
    });
    let (random_mean, _) = sweep(&problem, |seed| {
        run_two_obj(&Random::new(), &problem, seed, BUDGET)
    });

    let wins = |other: &[f64]| {
        aware_values
            .iter()
            .zip(other)
            .filter(|(a, b)| a < b)
            .count()
    };
    let wins_blind = wins(&blind_values);
    let wins_gpei = wins(&gpei_values);

    println!(
        "CARBS ablation (resource-bowl, budget {BUDGET}, {} seeds, capped-best-loss, lower is \
         better): cost-aware {aware_mean:.3}, cost-blind-CARBS {blind_mean:.3}, GP-EI(perf-only) \
         {gpei_mean:.3}, Random {random_mean:.3}; cost-aware beats cost-blind-CARBS on \
         {wins_blind}/{n} seeds, beats GP-EI on {wins_gpei}/{n} seeds",
        aware_values.len(),
        n = aware_values.len(),
    );

    // (a) The problem is genuinely cost-dependent (else the whole test is vacuous):
    // the affordability cap sits strictly inside the cost range, so the global
    // optimum (at the most expensive corner) is unreachable within budget and
    // ignoring cost really does forgo something reachable cheaply.
    let cap = problem.cost_cap();
    assert!(
        cap > 1.0 && cap < 20.0,
        "the cost cap must sit inside the cost range (1.0, 20.0), got {cap}"
    );

    // (b) THE REGRESSION-BITE (the cleanest ablation: one flag). Cost-aware CARBS
    // beats the SAME sampler with only `with_cost_aware(false)` toggled — identical
    // GP machinery, cost model off — by a real mean margin. This isolates the win
    // to the cost model: nothing else differs between the two arms.
    let margin = blind_mean - aware_mean;
    assert!(
        margin >= 2.0,
        "cost-aware CARBS ({aware_mean:.3}) must beat the cost-blind arm ({blind_mean:.3}) — same \
         machinery, cost model off — by a real margin, got {margin:.3}"
    );
    // ...on a large majority of seeds (a distribution, not one lucky seed).
    assert!(
        wins_blind >= 26,
        "cost-aware CARBS should beat its cost-blind self on the large majority of the {} seeds, \
         won only {wins_blind}",
        aware_values.len()
    );

    // (c) It also beats an INDEPENDENT cost-blind baseline — a plain GP-EI on
    // performance only, which never sees the cost — so the win is not merely
    // CARBS beating its own crippled self. GP-EI's global acquisition stumbles into
    // cheap-good points more than CARBS's local search around the expensive
    // optimum does, so this margin is smaller than the regression-bite's, but it is
    // real and holds on a clear majority of seeds.
    assert!(
        aware_mean + 0.3 < gpei_mean,
        "cost-aware CARBS ({aware_mean:.3}) must beat plain GP-EI on perf only ({gpei_mean:.3})"
    );
    assert!(
        wins_gpei >= 20,
        "cost-aware CARBS should beat GP-EI(perf-only) on a clear majority of the {} seeds, won \
         only {wins_gpei}",
        aware_values.len()
    );

    // (d) ...and beats blind Random search by a wide margin.
    assert!(
        aware_mean + 2.0 < random_mean,
        "cost-aware CARBS ({aware_mean:.3}) must beat Random ({random_mean:.3}) by a wide margin"
    );
}

// ======================================================= 3. determinism

/// Single-worker CARBS with a fixed seed replays the entire run bit-for-bit: the
/// same sequence of `(perf, cost)` trials.
#[test]
fn carbs_is_deterministic_same_seed() {
    let problem = CostProblem::new_with_resource_bowl(2);
    let first = run_two_obj(&cost_aware(), &problem, 7, BUDGET);
    let second = run_two_obj(&cost_aware(), &problem, 7, BUDGET);
    assert_eq!(first.len(), second.len());
    for (a, b) in first.iter().zip(&second) {
        assert_eq!(a.0.to_bits(), b.0.to_bits(), "perf differs");
        assert_eq!(a.1.to_bits(), b.1.to_bits(), "cost differs");
    }
}
