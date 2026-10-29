//! The PBT oracle: prove [`Pbt`](atune_core::scheduler::Pbt) discovers a
//! hyperparameter **schedule** and beats the best fixed hyperparameter and random
//! search — the way the scheduler oracle proved the pruners.
//!
//! PBT only earns its complexity when the best hyperparameter *changes over
//! training*. The [`ScheduleProblem`](atune_bench::pbt_bench::ScheduleProblem) is
//! deliberately nonstationary: the optimal learning rate falls over the run, so
//! no single fixed value can reach the optimum but a decreasing **schedule** can.
//! Every assertion here drives the **real study loop** with the real `Pbt`
//! scheduler — the [`Fork`](atune_core::scheduler::Decision::Fork) path, the
//! checkpoint-reference hand-off and the recorded lineage — so a broken PBT (one
//! that stops exploiting, or explores the wrong way) fails a specific assertion,
//! not a vague one.
//!
//! # Determinism honesty
//!
//! The run is single-worker with a fixed seed, so the whole population
//! trajectory, the winner and its lineage are **reproducible bit-for-bit on a
//! given platform** ([`pbt_is_deterministic_same_seed_same_population`]). The
//! reward and the log-scaled sampler use `libm` transcendentals (`log10`,
//! `powf`, `ln`/`exp`), and bit-exactness is a per-platform property
//! (`docs/concepts/determinism.md`) — so the *headline* claims below are asserted
//! as **margins and directions with tolerance**, robust to a last-ULP wobble,
//! rather than as exact goldens. That is the same tolerance stance the design
//! reserves for the faer-backed numeric paths.

#![expect(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    reason = "an integration test may unwrap and casts a tiny schedule length to `f64`"
)]
#![allow(
    clippy::float_cmp,
    reason = "an integration test compares exact constants"
)]

use atune_bench::pbt_bench::{Member, ScheduleProblem};
use atune_core::scheduler::Pbt;
use std::collections::HashMap;

/// The study seed the oracle is pinned to. Single-worker + this seed fixes the
/// whole trajectory; a different seed is a different (still valid) run.
const SEED: u64 = 3;

/// The trial budget — 120 single-segment trials. Enough for a lineage to train
/// the full six-segment schedule and for random search to get a fair 20 schedules
/// (`120 / 6`) at a matched budget.
const BUDGET: u64 = 120;

/// The problem the whole oracle runs against (the tuned default).
fn problem() -> ScheduleProblem {
    ScheduleProblem::default()
}

/// The tuned PBT scheduler.
fn pbt() -> Pbt {
    atune_bench::pbt_bench::tuned_pbt().unwrap()
}

// ======================================= 1. PBT beats the best fixed hyperparam

/// The headline. On a problem where the optimal learning rate falls over
/// training, PBT's exploit-and-explore discovers a **decreasing schedule** whose
/// total return clears the best **fixed** learning rate — swept over a dense grid
/// — by a real margin, and lands near the (unreachable) ideal schedule ceiling.
#[test]
fn pbt_discovers_a_schedule_and_beats_the_best_fixed_hyperparameter() {
    let problem = problem();
    let report = atune_bench::pbt_bench::run_pbt(&problem, &pbt(), BUDGET, SEED).unwrap();

    // The strong fixed baseline: the best of 400 log-spaced fixed learning rates,
    // each run over the whole schedule. And the ceiling a perfect schedule hits.
    let (_, best_fixed) = problem.best_fixed(400, SEED);
    let ideal = problem.ideal_schedule_total(SEED);

    // The problem really is schedule-dependent: the ideal schedule strictly beats
    // the best fixed value (otherwise the whole test would be vacuous).
    assert!(
        ideal > best_fixed + 8.0,
        "the problem must be schedule-dependent: ideal {ideal:.2} vs best fixed {best_fixed:.2}"
    );

    // PBT beats the best fixed hyperparameter by a real margin.
    let margin = report.best_progress - best_fixed;
    assert!(
        margin >= 7.0,
        "PBT ({:.2}) must beat the best fixed hyperparameter ({best_fixed:.2}) by a real margin, \
         got {margin:.2}",
        report.best_progress
    );

    // And it climbs most of the way to the ideal schedule ceiling.
    assert!(
        report.best_progress > 0.9 * ideal,
        "PBT ({:.2}) should reach near the ideal schedule ceiling ({ideal:.2})",
        report.best_progress
    );

    // A pinned baseline band (regression guard, tolerant of cross-platform ULP
    // wobble): a PBT that stops exploiting collapses far below this, a PBT that
    // explores the wrong way falls below the fixed baseline.
    assert!(
        (PBT_BEST_LOW..=PBT_BEST_HIGH).contains(&report.best_progress),
        "PBT best {:.2} outside the pinned band [{PBT_BEST_LOW}, {PBT_BEST_HIGH}] — a real change, \
         review it",
        report.best_progress
    );

    // A full schedule was actually trained (some lineage reached every segment).
    assert!(
        report.max_depth >= problem.segments,
        "a lineage must train the whole schedule: max depth {} < {} segments",
        report.max_depth,
        problem.segments
    );
    assert!(
        report.forks >= 20,
        "PBT must fork repeatedly, got {}",
        report.forks
    );
    assert_eq!(
        report.members.len(),
        usize::try_from(BUDGET).unwrap(),
        "every budgeted trial ran"
    );
}

/// The pinned PBT best band for [`pbt_discovers_a_schedule_and_beats_the_best_fixed_hyperparameter`].
///
/// Measured `58.20` at this seed/budget (ideal `60.23`, best fixed `47.54`). The
/// band is generous enough to absorb a last-ULP transcendental wobble across
/// platforms, yet tight enough that a regression which stops PBT exploiting
/// (best collapses toward a single segment's `~10`) or explores the wrong way
/// (best drops below the fixed `~47`) fails. Change it only alongside a
/// deliberate PBT or problem change, reviewing the diff.
const PBT_BEST_LOW: f64 = 55.0;
/// The upper edge of the pinned band — just above the ideal ceiling, so a bug
/// that inflates the objective is caught too.
const PBT_BEST_HIGH: f64 = 60.5;

// ======================================= 2. PBT beats random search, matched

/// PBT's *directed* exploit-and-explore beats *blind* random search over the same
/// schedule space at a matched total budget: random search evaluates
/// `BUDGET / segments` full random schedules, PBT spends the same segments guiding
/// its population. The margin is the assertion.
#[test]
fn pbt_beats_random_search_at_matched_budget() {
    let problem = problem();
    let report = atune_bench::pbt_bench::run_pbt(&problem, &pbt(), BUDGET, SEED).unwrap();
    let random = atune_bench::pbt_bench::random_search_best(&problem, BUDGET, SEED);

    // Random search over schedules does beat the best *fixed* value (a lucky
    // schedule can), so this is a genuine, harder-than-fixed baseline...
    let (_, best_fixed) = problem.best_fixed(400, SEED);
    assert!(
        random > best_fixed,
        "random schedule search ({random:.2}) should clear the best fixed value ({best_fixed:.2})"
    );

    // ...and PBT still beats it by a real margin.
    let margin = report.best_progress - random;
    assert!(
        margin >= 4.0,
        "PBT ({:.2}) must beat matched-budget random search ({random:.2}) by a real margin, got \
         {margin:.2}",
        report.best_progress
    );
}

// ======================================= 3. the winning lineage shows the schedule

/// The winning member's lineage is the discovered schedule made inspectable: a
/// non-trivial chain of exploits whose learning rate falls from a high value
/// early to a low value late — the direction the nonstationary problem rewards.
#[test]
fn the_winning_lineage_shows_the_discovered_schedule() {
    let problem = problem();
    let report = atune_bench::pbt_bench::run_pbt(&problem, &pbt(), BUDGET, SEED).unwrap();

    // The lineage is non-trivial: the winner is a fork of a chain that trained the
    // whole schedule (at least one exploit happened along it).
    let chain = report.winning_chain();
    assert!(
        chain.len() >= problem.segments as usize,
        "the winning lineage must span the whole schedule: chain length {} < {}",
        chain.len(),
        problem.segments
    );
    let by_number: HashMap<u64, &Member> = report.members.iter().map(|m| (m.number, m)).collect();
    // The chain's root is a genuine root (no parent); the winner is a fork.
    assert!(
        by_number[&chain[0]].parent.is_none(),
        "the lineage root is a sampled root trial, not a fork"
    );
    let winner = by_number[report.winning_chain().last().unwrap()];
    assert!(
        winner.parent.is_some(),
        "the winning member is a fork (an exploit child)"
    );
    assert_eq!(winner.number, report.best_number);

    // The schedule PBT discovered: one learning rate per segment along the chain.
    let schedule = &report.discovered_schedule;
    assert_eq!(
        schedule.len(),
        chain.len(),
        "the schedule is the chain's learning rates"
    );
    assert!(schedule.len() >= problem.segments as usize);

    // Every step is a genuine perturbation: no two consecutive members share a
    // learning rate (explore changed it each time — the surviving line carries
    // perturbed values, not an inherited constant).
    for pair in schedule.windows(2) {
        assert_ne!(
            pair[0], pair[1],
            "each exploit-and-explore step perturbs the learning rate"
        );
    }

    // The rewarded direction: high learning rate early, low late.
    let (first, last) = (schedule[0], *schedule.last().unwrap());
    assert!(
        first > last,
        "the schedule must fall over training (high lr early, low late): {first:.4} -> {last:.4}"
    );
    assert!(
        first / last >= 4.0,
        "the fall must be substantial (multiple exploit steps), got a factor of {:.1}",
        first / last
    );
    assert!(
        first > 0.05,
        "the schedule starts with a high learning rate: {first:.4}"
    );
    assert!(last < 0.02, "and ends with a low one: {last:.4}");

    // It is (all but at most one step) monotone decreasing — it tracks the
    // optimum down, not a random walk.
    let decreasing = schedule.windows(2).filter(|p| p[1] <= p[0]).count();
    assert!(
        decreasing + 1 >= schedule.len() - 1,
        "the discovered schedule must be essentially monotone decreasing ({decreasing} of {} steps)",
        schedule.len() - 1
    );

    // The discovered schedule's slope tracks the problem's own optimum slope: the
    // average log10 step is negative and near the problem's per-segment shift.
    let slope = (last.log10() - first.log10()) / (schedule.len() as f64 - 1.0);
    assert!(
        slope < 0.0,
        "the schedule descends in log space: slope {slope:.3}"
    );
    assert!(
        slope < -0.4 * problem.shift && slope > -1.8 * problem.shift,
        "the schedule slope ({slope:.3}) tracks the optimum slope (-{:.3})",
        problem.shift
    );
}

// ======================================= 4. determinism is pinned

/// Single-worker PBT with a fixed seed replays the entire run: the same
/// population, the same winner, the same lineage and the same discovered schedule
/// — bit-for-bit on this platform. Pinned so a nondeterminism regression fails the
/// build.
#[test]
fn pbt_is_deterministic_same_seed_same_population() {
    let problem = problem();
    let first = atune_bench::pbt_bench::run_pbt(&problem, &pbt(), BUDGET, SEED).unwrap();
    let second = atune_bench::pbt_bench::run_pbt(&problem, &pbt(), BUDGET, SEED).unwrap();
    assert_eq!(first, second, "single-worker PBT must be reproducible");
    // Spell out the load-bearing pieces, so a regression names itself.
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

// ======================================= 5. exploit is load-bearing

/// Turning **off** exploitation (no member ever forks) is catastrophic on this
/// problem: without exploit no lineage can carry progress forward, so no schedule
/// is ever assembled — every trial stays a depth-one root and the best result
/// collapses far below even the best fixed hyperparameter. This is the direct
/// regression sentinel for "PBT stopped exploiting": the exploit is what buys the
/// win.
#[test]
fn without_exploit_pbt_cannot_assemble_a_schedule() {
    let problem = problem();

    // `bottom_fraction = 0` disables the exploit quantile — PBT answers `Continue`
    // to every report, so it never forks.
    let no_exploit = Pbt::try_new(1).unwrap().with_bottom_fraction(0.0);
    let starved = atune_bench::pbt_bench::run_pbt(&problem, &no_exploit, BUDGET, SEED).unwrap();

    assert_eq!(
        starved.forks, 0,
        "with exploiting disabled, PBT never forks"
    );
    assert_eq!(
        starved.max_depth, 1,
        "so no lineage deepens past a single segment"
    );

    let (_, best_fixed) = problem.best_fixed(400, SEED);
    assert!(
        starved.best_progress < best_fixed,
        "without exploit ({:.2}) PBT cannot even match a fixed hyperparameter ({best_fixed:.2})",
        starved.best_progress
    );

    // And exploit turned back on wins by a wide margin over the starved run — the
    // whole value of the fork machinery, quantified.
    let exploited = atune_bench::pbt_bench::run_pbt(&problem, &pbt(), BUDGET, SEED).unwrap();
    assert!(
        exploited.best_progress > starved.best_progress + 30.0,
        "exploit-and-explore ({:.2}) must dominate the no-exploit run ({:.2})",
        exploited.best_progress,
        starved.best_progress
    );
}

// ======================================= 6. report accessors

/// The report's derived accessors agree with its raw members, exercised so they
/// do not rot.
#[test]
fn report_accessors_agree_with_the_members() {
    let problem = problem();
    let report = atune_bench::pbt_bench::run_pbt(&problem, &pbt(), BUDGET, SEED).unwrap();

    // The best member is the one with the highest progress.
    let best = report.members.iter().max_by(|a, b| {
        a.progress
            .partial_cmp(&b.progress)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    assert_eq!(report.best_progress, best.unwrap().progress);

    // The winning chain ends at the winner and its links are consistent parents.
    let chain = report.winning_chain();
    assert_eq!(*chain.last().unwrap(), report.best_number);
    let by_number: HashMap<u64, &Member> = report.members.iter().map(|m| (m.number, m)).collect();
    for pair in chain.windows(2) {
        assert_eq!(
            by_number[&pair[1]].parent,
            Some(pair[0]),
            "each chain step is a real parent link"
        );
    }
    // Forks are exactly the members that record a parent.
    assert_eq!(
        report.forks,
        report.members.iter().filter(|m| m.parent.is_some()).count()
    );
}

/// PBT beats the best fixed hyperparameter **across many seeds**, not just the
/// pinned one — the answer to "is the headline a cherry-pick?".
///
/// The single-seed tests above pin an exact, reproducible trajectory; this one
/// establishes that the win generalizes. Over a sweep of seeds PBT clears the
/// best fixed learning rate on the large majority of them (it is a stochastic
/// search, so an occasional unlucky seed is expected — the point is that the win
/// is the rule, not the exception).
#[test]
fn pbt_beats_the_best_fixed_hyperparameter_on_most_seeds() {
    let problem = problem();
    let pbt = pbt();
    let n: u64 = 12;
    let mut wins = 0_u64;
    for seed in 1..=n {
        let report = atune_bench::pbt_bench::run_pbt(&problem, &pbt, BUDGET, seed).unwrap();
        let (_, best_fixed) = problem.best_fixed(400, seed);
        if report.best_progress > best_fixed {
            wins += 1;
        }
    }
    assert!(
        wins >= 10,
        "PBT should beat the best fixed hyperparameter on the large majority of \
         seeds; won only {wins}/{n} — a real regression, review it"
    );
}
