//! The scheduler oracle: validate the pruners on **simulated learning curves**,
//! asserting *which* trials were pruned and *why* — not merely that pruning
//! happened.
//!
//! A pruner that stops a would-have-won trial still "runs"; the whole point of
//! this test is to catch that. Every scenario here is a hand-constructed set of
//! [`LearningCurve`]s whose outcome is *knowable*: the curves and the sequential
//! (single-worker) completion order fix the competitor set the scheduler sees at
//! each decision point, so the pruned set is exact and reproducible
//! (`docs/concepts/determinism.md`). This is **not** oniro: the schedulers
//! are validated on synthetic curves here, so the test needs no live training
//! run.
//!
//! The curves are **maximization** return curves (values climb), so every study
//! below is `Maximize` unless noted; the Wilcoxon case minimizes, to exercise the
//! opposite direction.

#![expect(
    clippy::cast_precision_loss,
    reason = "an integration test counts a handful of trials in `f64`"
)]

use atune_bench::{BenchReport, LabeledCurve, LearningCurve, scheduler_bench};
use atune_core::scheduler::{
    AshaPruner, HyperbandPruner, MedianPruner, NopScheduler, Patient, Scheduler, WilcoxonPruner,
};
use atune_core::study::Direction;
use std::sync::Arc;

/// A factory that builds a fresh scheduler each call — for re-running a scenario
/// under the same scheduler without sharing its (transient) live state.
type SchedulerFactory = Arc<dyn Fn() -> Arc<dyn Scheduler> + Send + Sync>;

// ============================================================= curve fixtures

/// An explicit-table curve rising through the ASHA rungs 1, 3, 9.
fn rungs(v1: f64, v3: f64, v9: f64) -> LearningCurve {
    LearningCurve::new_with_table([(1, v1), (3, v3), (9, v9)])
}

/// An explicit-table curve over the median steps 1..=5.
fn steps5(values: [f64; 5]) -> LearningCurve {
    LearningCurve::new_with_table([
        (1, values[0]),
        (2, values[1]),
        (3, values[2]),
        (4, values[3]),
        (5, values[4]),
    ])
}

// ================================================ 1. ASHA prunes right trials

/// ASHA over the rungs `[1, 3, 9]` (η = 3) on a hand-verified set:
///
/// | # | role | curve @ (1,3,9) | ASHA verdict |
/// |---|------|-----------------|--------------|
/// | 0 | anchor | 85, 86, 87 | completes (optimistic bootstrap, then top) |
/// | 1 | **winner** | 70, 80, **99** | completes — the global best at rung 9 |
/// | 2 | deceptive | **95**, 50, — | promoted at rung 1, **pruned at rung 3** |
/// | 3 | dominated | 10, 20, 30 | **pruned at rung 1** |
/// | 4 | dominated | 10, 20, 30 | **pruned at rung 1** |
///
/// The completion order (one worker) is the trial order, so trial *i* only ever
/// competes against `0..i`. Every verdict below is hand-derived from the async
/// successive-halving rule, and asserted exactly.
#[test]
fn asha_prunes_the_dominated_early_and_the_deceptive_late_and_keeps_the_winner() {
    let scenario = vec![
        LabeledCurve::new("anchor".to_owned(), rungs(85.0, 86.0, 87.0)),
        LabeledCurve::new("winner".to_owned(), rungs(70.0, 80.0, 99.0)),
        LabeledCurve::new("deceptive".to_owned(), rungs(95.0, 50.0, 50.0)),
        LabeledCurve::new("dominated".to_owned(), rungs(10.0, 20.0, 30.0)),
        LabeledCurve::new("dominated".to_owned(), rungs(10.0, 20.0, 30.0)),
    ];
    let report = scheduler_bench::run(
        Arc::new(AshaPruner::try_new(1, 27, 3).unwrap()),
        &scenario,
        Direction::Maximize,
        &[1, 3, 9],
        9,
        7,
    )
    .unwrap();

    // The winner and the anchor survive to completion; the clearly-dominated and
    // the deceptive are gone. Assert the EXACT survivor / pruned partition.
    assert_eq!(report.pruned_numbers(), vec![2, 3, 4], "exact pruned set");

    let winner = report.outcome(1).unwrap();
    assert!(!winner.pruned, "the eventual winner must never be pruned");
    assert_eq!(winner.objective_value, Some(99.0));
    assert_eq!(
        report.best_number,
        Some(1),
        "the winner is the study's best"
    );
    assert_eq!(report.best_value, Some(99.0));

    // The deceptive curve is promoted at rung 1 (its 95 is best there) but caught
    // at rung 3 once its plateau shows — pruned at step 3, adopting its rung-3
    // value as its objective.
    let deceptive = report.outcome(2).unwrap();
    assert_eq!(
        deceptive.pruned_at_step,
        Some(3),
        "deceptive caught at rung 3"
    );
    assert_eq!(deceptive.objective_value, Some(50.0));

    // The dominated curves are cut at the *first* rung — the budget win.
    for number in [3, 4] {
        let dominated = report.outcome(number).unwrap();
        assert_eq!(dominated.pruned_at_step, Some(1), "dominated cut at rung 1");
        assert_eq!(dominated.objective_value, Some(10.0));
        assert_eq!(dominated.steps_consumed, 1);
    }

    // Total resource: 9 + 9 + 3 + 1 + 1 = 23 env-steps.
    assert_eq!(report.total_steps, 23);
}

// ============================================== 2. Median prunes right trials

/// The variance-*unaware* median over steps `1..=5` (startup 5) on a set whose
/// median at every step is the flat-50 baseline:
///
/// | # | role | ASHA-free verdict |
/// |---|------|-------------------|
/// | 0–4 | baseline (flat 50) | complete (they *are* the baseline) |
/// | 5 | **winner** (55→99) | above the median at every step → completes |
/// | 6 | deceptive (90→52) | above the median at every step → **completes (not caught)** |
/// | 7–8 | dominated (flat 30) | below the median → **pruned at step 1** |
///
/// This pins two things at once: the slow-starter that ends best survives (it is
/// above the pruning percentile at the pruning steps), and the honest
/// *limitation* — a plain median **cannot** catch a deceptive curve that stays
/// above the population median, however mediocre its plateau.
#[test]
fn median_keeps_the_slow_starter_prunes_the_dominated_and_cannot_catch_the_deceptive() {
    let mut scenario = LabeledCurve::repeated("baseline", &steps5([50.0; 5]), 5);
    scenario.push(LabeledCurve::new(
        "winner".to_owned(),
        steps5([55.0, 60.0, 70.0, 85.0, 99.0]),
    ));
    scenario.push(LabeledCurve::new(
        "deceptive".to_owned(),
        steps5([90.0, 80.0, 65.0, 55.0, 52.0]),
    ));
    scenario.push(LabeledCurve::new("dominated".to_owned(), steps5([30.0; 5])));
    scenario.push(LabeledCurve::new("dominated".to_owned(), steps5([30.0; 5])));

    let report = scheduler_bench::run(
        Arc::new(MedianPruner::new().with_startup_trials(5)),
        &scenario,
        Direction::Maximize,
        &[1, 2, 3, 4, 5],
        5,
        3,
    )
    .unwrap();

    assert_eq!(
        report.pruned_numbers(),
        vec![7, 8],
        "only the dominated pruned"
    );

    // The slow-starter that ends best survives and wins.
    let winner = report.outcome(5).unwrap();
    assert!(!winner.pruned);
    assert_eq!(winner.objective_value, Some(99.0));
    assert_eq!(report.best_number, Some(5));

    // The documented limitation: a plain median does NOT catch the deceptive
    // curve, because it never drops below the population median.
    let deceptive = report.outcome(6).unwrap();
    assert!(
        !deceptive.pruned,
        "a plain median cannot catch an above-median deceptive plateau"
    );
    assert_eq!(
        deceptive.objective_value,
        Some(52.0),
        "it completes mediocre"
    );

    // The dominated trials are cut at the first step and adopt that value.
    for number in [7, 8] {
        let dominated = report.outcome(number).unwrap();
        assert_eq!(dominated.pruned_at_step, Some(1));
        assert_eq!(dominated.objective_value, Some(30.0));
    }
}

// ============================ 3. the deceptive curve — a later-rung catch

/// ASHA catches a deceptive curve at a **later** rung once enough late bloomers
/// overtake it — even though it reached the first rung as the *best* trial there.
///
/// This is the complement of [`median_keeps_the_slow_starter_prunes_the_dominated_and_cannot_catch_the_deceptive`]:
/// where the plain median (comparing to a low, mostly-mediocre population median)
/// cannot catch an above-median deceptive plateau, ASHA — which re-ranks against
/// only the trials that *reached the rung*, all of them strong — does. The two
/// tests together are the honest "deceptive curve" story: caught by successive
/// halving, missed by a naive percentile against a weak field.
#[test]
fn asha_catches_the_deceptive_plateau_at_a_later_rung() {
    // Six strong late bloomers arrive first and fill the rungs; the deceptive
    // curve arrives last, best at rung 1 but collapsed by rung 3.
    let mut scenario: Vec<LabeledCurve> = (0..6)
        .map(|_| LabeledCurve::new("late-bloomer".to_owned(), rungs(60.0, 75.0, 95.0)))
        .collect();
    scenario.push(LabeledCurve::new(
        "deceptive".to_owned(),
        rungs(95.0, 40.0, 40.0),
    ));

    let report = scheduler_bench::run(
        Arc::new(AshaPruner::try_new(1, 27, 3).unwrap()),
        &scenario,
        Direction::Maximize,
        &[1, 3, 9],
        9,
        11,
    )
    .unwrap();

    let deceptive = report.outcome(6).unwrap();
    assert!(deceptive.pruned, "ASHA catches the deceptive curve");
    assert_eq!(
        deceptive.pruned_at_step,
        Some(3),
        "caught at a later rung, not the first — it led at rung 1"
    );
    assert_eq!(
        deceptive.objective_value,
        Some(40.0),
        "its collapsed rung-3 value"
    );
    // The strong late bloomers are the survivors and the study's best.
    assert!(
        report.none_pruned("late-bloomer"),
        "the genuine trials survive"
    );
    assert_eq!(report.best_value, Some(95.0));
}

// ================================================== 4. budget saved, no regress

/// Pruning spends materially fewer resource-steps than running every trial to the
/// end, and reaches a **no-worse** best. Measured against the no-op scheduler on
/// the identical scenario (five good trials seed a high baseline, then twenty-five
/// clearly-dominated trials that the median cuts at the first step).
#[test]
fn pruning_saves_budget_without_regressing_the_best() {
    let mut scenario = LabeledCurve::repeated("good", &steps5([80.0; 5]), 4);
    scenario.push(LabeledCurve::new("winner".to_owned(), steps5([99.0; 5])));
    scenario.extend(LabeledCurve::repeated("dominated", &steps5([20.0; 5]), 25));

    let baseline = scheduler_bench::run(
        Arc::new(NopScheduler::new()),
        &scenario,
        Direction::Maximize,
        &[1, 2, 3, 4, 5],
        5,
        1,
    )
    .unwrap();
    let pruned = scheduler_bench::run(
        Arc::new(MedianPruner::new().with_startup_trials(5)),
        &scenario,
        Direction::Maximize,
        &[1, 2, 3, 4, 5],
        5,
        1,
    )
    .unwrap();

    // Exact accounting: 30 trials × 5 steps = 150 with no pruning; 5 baseline × 5
    // + 25 dominated × 1 = 50 with the median. A ≥ 3× budget reduction.
    assert_eq!(baseline.total_steps, 150, "no-op spends the full budget");
    assert_eq!(
        pruned.total_steps, 50,
        "the median cuts the dominated at step 1"
    );
    assert!(
        (pruned.total_steps as f64) < 0.4 * (baseline.total_steps as f64),
        "a real, material budget saving"
    );
    assert!(pruned.all_pruned("dominated"), "every dominated cut");

    // And the best does not regress: the winner completes under both.
    assert_eq!(baseline.best_value, Some(99.0));
    assert_eq!(
        pruned.best_value,
        Some(99.0),
        "best is not sacrificed to speed"
    );
}

// ============================================= 5. variance-awareness contrast

/// On curves that differ **only by noise**, a plain percentile prunes trials that
/// are merely momentarily behind, while the variance-aware median declines to
/// prune within a dispersion of the median. The contrast is the assertion: the
/// plain pruner cuts many, the variance-aware one cuts far fewer, on the
/// identical noisy population.
#[test]
fn variance_aware_median_ignores_the_noise_a_plain_percentile_prunes() {
    // Thirty trials, all the SAME flat trend at 50 with ±8 noise; only the
    // per-trial noise realization differs (the driver keys it on the trial
    // number), so nothing here is genuinely better or worse than anything else.
    let scenario =
        LabeledCurve::repeated("noise", &LearningCurve::new_with_noisy_flat(50.0, 8.0), 30);
    let steps = [1, 2, 3, 4, 5];
    let count = |scheduler: Arc<dyn Scheduler>| {
        scheduler_bench::run(scheduler, &scenario, Direction::Maximize, &steps, 5, 20)
            .unwrap()
            .pruned_count()
    };

    // The naive percentile prunes almost every trial that dips below the median
    // at any of the five steps — pure noise, cut wholesale.
    let plain = count(Arc::new(MedianPruner::new().with_startup_trials(8)));
    // The variance-aware median, with kappa scaled to span the ±8 noise band
    // (a gap must exceed ~2.5 dispersions to prune), leaves that same noise
    // essentially untouched.
    let robust = count(Arc::new(
        MedianPruner::new_with_variance_aware()
            .with_startup_trials(8)
            .with_kappa(2.5),
    ));

    assert!(
        plain >= 15,
        "a naive percentile prunes pure noise aggressively (got {plain})"
    );
    assert!(
        robust <= 3,
        "the variance-aware median leaves pure noise essentially untouched (got {robust})"
    );
    assert!(
        robust * 5 <= plain,
        "and prunes far fewer than the plain percentile: plain {plain}, robust {robust}"
    );
}

// =================================================== 6. determinism is pinned

/// The whole bench is reproducible: the same seed prunes the same trials, for
/// every real scheduler. Pinned so a nondeterminism regression fails the build.
#[test]
fn scheduling_is_deterministic_same_seed_same_pruned_set() {
    let scenario = vec![
        LabeledCurve::new("anchor".to_owned(), rungs(85.0, 86.0, 87.0)),
        LabeledCurve::new("winner".to_owned(), rungs(70.0, 80.0, 99.0)),
        LabeledCurve::new("deceptive".to_owned(), rungs(95.0, 50.0, 50.0)),
        LabeledCurve::new("dominated".to_owned(), rungs(10.0, 20.0, 30.0)),
        LabeledCurve::new("dominated".to_owned(), rungs(10.0, 20.0, 30.0)),
    ];
    let schedulers: Vec<(&str, SchedulerFactory)> = vec![
        (
            "asha",
            Arc::new(|| Arc::new(AshaPruner::try_new(1, 27, 3).unwrap()) as Arc<dyn Scheduler>),
        ),
        (
            "hyperband",
            Arc::new(|| {
                Arc::new(HyperbandPruner::try_new(1, 27, 3).unwrap()) as Arc<dyn Scheduler>
            }),
        ),
        (
            "median",
            Arc::new(|| Arc::new(MedianPruner::new().with_startup_trials(2)) as Arc<dyn Scheduler>),
        ),
    ];
    for (name, make) in schedulers {
        let first = scheduler_bench::run(make(), &scenario, Direction::Maximize, &[1, 3, 9], 9, 55)
            .unwrap();
        let second =
            scheduler_bench::run(make(), &scenario, Direction::Maximize, &[1, 3, 9], 9, 55)
                .unwrap();
        assert_eq!(first, second, "{name} is not reproducible");
    }
}

// ======================== 7. pruned objective = last intermediate, end to end

/// The pruned-adopts-last-intermediate rule (`docs/concepts/study-and-trial.md`),
/// verified through the whole study — the value is read back from storage, not
/// asserted on a hand-built trial.
#[test]
fn a_pruned_trials_objective_is_its_last_intermediate_value_end_to_end() {
    let scenario = vec![
        LabeledCurve::new("anchor".to_owned(), rungs(85.0, 86.0, 87.0)),
        LabeledCurve::new("winner".to_owned(), rungs(70.0, 80.0, 99.0)),
        // A curve that reports a DISTINCT value at each rung, so "last
        // intermediate" is unambiguous: it is caught at rung 3, where it reported
        // 44 — not its rung-1 value 96, and not the 42 it never reached at rung 9.
        LabeledCurve::new("faller".to_owned(), rungs(96.0, 44.0, 42.0)),
        LabeledCurve::new("dominated".to_owned(), rungs(10.0, 20.0, 30.0)),
    ];
    let report = scheduler_bench::run(
        Arc::new(AshaPruner::try_new(1, 27, 3).unwrap()),
        &scenario,
        Direction::Maximize,
        &[1, 3, 9],
        9,
        7,
    )
    .unwrap();

    let faller = report.outcome(2).unwrap();
    assert_eq!(faller.pruned_at_step, Some(3));
    assert_eq!(
        faller.objective_value,
        Some(44.0),
        "the objective is the value AT the prune step, not before or after"
    );
    assert_ne!(faller.objective_value, Some(faller.would_be_final));
}

// ================================================== 8. Hyperband end to end

/// Hyperband splits trials across `crc32`-assigned brackets and prunes within
/// each. On a dominated-heavy population it still saves budget over the no-op and
/// never regresses the best, deterministically.
#[test]
fn hyperband_prunes_deterministically_and_saves_budget() {
    let mut scenario = vec![LabeledCurve::new(
        "winner".to_owned(),
        rungs(70.0, 85.0, 99.0),
    )];
    scenario.extend(LabeledCurve::repeated(
        "dominated",
        &rungs(5.0, 6.0, 7.0),
        23,
    ));

    let hb = || Arc::new(HyperbandPruner::try_new(1, 27, 3).unwrap()) as Arc<dyn Scheduler>;
    let steps = [1, 3, 9];
    let report = scheduler_bench::run(hb(), &scenario, Direction::Maximize, &steps, 9, 4).unwrap();
    let baseline = scheduler_bench::run(
        Arc::new(NopScheduler::new()),
        &scenario,
        Direction::Maximize,
        &steps,
        9,
        4,
    )
    .unwrap();

    assert!(report.pruned_count() > 0, "Hyperband prunes the dominated");
    assert!(
        report.total_steps < baseline.total_steps,
        "and saves budget: {} < {}",
        report.total_steps,
        baseline.total_steps
    );
    assert_eq!(report.best_value, baseline.best_value, "best is preserved");
    // Determinism.
    let again = scheduler_bench::run(hb(), &scenario, Direction::Maximize, &steps, 9, 4).unwrap();
    assert_eq!(report, again);
}

// ================================================== 9. Wilcoxon (its contract)

/// The Wilcoxon pruner's honest use: each report is an **independent, comparable
/// sub-evaluation**, not a point on a learning curve (see the pruner's own docs).
/// A consistently-worse trial is pruned versus the incumbent; a
/// statistically-equal one is not. Minimizing, to exercise the opposite
/// direction.
#[test]
fn wilcoxon_prunes_a_consistently_worse_trial_but_not_an_equal_one() {
    let per_step = |values: [f64; 8]| {
        LearningCurve::new_with_table((0..8usize).map(|s| (s as u64, values[s])))
    };
    let scenario = vec![
        // The incumbent: eight sub-evaluations at 0.0 (a perfect minimizer).
        LabeledCurve::new("incumbent".to_owned(), per_step([0.0; 8])),
        // Consistently worse across the eight paired sub-evaluations.
        LabeledCurve::new(
            "worse".to_owned(),
            per_step([0.5, 0.7, 0.2, 0.9, 0.3, 0.1, 0.4, 0.8]),
        ),
        // Statistically identical to the incumbent.
        LabeledCurve::new("equal".to_owned(), per_step([0.0; 8])),
    ];
    let report = scheduler_bench::run(
        Arc::new(WilcoxonPruner::new().with_min_pairs(5)),
        &scenario,
        Direction::Minimize,
        &[0, 1, 2, 3, 4, 5, 6, 7],
        7,
        0,
    )
    .unwrap();

    assert!(
        report.outcome(1).unwrap().pruned,
        "a significantly worse trial is pruned"
    );
    assert!(
        !report.outcome(2).unwrap().pruned,
        "a trial tied with the incumbent is never pruned"
    );
}

// =================================================== 10. Patient decorator

/// [`Patient`] over a bare pruner suppresses the early prunes the inner rule would
/// make on a noisy curve until a trial has gone `patience` reports without
/// improving — so it prunes strictly fewer trials than the bare pruner on the same
/// noisy population.
#[test]
fn patient_suppresses_early_prunes_that_a_bare_pruner_would_make() {
    let scenario = LabeledCurve::repeated(
        "noise",
        &LearningCurve::new_with_noisy(100.0, 0.3, 10.0),
        24,
    );
    let steps = [1, 2, 3, 4, 5];

    let bare = scheduler_bench::run(
        Arc::new(MedianPruner::new().with_startup_trials(5)),
        &scenario,
        Direction::Maximize,
        &steps,
        5,
        31,
    )
    .unwrap();
    let patient = scheduler_bench::run(
        Arc::new(Patient::new(
            4,
            Arc::new(MedianPruner::new().with_startup_trials(5)),
        )),
        &scenario,
        Direction::Maximize,
        &steps,
        5,
        31,
    )
    .unwrap();

    assert!(bare.pruned_count() > 0, "the bare median prunes noise");
    assert!(
        patient.pruned_count() < bare.pruned_count(),
        "Patient dampens the early pruning: bare {}, patient {}",
        bare.pruned_count(),
        patient.pruned_count()
    );
}

// ============================ 11. steps-consumed baseline across schedulers

/// A compact regression baseline: the total resource each scheduler spends on one
/// shared scenario. Pinning these exact numbers means a change that makes a pruner
/// stop pruning (ASHA's total creeping back toward the no-op's) fails the build.
#[test]
fn steps_consumed_per_scheduler_is_pinned() {
    let mut scenario = vec![
        LabeledCurve::new("winner".to_owned(), rungs(70.0, 85.0, 99.0)),
        LabeledCurve::new("anchor".to_owned(), rungs(80.0, 82.0, 84.0)),
    ];
    scenario.extend(LabeledCurve::repeated(
        "dominated",
        &rungs(10.0, 15.0, 20.0),
        6,
    ));

    let steps = [1, 3, 9];
    let total = |scheduler: Arc<dyn Scheduler>| -> u64 {
        scheduler_bench::run(scheduler, &scenario, Direction::Maximize, &steps, 9, 8)
            .unwrap()
            .total_steps
    };

    let nop = total(Arc::new(NopScheduler::new()));
    let asha = total(Arc::new(AshaPruner::try_new(1, 27, 3).unwrap()));

    // 8 trials × 9 steps with no pruning.
    assert_eq!(nop, 72, "no-op spends the full budget");
    // ASHA prunes the six dominated at the first rungs; pinned exactly.
    assert_eq!(asha, ASHA_TOTAL_STEPS, "ASHA's resource budget is pinned");
    assert!(asha < nop, "and it is a real saving");
}

/// The pinned ASHA resource total for [`steps_consumed_per_scheduler_is_pinned`].
///
/// The two good trials run the full ladder (9 + 9 = 18) and the six dominated
/// are each cut at the first rung (6 × 1), for 24 env-steps against the no-op's
/// 72. Change this only alongside a deliberate scheduler change, reviewing the
/// diff — a regression that makes ASHA stop pruning drives it back toward 72.
const ASHA_TOTAL_STEPS: u64 = 24;

/// A helper the report exposes, exercised so it does not rot.
#[test]
fn report_accessors_agree_with_the_outcomes() {
    let scenario = vec![
        LabeledCurve::new("winner".to_owned(), rungs(70.0, 80.0, 99.0)),
        LabeledCurve::new("dominated".to_owned(), rungs(10.0, 20.0, 30.0)),
        LabeledCurve::new("dominated".to_owned(), rungs(10.0, 20.0, 30.0)),
    ];
    let report: BenchReport = scheduler_bench::run(
        Arc::new(AshaPruner::try_new(1, 27, 3).unwrap()),
        &scenario,
        Direction::Maximize,
        &[1, 3, 9],
        9,
        7,
    )
    .unwrap();
    assert_eq!(report.pruned_count(), report.pruned_numbers().len());
    assert_eq!(report.with_label("dominated").len(), 2);
    assert!(report.none_pruned("winner"));
}
