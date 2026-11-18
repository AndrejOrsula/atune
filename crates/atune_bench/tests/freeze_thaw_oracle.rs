//! The `FreezeThaw` oracle — the acceptance that the study loop's Pause/Resume
//! seam executes end to end.
//!
//! [`FreezeThaw`](atune_core::scheduler::FreezeThaw) is the first scheduler that
//! emits [`Decision::Pause`](atune_core::scheduler::Decision::Pause) and
//! [`Command::ResumeTrial`](atune_core::scheduler::Command::ResumeTrial), both
//! long wired into the study loop but never before produced by a built-in
//! scheduler. This oracle drives the **real** [`Study`](atune_core::study::Study)
//! loop over synthetic learning curves and asserts three things:
//!
//! 1. **The exact frozen and thawed sets** ("the exact set, not just 'it
//!    paused'"). Over a hand-designed scenario — a deceptive fast-starter, a
//!    noisy slow-blooming winner and moderate anchors — the scheduler must
//!    pause exactly the trials whose extrapolated asymptote is not competitive,
//!    resume exactly the promising frozen one, and let it reach the top from
//!    its checkpoint. A paused trial ends `Paused` keeping its checkpoint; the
//!    resumed trial continues past its pause step rather than restarting.
//! 2. **Budget saving over a seed sweep** (a claim is a distribution).
//!    Freeze-thaw spends fewer resource-units than running every trial to
//!    completion, asserted over a wide seed sweep with the quality margin
//!    measured and printed — never a single lucky seed.
//! 3. **Determinism**: the same seeds decide identically.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    reason = "an integration oracle may unwrap, casts tiny step counts, and prints margins"
)]

use atune_bench::freeze_thaw_bench;
use atune_bench::freeze_thaw_bench::FreezeThawReport;
use atune_bench::synthetic::{LabeledCurve, LearningCurve};
use atune_core::scheduler::{FreezeThaw, NopScheduler};
use atune_core::study::Direction;
use atune_core::trial::TrialState;
use std::sync::Arc;

/// The hand-designed seam scenario, in trial-number order.
///
/// - `#0`, `#3` **mid** anchors: rise fast to `0.75` and complete, forming the
///   incumbent bar the field is judged against.
/// - `#1` **slow-blooming winner**: a noisy, slow rise toward `0.98`. Its early
///   four points extrapolate *below* the anchors (so it is frozen), but with real
///   fit uncertainty (the noise), so the acquisition `ĉ + κ·σ̂` marks it as worth
///   a slot — it is the one trial thawed, and once resumed it reaches the top.
/// - `#2`, `#4` **deceptive**: rise fast to a low `0.50` plateau. Their
///   extrapolation is confidently mediocre, so they are frozen *and stay frozen*
///   — freeze-thaw does not spend a slot on a trial behind on its best case.
fn seam_curves() -> Vec<LabeledCurve> {
    vec![
        LabeledCurve::new("mid".to_owned(), LearningCurve::new_with_deceptive(0.75)),
        LabeledCurve::new(
            "slow_win".to_owned(),
            LearningCurve::new_with_noisy(0.98, 0.10, 0.15),
        ),
        LabeledCurve::new(
            "deceptive".to_owned(),
            LearningCurve::new_with_deceptive(0.50),
        ),
        LabeledCurve::new("mid".to_owned(), LearningCurve::new_with_deceptive(0.75)),
        LabeledCurve::new(
            "deceptive".to_owned(),
            LearningCurve::new_with_deceptive(0.50),
        ),
    ]
}

fn run_seam() -> FreezeThawReport {
    freeze_thaw_bench::run(
        Arc::new(FreezeThaw::try_new(1).unwrap().with_kappa(4.0)),
        &seam_curves(),
        Direction::Maximize,
        12,
        7,
    )
    .unwrap()
}

/// The exact frozen and thawed sets through the real loop.
#[test]
fn freeze_thaw_freezes_and_thaws_the_exact_sets() {
    let report = run_seam();

    // The EXACT set of trials paused: the slow-blooming winner (frozen early on
    // few points) and the two deceptive trials.
    assert_eq!(
        report.paused_numbers(),
        vec![1, 2, 4],
        "the exact frozen set: the mis-judged slow winner and both deceptive trials"
    );
    // The EXACT set of trials resumed: only the promising slow winner is thawed;
    // the deceptive trials, confidently behind the incumbent, are left frozen.
    assert_eq!(
        report.resumed_numbers(),
        vec![1],
        "the exact thawed set: only the promising frozen trial is resumed"
    );

    // A paused-and-never-thawed trial ends `Paused` (non-terminal, resumable) and
    // keeps its checkpoint reference.
    assert_eq!(report.still_paused_numbers(), vec![2, 4]);
    for number in [2, 4] {
        let outcome = report.outcome(number).unwrap();
        assert_eq!(outcome.state, TrialState::Paused);
        assert!(
            outcome.latest_checkpoint_step.is_some(),
            "a frozen trial keeps its checkpoint reference"
        );
    }

    // The thawed winner CONTINUED from its checkpoint: it was frozen at an early
    // step, resumed, and ran on to the final step (never restarting at zero).
    let winner = report.outcome(1).unwrap();
    assert_eq!(
        winner.state,
        TrialState::Complete,
        "the thawed winner finishes"
    );
    assert!(winner.resumed, "and it was genuinely resumed");
    let pause_step = *winner.paused_at.iter().max().unwrap();
    assert!(
        winner.steps_consumed > pause_step,
        "the resumed trial continued past its pause step {pause_step} to {}, not restarted",
        winner.steps_consumed
    );
    assert_eq!(winner.latest_checkpoint_step, Some(12));

    // And it reaches the top: the resumed slow winner is the study's best trial,
    // ahead of the mid anchors it was frozen behind.
    assert_eq!(
        report.best_number,
        Some(1),
        "the thawed winner reaches the top"
    );
    let mid = report.outcome(0).unwrap().value.unwrap();
    assert!(
        report.best_value.unwrap() > mid,
        "the resumed winner ({:?}) beats the anchor it was frozen behind ({mid})",
        report.best_value
    );

    // Freeze-thaw spent less than running all five trials to step 12 (= 60).
    assert!(
        report.total_steps < 60,
        "freezing shrinks the budget: {} < 60",
        report.total_steps
    );
}

/// Error injection — the exact-set assertion must *bite*. A scheduler that
/// froze nothing (the no-op) fails it, so the test is not vacuously green.
#[test]
fn a_scheduler_that_freezes_nothing_fails_the_exact_set() {
    let report = freeze_thaw_bench::run(
        Arc::new(NopScheduler::new()),
        &seam_curves(),
        Direction::Maximize,
        12,
        7,
    )
    .unwrap();
    // Naming the offenders separates "one stray pause" from "the no-op is not a
    // no-op at all", which want different investigations.
    assert!(
        report.paused_numbers().is_empty(),
        "nop freezes nothing, but paused {:?}",
        report.paused_numbers()
    );
    assert!(
        report.resumed_numbers().is_empty(),
        "nop thaws nothing, but resumed {:?}",
        report.resumed_numbers()
    );
    assert_eq!(report.total_steps, 60, "and spends the full budget");
}

/// The sweep scenario: three winners interleaved with five deceptive trials, all
/// noisy so the study seed changes every realization.
fn sweep_curves() -> Vec<LabeledCurve> {
    let pattern = [
        ("win", 0.95, 0.9),
        ("dec", 0.55, 2.0),
        ("dec", 0.55, 2.0),
        ("win", 0.95, 0.6),
        ("dec", 0.55, 2.0),
        ("dec", 0.55, 2.0),
        ("win", 0.95, 0.4),
        ("dec", 0.55, 2.0),
    ];
    pattern
        .into_iter()
        .map(|(label, asymptote, rate)| {
            LabeledCurve::new(
                label.to_owned(),
                LearningCurve::new_with_noisy(asymptote, rate, 0.05),
            )
        })
        .collect()
}

/// Budget saving is a distribution, not a seed.
///
/// The headline claim freeze-thaw actually earns is **budget**: it reaches a
/// comparable best while spending fewer resource-units than running every trial
/// to completion. That is a *mechanical* property (a frozen trial reports fewer
/// steps, and a resume never re-runs steps it already did), so it holds on every
/// seed; the quality is asserted only in the form that survives the sweep, with
/// the margin measured and printed (`docs/project/contributing.md#numerical-validation`).
#[test]
fn freeze_thaw_saves_budget_over_a_seed_sweep() {
    let curves = sweep_curves();
    let n_seeds = 64_u64;

    let mut ft_total = 0_u64;
    let mut nop_total = 0_u64;
    let mut all_le = true;
    let mut strict_savings = 0_u64;
    let mut quality_within = 0_u64;
    let mut worst_quality_gap = f64::NEG_INFINITY;

    for seed in 0..n_seeds {
        let ft = freeze_thaw_bench::run(
            Arc::new(FreezeThaw::try_new(1).unwrap().with_kappa(2.0)),
            &curves,
            Direction::Maximize,
            12,
            seed,
        )
        .unwrap();
        let nop = freeze_thaw_bench::run(
            Arc::new(NopScheduler::new()),
            &curves,
            Direction::Maximize,
            12,
            seed,
        )
        .unwrap();

        ft_total += ft.total_steps;
        nop_total += nop.total_steps;
        all_le &= ft.total_steps <= nop.total_steps;
        if ft.total_steps < nop.total_steps {
            strict_savings += 1;
        }
        let gap = nop.best_value.unwrap() - ft.best_value.unwrap();
        worst_quality_gap = worst_quality_gap.max(gap);
        if gap <= 0.10 {
            quality_within += 1;
        }
    }

    let mean_saving = 100.0 * (nop_total - ft_total) as f64 / nop_total as f64;
    println!(
        "FreezeThaw seed sweep: seeds={n_seeds} strict_savings={strict_savings}/{n_seeds} \
         ft_total={ft_total} nop_total={nop_total} mean_saving={mean_saving:.1}% \
         quality_within_0.10={quality_within}/{n_seeds} worst_quality_gap={worst_quality_gap:.4}"
    );

    // HARD, mechanical, every seed: freeze-thaw never spends more than running
    // all trials to completion (a frozen trial reports fewer steps; a resume
    // never re-runs a step).
    assert!(
        all_le,
        "freeze-thaw never spends more resource than the no-op baseline"
    );
    // Strict saving on the overwhelming majority (measured 64/64) — a threshold
    // with headroom below the population (`docs/project/contributing.md#numerical-validation`).
    assert!(
        strict_savings >= (n_seeds * 9) / 10,
        "freeze-thaw strictly saves budget on ≥90% of seeds (measured {strict_savings}/{n_seeds})"
    );
    // A real aggregate margin (measured ≈37%): assert well below it.
    assert!(
        mean_saving > 20.0,
        "the mean resource saving is substantial (measured {mean_saving:.1}%)"
    );
    // Quality preserved on ≥90% of seeds (measured 64/64, worst gap ≈0): asserted
    // as the property that survives the sweep, not per-seed dominance.
    assert!(
        quality_within >= (n_seeds * 9) / 10,
        "freeze-thaw keeps a comparable best on ≥90% of seeds (measured {quality_within}/{n_seeds})"
    );
}

/// FIX B — a paused winner is resumed on a **freed slot**, not stranded.
///
/// The scenario is `[mid, mid, winner, deceptive, deceptive]`. The two `mid`
/// anchors complete first and set the incumbent bar (`0.75`). The `winner` is a
/// hand-built [`Table`](atune_bench::synthetic::LearningCurve::Table) whose first
/// four points genuinely extrapolate **below** the bar — so it is frozen — yet
/// with enough fit uncertainty that its optimistic acquisition `ĉ + κ·σ̂` clears
/// the bar, and whose second-wind rise reaches `0.95`. Crucially, **only
/// `deceptive` trials follow the winner's pause, and they freeze rather than
/// complete**, so no terminal completion ever occurs after the winner is frozen:
/// the `on_trial_end` resume can *never* reach it (both anchors finished before it
/// was even created). Before FIX B that stranded the winner and `#0` (`0.75`) won
/// the study; with FIX B the loop consults the scheduler on the freed slot,
/// resumes the winner, and it completes as the study best. The two deceptive
/// trials, behind on their best case, are left frozen — the discrimination the
/// slot-driven resume must preserve.
///
/// The whole scenario is noise-free (a table winner, smooth anchors), so it is
/// deterministic independent of the seed — an exact-set assertion, not a lucky
/// realization.
#[test]
fn freeze_thaw_resumes_a_stranded_winner_on_a_freed_slot() {
    // Frozen by the pessimistic 4-point fit (ĉ ≈ 0.64 < 0.75), resumable by its
    // uncertainty (σ̂ ≈ 0.075, so ĉ + 4σ̂ ≈ 0.94 > 0.75), then a clear rise to 0.95.
    let winner = LearningCurve::new_with_table([
        (1, 0.40),
        (2, 0.66),
        (3, 0.58),
        (4, 0.68),
        (5, 0.80),
        (6, 0.87),
        (7, 0.90),
        (8, 0.92),
        (9, 0.93),
        (10, 0.94),
        (11, 0.945),
        (12, 0.95),
    ]);
    let curves = vec![
        LabeledCurve::new("mid".to_owned(), LearningCurve::new_with_deceptive(0.75)),
        LabeledCurve::new("mid".to_owned(), LearningCurve::new_with_deceptive(0.75)),
        LabeledCurve::new("winner".to_owned(), winner),
        LabeledCurve::new(
            "deceptive".to_owned(),
            LearningCurve::new_with_deceptive(0.50),
        ),
        LabeledCurve::new(
            "deceptive".to_owned(),
            LearningCurve::new_with_deceptive(0.50),
        ),
    ];
    let report = freeze_thaw_bench::run(
        Arc::new(FreezeThaw::try_new(1).unwrap().with_kappa(4.0)),
        &curves,
        Direction::Maximize,
        12,
        7,
    )
    .unwrap();

    // The winner (#2) is frozen early — the pause the on_trial_end path can never
    // undo, because nothing completes after it.
    let winner_out = report.outcome(2).unwrap();
    assert!(
        !winner_out.paused_at.is_empty(),
        "the winner is frozen early"
    );
    // Only the winner is thawed, and only a *slot-driven* resume could reach it.
    assert_eq!(
        report.resumed_numbers(),
        vec![2],
        "only the frozen winner is resumed, on a freed slot"
    );
    assert!(winner_out.resumed, "and it is genuinely resumed");
    assert_eq!(
        winner_out.state,
        TrialState::Complete,
        "the resumed winner finishes rather than staying stranded"
    );
    let pause_step = *winner_out.paused_at.iter().max().unwrap();
    assert!(
        winner_out.steps_consumed > pause_step,
        "the resumed winner continued past its pause step {pause_step} to {}, not restarted",
        winner_out.steps_consumed
    );

    // It reaches the top, ahead of the anchor it was frozen behind.
    assert_eq!(
        report.best_number,
        Some(2),
        "the resumed winner becomes the study best, not the anchor it was frozen behind"
    );
    let anchor = report.outcome(0).unwrap().value.unwrap();
    assert!(
        report.best_value.unwrap() > anchor,
        "the resumed winner ({:?}) beats the anchor {anchor} it was frozen behind",
        report.best_value
    );

    // The genuinely-hopeless deceptive trials are *not* woken — the slot-driven
    // resume still spends a slot only on a trial that can beat the incumbent.
    assert_eq!(
        report.still_paused_numbers(),
        vec![3, 4],
        "the deceptive trials, behind on their best case, stay frozen"
    );
}

/// The whole run is a pure function of the seeds: identical reports both times.
#[test]
fn freeze_thaw_is_deterministic() {
    assert_eq!(
        run_seam(),
        run_seam(),
        "same seed, identical freeze/thaw report"
    );

    let curves = sweep_curves();
    for seed in [0_u64, 13, 64] {
        let once = freeze_thaw_bench::run(
            Arc::new(FreezeThaw::try_new(1).unwrap().with_kappa(2.0)),
            &curves,
            Direction::Maximize,
            12,
            seed,
        )
        .unwrap();
        let twice = freeze_thaw_bench::run(
            Arc::new(FreezeThaw::try_new(1).unwrap().with_kappa(2.0)),
            &curves,
            Direction::Maximize,
            12,
            seed,
        )
        .unwrap();
        assert_eq!(once, twice, "seed {seed} replays identically");
    }
}
