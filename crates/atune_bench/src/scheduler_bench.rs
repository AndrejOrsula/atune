//! The scheduler oracle's driver: run a real [`Study`] with a scheduler over
//! synthetic curves and record exactly what it pruned.
//!
//! This is the other half of the scheduler gate. Where
//! [`harness`](crate::harness) drives the *sampler* seam, this drives the **whole
//! study loop** — because a scheduler is only ever consulted through
//! [`TrialCtx::report`](atune_core::objective::TrialCtx::report), inside the
//! objective's inner loop (`docs/extending/scheduler.md`). So the oracle
//! must run the real loop, let the objective stream a
//! [`LearningCurve`](crate::synthetic::LearningCurve) step by step, and honour
//! the prune signal the loop returns.
//!
//! # Why the study loop works here without the `system` feature
//!
//! [`Study::optimize`](atune_core::study::Study::optimize) at the default
//! `parallelism(1)` spawns no threads and catches no panics — the wasm-clean path
//! (`docs/extending/objective-and-executor.md`) — so this driver also runs against
//! `atune_core` with default features off when the crate's host-only `overhead`
//! feature is disabled. It needs none of that arm's storage/clock facilities.
//! Single-worker is also what makes the pruning **deterministic**: a scheduled
//! study is *replayable, not pre-determined* under parallelism (its prunes depend
//! on completion order), but under one worker with a fixed seed the completion
//! order is fixed, so the whole pruned set is reproducible
//! (`docs/concepts/determinism.md`).
//!
//! # How a trial is bound to a curve
//!
//! The objective reads `ctx.meta().number` and evaluates `curves[number]`.
//! Trials complete in number order (one worker, no queue), so trial `i` is
//! `curves[i]` and completes before trial `i + 1` — which is what makes the
//! competitor set a scheduler sees at each decision point knowable, and the
//! whole scenario hand-verifiable.

use crate::synthetic;
use crate::synthetic::LabeledCurve;
use atune_core::clock::ManualClock;
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::scheduler::Scheduler;
use atune_core::study::{Budget, Direction, Study, StudyConfig, StudyView};
use atune_core::trial::{FrozenTrial, TrialState};
use atune_core::{Error, Result};
use std::sync::Arc;

/// What one trial did under the scheduler.
///
/// The record the oracle asserts against: not just *that* pruning happened, but
/// which trial, at what step, and with what value — the whole point of the
/// scheduler gate.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialOutcome {
    /// The trial's per-study number (and its index into the scenario).
    pub number: u64,
    /// The role label of the curve it ran (from [`LabeledCurve::label`]).
    pub label: String,
    /// Whether the scheduler pruned it.
    pub pruned: bool,
    /// The step it was pruned at — its last reported step — or `None` if it
    /// completed.
    pub pruned_at_step: Option<u64>,
    /// The objective value the study ranks it by. For a pruned trial this is its
    /// **last intermediate value** (`docs/concepts/study-and-trial.md`), read back
    /// from storage end-to-end — the rule ASHA's correctness depends on.
    pub objective_value: Option<f64>,
    /// The value the curve *would* have reached at the scenario's final step, had
    /// it not been pruned — recomputed from the curve, for a budget-vs-quality
    /// comparison.
    pub would_be_final: f64,
    /// The resource this trial consumed: its highest reported step (env-steps in
    /// the study's default [`ResourceUnit`](atune_core::study::ResourceUnit)).
    pub steps_consumed: u64,
}

/// The result of driving a whole scenario through one scheduler.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchReport {
    /// One entry per trial, in trial-number order.
    pub outcomes: Vec<TrialOutcome>,
    /// The total resource spent — the sum of every trial's
    /// [`steps_consumed`](TrialOutcome::steps_consumed). This is the budget a
    /// pruner is meant to shrink.
    pub total_steps: u64,
    /// The study's best trial number (tune-ranked), if any.
    pub best_number: Option<u64>,
    /// The best objective value, if any.
    pub best_value: Option<f64>,
}

impl BenchReport {
    /// How many trials the scheduler pruned.
    #[must_use]
    pub fn pruned_count(&self) -> usize {
        self.outcomes.iter().filter(|o| o.pruned).count()
    }

    /// The numbers of the pruned trials, ascending.
    #[must_use]
    pub fn pruned_numbers(&self) -> Vec<u64> {
        self.outcomes
            .iter()
            .filter(|o| o.pruned)
            .map(|o| o.number)
            .collect()
    }

    /// The outcome of the trial with this number, if it exists.
    #[must_use]
    pub fn outcome(&self, number: u64) -> Option<&TrialOutcome> {
        self.outcomes.iter().find(|o| o.number == number)
    }

    /// Every outcome whose curve carried `label`.
    #[must_use]
    pub fn with_label<'a>(&'a self, label: &str) -> Vec<&'a TrialOutcome> {
        self.outcomes.iter().filter(|o| o.label == label).collect()
    }

    /// `true` when no trial carrying `label` was pruned.
    #[must_use]
    pub fn none_pruned(&self, label: &str) -> bool {
        self.outcomes
            .iter()
            .filter(|outcome| outcome.label == label)
            .all(|outcome| !outcome.pruned)
    }

    /// `true` when **every** trial carrying `label` was pruned.
    #[must_use]
    pub fn all_pruned(&self, label: &str) -> bool {
        let mut matching = self
            .outcomes
            .iter()
            .filter(|outcome| outcome.label == label);
        matching.clone().next().is_some() && matching.all(|outcome| outcome.pruned)
    }
}

/// Runs `scheduler` over `curves` and records what it pruned.
///
/// Builds a single-objective study in `direction`, one trial per curve, and runs
/// each trial's objective so that it reports `curves[i].value_at(step)` at every
/// `report_steps` value and returns its value at `final_step`. The scheduler's
/// [`Decision::Prune`](atune_core::scheduler::Decision::Prune) is honoured by the
/// loop (via the `?` on `report`), and the resulting per-trial fate is read back
/// from storage.
///
/// `seed` is the study seed; it also derives each trial's independent noise
/// realization ([`crate::synthetic::noise_seed`]), so the whole run is reproducible from it.
///
/// # Errors
///
/// [`Error::InvalidSpace`] if `direction` is
/// somehow empty (it never is), plus anything storage reports. A pruned trial is
/// **not** an error — the loop records it and carries on.
pub fn run(
    scheduler: Arc<dyn Scheduler>,
    curves: &[LabeledCurve],
    direction: Direction,
    report_steps: &[u64],
    final_step: u64,
    seed: u64,
) -> Result<BenchReport> {
    let count = u64::try_from(curves.len()).unwrap_or(u64::MAX);
    let config = StudyConfig::new("scheduler-oracle")
        .with_seed(seed)
        .with_directions([direction])?;
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(scheduler)
        .budget(Budget::new_with_trials(count))
        .create(config)?;

    study.optimize(|ctx: &mut TrialCtx<'_>| {
        run_trial(ctx, curves, report_steps, final_step, seed)
    })?;

    let view = study.view()?;
    let (outcomes, total_steps) = collect_outcomes(&view, curves, final_step, seed);
    let best = study.best_trial()?;
    Ok(BenchReport {
        outcomes,
        total_steps,
        best_number: best.as_ref().map(|trial| trial.number.get()),
        best_value: best.as_ref().and_then(FrozenTrial::single_objective_value),
    })
}

fn run_trial(
    ctx: &mut TrialCtx<'_>,
    curves: &[LabeledCurve],
    report_steps: &[u64],
    final_step: u64,
    seed: u64,
) -> Result<Outcome> {
    let number = ctx.meta().number.get();
    let curve = &curve_at(curves, number)?.curve;
    let trial_seed = synthetic::noise_seed(seed, number);
    for &step in report_steps {
        // `?` propagates the scheduler's prune (an `Error::TrialPruned`),
        // which the loop turns into a pruned trial — the whole mechanism
        // under test.
        ctx.report(step, &[curve.value_at(step, trial_seed)])?;
    }
    Ok(curve.value_at(final_step, trial_seed).into())
}

fn collect_outcomes(
    view: &StudyView,
    curves: &[LabeledCurve],
    final_step: u64,
    seed: u64,
) -> (Vec<TrialOutcome>, u64) {
    let mut outcomes = Vec::with_capacity(curves.len());
    let mut total_steps = 0_u64;
    for trial in view.all() {
        let number = trial.number.get();
        let pruned = trial.state == TrialState::Pruned;
        let steps_consumed = trial
            .intermediates
            .iter()
            .map(|intermediate| intermediate.step)
            .max()
            .unwrap_or(0);
        let (label, would_be_final) = curve_at(curves, number).map_or_else(
            |_| (String::new(), f64::NAN),
            |labeled| {
                let trial_seed = synthetic::noise_seed(seed, number);
                (
                    labeled.label.clone(),
                    labeled.curve.value_at(final_step, trial_seed),
                )
            },
        );
        total_steps = total_steps.saturating_add(steps_consumed);
        outcomes.push(TrialOutcome {
            number,
            label,
            pruned,
            pruned_at_step: if pruned {
                trial
                    .intermediates
                    .last()
                    .map(|intermediate| intermediate.step)
            } else {
                None
            },
            objective_value: trial.single_objective_value(),
            would_be_final,
            steps_consumed,
        });
    }

    (outcomes, total_steps)
}

/// The scenario entry for a trial number, or a clean error if it is out of range
/// (which the fixed `budget = curves.len()` guarantees never happens).
///
/// `pub(crate)` so the freeze/thaw driver ([`crate::freeze_thaw_bench`]) binds
/// trials to curves the same way.
pub(crate) fn curve_at(curves: &[LabeledCurve], number: u64) -> Result<&LabeledCurve> {
    usize::try_from(number)
        .ok()
        .and_then(|index| curves.get(index))
        .ok_or_else(|| Error::Sampler(format!("scenario has no curve for trial {number}")))
}

#[cfg(test)]
mod tests {

    use crate::synthetic::{LabeledCurve, LearningCurve};
    use atune_core::scheduler::NopScheduler;
    use atune_core::study::Direction;
    use std::sync::Arc;

    /// With the no-op scheduler nothing is pruned, every trial spends the full
    /// budget, and the report reads back each curve's final value.
    #[test]
    fn nop_scheduler_prunes_nothing_and_spends_the_full_budget() {
        let curves = vec![
            LabeledCurve::new(
                "a".to_owned(),
                LearningCurve::new_with_table([(1, 10.0), (3, 20.0), (9, 30.0)]),
            ),
            LabeledCurve::new(
                "b".to_owned(),
                LearningCurve::new_with_table([(1, 40.0), (3, 50.0), (9, 60.0)]),
            ),
        ];
        let report = super::run(
            Arc::new(NopScheduler::new()),
            &curves,
            Direction::Maximize,
            &[1, 3, 9],
            9,
            0,
        )
        .unwrap();

        assert_eq!(report.pruned_count(), 0);
        assert_eq!(report.total_steps, 18, "both trials ran to step 9");
        assert_eq!(report.best_number, Some(1));
        assert_eq!(report.best_value, Some(60.0));
        assert_eq!(report.outcome(0).unwrap().objective_value, Some(30.0));
    }

    /// The driver is a pure function of the seed: same seed, identical report.
    #[test]
    fn a_run_is_reproducible() {
        let curves =
            LabeledCurve::repeated("noise", &LearningCurve::new_with_noisy_flat(50.0, 8.0), 12);
        let once = super::run(
            Arc::new(NopScheduler::new()),
            &curves,
            Direction::Maximize,
            &[1, 2, 3],
            3,
            99,
        )
        .unwrap();
        let twice = super::run(
            Arc::new(NopScheduler::new()),
            &curves,
            Direction::Maximize,
            &[1, 2, 3],
            3,
            99,
        )
        .unwrap();
        assert_eq!(once, twice);
    }
}
