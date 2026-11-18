//! [`Ceiling`]: an out-of-tree scheduler, written as the smallest useful pruner.
//!
//! The sampler next door had to become history-dependent to do its job. This
//! scheduler shows the other end of the seam's table: it decides from the report
//! alone, so it is **stateless** and order-independent, and the same study gives
//! the same prunes under any number of workers.

use atune_core::error::{Error, Result};
use atune_core::scheduler::{Decision, FanReportMode, Scheduler};
use atune_core::study::StudyView;
use atune_core::trial::TrialMeta;

/// Prunes a trial whose first objective is worse than a fixed bound once it has
/// reached a given step.
///
/// "Worse" follows the study's first [`Direction`](atune_core::study::Direction):
/// above the bound when minimizing, below it when maximizing. A report equal to
/// the bound continues. A NaN report is pruned, because a run that diverged has
/// nothing left to show, and `Direction::is_better` would otherwise let it run
/// to the end. Reports before `from_step` always continue, which is the warm-up
/// every learning curve needs before its value means anything.
///
/// A pruner in the sense of the guide's *Write a scheduler* page: it only ever
/// answers [`Decision::Continue`] or [`Decision::Prune`], so it needs neither
/// `on_trial_end` nor `resume_candidates`, and it persists nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ceiling {
    /// The value a trial must not be worse than.
    bound: f64,
    /// The first step at which the bound applies.
    from_step: u64,
}

impl Ceiling {
    /// Creates the scheduler.
    ///
    /// # Errors
    ///
    /// [`Error::Scheduler`] for a bound that is not finite: a NaN bound would
    /// never compare, and an infinite one would prune every trial or none, which
    /// is a configuration mistake rather than a policy.
    pub fn try_new(bound: f64, from_step: u64) -> Result<Self> {
        if !bound.is_finite() {
            return Err(Error::Scheduler(format!(
                "ceiling bound must be finite, got {bound}"
            )));
        }
        Ok(Self { bound, from_step })
    }
}

impl Scheduler for Ceiling {
    /// Accepts a multi-seed fan's aligned aggregate.
    ///
    /// Safe to opt into because a decision reads one value at one step and
    /// nothing else: the aggregate of a fan is exactly such a value, and the
    /// decision applies to the whole logical trial.
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    /// Prunes a report worse than the bound at or after `from_step`.
    ///
    /// # Errors
    ///
    /// [`Error::Scheduler`] for a report that carries no value, or a study with
    /// no direction. The study loop reads either as "no decision" and lets the
    /// trial continue, which is the seam's rule for a scheduler that cannot
    /// decide.
    fn on_report(
        &self,
        study: &StudyView,
        _trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        if step < self.from_step {
            return Ok(Decision::Continue);
        }
        let direction = study
            .directions()
            .first()
            .ok_or_else(|| Error::Scheduler("the study declares no direction".into()))?;
        let value = values
            .first()
            .ok_or_else(|| Error::Scheduler(format!("the report at step {step} is empty")))?;
        if value.is_nan() || direction.is_better(self.bound, *value) {
            Ok(Decision::Prune)
        } else {
            Ok(Decision::Continue)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Ceiling;
    use atune_core::error::{Error, Result};
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::scheduler::{Decision, Scheduler};
    use atune_core::space::{ParamValue, Scale};
    use atune_core::study::{Budget, Direction, Study, StudyConfig, StudyView};
    use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};
    use std::sync::Arc;

    /// Reports per trial that is not pruned.
    const STEPS: u32 = 8;
    /// The step from which the bound applies.
    const FROM_STEP: u32 = 4;
    /// Trials per study.
    const TRIALS: u64 = 24;
    /// The seed that makes each run reproducible.
    const SEED: u64 = 7;

    /// The learning-curve offset at a step: large early, shrinking to zero.
    fn offset(step: u32) -> f64 {
        1.0 / f64::from(step)
    }

    /// The steps `1..=last` as a trial records them.
    fn steps(last: u32) -> Vec<u64> {
        (1..=u64::from(last)).collect()
    }

    /// Runs a study whose trial reports `x ± offset(step)` at each step and
    /// returns its trials in number order.
    ///
    /// Minimizing, the curve falls towards `x`; maximizing, it rises towards it.
    /// Either way it improves with every step, so a trial the bound spares at
    /// `FROM_STEP` is spared for good, and which trials are pruned follows from
    /// `x` alone.
    fn run(scheduler: Arc<dyn Scheduler>, direction: Direction) -> Result<Vec<FrozenTrial>> {
        let study = Study::builder()
            .scheduler(scheduler)
            .budget(Budget::new_with_trials(TRIALS))
            .create(
                StudyConfig::new("atune_plugin_example_ceiling")
                    .with_seed(SEED)
                    .with_directions([direction])?,
            )?;
        study.optimize(|ctx| {
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            let mut value = x;
            for step in 1..=STEPS {
                value = match direction {
                    Direction::Minimize => x + offset(step),
                    Direction::Maximize => x - offset(step),
                };
                ctx.report(u64::from(step), &[value])?;
            }
            Ok(value.into())
        })?;
        let view = study.view()?;
        Ok(view.all().cloned().collect())
    }

    /// The parameter a trial drew.
    fn x(trial: &FrozenTrial) -> Result<f64> {
        trial
            .params
            .get("x")
            .and_then(ParamValue::as_f64)
            .ok_or_else(|| Error::Conflict(format!("trial {} has no `x`", trial.number.get())))
    }

    /// Checks every trial against the prune rule and returns how many were
    /// pruned, so a caller can insist that both outcomes occurred.
    fn check(trials: &[FrozenTrial], pruned_when: impl Fn(f64) -> bool) -> Result<usize> {
        assert_eq!(
            trials.len(),
            usize::try_from(TRIALS).unwrap(),
            "every trial ran"
        );
        let mut pruned = 0;
        for trial in trials {
            let x = x(trial)?;
            let reported: Vec<u64> = trial
                .intermediates
                .iter()
                .map(|intermediate| intermediate.step)
                .collect();
            if pruned_when(x) {
                pruned += 1;
                assert_eq!(trial.state, TrialState::Pruned, "x = {x} is past the bound");
                // Pruned at the first step the bound applies, not before it and
                // not after it.
                assert_eq!(reported, steps(FROM_STEP), "x = {x}");
                assert_eq!(
                    trial.objective_value(),
                    trial
                        .last_intermediate()
                        .map(|intermediate| intermediate.values.as_slice()),
                    "a pruned trial keeps its last report as its value"
                );
            } else {
                assert_eq!(
                    trial.state,
                    TrialState::Complete,
                    "x = {x} is inside the bound"
                );
                assert_eq!(reported, steps(STEPS), "x = {x}");
            }
        }
        Ok(pruned)
    }

    #[test]
    fn a_minimizing_study_prunes_above_the_bound() -> Result<()> {
        // At `FROM_STEP` a trial reports `x + 1/4`, so a bound of 0.75 prunes
        // exactly the trials with `x > 0.5`.
        let bound = 0.5 + offset(FROM_STEP);
        let trials = run(
            Arc::new(Ceiling::try_new(bound, u64::from(FROM_STEP))?),
            Direction::Minimize,
        )?;
        let pruned = check(&trials, |x| x + offset(FROM_STEP) > bound)?;
        assert!(
            (1..trials.len()).contains(&pruned),
            "both outcomes must occur for the check to mean anything: {pruned} pruned"
        );
        Ok(())
    }

    #[test]
    fn a_maximizing_study_prunes_below_the_bound() -> Result<()> {
        // The mirror case: `x - 1/4` below 0.25 is worse, so `x < 0.5` is pruned.
        let bound = 0.5 - offset(FROM_STEP);
        let trials = run(
            Arc::new(Ceiling::try_new(bound, u64::from(FROM_STEP))?),
            Direction::Maximize,
        )?;
        let pruned = check(&trials, |x| x - offset(FROM_STEP) < bound)?;
        assert!(
            (1..trials.len()).contains(&pruned),
            "both outcomes must occur for the check to mean anything: {pruned} pruned"
        );
        Ok(())
    }

    #[test]
    fn the_rule_holds_at_its_edges() -> Result<()> {
        let ceiling = Ceiling::try_new(1.0, 4)?;
        let trial = TrialMeta::new(TrialId::new(0), TrialNumber::new(0), SEED);
        let minimizing = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        let decide =
            |view: &StudyView, step, values: &[f64]| ceiling.on_report(view, &trial, step, values);
        assert_eq!(
            decide(&minimizing, 3, &[9.0])?,
            Decision::Continue,
            "warm-up"
        );
        assert_eq!(
            decide(&minimizing, 4, &[1.0])?,
            Decision::Continue,
            "at the bound"
        );
        assert_eq!(
            decide(&minimizing, 4, &[1.5])?,
            Decision::Prune,
            "past the bound"
        );
        assert_eq!(
            decide(&minimizing, 9, &[f64::NAN])?,
            Decision::Prune,
            "diverged"
        );
        // Only the first objective is gated; a second one cannot rescue a trial.
        assert_eq!(
            decide(&minimizing, 4, &[1.5, 0.0])?,
            Decision::Prune,
            "first objective"
        );
        assert!(
            matches!(decide(&minimizing, 4, &[]), Err(Error::Scheduler(_))),
            "an empty report has nothing to decide on"
        );
        let directionless = StudyView::new(StudyId::new(0), Vec::new(), None);
        assert!(
            matches!(decide(&directionless, 4, &[0.0]), Err(Error::Scheduler(_))),
            "a study without a direction has no notion of worse"
        );
        Ok(())
    }

    #[test]
    fn a_bound_that_cannot_compare_is_refused() {
        for bound in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    Ceiling::try_new(bound, u64::from(FROM_STEP)),
                    Err(Error::Scheduler(_))
                ),
                "bound {bound} must be refused"
            );
        }
    }

    #[test]
    fn nothing_is_persisted() -> Result<()> {
        assert!(
            Ceiling::try_new(0.0, u64::from(FROM_STEP))?
                .state()?
                .is_none()
        );
        Ok(())
    }
}
