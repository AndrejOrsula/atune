//! The scheduler that never intervenes.

use super::api::{Decision, FanReportMode, Scheduler};
use crate::error::Result;
use crate::study_data::ScriptedSchedulerCapability;
use crate::trial::TrialMeta;
use crate::view::StudyView;

/// Lets every trial run to completion.
///
/// The **degenerate scheduler**: it answers [`Decision::Continue`] to every
/// report, keeps no state, and persists nothing. It exists so that the study
/// loop has exactly one code path — a study always has a scheduler, and
/// "no pruning" is expressed as a scheduler rather than as an `Option` and a
/// branch at every call site.
///
/// This is what a study runs by default. Choosing it is a statement:
/// *no trial is ever stopped early*, so a multi-fidelity budget is spent in
/// full on every configuration.
///
/// The real schedulers — median stopping, ASHA, Hyperband, and the
/// pause/fork-capable PBT family — live beside it. They are what
/// [`Decision::Pause`](super::Decision::Pause) and
/// [`Decision::Fork`](super::Decision::Fork) were declared for; `NopScheduler`
/// never produces either.
///
/// ```
/// use atune_core::id::{StudyId, TrialId, TrialNumber};
/// use atune_core::scheduler::{Decision, NopScheduler, Scheduler};
/// use atune_core::study::StudyView;
/// use atune_core::trial::TrialMeta;
///
/// let scheduler = NopScheduler::new();
/// let view = StudyView::new(StudyId::new(0), vec![], None);
/// let trial = TrialMeta::new_with_study_seed(TrialId::new(1), TrialNumber::new(0), 0);
///
/// assert_eq!(
///     scheduler.on_report(&view, &trial, 10, &[0.5]).unwrap(),
///     Decision::Continue
/// );
/// ```
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NopScheduler;

impl NopScheduler {
    /// Creates the scheduler. It holds no state, so every value is the same as
    /// [`NopScheduler::default`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Scheduler for NopScheduler {
    fn scripted_capability(&self) -> ScriptedSchedulerCapability {
        ScriptedSchedulerCapability::Nop
    }

    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    /// Always [`Decision::Continue`], whatever was reported.
    ///
    /// # Errors
    ///
    /// Never.
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Continue)
    }
}

#[cfg(test)]
mod tests {
    use super::NopScheduler;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::scheduler::{Decision, Scheduler};
    use crate::trial::{FrozenTrial, TrialMeta};
    use crate::view::StudyView;
    use std::sync::Arc;

    fn view() -> StudyView {
        StudyView::new(StudyId::new(0), vec![], None)
    }

    fn meta(number: u64) -> TrialMeta {
        TrialMeta::new_with_study_seed(TrialId::new(number + 1), TrialNumber::new(number), 0)
    }

    #[test]
    fn every_report_continues_whatever_it_says() {
        let scheduler = NopScheduler::new();
        let cases: &[&[f64]] = &[
            &[],
            &[0.0],
            &[f64::NAN],
            &[f64::NEG_INFINITY],
            &[1.0, -2.0, 3.0],
        ];
        for (step, values) in cases.iter().enumerate() {
            let decision = scheduler
                .on_report(&view(), &meta(step as u64), step as u64, values)
                .unwrap();
            assert_eq!(decision, Decision::Continue, "values {values:?}");
            assert!(!decision.stops_the_trial());
        }
    }

    #[test]
    fn it_issues_no_commands_and_persists_no_state() {
        let scheduler: Arc<dyn Scheduler> = Arc::new(NopScheduler::new());
        let trial = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(0), 0);
        assert!(
            scheduler.on_trial_end(&view(), &trial).unwrap().is_empty(),
            "the degenerate scheduler never asks for anything"
        );
        assert!(scheduler.state().unwrap().is_none());
    }
}
