//! Each fork a trial requests becomes its own finalization effect.

use atune_core::error::Result;
use atune_core::objective::Outcome;
use atune_core::scheduler::{Decision, Scheduler};
use atune_core::space::Assignment;
use atune_core::study::{Budget, Study, StudyConfig, StudyView};
use atune_core::trial::{TrialMeta, TrialState};
use std::sync::Arc;

/// Forks the first trial at every report and lets every other trial run.
struct ForkFirstTrialAtEachReport;

impl Scheduler for ForkFirstTrialAtEachReport {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        if trial.number.get() == 0 {
            return Ok(Decision::Fork {
                parent: trial.id,
                mutation: Assignment::new(),
            });
        }
        Ok(Decision::Continue)
    }
}

#[test]
fn two_forks_from_one_trial_create_two_children() {
    let study = Study::builder()
        .budget(Budget::new_with_trials(3))
        .scheduler(Arc::new(ForkFirstTrialAtEachReport))
        .create(StudyConfig::new("two-forks"))
        .unwrap();
    study
        .optimize(|ctx| {
            ctx.report(1, &[1.0])?;
            ctx.report(2, &[1.0])?;
            Ok(Outcome::from(1.0))
        })
        .unwrap();

    let view = study.view().unwrap();
    let parent = view.all().next().unwrap().id;
    let children: Vec<_> = view
        .all()
        .filter(|trial| trial.parent == Some(parent))
        .collect();
    assert_eq!(children.len(), 2, "each fork creates its own child");
    assert!(
        children
            .iter()
            .all(|child| child.state == TrialState::Complete),
        "both children run to completion"
    );
}
