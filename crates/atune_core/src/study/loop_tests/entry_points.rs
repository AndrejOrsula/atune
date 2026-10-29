//! Entry points: builder-created studies and the two `optimize` forms.

use super::support;
use crate::clock::ManualClock;
use crate::error::Result;
use crate::objective::{Outcome, TrialCtx};
use crate::scheduler::{Decision, NopScheduler, Scheduler, ScriptedSchedulerCapability};
use crate::space::Scale;
use crate::storage::{MemStorage, Storage};
use crate::study::{Budget, Study, StudyConfig, StudyView};
use crate::trial::TrialMeta;
use std::sync::Arc;

// -------------------------------------------------------- the entry points

/// A closure objective needs **no type annotation**, and the trait-object form
/// reaches the same implementation.
///
/// The quickstart is three lines, and
/// `study.optimize(|ctx| { .. })` used to fail with `error[E0282]: type
/// annotations needed`: a bound of `impl Objective` gives the compiler nothing
/// to deduce a closure's argument type from. [`Study::optimize`] is therefore
/// bound by a *function trait*, which does, and
/// [`Study::optimize_with`] keeps the general `&dyn Objective` path. This test
/// is really a compile-time assertion; the equality is the cheap proof that one
/// implementation serves both.
#[test]
fn both_entry_points_agree_and_a_closure_needs_no_annotation() {
    let run = |use_trait_object: bool| {
        // No `.storage(..)` either: in-memory is the default.
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(8))
            .create(StudyConfig::new("entry-points").with_seed(103))
            .unwrap();

        if use_trait_object {
            let objective: &dyn crate::objective::Objective =
                &|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
                    Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into())
                };
            study.optimize_with(objective).unwrap();
        } else {
            // Note the bare `ctx` — this line is the regression test.
            study
                .optimize(|ctx| Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into()))
                .unwrap();
        }
        support::assignments(&study)
    };

    assert_eq!(run(false).len(), 8, "the default storage really stores");
    assert_eq!(
        run(false),
        run(true),
        "`optimize` and `optimize_with` must be one implementation"
    );
}

/// A scheduler supplied by a library caller is never silently represented as
/// the CLI's no-op scheduler.
#[test]
fn study_creation_persists_a_fail_closed_scheduler_capability() {
    struct ExternalScheduler;

    impl Scheduler for ExternalScheduler {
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

    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let external = Study::builder()
        .storage(Arc::clone(&storage))
        .scheduler(Arc::new(ExternalScheduler))
        .create(StudyConfig::new("external-scheduler"))
        .unwrap();
    assert_eq!(
        external.config().scheduler_capability(),
        Some(ScriptedSchedulerCapability::Unsupported)
    );

    let nop = Study::builder()
        .storage(storage)
        .scheduler(Arc::new(NopScheduler::new()))
        .create(StudyConfig::new("nop-scheduler"))
        .unwrap();
    assert_eq!(
        nop.config().scheduler_capability(),
        Some(ScriptedSchedulerCapability::Nop)
    );
}
