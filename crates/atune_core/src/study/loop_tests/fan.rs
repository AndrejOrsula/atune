//! Fan visibility: reading per-seed fans and executing aligned fan reports.

use super::support;
use crate::clock::ManualClock;
use crate::error::{Error, Result};
use crate::objective::{Outcome, TrialCtx};
use crate::scheduler::{Command, Decision, FanReportMode, Scheduler};
use crate::seed_protocol;
use crate::seed_protocol::{FAN_BLOB_KIND, FAN_BLOB_VERSION, ReplicateFan, ReplicateResult};
use crate::storage::{MemStorage, StateBlob, Storage};
use crate::study::{Budget, Study, StudyConfig, StudyView};
use crate::trial::{FrozenTrial, Intermediate, TrialMeta, TrialState};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[test]
fn study_reads_a_fan_from_its_independent_typed_scope() {
    let storage = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(Arc::<MemStorage>::clone(&storage))
        .clock(Arc::new(ManualClock::new(0)))
        .create(StudyConfig::new("typed-fan"))
        .unwrap();
    let trial = storage.create_trial(study.id(), None).unwrap().id;
    let fan = ReplicateFan::new_with_tune(vec![ReplicateResult::new(0, 7, vec![1.0])]);
    storage
        .put_state(
            seed_protocol::fan_scope(study.id(), trial),
            StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, &fan).unwrap(),
        )
        .unwrap();

    assert_eq!(study.trial_fan(trial).unwrap(), Some(fan));
}

// =========================================================================
// Scheduler FAN VISIBILITY
//
// A scheduler at trial end can read the finishing trial's per-seed fan through
// FrozenTrial::replicates (populated by the loop for a fanned study).
// =========================================================================

/// Records how many replicates each finishing trial carried at `on_trial_end`.
#[derive(Debug)]
struct FanWatcher {
    seen: Arc<Mutex<Vec<usize>>>,
}

impl Scheduler for FanWatcher {
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Continue)
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        self.seen.lock().unwrap().push(trial.replicates.len());
        Ok(Vec::new())
    }
}

#[test]
fn a_scheduler_reads_the_finishing_trials_fan_at_trial_end() {
    use crate::seed_protocol::SeedProtocol;

    let seen = Arc::new(Mutex::new(Vec::new()));
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(FanWatcher {
            seen: Arc::clone(&seen),
        }))
        .budget(Budget::new_with_trials(2))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
        .create(
            StudyConfig::new("fan-visible")
                .with_seed(11)
                .with_space(support::counter_space()),
        )
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let value = ctx.suggest("x", &support::dist_x())?.as_f64().unwrap();
            Ok(value.into())
        })
        .unwrap();

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2, "on_trial_end ran for both fanned trials");
    assert!(
        seen.iter().all(|&k| k == 3),
        "each finishing trial carried its 3-seed fan through the seam: {seen:?}"
    );
}

#[derive(Debug)]
struct DefaultFanMode;

impl Scheduler for DefaultFanMode {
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

#[test]
fn a_custom_scheduler_must_opt_in_before_a_fan_study_is_created() {
    use crate::seed_protocol::SeedProtocol;

    let storage = Arc::new(MemStorage::new());
    let result = Study::builder()
        .storage(Arc::<MemStorage>::clone(&storage))
        .scheduler(Arc::new(DefaultFanMode))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .create(StudyConfig::new("fan-rejected"));
    assert!(matches!(result, Err(Error::Unsupported(_))));
    assert_eq!(
        storage.study_count().unwrap(),
        0,
        "configuration rejection must precede durable study creation"
    );
}

#[test]
fn patient_preserves_both_positive_and_rejected_fan_capabilities() {
    use crate::scheduler::Patient;
    use crate::seed_protocol::SeedProtocol;

    let rejected_storage = Arc::new(MemStorage::new());
    let rejected = Study::builder()
        .storage(Arc::<MemStorage>::clone(&rejected_storage))
        .scheduler(Arc::new(Patient::new(1, Arc::new(DefaultFanMode))))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .create(StudyConfig::new("patient-fan-rejected"));
    assert!(matches!(rejected, Err(Error::Unsupported(_))));
    assert_eq!(rejected_storage.study_count().unwrap(), 0);

    let seen = Arc::new(Mutex::new(Vec::new()));
    let scheduler = Patient::new(
        0,
        Arc::new(AggregateFanPruner {
            seen: Arc::clone(&seen),
        }),
    );
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(scheduler))
        .budget(Budget::new_with_trials(1))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .create(StudyConfig::new("patient-fan-aligned"))
        .unwrap();
    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            ctx.report(1, &[0.5])?;
            ctx.report(2, &[1.0])?;
            Ok(1.0.into())
        })
        .unwrap();

    assert_eq!(&*seen.lock().unwrap(), &[(1, vec![0.5]), (2, vec![1.0])]);
    assert_eq!(
        study.view().unwrap().all().next().unwrap().state,
        TrialState::Pruned
    );
}

#[derive(Debug)]
struct AggregateFanPruner {
    seen: FanReports,
}

type FanReports = Arc<Mutex<Vec<(u64, Vec<f64>)>>>;

impl Scheduler for AggregateFanPruner {
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        self.seen.lock().unwrap().push((step, values.to_vec()));
        Ok(if step == 2 {
            Decision::Prune
        } else {
            Decision::Continue
        })
    }
}

#[test]
fn aligned_fan_reports_are_aggregated_and_one_decision_prunes_the_whole_fan() {
    use crate::seed_protocol::SeedProtocol;

    let seen = Arc::new(Mutex::new(Vec::new()));
    let calls = AtomicUsize::new(0);
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(AggregateFanPruner {
            seen: Arc::clone(&seen),
        }))
        .budget(Budget::new_with_trials(1))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
        .create(StudyConfig::new("fan-aggregate"))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let replicate = f64::from(u32::try_from(calls.fetch_add(1, Ordering::SeqCst)).unwrap());
            ctx.report(1, &[replicate])?;
            ctx.report(2, &[replicate * 2.0])?;
            Ok(replicate.into())
        })
        .unwrap();

    assert_eq!(&*seen.lock().unwrap(), &[(1, vec![1.0]), (2, vec![2.0])]);
    let view = study.view().unwrap();
    let trial = view.all().next().unwrap();
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(trial.objective_value(), Some(&[2.0][..]));
    assert_eq!(study.trial_fan(trial.id).unwrap().unwrap().tune.len(), 3);
}

#[test]
fn a_cut_short_pruned_fan_still_consumes_the_durable_fidelity_budget() {
    use crate::seed_protocol::SeedProtocol;

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(3).with_fidelity_units(3))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .create(StudyConfig::new("pruned-fan-fidelity"))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            ctx.report(2, &[1.0])?;
            Err(Error::TrialPruned)
        })
        .unwrap();

    let view = study.view().unwrap();
    assert_eq!(view.len(), 2, "two 2-unit fans spend a 3-unit budget");
    for trial in view.all() {
        assert_eq!(trial.state, TrialState::Pruned);
        assert_eq!(
            trial.intermediates,
            vec![Intermediate {
                step: 2,
                values: Vec::<f64>::new()
            }]
        );
        assert_eq!(
            trial.objective_value(),
            None,
            "the fidelity marker is not a fabricated objective"
        );
    }
}

/// Every core built-in traverses the real two-seed aligned-report path. This
/// complements the declaration catalog: adding a built-in mode without a
/// composable Study execution now fails here.
#[test]
fn every_core_builtin_executes_an_aligned_two_seed_report() {
    use crate::scheduler::{
        AshaPruner, FreezeThaw, HyperbandPruner, MedianPruner, NopScheduler, Pbt, WilcoxonPruner,
    };
    use crate::seed_protocol::SeedProtocol;

    let schedulers: Vec<(&str, Arc<dyn Scheduler>)> = vec![
        ("nop", Arc::new(NopScheduler::new())),
        ("asha", Arc::new(AshaPruner::try_new(10, 90, 3).unwrap())),
        (
            "hyperband",
            Arc::new(HyperbandPruner::try_new(10, 90, 3).unwrap()),
        ),
        ("median", Arc::new(MedianPruner::new())),
        ("wilcoxon", Arc::new(WilcoxonPruner::new())),
        ("freeze-thaw", Arc::new(FreezeThaw::try_new(100).unwrap())),
        ("pbt", Arc::new(Pbt::try_new(100).unwrap())),
    ];

    for (name, scheduler) in schedulers {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .scheduler(scheduler)
            .budget(Budget::new_with_trials(1))
            .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
            .create(StudyConfig::new(format!("fan-{name}")))
            .unwrap_or_else(|error| panic!("{name} rejected fan creation: {error}"));
        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
                ctx.report(1, &[2.0])?;
                Ok(2.0.into())
            })
            .unwrap_or_else(|error| panic!("{name} failed fan execution: {error}"));
        let view = study.view().unwrap();
        let trial = view.all().next().unwrap();
        assert_eq!(trial.state, TrialState::Complete, "{name}");
        assert_eq!(
            trial.intermediates,
            vec![
                Intermediate {
                    step: 1,
                    values: vec![2.0]
                },
                Intermediate {
                    step: 2,
                    values: vec![2.0]
                }
            ],
            "{name}: aligned report plus total fan-fidelity charge"
        );
        assert_eq!(
            study.trial_fan(trial.id).unwrap().unwrap().tune.len(),
            2,
            "{name}"
        );
    }
}

#[test]
fn misaligned_fan_steps_fail_loudly() {
    use crate::seed_protocol::SeedProtocol;

    let calls = AtomicUsize::new(0);
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .create(StudyConfig::new("fan-misaligned"))
        .unwrap();
    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let replicate = calls.fetch_add(1, Ordering::SeqCst);
            ctx.report(u64::try_from(replicate + 1).unwrap(), &[1.0])?;
            Ok(1.0.into())
        })
        .unwrap();

    let view = study.view().unwrap();
    let trial = view.all().next().unwrap();
    assert_eq!(trial.state, TrialState::Failed);
    assert!(
        trial
            .error
            .as_deref()
            .is_some_and(|message| message.contains("same resource steps"))
    );
}
