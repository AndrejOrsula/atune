//! Rung-synchronous multi-seed fans and replicate-keyed checkpoints.
//!
//! A sequential fan runs every replicate to completion before the scheduler
//! sees an aggregate. With `StudyBuilder::fan_sync_steps` the replicates run
//! in segments that end at each sync step, so a prune there stops every
//! replicate; each segment resumes a replicate from its own checkpoint.

#![expect(clippy::unwrap_used, reason = "integration test helpers may unwrap")]

use atune_core::checkpoint::CheckpointRef;
use atune_core::clock::ManualClock;
use atune_core::error::{Error, Result};
use atune_core::id::TrialId;
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::scheduler::{Command, Decision, FanReportMode, Scheduler};
use atune_core::seed_protocol::SeedProtocol;
use atune_core::space::{Assignment, Scale};
use atune_core::study::{Budget, Study, StudyBuilder, StudyConfig, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};
use std::io;
use std::sync::{Arc, Mutex};

/// Where every replicate segment ends.
const FINAL_STEP: u64 = 30;

/// Prunes trial 1 at the first aggregate it sees at step 10 or later, and
/// records every aggregate step it is handed.
#[derive(Default)]
struct PruneTrialOne {
    seen: Mutex<Vec<(u64, u64)>>,
}

impl Scheduler for PruneTrialOne {
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        self.seen.lock().unwrap().push((trial.number.get(), step));
        Ok(if trial.number.get() == 1 && step >= 10 {
            Decision::Prune
        } else {
            Decision::Continue
        })
    }
}

/// Where one replicate segment started: `(trial, replicate, parent step,
/// parent reference)`.
type Start = (u64, u32, Option<u64>, Option<String>);

/// Every `(trial, replicate, step)` an objective reported, and every segment
/// start.
#[derive(Default)]
struct Trace {
    reports: Mutex<Vec<(u64, u32, u64)>>,
    starts: Mutex<Vec<Start>>,
}

/// A resumable objective: it continues from its replicate's checkpoint,
/// records one before each report, and reports every 5 steps to 30.
fn resumable(trace: &Trace, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    resumable_until(trace, ctx, FINAL_STEP)
}

/// [`resumable`], reporting up to `last` instead.
fn resumable_until(trace: &Trace, ctx: &mut TrialCtx<'_>, last: u64) -> Result<Outcome> {
    let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
    let trial = ctx.meta().number.get();
    let replicate = ctx.replicate_index().unwrap();
    let start = ctx.parent_step().unwrap_or(0);
    trace.starts.lock().unwrap().push((
        trial,
        replicate,
        ctx.parent_step(),
        ctx.parent_checkpoint().map(str::to_owned),
    ));
    #[expect(clippy::cast_precision_loss, reason = "a small deterministic jitter")]
    let jitter = (ctx.replicate_seed() % 100) as f64 / 1_000.0;
    let mut step = start;
    while step < last {
        step += 5;
        ctx.record_checkpoint(step, format!("t{trial}/r{replicate}/s{step}"))?;
        trace.reports.lock().unwrap().push((trial, replicate, step));
        #[expect(clippy::cast_precision_loss, reason = "steps are small")]
        let value = x + jitter + step as f64;
        ctx.report(step, &[value])?;
    }
    Ok((x + jitter).into())
}

fn builder(scheduler: Arc<PruneTrialOne>) -> StudyBuilder {
    Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(3))
        .scheduler(scheduler)
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
}

fn run(builder: StudyBuilder) -> (Study, Trace) {
    let study = builder
        .create(StudyConfig::new("fan-sync").with_seed(7))
        .unwrap();
    let trace = Trace::default();
    study.optimize(|ctx| resumable(&trace, ctx)).unwrap();
    (study, trace)
}

/// A prune at a sync step stops every replicate there; a sequential fan runs
/// every replicate to the end before the same prune.
#[test]
fn a_synced_fan_is_pruned_before_any_replicate_trains_past_the_rung() {
    let sequential = Arc::new(PruneTrialOne::default());
    let (study, trace) = run(builder(Arc::clone(&sequential)));
    let past_rung = |trace: &Trace| {
        trace
            .reports
            .lock()
            .unwrap()
            .iter()
            .filter(|(trial, _, step)| *trial == 1 && *step > 10)
            .count()
    };
    assert_eq!(past_rung(&trace), 3 * 4, "all three replicates ran 15..=30");
    let trial_one = study.view().unwrap().all().nth(1).unwrap().clone();
    assert_eq!(trial_one.state, TrialState::Pruned);

    let synced = Arc::new(PruneTrialOne::default());
    let (study, trace) = run(builder(Arc::clone(&synced)).fan_sync_steps([20, 10]));
    assert_eq!(
        past_rung(&trace),
        0,
        "no replicate of trial 1 ran past step 10"
    );
    let trial_one = study.view().unwrap().all().nth(1).unwrap().clone();
    assert_eq!(trial_one.state, TrialState::Pruned);
    // Trial 1's scheduler saw steps 5 and 10, then nothing.
    let seen: Vec<u64> = synced
        .seen
        .lock()
        .unwrap()
        .iter()
        .filter(|(trial, _)| *trial == 1)
        .map(|(_, step)| *step)
        .collect();
    assert_eq!(seen, [5, 10]);
    // A pruned synced fan stores no fan blob.
    assert!(study.trial_fan(trial_one.id).unwrap().is_none());
}

/// An unpruned synced fan reaches exactly the sequential fan's result, and
/// each later segment starts from that replicate's own latest checkpoint.
#[test]
fn a_synced_fan_resumes_each_replicate_from_its_own_checkpoint() {
    let (sequential, _) = run(builder(Arc::new(PruneTrialOne::default())));
    let (synced, trace) = run(builder(Arc::new(PruneTrialOne::default())).fan_sync_steps([10, 20]));

    for number in [0_usize, 2] {
        let a = sequential
            .view()
            .unwrap()
            .all()
            .nth(number)
            .unwrap()
            .clone();
        let b = synced.view().unwrap().all().nth(number).unwrap().clone();
        assert_eq!(a.state, TrialState::Complete);
        assert_eq!(a.values, b.values, "trial {number} aggregate");
        assert_eq!(
            sequential.trial_fan(a.id).unwrap(),
            synced.trial_fan(b.id).unwrap(),
            "trial {number} replicate fan"
        );
    }

    // Trial 0: each replicate ran three segments, the later two from its own
    // checkpoint at the previous sync step.
    let starts: Vec<_> = trace
        .starts
        .lock()
        .unwrap()
        .iter()
        .filter(|(trial, ..)| *trial == 0)
        .cloned()
        .collect();
    let expected: Vec<_> = [None, Some(10), Some(20)]
        .into_iter()
        .flat_map(|step| {
            (0..3_u32).map(move |replicate| {
                (
                    0,
                    replicate,
                    step,
                    step.map(|step| format!("t0/r{replicate}/s{step}")),
                )
            })
        })
        .collect();
    assert_eq!(starts, expected);
}

/// Pauses trial 0 at its first aggregate at step 10 or later, and resumes it
/// once another trial ends.
#[derive(Default)]
struct PauseTrialZero {
    paused: Mutex<Option<TrialId>>,
    resumed: Mutex<bool>,
}

impl Scheduler for PauseTrialZero {
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        let mut paused = self.paused.lock().unwrap();
        if trial.number.get() == 0 && step >= 10 && paused.is_none() {
            *paused = Some(trial.id);
            return Ok(Decision::Pause);
        }
        Ok(Decision::Continue)
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        let paused = *self.paused.lock().unwrap();
        let mut resumed = self.resumed.lock().unwrap();
        match paused {
            Some(target) if target != trial.id && !*resumed => {
                *resumed = true;
                Ok(vec![Command::ResumeTrial(target)])
            }
            _ => Ok(Vec::new()),
        }
    }
}

/// A synced fan paused at a sync step resumes every replicate from its own
/// checkpoint there and completes with the uninterrupted fan's values.
#[test]
fn a_paused_synced_fan_resumes_each_replicate_from_its_own_checkpoint() {
    let (uninterrupted, _) =
        run(builder(Arc::new(PruneTrialOne::default())).fan_sync_steps([10, 20]));
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(2))
        .scheduler(Arc::new(PauseTrialZero::default()))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
        .fan_sync_steps([10, 20])
        .create(StudyConfig::new("fan-sync").with_seed(7))
        .unwrap();
    let trace = Trace::default();
    study.optimize(|ctx| resumable(&trace, ctx)).unwrap();

    let paused = study.view().unwrap().all().next().unwrap().clone();
    let control = uninterrupted.view().unwrap().all().next().unwrap().clone();
    assert_eq!(paused.state, TrialState::Complete);
    assert_eq!(paused.values, control.values);
    // No replicate of trial 0 trained past step 10 before the pause, and every
    // replicate's first segment after it started from its own step-10
    // checkpoint.
    let starts: Vec<_> = trace
        .starts
        .lock()
        .unwrap()
        .iter()
        .filter(|(trial, ..)| *trial == 0)
        .cloned()
        .collect();
    let resumed: Vec<_> = starts[3..6].to_vec();
    let expected: Vec<_> = (0..3_u32)
        .map(|replicate| (0, replicate, Some(10), Some(format!("t0/r{replicate}/s10"))))
        .collect();
    assert_eq!(
        starts[..3].iter().map(|start| start.2).collect::<Vec<_>>(),
        [None; 3]
    );
    assert_eq!(resumed, expected);
    let fan = study.trial_fan(paused.id).unwrap().unwrap();
    assert_eq!(fan.tune.len(), 3);
}

/// Forks trial 1 from trial 0 at trial 1's sync-step aggregate, once.
#[derive(Default)]
struct ForkAtSync {
    forked: Mutex<bool>,
}

impl Scheduler for ForkAtSync {
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        let mut forked = self.forked.lock().unwrap();
        if trial.number.get() == 1 && step == 10 && !*forked {
            *forked = true;
            let parent = study.all().next().unwrap().id;
            return Ok(Decision::Fork {
                parent,
                mutation: Assignment::new(),
            });
        }
        Ok(Decision::Continue)
    }
}

/// A fork requested at a sync step creates a child whose replicates each
/// start from the parent's own latest reference for that replicate.
#[test]
fn a_fork_at_a_sync_step_resumes_each_child_replicate_from_its_parent_replicate() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(3))
        .scheduler(Arc::new(ForkAtSync::default()))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
        .fan_sync_steps([10, 20])
        .create(StudyConfig::new("fan-sync").with_seed(7))
        .unwrap();
    let trace = Trace::default();
    study.optimize(|ctx| resumable(&trace, ctx)).unwrap();

    let view = study.view().unwrap();
    let parent = view.all().next().unwrap().clone();
    let child = view
        .all()
        .find(|trial| trial.parent == Some(parent.id))
        .expect("the fork created a child")
        .clone();
    assert_eq!(child.state, TrialState::Complete);
    let starts: Vec<_> = trace
        .starts
        .lock()
        .unwrap()
        .iter()
        .filter(|(trial, ..)| *trial == child.number.get())
        .cloned()
        .collect();
    let expected: Vec<_> = (0..3_u32)
        .map(|replicate| {
            (
                child.number.get(),
                replicate,
                Some(FINAL_STEP),
                Some(format!("t0/r{replicate}/s{FINAL_STEP}")),
            )
        })
        .collect();
    assert_eq!(starts, expected);
}

/// The fidelity budget's charge for `trial`.
fn trained(study: &Study, trial: TrialId) -> u64 {
    study
        .resource_ledger()
        .unwrap()
        .trials
        .iter()
        .find(|entry| entry.trial == trial)
        .unwrap()
        .trained
}

/// A sequential fan paused after its first run is charged, once it resumes,
/// for every replicate's steps in both runs, not only those after the pause.
#[test]
fn a_resumed_sequential_fan_is_charged_for_both_runs() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(2))
        .scheduler(Arc::new(PauseTrialZero::default()))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
        .create(StudyConfig::new("fan-sync").with_seed(7))
        .unwrap();
    let trace = Trace::default();
    // A first run stops at step 10, and a resumed one goes on to the end.
    study
        .optimize(|ctx| {
            let last = ctx.parent_step().map_or(10, |_| FINAL_STEP);
            resumable_until(&trace, ctx, last)
        })
        .unwrap();

    let view = study.view().unwrap();
    let paused = view.all().next().unwrap().clone();
    assert_eq!(paused.state, TrialState::Complete);
    assert_eq!(trained(&study, paused.id), 3 * FINAL_STEP);
    let other = view.all().nth(1).unwrap().id;
    assert_eq!(trained(&study, other), 3 * 10);
}

/// Forks trial 0 from itself at its first sync-step aggregate, once.
#[derive(Default)]
struct ForkSelfAtSync {
    forked: Mutex<bool>,
}

impl Scheduler for ForkSelfAtSync {
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        let mut forked = self.forked.lock().unwrap();
        if trial.number.get() == 0 && step == 10 && !*forked {
            *forked = true;
            return Ok(Decision::Fork {
                parent: trial.id,
                mutation: Assignment::new(),
            });
        }
        Ok(Decision::Continue)
    }
}

/// A synced fan forked at a sync step is charged only for what its
/// replicates trained past the fork step.
#[test]
fn a_synced_fork_is_charged_only_past_the_fork_step() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(2))
        .scheduler(Arc::new(ForkSelfAtSync::default()))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
        .fan_sync_steps([10, 20])
        .create(StudyConfig::new("fan-sync").with_seed(7))
        .unwrap();
    let trace = Trace::default();
    // The parent stops at the fork step, so its child starts from there.
    study
        .optimize(|ctx| {
            let last = if ctx.meta().number.get() == 0 {
                10
            } else {
                FINAL_STEP
            };
            resumable_until(&trace, ctx, last)
        })
        .unwrap();

    let view = study.view().unwrap();
    let parent = view.all().next().unwrap().clone();
    let child = view
        .all()
        .find(|trial| trial.parent == Some(parent.id))
        .expect("the fork created a child")
        .clone();
    assert_eq!(child.state, TrialState::Complete);
    assert_eq!(trained(&study, parent.id), 3 * 10);
    assert_eq!(trained(&study, child.id), 3 * (FINAL_STEP - 10));
}

/// Inside a fan, replicates keep separate checkpoint references.
#[test]
fn fan_checkpoints_are_kept_per_replicate() {
    let (study, _) = run(builder(Arc::new(PruneTrialOne::default())));
    let trial = study.view().unwrap().all().next().unwrap().clone();
    let checkpoints = study.trial_checkpoints(trial.id).unwrap().unwrap();
    for replicate in 0..3_u32 {
        assert_eq!(
            checkpoints.latest_for(replicate),
            Some(CheckpointRef {
                step: 30,
                reference: format!("t0/r{replicate}/s30").as_str(),
            })
        );
    }
    // The trial level still holds the most recent reference at each step.
    assert_eq!(
        checkpoints.latest(),
        Some(CheckpointRef {
            step: 30,
            reference: "t0/r2/s30",
        })
    );
}

/// Sync steps need a fan wider than one seed, and positive steps.
#[test]
fn fan_sync_steps_are_validated_at_create() {
    let narrow = Study::builder()
        .fan_sync_steps([10])
        .create(StudyConfig::new("narrow"));
    assert!(matches!(narrow, Err(Error::Conflict(_))), "{narrow:?}");

    let zero = Study::builder()
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .fan_sync_steps([0, 10])
        .create(StudyConfig::new("zero"));
    assert!(
        matches!(zero, Err(Error::OutOfRange { ref param, .. }) if param == "fan_sync_steps"),
        "{zero:?}"
    );
}

/// Runs a synced fan whose trial 0 replicate 1 returns `exit` at its first
/// segment instead of training; every other replicate is [`resumable`].
fn run_with_replicate_exit(exit: fn() -> Error) -> (Study, Trace) {
    let study = builder(Arc::new(PruneTrialOne::default()))
        .fan_sync_steps([10])
        .create(StudyConfig::new("fan-sync-exit").with_seed(7))
        .unwrap();
    let trace = Trace::default();
    study
        .optimize(|ctx| {
            if ctx.meta().number.get() == 0 && ctx.replicate_index() == Some(1) {
                return Err(exit());
            }
            resumable(&trace, ctx)
        })
        .unwrap();
    (study, trace)
}

/// The replicates of trial 0 that started a segment, in order.
fn trial_zero_replicates(trace: &Trace) -> Vec<u32> {
    let starts = trace.starts.lock().unwrap();
    let trial_zero = starts.iter().filter(|start| start.0 == 0);
    trial_zero.map(|start| start.1).collect()
}

/// A replicate that prunes itself inside a sync segment prunes the whole fan
/// there: no later replicate starts, and the study moves on to the next trial.
#[test]
fn a_replicate_that_prunes_itself_prunes_the_synced_fan() {
    let (study, trace) = run_with_replicate_exit(|| Error::TrialPruned);

    let view = study.view().unwrap();
    let trials: Vec<&FrozenTrial> = view.all().collect();
    assert_eq!(trials[0].state, TrialState::Pruned);
    assert_eq!(trial_zero_replicates(&trace), [0], "replicate 2 never ran");
    assert!(study.trial_fan(trials[0].id).unwrap().is_none());
    assert_eq!(trials[2].state, TrialState::Complete);
}

/// A replicate whose objective fails inside a sync segment fails the whole
/// fan there, and the study moves on to the next trial.
#[test]
fn a_replicate_that_fails_fails_the_synced_fan() {
    let (study, trace) =
        run_with_replicate_exit(|| Error::objective(io::Error::other("replicate crashed")));

    let view = study.view().unwrap();
    let trials: Vec<&FrozenTrial> = view.all().collect();
    assert_eq!(trials[0].state, TrialState::Failed);
    assert_eq!(trial_zero_replicates(&trace), [0], "replicate 2 never ran");
    assert!(study.trial_fan(trials[0].id).unwrap().is_none());
    assert_eq!(trials[2].state, TrialState::Complete);
}

/// A one-trial synced fan with sync steps 10 and 20 that never prunes.
fn synced_study() -> Study {
    Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .scheduler(Arc::new(PruneTrialOne::default()))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
        .fan_sync_steps([10, 20])
        .create(StudyConfig::new("fan-sync").with_seed(7))
        .unwrap()
}

/// Runs [`synced_study`] with an objective in which replicate 1 ends its
/// last segment with `end` instead of its value, and returns the trial.
fn synced_fan_ended_by_replicate_one(end: fn() -> Result<Outcome>) -> (Study, FrozenTrial) {
    let study = synced_study();
    let trace = Trace::default();
    study
        .optimize(|ctx| {
            let replicate = ctx.replicate_index().unwrap();
            let last_segment = ctx.parent_step() == Some(20);
            let outcome = resumable(&trace, ctx)?;
            if replicate == 1 && last_segment {
                return end();
            }
            Ok(outcome)
        })
        .unwrap();
    let trial = study.view().unwrap().all().next().unwrap().clone();
    (study, trial)
}

/// A replicate that prunes itself in the last segment prunes the whole fan,
/// charged for the steps every replicate ran: replicates 0 and 1 reached 30,
/// replicate 2 had not resumed past 20.
#[test]
fn a_replicate_prune_ends_a_synced_fan() {
    let (study, trial) = synced_fan_ended_by_replicate_one(|| Err(Error::TrialPruned));
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(trained(&study, trial.id), 30 + 30 + 20);
    assert!(study.trial_fan(trial.id).unwrap().is_none());
}

/// A replicate that returns the wrong number of values fails the whole fan,
/// charged like the prune above.
#[test]
fn a_replicate_of_the_wrong_arity_fails_a_synced_fan() {
    let (study, trial) = synced_fan_ended_by_replicate_one(|| Ok(vec![1.0, 2.0].into()));
    assert_eq!(trial.state, TrialState::Failed);
    let error = trial.error.as_deref().unwrap();
    assert!(
        error.contains(
            "objective returned 2 value(s) for a study with 1 direction(s) (replicate 1)"
        ),
        "{error}"
    );
    assert_eq!(trained(&study, trial.id), 30 + 30 + 20);
    assert!(study.trial_fan(trial.id).unwrap().is_none());
}

/// Replicates that report different steps before a sync step cannot be
/// aggregated there: the fan fails, charged for what every replicate ran.
#[test]
fn replicates_misaligned_at_a_sync_step_fail_a_synced_fan() {
    let study = synced_study();
    study
        .optimize(|ctx| {
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            // Replicate 2 reports every 3 steps, the others every 5.
            let stride = if ctx.replicate_index() == Some(2) {
                3
            } else {
                5
            };
            let mut step = ctx.parent_step().unwrap_or(0);
            while step < FINAL_STEP {
                step += stride;
                ctx.report(step, &[x])?;
            }
            Ok(x.into())
        })
        .unwrap();
    let trial = study.view().unwrap().all().next().unwrap().clone();
    assert_eq!(trial.state, TrialState::Failed);
    let error = trial.error.as_deref().unwrap();
    assert!(
        error.contains("fan replicates must report the same resource steps"),
        "{error}"
    );
    // Replicates 0 and 1 yielded at 10, replicate 2 at 12.
    assert_eq!(trained(&study, trial.id), 10 + 10 + 12);
}

/// A fan whose replicates report no step trained nothing, so the fidelity
/// budget charges it nothing, sequential or synced.
#[test]
fn a_fan_that_reports_no_step_is_charged_nothing() {
    for sync in [&[][..], &[10, 20][..]] {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(1))
            .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
            .fan_sync_steps(sync.iter().copied())
            .create(StudyConfig::new("fan-sync").with_seed(7))
            .unwrap();
        study
            .optimize(|ctx| Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into()))
            .unwrap();
        let trial = study.view().unwrap().all().next().unwrap().clone();
        assert_eq!(trial.state, TrialState::Complete, "sync {sync:?}");
        let charged = study
            .resource_ledger()
            .unwrap()
            .trials
            .iter()
            .find(|entry| entry.trial == trial.id)
            .map_or(0, |entry| entry.trained);
        assert_eq!(charged, 0, "sync {sync:?}");
        assert_eq!(trial.intermediates, [], "sync {sync:?}");
    }
}

/// A one-trial sequential fan of three replicates, each recording the
/// constraint vector `constraints` gives its replicate index.
fn constrained_fan(constraints: fn(u32) -> Vec<f64>) -> (Study, FrozenTrial) {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
        .create(StudyConfig::new("fan-constraints").with_seed(7))
        .unwrap();
    study
        .optimize(|ctx| {
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            ctx.record_constraints(&constraints(ctx.replicate_index().unwrap()))?;
            Ok(x.into())
        })
        .unwrap();
    let trial = study.view().unwrap().all().next().unwrap().clone();
    (study, trial)
}

/// The fan's constraint vector is the worst value each dimension took over
/// its replicates.
#[test]
fn a_fan_records_the_worst_constraint_of_its_replicates() {
    let (study, trial) = constrained_fan(|replicate| vec![f64::from(replicate) - 1.0, -2.0]);
    assert_eq!(trial.state, TrialState::Complete, "{:?}", trial.error);
    assert_eq!(
        study.trial_constraints(trial.id).unwrap(),
        Some(vec![1.0, -2.0])
    );
}

/// Replicates that disagree on how many constraints there are cannot be
/// aggregated: the fan fails instead of ranking on a partial vector.
#[test]
fn a_fan_whose_replicates_disagree_on_constraint_dimensions_fails() {
    let (_, trial) = constrained_fan(|replicate| vec![0.0; 1 + usize::from(replicate == 1)]);
    assert_eq!(trial.state, TrialState::Failed);
    let error = trial.error.as_deref().unwrap();
    assert!(
        error.contains("fan replicates recorded different constraint dimensions"),
        "{error}"
    );
}

/// Pauses trial 0 at its first aggregate and resumes it once another trial
/// ends.
#[derive(Default)]
struct PauseAtFirstReport(PauseTrialZero);

impl Scheduler for PauseAtFirstReport {
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        self.0.on_report(study, trial, 10, values)
    }

    fn on_trial_end(&self, study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        self.0.on_trial_end(study, trial)
    }
}

/// A synced fan the scheduler pauses once every replicate has finished keeps
/// its fidelity report for the resumed run: the pause itself records none.
#[test]
fn a_fan_paused_after_its_replicates_finished_reports_its_fidelity_once() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(2))
        .scheduler(Arc::new(PauseAtFirstReport::default()))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
        .fan_sync_steps([10])
        .create(StudyConfig::new("fan-sync").with_seed(7))
        .unwrap();
    study
        .optimize(|ctx| {
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            // One report short of the sync step, so no replicate yields there.
            ctx.report(5, &[x])?;
            Ok(x.into())
        })
        .unwrap();
    let paused = study.view().unwrap().all().next().unwrap().clone();
    let steps: Vec<u64> = paused
        .intermediates
        .iter()
        .map(|report| report.step)
        .collect();
    assert_eq!(paused.state, TrialState::Complete);
    assert_eq!(steps, [5, 15], "{:?}", paused.intermediates);
}

/// Only the fan pauses a replicate, at a sync step: a replicate whose own
/// objective returns a pause in its last segment fails the fan.
#[test]
fn a_replicate_pause_outside_a_sync_step_fails_a_synced_fan() {
    let (study, trial) = synced_fan_ended_by_replicate_one(|| Err(Error::TrialPaused));
    assert_eq!(trial.state, TrialState::Failed);
    let error = trial.error.as_deref().unwrap();
    assert!(error.starts_with("replicate 1: "), "{error}");
    assert_eq!(trained(&study, trial.id), 30 + 30 + 20);
}
