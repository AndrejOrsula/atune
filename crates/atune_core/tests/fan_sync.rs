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
