//! The checkpoint contract and pause, fork and resume execution.

use super::support;
use super::support::{ForkOnce, StateFailsOncePauseScheduler, StateFailsOnceSampler};
use crate::clock::ManualClock;
use crate::error::{Error, Result};
use crate::id::{TrialId, WorkerId};
use crate::objective::{Outcome, TrialCtx};
use crate::sampler::Random;
use crate::scheduler::{Command, Decision, NopScheduler, Scheduler};
use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, Scale, SpaceSchema};
use crate::storage::{
    ClaimRequest, ClaimTarget, FinalizationAcquireRequest, FinalizationIntent, MemStorage,
    OutboxAdvanceRequest, OutboxEffectIntent, OutboxPhase, Storage, TerminalOutcome,
    TerminalRequest,
};
use crate::study::{Budget, RetryPolicy, Study, StudyConfig, StudyView};
use crate::trial::{FrozenTrial, TrialMeta, TrialState};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

// =========================================================================
// The CHECKPOINT CONTRACT + Pause/Fork/Resume EXECUTION
// =========================================================================

/// Pauses the first trial to report (once), then resumes it when a *different*
/// trial completes (once) — a minimal pause/resume policy, no real PBT.
#[derive(Debug)]
struct PauseThenResume {
    paused: Mutex<Option<TrialId>>,
    resumed: AtomicBool,
}

impl PauseThenResume {
    fn new() -> Self {
        Self {
            paused: Mutex::new(None),
            resumed: AtomicBool::new(false),
        }
    }
}

impl Scheduler for PauseThenResume {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        let mut paused = self.paused.lock().unwrap();
        if paused.is_none() {
            *paused = Some(trial.id);
            return Ok(Decision::Pause);
        }
        Ok(Decision::Continue)
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        let paused = *self.paused.lock().unwrap();
        if let Some(target) = paused
            && target != trial.id
            && !self.resumed.swap(true, Ordering::SeqCst)
        {
            return Ok(vec![Command::ResumeTrial(target)]);
        }
        Ok(Vec::new())
    }
}

#[test]
fn a_paused_trial_is_resumed_from_its_checkpoint_and_completes() {
    let runs: Arc<Mutex<BTreeMap<TrialId, u32>>> = Arc::new(Mutex::new(BTreeMap::new()));
    let resume_had_checkpoint = Arc::new(AtomicBool::new(false));
    // The step the resumed run was told its checkpoint sits at (`u64::MAX` = it
    // saw `None`), so the resume can continue the resource axis (fix: parent_step).
    let resume_saw_step = Arc::new(AtomicU64::new(u64::MAX));

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(PauseThenResume::new()))
        .budget(Budget::new_with_trials(2))
        .create(StudyConfig::new("resume").with_seed(41))
        .unwrap();

    let runs_obj = Arc::clone(&runs);
    let had_ckpt_obj = Arc::clone(&resume_had_checkpoint);
    let saw_step_obj = Arc::clone(&resume_saw_step);
    study
        .optimize(move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let run = {
                let mut map = runs_obj.lock().unwrap();
                let count = map.entry(ctx.meta().id).or_insert(0);
                *count += 1;
                *count
            };
            if run == 1 {
                // First run: record a checkpoint reference at step 7, then report
                // (which may pause this trial).
                ctx.record_checkpoint(7, format!("ckpt/{}", ctx.meta().id.get()))?;
                ctx.report(1, &[0.5])?;
                Ok(0.5.into())
            } else {
                // Resumed run: the trial was handed its own checkpoint back, at
                // the step it was recorded at, so it can continue from there.
                had_ckpt_obj.store(ctx.parent_checkpoint().is_some(), Ordering::SeqCst);
                saw_step_obj.store(ctx.parent_step().unwrap_or(u64::MAX), Ordering::SeqCst);
                ctx.report(2, &[0.4])?;
                Ok(0.4.into())
            }
        })
        .unwrap();

    let view = study.view().unwrap();
    let trial0 = view.get(crate::id::TrialNumber::new(0)).unwrap();
    let trial1 = view.get(crate::id::TrialNumber::new(1)).unwrap();

    // Trial 0 was paused on its first report, then resumed and completed.
    assert_eq!(
        trial0.state,
        TrialState::Complete,
        "the resumed trial ran to completion"
    );
    assert_eq!(
        runs.lock().unwrap().get(&trial0.id).copied(),
        Some(2),
        "the resumed trial ran twice: once before the pause, once after the resume"
    );
    assert!(
        resume_had_checkpoint.load(Ordering::SeqCst),
        "the resumed trial was handed its own checkpoint reference"
    );
    assert_eq!(
        resume_saw_step.load(Ordering::SeqCst),
        7,
        "the resumed trial was told the step its checkpoint sits at, so it can \
         continue the resource axis rather than restart at zero"
    );
    // Trial 1 (which triggered the resume) ran once and completed.
    assert_eq!(trial1.state, TrialState::Complete);
    assert_eq!(runs.lock().unwrap().get(&trial1.id).copied(), Some(1));
}

#[test]
fn a_fork_creates_a_child_with_the_parent_lineage_and_mutation() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
    ])
    .unwrap();
    let mut mutation = Assignment::new();
    mutation.insert("x", ParamValue::F64(0.9)); // a scalar (allowed) perturbation

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(ForkOnce {
            forked: AtomicBool::new(false),
            mutation,
        }))
        .budget(Budget::new_with_trials(3))
        .create(StudyConfig::new("fork").with_seed(5).with_space(space))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            let y = ctx.suggest_f64("y", 0.0..=1.0, Scale::Linear)?;
            ctx.report(1, &[x + y])?;
            Ok((x + y).into())
        })
        .unwrap();

    let view = study.view().unwrap();
    let parent = view.get(crate::id::TrialNumber::new(0)).unwrap();
    let child = view.get(crate::id::TrialNumber::new(1)).unwrap();

    // The lineage is recorded and readable: the child points at its parent.
    assert_eq!(
        child.parent,
        Some(parent.id),
        "the forked child records its parent trial"
    );
    // Its mutated parameter is the fork's value; unmutated ones are inherited
    // from the parent verbatim.
    assert_eq!(
        child.params.get("x"),
        Some(&ParamValue::F64(0.9)),
        "the mutated parameter takes the fork's value"
    );
    assert_eq!(
        child.params.get("y"),
        parent.params.get("y"),
        "an unmutated parameter is inherited from the parent"
    );
}

#[test]
fn a_fork_mutation_of_a_shape_parameter_is_refused() {
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "opt",
        Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let mut mutation = Assignment::new();
    mutation.insert("opt", ParamValue::Cat(1)); // a categorical (shape) mutation

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(ForkOnce {
            forked: AtomicBool::new(false),
            mutation,
        }))
        .budget(Budget::new_with_trials(2))
        .retry_policy(RetryPolicy::new_with_max_retries(1))
        .create(
            StudyConfig::new("fork-shape")
                .with_seed(5)
                .with_space(space),
        )
        .unwrap();

    let err = study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let _ = ctx.suggest_cat("opt", &["adam", "sgd"])?;
            ctx.report(1, &[1.0])?;
            Ok(1.0.into())
        })
        .unwrap_err();
    assert!(
        matches!(&err, Error::InvalidSpace(message) if message.contains("scalar") && message.contains("shape")),
        "a shape mutation must be refused loudly: {err:?}"
    );
    let view = study.view().unwrap();
    assert_eq!(
        view.running().count(),
        0,
        "invalid fork prep cannot strand Running"
    );
    let failed = view
        .failed()
        .next()
        .expect("source trial is terminally failed");
    let retry = view
        .all()
        .find(|trial| trial.state == TrialState::Waiting)
        .expect("the failed source retains its retry intent");
    assert_eq!(study.retry_record(retry.id).unwrap().unwrap().attempt, 1);
    assert_eq!(
        retry.params, failed.params,
        "retry uses the full context configuration"
    );
}

#[test]
fn sampler_state_failure_terminalizes_and_keeps_the_full_retry_configuration() {
    let storage = Arc::new(MemStorage::new());
    let storage_trait: Arc<dyn Storage> = Arc::clone(&storage) as Arc<dyn Storage>;
    let study = Study::builder()
        .storage(storage_trait)
        .sampler(Arc::new(StateFailsOnceSampler::new()))
        .budget(Budget::new_with_trials(2))
        .retry_policy(RetryPolicy::new_with_max_retries(1))
        .create(
            StudyConfig::new("sampler-state-fallback")
                .with_seed(7)
                .with_space(support::one_param_space()),
        )
        .unwrap();

    let error = study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let _ = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            Err(Error::Sampler(
                "objective failed before finalization".into(),
            ))
        })
        .unwrap_err();
    assert!(error.to_string().contains("injected sampler state failure"));

    let view = study.view().unwrap();
    assert_eq!(
        view.running().count(),
        0,
        "state capture cannot strand Running"
    );
    let failed = view.failed().next().expect("source trial is failed");
    let failed_params = failed.params.clone();
    let pending = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability")
        .list_outbox()
        .expect("list pending finalizations");
    assert_eq!(pending.len(), 1, "failed source retains one retry outbox");
    assert_eq!(pending[0].phase, OutboxPhase::Initial);
    assert!(
        matches!(
            study.recover_finalizations(),
            Err(Error::Conflict(message)) if message.contains("seam runtime is poisoned")
        ),
        "the poisoned runtime cannot retry callbacks"
    );

    let fresh = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .sampler(Arc::new(Random::new()))
        .scheduler(Arc::new(NopScheduler::new()))
        .worker(WorkerId::new(701))
        .load(study.id())
        .expect("fresh seams recover the retained retry outbox");
    let view = fresh.view().unwrap();
    let retry = view
        .all()
        .find(|trial| trial.state == TrialState::Waiting)
        .expect("the fresh runtime applies the retained retry effect");
    assert_eq!(fresh.retry_record(retry.id).unwrap().unwrap().attempt, 1);
    assert_eq!(
        retry.params, failed_params,
        "retry retained the complete configuration"
    );
}

#[test]
fn scheduler_pause_state_failure_terminalizes_and_keeps_the_retry_intent() {
    let storage = Arc::new(MemStorage::new());
    let storage_trait: Arc<dyn Storage> = Arc::clone(&storage) as Arc<dyn Storage>;
    let study = Study::builder()
        .storage(storage_trait)
        .scheduler(Arc::new(StateFailsOncePauseScheduler::new()))
        .budget(Budget::new_with_trials(2))
        .retry_policy(RetryPolicy::new_with_max_retries(1))
        .create(
            StudyConfig::new("scheduler-state-fallback")
                .with_seed(11)
                .with_space(support::one_param_space()),
        )
        .unwrap();

    let error = study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let _ = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            ctx.report(1, &[1.0])?;
            Ok(1.0.into())
        })
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected scheduler state failure")
    );

    let view = study.view().unwrap();
    assert_eq!(
        view.running().count(),
        0,
        "pause-state failure cannot strand Running"
    );
    let failed = view.failed().next().expect("paused source is failed");
    let failed_params = failed.params.clone();
    let pending = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability")
        .list_outbox()
        .expect("list pending finalizations");
    assert_eq!(
        pending.len(),
        1,
        "failed paused source retains one retry outbox"
    );
    assert_eq!(pending[0].phase, OutboxPhase::Initial);
    assert!(
        matches!(
            study.recover_finalizations(),
            Err(Error::Conflict(message)) if message.contains("seam runtime is poisoned")
        ),
        "the poisoned runtime cannot retry callbacks"
    );

    let fresh = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .sampler(Arc::new(Random::new()))
        .scheduler(Arc::new(NopScheduler::new()))
        .worker(WorkerId::new(702))
        .load(study.id())
        .expect("fresh seams recover the retained pause retry outbox");
    let view = fresh.view().unwrap();
    let retry = view
        .all()
        .find(|trial| trial.state == TrialState::Waiting)
        .expect("the fresh runtime applies the retained pause retry effect");
    assert_eq!(fresh.retry_record(retry.id).unwrap().unwrap().attempt, 1);
    assert_eq!(
        retry.params, failed_params,
        "pause retry retained the full configuration"
    );
}

#[test]
fn durable_resume_replay_acknowledges_a_terminal_race_but_direct_resume_does_not() {
    let storage = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(Arc::<MemStorage>::clone(&storage))
        .budget(Budget::new_with_trials(3))
        .create(StudyConfig::new("resume-race"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();

    let target = study.ask().unwrap().unwrap();
    let target_id = target.meta().id;
    study.tell_paused(target).unwrap();

    let source = study.ask().unwrap().unwrap();
    let source_token = source.handoff_token().unwrap();
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(source_token, TerminalOutcome::Complete(vec![1.0])),
            FinalizationIntent::new()
                .with_effect(OutboxEffectIntent::new_with_resume(0, target_id)),
        )
        .unwrap();

    // Move the durable source outbox through validation while the target is
    // still paused. The target is then terminalized before effect application,
    // reproducing the replay race without timing dependence.
    let finalization = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study.id()))
        .unwrap();
    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
    ] {
        lifecycle
            .advance_outbox_owned(
                finalization,
                OutboxAdvanceRequest::new(key, phase),
                crate::OperationId::NONE,
            )
            .unwrap();
    }
    lifecycle.release_finalization(finalization).unwrap();
    let target_token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(target_id),
            WorkerId::new(9),
            0,
        ))
        .unwrap();
    lifecycle
        .terminal_with_intent(
            TerminalRequest::new(target_token, TerminalOutcome::Complete(vec![2.0])),
            FinalizationIntent::new(),
        )
        .unwrap();

    study.recover_finalizations().unwrap();
    let replayed = lifecycle.get_outbox(key).unwrap().unwrap();
    assert_eq!(replayed.phase, OutboxPhase::Done);
    assert_eq!(
        storage.get_trial(target_id).unwrap().state,
        TrialState::Complete
    );
    // `resuming_a_non_paused_trial_is_refused` separately pins the direct
    // scheduler-command path: the replay-only race tolerance must not widen
    // that validation.
}
