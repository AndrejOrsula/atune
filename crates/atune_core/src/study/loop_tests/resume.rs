//! Resume: a second handle continues the study with its configuration and numbering.

use super::support;
#[cfg(feature = "system")]
use super::support::{HookedStorage, LeaseHooks};
use crate::clock::ManualClock;
#[cfg(feature = "system")]
use crate::error::Error;
use crate::error::Result;
#[cfg(feature = "system")]
use crate::id::TrialId;
use crate::id::WorkerId;
use crate::objective::{Outcome, TrialCtx};
#[cfg(feature = "system")]
use crate::scheduler::{Command, Decision, Scheduler};
use crate::space::Scale;
use crate::storage::{MemStorage, Storage};
#[cfg(feature = "system")]
use crate::study::StudyView;
use crate::study::{Budget, Study, StudyConfig};
#[cfg(feature = "system")]
use crate::trial::{FrozenTrial, TrialMeta, TrialState};
use std::sync::Arc;
#[cfg(feature = "system")]
use std::sync::Mutex;
#[cfg(feature = "system")]
use std::sync::atomic::Ordering;

// ------------------------------------------------------------------- resume

/// A study written by one handle is picked up by a second one against the same
/// storage, with the same configuration and contiguous numbering.
#[test]
fn a_second_handle_resumes_the_study() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let space = support::one_param_space();

    let first = Study::builder()
        .storage(Arc::clone(&storage))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(3))
        .worker(WorkerId::new(1))
        .create(
            StudyConfig::new("resumable")
                .with_seed(71)
                .with_space(space),
        )
        .unwrap();
    first
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into())
        })
        .unwrap();
    let before = support::assignments(&first);
    let id = first.id();
    drop(first);

    let second = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(5))
        .worker(WorkerId::new(2))
        .load(id)
        .unwrap();
    assert_eq!(second.config().seed(), 71, "the seed comes from storage");
    assert_eq!(second.worker(), WorkerId::new(2));

    second
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into())
        })
        .unwrap();

    let after = support::assignments(&second);
    assert_eq!(
        after.keys().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4],
        "numbering continues, contiguous, from where storage left it"
    );
    for (number, params) in &before {
        assert_eq!(after.get(number), Some(params), "history is not rewritten");
    }
    assert_eq!(
        second.trial_count().unwrap(),
        5,
        "the trial budget counts the trials already in the study"
    );
}

/// Two handles against one storage interleave without colliding — the
/// multi-worker case in miniature.
#[test]
fn two_handles_share_one_study_without_colliding() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let cfg = StudyConfig::new("shared").with_seed(73);
    let a = Study::builder()
        .storage(Arc::clone(&storage))
        .clock(Arc::new(ManualClock::new(0)))
        .worker(WorkerId::new(1))
        .create(cfg)
        .unwrap();
    let b = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .worker(WorkerId::new(2))
        .load(a.id())
        .unwrap();

    let mut numbers = Vec::new();
    for _ in 0..3 {
        let ctx_a = a.ask().unwrap().unwrap();
        let ctx_b = b.ask().unwrap().unwrap();
        numbers.push(ctx_a.meta().number.get());
        numbers.push(ctx_b.meta().number.get());
        a.tell(ctx_a, 1.0.into()).unwrap();
        b.tell(ctx_b, 2.0.into()).unwrap();
    }
    numbers.sort_unstable();
    assert_eq!(numbers, vec![0, 1, 2, 3, 4, 5], "no gaps, no duplicates");
    assert_eq!(a.trial_count().unwrap(), 6);
}

/// `ask` reports a spent budget as `Ok(None)` — a normal stop, not an error.
#[test]
fn ask_reports_a_spent_budget_as_none() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(StudyConfig::new("spent").with_seed(79))
        .unwrap();

    let ctx = study.ask().unwrap().expect("the first slot is free");
    study.tell(ctx, 1.0.into()).unwrap();
    assert!(study.ask().unwrap().is_none());
}

/// Pauses trial 0 on its report and, when any other trial ends, asks for the
/// paused trial to resume.
#[cfg(feature = "system")]
#[derive(Debug, Default)]
struct PauseThenResumeOnEnd {
    paused: Mutex<Option<TrialId>>,
}

#[cfg(feature = "system")]
impl Scheduler for PauseThenResumeOnEnd {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        if trial.number.get() != 0 {
            return Ok(Decision::Continue);
        }
        *self.paused.lock().unwrap() = Some(trial.id);
        Ok(Decision::Pause)
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        let paused = *self.paused.lock().unwrap();
        Ok(paused
            .filter(|paused| *paused != trial.id)
            .map(Command::ResumeTrial)
            .into_iter()
            .collect())
    }
}

/// A queued resume survives an `ask` that fails before its claim lands —
/// a missing lifecycle capability, or a refused claim whose observation
/// also fails — so the next `ask` still wakes the paused trial.
#[cfg(feature = "system")]
#[test]
fn a_failed_resume_attempt_keeps_the_trial_queued() {
    let hooks = Arc::new(LeaseHooks::default());
    let storage = Arc::new(HookedStorage::new(&hooks));
    let study = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(PauseThenResumeOnEnd::default()))
        .create(StudyConfig::new("resume-survives-errors"))
        .unwrap();

    let mut first = study.ask().unwrap().unwrap();
    let paused = first.meta().id;
    assert!(matches!(first.report(0, &[1.0]), Err(Error::TrialPaused)));
    assert!(first.is_paused());
    study.tell_paused(first).unwrap();
    // Its terminal callback queues the paused trial's resume.
    let other = study.ask().unwrap().unwrap();
    study.tell(other, 1.0.into()).unwrap();

    support::hide_lifecycle_once_on_this_thread();
    let missing = study.ask().map(|ctx| ctx.map(|ctx| ctx.meta().id));
    assert!(
        matches!(&missing, Err(Error::Unsupported(_))),
        "the resume met a missing lifecycle capability: {missing:?}"
    );
    hooks.claim_failures.store(1, Ordering::SeqCst);
    hooks.observe_failures.store(1, Ordering::SeqCst);
    let unobserved = study.ask().map(|ctx| ctx.map(|ctx| ctx.meta().id));
    assert!(
        matches!(&unobserved, Err(Error::Storage(message)) if message.contains("observe")),
        "the resume's claim and observation both failed: {unobserved:?}"
    );

    let resumed = study
        .ask()
        .unwrap()
        .expect("a trial is available after the failed attempts");
    assert_eq!(
        resumed.meta().id,
        paused,
        "the paused trial is still queued"
    );
    study.tell(resumed, 0.5.into()).unwrap();
}

/// A resume whose lease startup fails after its durable claim rolls back to
/// `Paused`; when that pause commits but its response is lost, the terminal
/// fallback is refused too. The trial is `Paused` again, so the wake must
/// survive both failures for the next `ask` to resume it.
#[cfg(feature = "system")]
#[test]
fn a_resume_whose_rollbacks_both_fail_stays_queued() {
    let hooks = Arc::new(LeaseHooks::default());
    let storage = Arc::new(HookedStorage::new(&hooks));
    let study = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(PauseThenResumeOnEnd::default()))
        .create(StudyConfig::new("resume-survives-rollback-failure"))
        .unwrap();

    let mut first = study.ask().unwrap().unwrap();
    let paused = first.meta().id;
    assert!(matches!(first.report(0, &[1.0]), Err(Error::TrialPaused)));
    study.tell_paused(first).unwrap();
    // Its terminal callback queues the paused trial's resume.
    let other = study.ask().unwrap().unwrap();
    study.tell(other, 1.0.into()).unwrap();

    hooks
        .hide_lifecycle_after_claim
        .store(true, Ordering::SeqCst);
    hooks.fenced_lost_responses.store(1, Ordering::SeqCst);
    let failed = study.ask().map(|ctx| ctx.map(|ctx| ctx.meta().id));
    assert!(
        matches!(&failed, Err(Error::Storage(message))
            if message.contains("resume pause rollback and terminal fallback failed")),
        "both rollback writes reported failure: {failed:?}"
    );
    assert_eq!(hooks.fenced_lost_responses.load(Ordering::SeqCst), 0);
    assert_eq!(
        storage.get_trial(paused).unwrap().state,
        TrialState::Paused,
        "the lost-response pause landed"
    );

    let resumed = study
        .ask()
        .unwrap()
        .expect("a trial is available after the failed resume");
    assert_eq!(
        resumed.meta().id,
        paused,
        "the paused trial is still queued"
    );
    study.tell(resumed, 0.5.into()).unwrap();
}
