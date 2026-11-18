//! Failure and retry: a failed trial is recorded, hidden from samplers and retried.

use super::support;
use crate::clock::ManualClock;
use crate::error::{Error, Result};
use crate::id::{TrialId, TrialNumber};
use crate::objective::{Outcome, TrialCtx};
use crate::scheduler::{Command, Decision, Scheduler};
use crate::space::{Assignment, Scale};
#[cfg(feature = "system")]
use crate::storage::{MemStorage, Storage};
use crate::study::{Budget, Direction, RetryPolicy, Study, StudyConfig, StudyView};
use crate::trial::{FrozenTrial, TrialMeta, TrialState};
use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(feature = "system")]
use std::thread;

// --------------------------------------------------------- failure and retry

/// A failing objective yields a `Failed` record that keeps its error text and
/// its parameters, is invisible to samplers, and is retried the configured
/// number of times with **identical** parameters.
#[test]
fn a_failing_trial_is_recorded_invisible_and_retried_with_the_same_params() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(3))
        .retry_policy(RetryPolicy::new_with_max_retries(2))
        .create(
            StudyConfig::new("retries")
                .with_seed(37)
                .with_space(support::one_param_space()),
        )
        .unwrap();

    let attempts = AtomicUsize::new(0);
    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let _ = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            attempts.fetch_add(1, Ordering::SeqCst);
            Err(Error::objective(io::Error::other("simulator crashed")))
        })
        .unwrap();

    assert_eq!(
        attempts.load(Ordering::SeqCst),
        3,
        "one attempt plus two retries"
    );

    let view = study.view().unwrap();
    assert_eq!(view.failed().count(), 3);
    assert_eq!(
        view.visible().count(),
        0,
        "failures teach the sampler nothing"
    );

    let params: Vec<&Assignment> = view.all().map(|trial| &trial.params).collect();
    assert_eq!(
        params[0], params[1],
        "a retry re-runs the same configuration"
    );
    assert_eq!(params[1], params[2]);

    for trial in view.all() {
        let error = trial.error.clone().unwrap_or_default();
        assert!(error.contains("simulator crashed"), "{error}");
        assert!(!trial.params.is_empty(), "and the parameters survive");
    }

    // The lineage is recorded, since `FrozenTrial::retries` has no writer in the
    // frozen `Storage` seam: only the lifecycle replacement path stamps it, and
    // a `RetryPolicy` retry does not go through that path.
    let ids: Vec<TrialId> = view.all().map(|trial| trial.id).collect();
    assert_eq!(study.retry_record(ids[0]).unwrap(), None);
    let first_retry = study.retry_record(ids[1]).unwrap().unwrap();
    assert_eq!(first_retry.attempt, 1);
    assert_eq!(first_retry.retry_of, ids[0]);
    assert_eq!(study.retry_record(ids[2]).unwrap().unwrap().attempt, 2);
}

/// A retry mapping is fixed **sequentially**, and pinned here so it cannot
/// drift unnoticed.
///
/// The complementary half of the caveat on [`RetryPolicy`]: under parallelism
/// the trial number a retry template lands on is thread-scheduling dependent
/// and is *documented* as such, because the enqueue happens when the failure is
/// observed and that moment is not orderable. Sequentially it is completely
/// determined, so that is the half a test can hold still.
#[test]
fn a_sequential_retry_map_is_fixed() {
    let retries_by_number = || {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(16))
            .retry_policy(RetryPolicy::new_with_max_retries(1))
            .create(
                StudyConfig::new("retry-map")
                    .with_seed(1)
                    .with_space(support::one_param_space()),
            )
            .unwrap();

        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
                let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
                if x < 0.5 {
                    return Err(Error::objective(io::Error::other("too small")));
                }
                Ok(x.into())
            })
            .unwrap();

        // Which trial numbers are retries, and of what: the mapping the caveat
        // is about.
        let view = study.view().unwrap();
        let map: BTreeMap<u64, Option<u32>> = view
            .all()
            .map(|trial| {
                (
                    trial.number.get(),
                    study
                        .retry_record(trial.id)
                        .unwrap()
                        .map(|record| record.attempt),
                )
            })
            .collect();
        (map, support::assignments(&study))
    };

    let (map, params) = retries_by_number();
    assert_eq!(map.len(), 16);
    // Reproducible, run to run.
    let (again, params_again) = retries_by_number();
    assert_eq!(map, again, "a sequential retry map must replay exactly");
    assert_eq!(params, params_again);

    // And pinned by value, so a change of behaviour shows up as a diff here
    // rather than as a silent shift in which configuration got a second run.
    let retried: Vec<u64> = map
        .iter()
        .filter_map(|(number, attempt)| attempt.map(|_| *number))
        .collect();
    assert_eq!(
        retried,
        vec![1, 4, 10, 12, 15],
        "the trial numbers carrying a retry template are fixed sequentially"
    );
    for number in &retried {
        assert_eq!(
            map[number],
            Some(1),
            "RetryPolicy::new_with_max_retries(1) gives exactly one extra attempt"
        );
        assert_eq!(
            params[number],
            params[&(number - 1)],
            "a retry re-runs the configuration of the trial before it"
        );
    }
}

/// Without a retry policy a failure is final.
#[test]
fn without_a_policy_a_failed_trial_is_not_retried() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(2))
        .create(StudyConfig::new("no-retry").with_seed(41))
        .unwrap();

    let seen: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            seen.lock().unwrap().push(ctx.meta().number.get());
            Err(Error::Sampler("nope".into()))
        })
        .unwrap();

    assert_eq!(
        *seen.lock().unwrap(),
        vec![0, 1],
        "two fresh trials, no repeat"
    );
    assert_eq!(study.view().unwrap().failed().count(), 2);
}

/// An objective returning the wrong number of values fails its own trial
/// rather than the study.
#[test]
fn a_wrong_shaped_outcome_fails_only_its_trial() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new("shape")
                .with_seed(43)
                .with_directions([Direction::Minimize, Direction::Maximize])
                .unwrap(),
        )
        .unwrap();

    study
        .optimize(|_: &mut TrialCtx<'_>| -> Result<Outcome> { Ok(1.0.into()) })
        .unwrap();

    let view = study.view().unwrap();
    let trial = view.get(TrialNumber::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Failed);
    assert!(
        trial
            .error
            .clone()
            .unwrap_or_default()
            .contains("2 direction(s)"),
        "{:?}",
        trial.error
    );
}

/// A panicking objective unwinds through the sequential worker boundary. Its
/// live trial remains `Running`, and retry policy creates no fabricated
/// failure or retry child.
#[cfg(feature = "system")]
#[test]
fn a_panicking_objective_leaves_running_trial_without_retry() {
    let storage = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(Arc::<MemStorage>::clone(&storage))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(2))
        .retry_policy(RetryPolicy::new_with_max_retries(1))
        .create(StudyConfig::new("panic").with_seed(47))
        .unwrap();
    let attempts = AtomicUsize::new(0);

    let joined = thread::scope(|scope| {
        scope
            .spawn(|| {
                study.optimize(|_ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
                    attempts.fetch_add(1, Ordering::SeqCst);
                    panic!("objective exploded")
                })
            })
            .join()
    });
    assert!(
        joined.is_err(),
        "the sequential objective panic must unwind"
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 1);

    let view = study.view().unwrap();
    assert_eq!(view.all().count(), 1, "no retry trial was created");
    let trial = view.all().next().unwrap();
    assert_eq!(trial.state, TrialState::Running);
    assert_eq!(
        storage.get_trial(trial.id).unwrap().state,
        TrialState::Running
    );
    assert_eq!(study.retry_record(trial.id).unwrap(), None);
}

/// Pauses trial 1 on its report and resumes it when trial 2 ends.
#[derive(Debug, Default)]
struct PauseRetryChild {
    child: Mutex<Option<TrialId>>,
}

impl Scheduler for PauseRetryChild {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        if trial.number.get() != 1 {
            return Ok(Decision::Continue);
        }
        *self.child.lock().unwrap() = Some(trial.id);
        Ok(Decision::Pause)
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        if trial.number.get() != 2 {
            return Ok(Vec::new());
        }
        Ok(self
            .child
            .lock()
            .unwrap()
            .map(Command::ResumeTrial)
            .into_iter()
            .collect())
    }
}

/// A retry child that pauses and is resumed keeps its retry attempt, so its
/// second failure respects the policy bound instead of restarting the count.
#[test]
fn a_resumed_retry_child_keeps_its_attempt() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(4))
        .retry_policy(RetryPolicy::new_with_max_retries(1))
        .scheduler(Arc::new(PauseRetryChild::default()))
        .create(StudyConfig::new("resumed-retry-child").with_seed(53))
        .unwrap();

    let child_runs = AtomicUsize::new(0);
    let resumed_attempt = Mutex::new(None);
    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            match ctx.meta().number.get() {
                0 => Err(Error::objective(io::Error::other("first failure"))),
                1 if child_runs.fetch_add(1, Ordering::SeqCst) == 0 => {
                    // The retry child: its report pauses it.
                    ctx.report(0, &[0.5])?;
                    Ok(0.5.into())
                }
                1 => {
                    *resumed_attempt.lock().unwrap() = Some(ctx.attempt());
                    Err(Error::objective(io::Error::other("second failure")))
                }
                _ => Ok(1.0.into()),
            }
        })
        .unwrap();

    assert_eq!(child_runs.load(Ordering::SeqCst), 2, "paused, then resumed");
    assert_eq!(
        *resumed_attempt.lock().unwrap(),
        Some(1),
        "the resumed child carries its persisted retry attempt"
    );
    let view = study.view().unwrap();
    let ids: Vec<TrialId> = view.all().map(|trial| trial.id).collect();
    let [_, retried, _, completed] = ids.as_slice() else {
        panic!("expected four trial ids");
    };
    assert_eq!(study.retry_record(*retried).unwrap().unwrap().attempt, 1);
    assert_eq!(
        study.retry_record(*completed).unwrap(),
        None,
        "the spent retry budget creates no further retry"
    );
    let states: Vec<TrialState> = view.all().map(|trial| trial.state).collect();
    assert_eq!(
        states,
        vec![
            TrialState::Failed,
            TrialState::Failed,
            TrialState::Complete,
            TrialState::Complete
        ]
    );
}
