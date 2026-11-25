//! Manual `ask`/`tell`: terminal states, parked-trial ownership and liveness.

use pyo3::prelude::{PyAnyMethods, Python};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::study::{HandleSettings, Study};
use atune_facade::sampler::Sampler;
use atune_facade::scheduler::{NopScheduler, Scheduler};
use atune_facade::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_facade::storage::{MemStorage, StateBlob, Storage};
use atune_facade::trial::{FrozenTrial, TrialMeta};
use atune_facade::{Error, Result, StudyConfig, StudyView};

use super::support;

#[derive(Debug)]
struct FailsOnceCapturingFinalizedSamplerState {
    saw_terminal_callback: AtomicBool,
    fail_next_state: AtomicBool,
}

impl Sampler for FailsOnceCapturingFinalizedSamplerState {
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        atune_facade::Random::new().infer_relative_space(study)
    }

    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        atune_facade::Random::new().sample_relative(study, trial, space)
    }

    fn sample_independent(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        atune_facade::Random::new().sample_independent(study, trial, name, dist)
    }

    fn after_trial(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<()> {
        if !self.saw_terminal_callback.swap(true, Ordering::SeqCst) {
            self.fail_next_state.store(true, Ordering::SeqCst);
        }
        Ok(())
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        if self.fail_next_state.swap(false, Ordering::SeqCst) {
            return Err(Error::Sampler("injected terminal callback failure".into()));
        }
        Ok(Some(StateBlob::new(
            "manual-tell-finalization-test",
            1,
            serde_json::Value::Null,
        )))
    }

    fn restore_state(&self, _blob: &StateBlob) -> Result<()> {
        Ok(())
    }

    fn reseed(&self, _seed: u64) {}
}

/// 5. The manual `ask`/`tell` round-trip drives the study and updates
///    `best_trial`.
#[test]
fn ask_tell_round_trip() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"ask_tell",
            cr#"
import atune
study = atune.create_study(direction="minimize",
                           sampler=atune.samplers.Tpe(), seed=1)
for _ in range(15):
    trial = study.ask()
    x = trial.suggest_float("x", 0.0, 1.0)
    study.tell(trial, (x - 0.3) ** 2)
best = study.best_trial
best_value = best.value
best_x = best.params["x"]
n_trials = len(study.trials)
"#,
        );
        let best_value: f64 = module.getattr("best_value").unwrap().extract().unwrap();
        let best_x: f64 = module.getattr("best_x").unwrap().extract().unwrap();
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(n_trials, 15);
        assert!(
            best_value < 0.2,
            "ask/tell best value {best_value} not small"
        );
        assert!(
            (best_x - 0.3).abs() < 0.6,
            "ask/tell best x {best_x} not near 0.3"
        );
    });
}

/// 16. Manual `tell` records terminal states: `state=\"pruned\"` and
///     `state=\"failed\"`.
#[test]
fn manual_tell_records_terminal_states() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"manual_tell",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
# complete
t = study.ask(); t.suggest_float("x", 0.0, 1.0); study.tell(t, 0.5)
# pruned
t = study.ask(); t.suggest_float("x", 0.0, 1.0); study.tell(t, state="pruned")
# failed, with a message
t = study.ask(); t.suggest_float("x", 0.0, 1.0); study.tell(t, "boom", state="failed")
states = sorted(s.state for s in study.trials)
errors = [s.error for s in study.trials if s.state == "failed"]
"#,
        );
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        let errors: Vec<Option<String>> = module.getattr("errors").unwrap().extract().unwrap();
        assert_eq!(states, ["complete", "failed", "pruned"]);
        assert_eq!(errors, [Some("boom".to_owned())]);
    });
}

/// A Trial handle is an exact parked-operation identity. A handle from another
/// study cannot retire the real operation, which remains tellable afterwards.
#[test]
fn manual_tell_rejects_wrong_trial_without_losing_the_parked_operation() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"manual_tell_identity",
            cr#"
import atune

left = atune.create_study(direction="minimize", seed=1)
right = atune.create_study(direction="minimize", seed=2)
left_trial = left.ask()
right_trial = right.ask()
left_trial.suggest_float("x", 0.0, 1.0)
right_trial.suggest_float("x", 0.0, 1.0)

message = ""
try:
    left.tell(right_trial, 9.0)
except atune.AtuneError as error:
    message = str(error)

# The rejected handle did not consume either parked operation.
left.tell(left_trial, 1.0)
right.tell(right_trial, 2.0)
left_state = left.trials[0].state
right_state = right.trials[0].state
"#,
        );
        let message: String = module.getattr("message").unwrap().extract().unwrap();
        let left_state: String = module.getattr("left_state").unwrap().extract().unwrap();
        let right_state: String = module.getattr("right_state").unwrap().extract().unwrap();
        assert!(
            message.contains("does not match"),
            "wrong-handle error: {message}"
        );
        assert_eq!(left_state, "complete");
        assert_eq!(right_state, "complete");
    });
}

/// A core terminal validation failure leaves the parked context usable for an
/// exact retry instead of retiring it before durable success.
#[test]
fn failed_manual_tell_keeps_the_operation_retryable() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"manual_tell_retry",
            cr#"
import atune

study = atune.create_study(direction=["minimize", "maximize"], seed=3)
trial = study.ask()
trial.suggest_float("x", 0.0, 1.0)
message = ""
try:
    study.tell(trial, 1.0)
except atune.AtuneError as error:
    message = str(error)

# Wrong objective arity committed nothing; the same exact handle can retry.
study.tell(trial, [1.0, 2.0])
state = study.trials[0].state
values = study.trials[0].values
"#,
        );
        let message: String = module.getattr("message").unwrap().extract().unwrap();
        let state: String = module.getattr("state").unwrap().extract().unwrap();
        let values: Vec<f64> = module.getattr("values").unwrap().extract().unwrap();
        assert!(message.contains("2 objective"), "arity error: {message}");
        assert_eq!(state, "complete");
        assert_eq!(values, [1.0, 2.0]);
    });
}

/// A terminal commit followed by a finalization callback error still retires
/// the parked owner; the next ask recovers the outbox and proceeds.
#[test]
fn study_committed_manual_tell_retires_owner_when_finalization_errors() {
    crate::init_python();
    Python::attach(|py| {
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let sampler: Arc<dyn Sampler> = Arc::new(FailsOnceCapturingFinalizedSamplerState {
            saw_terminal_callback: AtomicBool::new(false),
            fail_next_state: AtomicBool::new(false),
        });
        let scheduler: Arc<dyn Scheduler> = Arc::new(NopScheduler::new());
        let inner = atune_facade::Study::builder()
            .storage(Arc::clone(&storage))
            .sampler(Arc::clone(&sampler))
            .scheduler(Arc::clone(&scheduler))
            .create(StudyConfig::new("python-tell-finalization-recovery"))
            .unwrap();
        let study = pyo3::Bound::new(
            py,
            Study::new(
                inner,
                storage,
                sampler,
                scheduler,
                HandleSettings::default(),
            ),
        )
        .unwrap();

        let trial = study.call_method0("ask").unwrap();
        trial
            .call_method1("suggest_float", ("x", 0.0, 1.0))
            .unwrap();
        let error = study
            .call_method1("tell", (&trial, 0.5))
            .expect_err("the post-commit sampler state capture fails once");
        assert!(
            error
                .to_string()
                .contains("injected terminal callback failure"),
            "tell error: {error}"
        );
        let states: Vec<String> = study
            .getattr("trials")
            .unwrap()
            .try_iter()
            .unwrap()
            .map(|trial| trial.unwrap().getattr("state").unwrap().extract().unwrap())
            .collect();
        assert_eq!(states, ["complete"], "terminal write already committed");

        let next_trial = study
            .call_method0("ask")
            .expect("the completed owner is retired and finalization retries");
        next_trial
            .call_method1("suggest_float", ("x", 0.0, 1.0))
            .unwrap();
        study.call_method1("tell", (&next_trial, 0.25)).unwrap();
        let states: Vec<String> = study
            .getattr("trials")
            .unwrap()
            .try_iter()
            .unwrap()
            .map(|trial| trial.unwrap().getattr("state").unwrap().extract().unwrap())
            .collect();
        assert_eq!(states, ["complete", "complete"]);
    });
}

/// A parked ask/tell owner is finalized even when Python releases both handles
/// on a thread other than the one that created them. The join is the only
/// synchronization: the reopened `SQLite` file is inspected after that thread has
/// finished, never after a timing-based delay.
#[test]
fn wrong_thread_drop_finalizes_parked_trial() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"wrong_thread_drop",
            cr#"
import atune
import os
import tempfile
import threading

path = os.path.join(tempfile.mkdtemp(), "drop.db")
study = atune.create_study(direction="minimize", storage=path, seed=11)
trial = study.ask()
trial.suggest_float("x", 0.0, 1.0)

# Transfer the only Python references to the worker. Its join is the
# deterministic ownership hand-off; no sleep is needed.
handles = [study, trial]
study = None
trial = None
def discard_handles():
    handles.pop()  # Trial
    handles.pop()  # Study, with the parked owner
worker = threading.Thread(target=discard_handles)
worker.start()
worker.join()

reopened = atune.load_study(path)
states = [trial.state for trial in reopened.trials]
running = [state for state in states if state == "running"]

# A finalized owner must not leave ask/tell parked on the reopened handle.
next_trial = reopened.ask()
next_trial.suggest_float("x", 0.0, 1.0)
reopened.tell(next_trial, 0.25)
after = [trial.state for trial in reopened.trials]
"#,
        );
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        let running: Vec<String> = module.getattr("running").unwrap().extract().unwrap();
        let after: Vec<String> = module.getattr("after").unwrap().extract().unwrap();
        assert_eq!(states, ["failed"], "dropped parked work is terminalized");
        assert!(running.is_empty(), "no dropped trial may remain Running");
        assert_eq!(after, ["failed", "complete"]);
    });
}

/// Dropping only the Trial on another thread retires the owning Study's parked
/// slot; the same Python Study can ask again without being permanently wedged.
#[test]
fn wrong_thread_trial_drop_allows_same_study_to_continue() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"wrong_thread_trial_drop",
            cr#"
import atune
import threading

study = atune.create_study(direction="minimize", seed=13)
trial = study.ask()
trial.suggest_float("x", 0.0, 1.0)

handles = [trial]
trial = None
worker = threading.Thread(target=lambda: handles.pop())
worker.start()
worker.join()

next_trial = study.ask()
next_trial.suggest_float("x", 0.0, 1.0)
study.tell(next_trial, 0.25)
states = [trial.state for trial in study.trials]
"#,
        );
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        assert_eq!(
            states,
            ["failed", "complete"],
            "an inactive parked owner must not block the same Study handle"
        );
    });
}

/// A failed terminal validation keeps the exact parked owner retryable, and a
/// successful retry releases it so the next ask can proceed.
#[test]
fn ask_tell_recovery_releases_owner_after_retry() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"ask_tell_recovery_owner",
            cr#"
import atune

study = atune.create_study(direction=["minimize", "maximize"], seed=12)
trial = study.ask()
trial.suggest_float("x", 0.0, 1.0)
try:
    study.tell(trial, 1.0)  # wrong objective arity; must not consume the owner
except atune.AtuneError as error:
    rejected = str(error)
state_after_rejection = study.trials[0].state

study.tell(trial, [1.0, 2.0])
state_after_retry = study.trials[0].state

# If tell retired the owner before durable success, this ask would report that
# a previous trial is still outstanding or the durable state would stay live.
next_trial = study.ask()
next_trial.suggest_float("x", 0.0, 1.0)
study.tell(next_trial, [2.0, 3.0])
states = [trial.state for trial in study.trials]
"#,
        );
        let rejected: String = module.getattr("rejected").unwrap().extract().unwrap();
        let state_after_rejection: String = module
            .getattr("state_after_rejection")
            .unwrap()
            .extract()
            .unwrap();
        let state_after_retry: String = module
            .getattr("state_after_retry")
            .unwrap()
            .extract()
            .unwrap();
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        assert!(
            rejected.contains("2 objective"),
            "arity rejection: {rejected}"
        );
        assert_eq!(state_after_rejection, "running");
        assert_eq!(state_after_retry, "complete");
        assert_eq!(states, ["complete", "complete"]);
    });
}

/// 7. A `Trial` stashed by the objective and touched after `optimize` returns
///    raises `AtuneError` (the liveness guard), rather than crashing.
#[test]
fn expired_trial_raises_atune_error() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"expired_trial",
            cr#"
import atune
study = atune.create_study(seed=0)
stash = {}
def objective(trial):
    stash["trial"] = trial
    return trial.suggest_float("x", 0.0, 1.0)
study.optimize(objective, n_trials=3)
outcome = ""
try:
    stash["trial"].suggest_float("y", 0.0, 1.0)
except atune.AtuneError:
    outcome = "atune-error"
except BaseException as error:
    outcome = "other:" + type(error).__name__
"#,
        );
        let outcome: String = module.getattr("outcome").unwrap().extract().unwrap();
        assert_eq!(
            outcome, "atune-error",
            "an expired trial must raise AtuneError, got {outcome:?}"
        );
    });
}
