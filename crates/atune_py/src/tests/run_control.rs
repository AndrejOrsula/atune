//! Run control: timeouts, stop, callbacks, `catch`, targets and re-entry.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::{Bound, Py, PyAny, PyAnyMethods, PyStringMethods, Python};
use std::sync::{Arc, Barrier};

use super::support;
use crate::objective::ErrSlot;
use crate::study::{HandleSettings, Study};
use atune_facade::Random;
use std::thread;

#[test]
fn callback_error_slot_first_record_wins_under_race() {
    crate::init_python();
    Python::attach(|py| {
        let slot = Arc::new(ErrSlot::default());
        let start = Arc::new(Barrier::new(8));
        let errors: Vec<_> = (0..8)
            .map(|index| PyRuntimeError::new_err(format!("race-{index}")))
            .collect();
        thread::scope(|scope| {
            for error in errors {
                let slot = Arc::clone(&slot);
                let start = Arc::clone(&start);
                scope.spawn(move || {
                    start.wait();
                    slot.record(error);
                });
            }
        });

        let first = slot.read(py).expect("one racing callback must win");
        let first_value = first.value(py);
        let first_message = first_value.str().unwrap().to_string_lossy().into_owned();
        assert!(
            (0..8).any(|index| first_message == format!("race-{index}")),
            "unexpected first callback error: {first_message:?}"
        );
        slot.record(PyRuntimeError::new_err("late-error"));
        let reread = slot.read(py).expect("the winning error remains recorded");
        assert!(
            first_value.is(reread.value(py)),
            "later callback errors must not replace the first error"
        );
    });
}

#[test]
fn callback_error_read_preserves_python_exception_and_traceback() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"callback_error_traceback",
            c"def fail():\n    raise RuntimeError('original callback error')\n",
        );
        let original = module.getattr("fail").unwrap().call0().unwrap_err();
        let expected = original.clone_ref(py);
        let original_traceback = original
            .traceback(py)
            .expect("Python raised with traceback");
        let slot = ErrSlot::default();
        slot.record(original);

        let read = slot
            .read(py)
            .expect("the original Python error was recorded");
        assert!(expected.value(py).is(read.value(py)));
        assert!(original_traceback.is(read.traceback(py).expect("traceback is preserved")));
    });
}

/// A nested optimize is rejected without resetting the outer run's stop flag;
/// the slot is released so a later optimize starts normally.
#[test]
fn nested_optimize_is_rejected_without_clearing_outer_stop() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"nested_optimize_guard",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
outer = []
inner = []
nested_error = ""

def inner_objective(trial):
    inner.append(trial.number)
    return trial.suggest_float("x", 0.0, 1.0)

def outer_objective(trial):
    outer.append(trial.number)
    global nested_error
    if len(outer) == 1:
        study.stop()
        try:
            study.optimize(inner_objective, n_trials=1)
        except atune.AtuneError as error:
            nested_error = str(error)
    return trial.suggest_float("x", 0.0, 1.0)

study.optimize(outer_objective, n_trials=3)
after_outer = len(study.trials)
study.optimize(lambda trial: trial.suggest_float("x", 0.0, 1.0), n_trials=1)
after_followup = len(study.trials)
"#,
        );
        let outer: Vec<u64> = module.getattr("outer").unwrap().extract().unwrap();
        let inner: Vec<u64> = module.getattr("inner").unwrap().extract().unwrap();
        let nested_error: String = module.getattr("nested_error").unwrap().extract().unwrap();
        assert_eq!(outer, [0]);
        assert!(inner.is_empty(), "the nested run must not start a trial");
        assert!(
            nested_error.contains("already running"),
            "nested optimize must report the active-run error: {nested_error:?}"
        );
        assert_eq!(
            module
                .getattr("after_outer")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            1
        );
        assert_eq!(
            module
                .getattr("after_followup")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            2,
            "a later optimize must acquire a fresh run slot"
        );
    });
}

/// Re-evaluation owns the same active-run slot: it cannot start inside an
/// optimize objective, then releases it for a later legitimate call.
#[test]
fn reevaluate_reentry_is_rejected_and_the_slot_is_released() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"reevaluate_guard",
            cr#"
import atune

study = atune.create_study(direction="minimize", n_test_seeds=1, seed=0)
nested_error = ""

def inner_objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)

def outer_objective(trial):
    global nested_error
    try:
        study.reevaluate(inner_objective, top_k=1)
    except atune.AtuneError as error:
        nested_error = str(error)
    return trial.suggest_float("x", 0.0, 1.0)

study.optimize(outer_objective, n_trials=1)
report = study.reevaluate(inner_objective, top_k=1)
"#,
        );
        let nested_error: String = module.getattr("nested_error").unwrap().extract().unwrap();
        assert!(nested_error.contains("already running"), "{nested_error:?}");
        assert_eq!(
            module
                .getattr("report")
                .unwrap()
                .getattr("best")
                .unwrap()
                .extract::<u64>()
                .unwrap(),
            0
        );
    });
}

/// 44. `n_trials=None` with a `timeout=` ends on the **deadline**,
///     and every trial it recorded is a whole trial.
///
/// Deliberately not a wall-clock assertion. The first run has *no* trial bound
/// and a sampler that never exhausts, so the only thing that can end it is the
/// timeout — if the deadline were not honoured the test would hang rather than
/// fail on a tight window. The second run pins the other direction: a
/// thousand-trial bound that the timeout cuts short, so `n < 1000` proves the
/// deadline (not the count) ended it. The invariants — every state `complete`,
/// nothing left `running` or `waiting`, at least one trial — are what "no trial
/// is half-recorded" means here.
#[test]
fn timeout_ends_the_run_and_records_whole_trials() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"timeout_stops",
            cr#"
import atune, time

def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    time.sleep(0.05)
    return x

# No trial bound at all: the timeout is the only stop condition there is.
unbounded = atune.create_study(direction="minimize", seed=0)
unbounded.optimize(objective, n_trials=None, timeout=2.0)
unbounded_states = [t.state for t in unbounded.trials]
unbounded_values = [t.value for t in unbounded.trials]

# A bound the timeout must cut short: 1000 trials of 50 ms cannot fit in 2 s.
# Both windows outlast a loaded runner's stall before the first trial.
bounded = atune.create_study(direction="minimize", seed=0)
bounded.optimize(objective, n_trials=1000, timeout=2.0)
bounded_n = len(bounded.trials)
bounded_states = [t.state for t in bounded.trials]

# A timeout that cannot be meant is refused rather than read as "stop now".
try:
    atune.create_study(seed=0).optimize(objective, n_trials=1, timeout=-1.0)
    refused = "accepted"
except atune.AtuneError as error:
    refused = str(error)
"#,
        );
        let states = |name: &str| {
            module
                .getattr(name)
                .unwrap()
                .extract::<Vec<String>>()
                .unwrap()
        };
        let unbounded_states = states("unbounded_states");
        assert!(
            !unbounded_states.is_empty(),
            "the timeout must let at least one trial run"
        );
        assert!(
            unbounded_states.iter().all(|state| state == "complete"),
            "every recorded trial must be whole, got {unbounded_states:?}"
        );
        let values: Vec<Option<f64>> = module
            .getattr("unbounded_values")
            .unwrap()
            .extract()
            .unwrap();
        assert!(
            values.iter().all(Option::is_some),
            "a complete trial carries its value: {values:?}"
        );
        let bounded_n: usize = module.getattr("bounded_n").unwrap().extract().unwrap();
        assert!(
            (1..1000).contains(&bounded_n),
            "the deadline, not the trial count, must have ended the run; ran {bounded_n} trials"
        );
        assert!(
            states("bounded_states")
                .iter()
                .all(|state| state == "complete"),
            "no trial may be left half-recorded when the deadline bites"
        );
        let refused: String = module.getattr("refused").unwrap().extract().unwrap();
        assert!(
            refused.contains("timeout="),
            "a negative timeout must be refused, naming the keyword; got {refused:?}"
        );
    });
}

/// 45. `Study.stop()` from inside an objective ends the run after
///     the trial that called it — and that trial is recorded like any other.
#[test]
fn stop_from_an_objective_ends_the_run() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"stop_objective",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
calls = {"n": 0}
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    calls["n"] += 1
    if calls["n"] == 3:
        study.stop()
    return x
# A bound far beyond what should run, so only the stop can end this.
study.optimize(objective, n_trials=50)
n_calls = calls["n"]
states = [t.state for t in study.trials]
last_has_value = study.trials[-1].value is not None
"#,
        );
        let n_calls: usize = module.getattr("n_calls").unwrap().extract().unwrap();
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        assert_eq!(
            n_calls, 3,
            "the objective must not be called again after stop"
        );
        assert_eq!(
            states,
            vec!["complete".to_owned(); 3],
            "the trial that asked to stop is completed and recorded, like any other"
        );
        assert!(
            module
                .getattr("last_has_value")
                .unwrap()
                .extract::<bool>()
                .unwrap(),
            "stop() is not a cancellation: the trial in flight keeps its value"
        );
    });
}

/// A lease renewal after `Study.stop()` stores a real wall-clock
/// heartbeat, not the run's deadline (`u64::MAX` without a timeout): the
/// objective that stops the run keeps going for longer than one renewal
/// interval (1 s), so at least one renewal follows the stop. The journal is
/// read back from the journal file itself.
#[test]
fn stop_keeps_lease_heartbeats_on_the_wall_clock() {
    use atune_facade::clock::{Clock, SystemClock};
    use atune_facade::storage::{JournalStorage, StudyCatalog};

    crate::init_python();
    let (path, tmp): (String, Py<PyAny>) = Python::attach(|py| {
        let module = support::run(
            py,
            c"stop_heartbeat",
            cr#"
import os, tempfile, time
import atune
tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "stopped.atj")
study = atune.create_study(storage=path, direction="minimize", seed=0)
def objective(trial):
    study.stop()
    time.sleep(2.5)  # spans at least one 1 s lease renewal
    return trial.suggest_float("x", 0.0, 1.0)
study.optimize(objective, n_trials=5)
"#,
        );
        (
            module.getattr("path").unwrap().extract().unwrap(),
            module.getattr("tmp").unwrap().unbind(),
        )
    });
    let finished = SystemClock::new().now_millis();
    let storage = Arc::new(JournalStorage::try_new(&path).unwrap());
    let summaries = storage.list_studies().unwrap();
    let study = atune_facade::Study::builder()
        .storage(storage)
        .load(summaries[0].id)
        .unwrap();
    let view = study.view().unwrap();
    let trials: Vec<_> = view.all().collect();
    let [trial] = trials.as_slice() else {
        panic!("stop() ends the run after one trial");
    };
    let heartbeat = trial
        .heartbeat_millis
        .expect("a renewed trial records a heartbeat");
    assert!(
        heartbeat >= trial.created_at_millis && heartbeat <= finished,
        "heartbeat {heartbeat} must be a wall-clock time between the trial's creation ({}) and \
         the end of the run ({finished})",
        trial.created_at_millis
    );
    drop(study);
    Python::attach(|py| tmp.call_method0(py, "cleanup").unwrap());
}

/// A `stop()` raised while `optimize` is still setting up, here from the
/// `callbacks=` iterable's `__iter__`, ends the run before its first trial,
/// as it did when the stop travelled through the run clock.
#[test]
fn stop_during_optimize_setup_runs_no_trial() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"stop_during_setup",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
calls = {"objective": 0, "callback": 0}
def callback(study, trial):
    calls["callback"] += 1
class StoppingCallbacks:
    def __iter__(self):
        study.stop()
        return iter([callback])
def objective(trial):
    calls["objective"] += 1
    return trial.suggest_float("x", 0.0, 1.0)
study.optimize(objective, n_trials=5, callbacks=StoppingCallbacks())
stopped = (len(study.trials), calls["objective"], calls["callback"])
# The request belonged to that run: the next one starts unstopped.
study.optimize(objective, n_trials=2)
"#,
        );
        let stopped: (usize, usize, usize) = module.getattr("stopped").unwrap().extract().unwrap();
        assert_eq!(
            stopped,
            (0, 0, 0),
            "a stop() during setup must start no trial, objective or callback"
        );
        let after = module
            .getattr("study")
            .unwrap()
            .getattr("trials")
            .unwrap()
            .len()
            .unwrap();
        assert_eq!(after, 2, "the next optimize must not inherit the stop");
    });
}

/// A `KeyboardInterrupt` or `SystemExit` raised by a callback ends an
/// unbounded run after the trial that raised it and re-raises verbatim, as an
/// objective's does; any other callback exception still lets the run continue.
/// The objective stops the run itself after `SAFETY` calls, so a run the
/// interrupt fails to stop ends there instead of running forever.
#[test]
fn an_interrupting_callback_ends_an_unbounded_run() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"interrupting_callback",
            cr#"
import atune
SAFETY = 20
def run(error):
    study = atune.create_study(direction="minimize", seed=0)
    calls = {"objective": 0, "callback": 0}
    def objective(trial):
        calls["objective"] += 1
        if calls["objective"] == SAFETY:
            study.stop()
        return trial.suggest_float("x", 0.0, 1.0)
    def callback(_study, _trial):
        calls["callback"] += 1
        raise error
    try:
        study.optimize(objective, n_trials=None, callbacks=[callback])
    except BaseException as raised:
        outcome = (type(raised).__name__, raised is error)
    else:
        outcome = ("nothing", False)
    return (len(study.trials), calls["objective"], calls["callback"]) + outcome
interrupt = run(KeyboardInterrupt("callback interrupt"))
exit = run(SystemExit(3))
other = run(ValueError("callback boom"))
"#,
        );
        let outcome = |name: &str| -> (usize, usize, usize, String, bool) {
            module.getattr(name).unwrap().extract().unwrap()
        };
        assert_eq!(
            outcome("interrupt"),
            (1, 1, 1, "KeyboardInterrupt".to_owned(), true),
            "(trials, objective calls, callback calls, raised, verbatim): a callback's \
             KeyboardInterrupt must end the run after its trial and re-raise"
        );
        assert_eq!(
            outcome("exit"),
            (1, 1, 1, "SystemExit".to_owned(), true),
            "a callback's SystemExit must end the run after its trial and re-raise"
        );
        assert_eq!(
            outcome("other"),
            (20, 20, 20, "ValueError".to_owned(), true),
            "any other callback exception lets the run continue to the safety stop, then \
             re-raises"
        );
    });
}

/// 46. `Study.stop()` from inside a **callback** ends the run, with
///     `n_trials=None` — the two features that only compose if the callback runs
///     before the next `ask`.
#[test]
fn stop_from_a_callback_ends_the_run() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"stop_callback",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)
seen = []
def watchdog(_study, trial):
    seen.append(trial.number)
    if len(seen) == 2:
        _study.stop()
study.optimize(objective, n_trials=None, callbacks=[watchdog])
seen_numbers = seen
n_trials = len(study.trials)
"#,
        );
        let seen: Vec<usize> = module.getattr("seen_numbers").unwrap().extract().unwrap();
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(
            seen,
            vec![0, 1],
            "the callback saw exactly the trials that ran"
        );
        assert_eq!(
            n_trials, 2,
            "an unbounded run must end on the callback's stop()"
        );
    });
}

/// 47. A callback is called once per trial, in order, with
///     Optuna's two arguments: the very `Study` object and the finished
///     `FrozenTrial`.
///
/// This BITES on the arguments: passing anything but `(study, frozen_trial)` —
/// a trial alone, a copy of the study — breaks every migrated Optuna callback,
/// and the `is` check is what pins the identity rather than the shape.
#[test]
fn callbacks_receive_the_study_and_the_finished_trial() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"callback_args",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    if trial.number == 2:
        raise atune.Pruned()
    if trial.number == 3:
        raise ValueError("boom")
    return x
first = []
second = []
def one(arg_study, trial):
    first.append((arg_study is study, trial.number, trial.state, trial.value is not None))
def two(arg_study, trial):
    second.append(trial.number)
raised = ""
try:
    study.optimize(objective, n_trials=5, callbacks=[one, two])
except ValueError as error:
    raised = str(error)
numbers = [entry[1] for entry in first]
identical = all(entry[0] for entry in first)
states = [entry[2] for entry in first]
order = second
seen_len = len(study.trials)
"#,
        );
        let numbers: Vec<usize> = module.getattr("numbers").unwrap().extract().unwrap();
        assert_eq!(
            numbers,
            vec![0, 1, 2, 3, 4],
            "once per trial, in trial order — including the pruned and the failed one"
        );
        assert!(
            module
                .getattr("identical")
                .unwrap()
                .extract::<bool>()
                .unwrap(),
            "the first argument must be the study object itself, as Optuna's is"
        );
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        assert_eq!(
            states,
            vec![
                "complete".to_owned(),
                "complete".to_owned(),
                "pruned".to_owned(),
                "failed".to_owned(),
                "complete".to_owned(),
            ],
            "the trial is already recorded when the callback sees it"
        );
        let order: Vec<usize> = module.getattr("order").unwrap().extract().unwrap();
        assert_eq!(
            order,
            vec![0, 1, 2, 3, 4],
            "every callback runs for every trial"
        );
        assert_eq!(
            module
                .getattr("seen_len")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            5
        );
        let raised: String = module.getattr("raised").unwrap().extract().unwrap();
        assert!(
            raised.contains("boom"),
            "the objective's exception still re-raises after the run: {raised:?}"
        );
    });
}

/// 48. An exception raised **by a callback** is treated exactly as
///     one raised by an objective: the run finishes, the trials are unaffected,
///     and the first exception re-raises verbatim afterwards.
#[test]
fn a_callback_exception_re_raises_after_the_run() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"callback_raises",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)
calls = {"n": 0}
def bad(_study, _trial):
    calls["n"] += 1
    raise ValueError("callback boom %d" % calls["n"])
def after(_study, _trial):
    calls["after"] = calls.get("after", 0) + 1
raised = ""
kind = ""
try:
    study.optimize(objective, n_trials=4, callbacks=[bad, after])
except BaseException as error:
    raised = str(error)
    kind = type(error).__name__
states = [t.state for t in study.trials]
n_calls = calls["n"]
n_after = calls.get("after", 0)
"#,
        );
        let kind: String = module.getattr("kind").unwrap().extract().unwrap();
        let raised: String = module.getattr("raised").unwrap().extract().unwrap();
        assert_eq!(
            kind, "ValueError",
            "the exception re-raises with its own type"
        );
        assert_eq!(
            raised, "callback boom 1",
            "the FIRST exception wins, verbatim"
        );
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        assert_eq!(
            states,
            vec!["complete".to_owned(); 4],
            "a raising callback neither stops the run nor changes what a trial recorded"
        );
        assert_eq!(
            module
                .getattr("n_calls")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            4,
            "the callback keeps being called: the run continues"
        );
        assert_eq!(
            module
                .getattr("n_after")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            0,
            "the callbacks after the raising one are skipped for that trial"
        );
    });
}

/// 49. `catch=` is the one thing that changes behaviour: an
///     exception of a caught type is **not** re-raised at the end of the run,
///     while one that is not in `catch` still is. Either way every trial is
///     recorded `failed` and the run completes — atune's contract, unchanged.
#[test]
fn catch_swallows_only_the_types_it_names() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"catch_types",
            cr#"
import atune

class Flaky(RuntimeError):
    pass

def objective(trial):
    trial.suggest_float("x", 0.0, 1.0)
    raise Flaky("bad configuration")

# The exact type.
caught = atune.create_study(seed=0)
caught_outcome = "returned"
try:
    caught.optimize(objective, n_trials=4, catch=(Flaky,))
except BaseException as error:
    caught_outcome = "raised:" + type(error).__name__
caught_states = [t.state for t in caught.trials]

# A base class of it: `catch` is subclass-aware, as Optuna's `except` is.
by_base = atune.create_study(seed=0)
by_base_outcome = "returned"
try:
    by_base.optimize(objective, n_trials=2, catch=(RuntimeError,))
except BaseException as error:
    by_base_outcome = "raised:" + type(error).__name__

# Not in `catch`: today's behaviour, unchanged.
uncaught = atune.create_study(seed=0)
uncaught_outcome = "returned"
try:
    uncaught.optimize(objective, n_trials=3, catch=(KeyError,))
except BaseException as error:
    uncaught_outcome = "raised:" + type(error).__name__
uncaught_states = [t.state for t in uncaught.trials]
"#,
        );
        let text = |name: &str| module.getattr(name).unwrap().extract::<String>().unwrap();
        let states = |name: &str| {
            module
                .getattr(name)
                .unwrap()
                .extract::<Vec<String>>()
                .unwrap()
        };
        assert_eq!(
            text("caught_outcome"),
            "returned",
            "a caught exception must not be re-raised when the run ends"
        );
        assert_eq!(
            states("caught_states"),
            vec!["failed".to_owned(); 4],
            "swallowing the exception does not hide the failures: every trial is recorded failed"
        );
        assert_eq!(
            text("by_base_outcome"),
            "returned",
            "catch=(RuntimeError,) swallows a RuntimeError subclass"
        );
        assert_eq!(
            text("uncaught_outcome"),
            "raised:Flaky",
            "an exception not in catch= re-raises verbatim, as before"
        );
        assert_eq!(
            states("uncaught_states"),
            vec!["failed".to_owned(); 3],
            "and the run still completed all its trials first"
        );
    });
}

/// 50. The arguments are validated rather than quietly ignored: a
///     `catch` element that is not an exception type raises, and so does a
///     `callbacks` element that is not callable (a keyword that is
///     accepted and does nothing makes the script mean something else).
#[test]
fn catch_and_callbacks_validate_their_elements() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"catch_validation",
            cr#"
import atune
def objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)

def outcome(**kwargs):
    study = atune.create_study(seed=0)
    try:
        study.optimize(objective, n_trials=1, **kwargs)
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    except BaseException as error:
        return "other:" + type(error).__name__
    return "accepted:" + str(len(study.trials))

not_a_type = outcome(catch=(ValueError, 3))
not_an_exception = outcome(catch=(int,))
a_string = outcome(catch="ValueError")
not_callable = outcome(callbacks=[42])
# The empty default, and an explicit empty tuple, both mean "catch nothing".
empty = outcome(catch=())
"#,
        );
        let text = |name: &str| module.getattr(name).unwrap().extract::<String>().unwrap();
        for name in ["not_a_type", "not_an_exception", "a_string"] {
            let outcome = text(name);
            assert!(
                outcome.starts_with("atune-error:") && outcome.contains("exception"),
                "{name} must raise, naming what catch= takes; got {outcome:?}"
            );
        }
        let not_callable = text("not_callable");
        assert!(
            not_callable.starts_with("atune-error:") && not_callable.contains("callable"),
            "a non-callable callback must raise; got {not_callable:?}"
        );
        assert_eq!(
            text("empty"),
            "accepted:1",
            "catch=() is Optuna's default and catches nothing"
        );
    });
}

/// 51. `stop()` outside a run is harmless — the next `optimize`
///     clears the flag — and `callbacks` with `n_jobs > 1` is refused loudly
///     rather than failing inside the callback on a worker thread.
///
/// The first half BITES: without the reset, a stray `stop()` (or one left over
/// from the previous run) would make the next `optimize` return after zero
/// trials, which reads exactly like a study whose budget was already spent.
#[test]
fn stop_outside_a_run_is_harmless_and_callbacks_need_one_worker() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"stop_outside",
            cr#"
import atune
def objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)

study = atune.create_study(direction="minimize", seed=0)
study.stop()                      # nothing is running: a no-op
before = len(study.trials)
study.optimize(objective, n_trials=3)
after_stray_stop = len(study.trials)

# And a stop that ended a run does not bleed into the next one.
def stopping(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    study.stop()
    return x
study.optimize(stopping, n_trials=10)
after_stop_run = len(study.trials)
study.optimize(objective, n_trials=2)
after_next_run = len(study.trials)

parallel = atune.create_study(seed=0)
try:
    parallel.optimize(objective, n_trials=4, n_jobs=2, callbacks=[lambda s, t: None])
    refusal = "accepted"
except atune.AtuneError as error:
    refusal = str(error)
"#,
        );
        let count = |name: &str| module.getattr(name).unwrap().extract::<usize>().unwrap();
        assert_eq!(count("before"), 0);
        assert_eq!(
            count("after_stray_stop"),
            3,
            "a stop() with no run in flight must not end the next one"
        );
        assert_eq!(
            count("after_stop_run"),
            4,
            "the stopping run contributed exactly its one trial"
        );
        assert_eq!(
            count("after_next_run"),
            6,
            "the previous run's stop must not bleed into this one"
        );
        let refusal: String = module.getattr("refusal").unwrap().extract().unwrap();
        assert!(
            refusal.contains("n_jobs=1"),
            "callbacks with n_jobs > 1 must be refused, saying what to do; got {refusal:?}"
        );
    });
}

/// `target_value` ends `optimize` once the best trial meets it, and `ask`
/// then refuses a new trial.
#[test]
fn target_value_stops_a_python_study() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"target_value",
            cr#"
import atune
study = atune.create_study(target_value=0.3)
study.optimize(lambda trial: 1.0 / (trial.number + 1), n_trials=100)
n_trials = len(study.trials)
try:
    study.ask()
    asked = "accepted"
except atune.AtuneError as error:
    asked = str(error)
refusals = []
for kwargs in ({"direction": ["minimize", "maximize"]}, {}):
    try:
        atune.create_study(target_value=float("nan") if not kwargs else 1.0, **kwargs)
        refusals.append("accepted")
    except atune.AtuneError as error:
        refusals.append(str(error))
"#,
        );
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(n_trials, 4, "1.0, 0.5, 0.33 then 0.25 meets the target");
        let asked: String = module.getattr("asked").unwrap().extract().unwrap();
        assert!(asked.contains("target value"), "{asked}");
        let refusals: Vec<String> = module.getattr("refusals").unwrap().extract().unwrap();
        assert!(refusals[0].contains("single-objective"), "{refusals:?}");
        assert!(refusals[1].contains("finite"), "{refusals:?}");
    });
}

/// Rebuilding an optimization handle must not erase absent-baseline poisoning
/// while the Python wrapper retains the same sampler object.
#[test]
fn optimize_reuses_the_poisoned_seam_runtime() {
    use atune_facade::sampler::Sampler;
    use atune_facade::scheduler::{NopScheduler, Scheduler};
    use atune_facade::space::{Assignment, Distribution, ParamValue, SpaceSchema};
    use atune_facade::storage::{MemStorage, StateBlob, Storage};
    use atune_facade::trial::{FrozenTrial, TrialMeta};
    use atune_facade::{Error, Result, StudyConfig, StudyView};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct FailsOnceAfterTrial(AtomicBool);

    impl Sampler for FailsOnceAfterTrial {
        fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
            Random::new().infer_relative_space(study)
        }

        fn sample_relative(
            &self,
            study: &StudyView,
            trial: &TrialMeta,
            space: &SpaceSchema,
        ) -> Result<Assignment> {
            Random::new().sample_relative(study, trial, space)
        }

        fn sample_independent(
            &self,
            study: &StudyView,
            trial: &TrialMeta,
            name: &str,
            dist: &Distribution,
        ) -> Result<ParamValue> {
            Random::new().sample_independent(study, trial, name, dist)
        }

        fn after_trial(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<()> {
            if !self.0.swap(true, Ordering::SeqCst) {
                return Err(Error::Sampler("injected absent-baseline failure".into()));
            }
            Ok(())
        }

        fn state(&self) -> Result<Option<StateBlob>> {
            Ok(None)
        }

        fn reseed(&self, _seed: u64) {}
    }

    crate::init_python();
    Python::attach(|py| {
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let sampler: Arc<dyn Sampler> = Arc::new(FailsOnceAfterTrial(AtomicBool::new(false)));
        let scheduler: Arc<dyn Scheduler> = Arc::new(NopScheduler::new());
        let inner = atune_facade::Study::builder()
            .storage(Arc::clone(&storage))
            .sampler(Arc::clone(&sampler))
            .scheduler(Arc::clone(&scheduler))
            .create(StudyConfig::new("python-poisoned-seams"))
            .unwrap();
        let study = Bound::new(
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
        let objective = py.eval(c"lambda trial: 0.0", None, None).unwrap();
        let first = study
            .call_method1("optimize", (&objective, 1_usize))
            .expect_err("the initial sampler failure must reach Python");
        assert!(
            first
                .to_string()
                .contains("injected absent-baseline failure")
        );
        let second = study
            .call_method1("optimize", (&objective, 1_usize))
            .expect_err("a rebuilt handle must not reuse a poisoned sampler");
        assert!(second.to_string().contains("seam runtime is poisoned"));
    });
}

/// 1. `optimize` reaches the optimum of a 1-D bowl with TPE.
#[test]
fn optimize_reaches_the_optimum() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"reach_optimum",
            cr#"
import atune
study = atune.create_study(direction="minimize",
                           sampler=atune.samplers.Tpe(), seed=0)
def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    return (x - 0.3) ** 2
study.optimize(objective, n_trials=40)
best = study.best_trial
best_value = best.value
best_x = best.params["x"]
"#,
        );
        let best_value: f64 = module.getattr("best_value").unwrap().extract().unwrap();
        let best_x: f64 = module.getattr("best_x").unwrap().extract().unwrap();
        assert!(best_value < 0.1, "best value {best_value} is not small");
        assert!(
            (best_x - 0.3).abs() < 0.5,
            "best x {best_x} is not near 0.3"
        );
    });
}

/// 2. Raising `atune.Pruned` records the trial `pruned` and `optimize`
///    continues over the remaining trials.
#[test]
fn prune_records_pruned_and_optimize_continues() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"prune_records",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
count = {"n": 0}
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    count["n"] += 1
    if count["n"] % 3 == 0:
        raise atune.Pruned()
    return x
study.optimize(objective, n_trials=9)
states = [t.state for t in study.trials]
n_total = len(states)
n_pruned = sum(1 for s in states if s == "pruned")
n_complete = sum(1 for s in states if s == "complete")
"#,
        );
        let n_total: usize = module.getattr("n_total").unwrap().extract().unwrap();
        let n_pruned: usize = module.getattr("n_pruned").unwrap().extract().unwrap();
        let n_complete: usize = module.getattr("n_complete").unwrap().extract().unwrap();
        assert_eq!(n_total, 9, "every trial should be recorded");
        assert_eq!(n_pruned, 3, "every third trial is pruned");
        assert_eq!(n_complete, 6, "the rest complete — the loop continued");
    });
}

/// 3. The same seed yields the same best trial number and params.
#[test]
fn same_seed_is_deterministic() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"determinism",
            cr#"
import atune
def run_once():
    study = atune.create_study(direction="minimize",
                               sampler=atune.samplers.Tpe(), seed=7)
    def objective(trial):
        x = trial.suggest_float("x", -5.0, 5.0)
        y = trial.suggest_float("y", -5.0, 5.0)
        return x * x + y * y
    study.optimize(objective, n_trials=25)
    best = study.best_trial
    return (best.number, best.params["x"], best.params["y"])
first = run_once()
second = run_once()
identical = (first == second)
"#,
        );
        let identical: bool = module.getattr("identical").unwrap().extract().unwrap();
        assert!(identical, "same seed must reproduce the same best trial");
    });
}

/// 4. An objective that raises a foreign exception makes `optimize` raise and
///    records the trial `failed`.
#[test]
fn exception_propagates_and_records_failed() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"exception_prop",
            cr#"
import atune
study = atune.create_study(seed=0)
def objective(trial):
    trial.suggest_float("x", 0.0, 1.0)
    raise ValueError("boom")
raised = ""
try:
    study.optimize(objective, n_trials=5)
except Exception as error:
    raised = str(error)
states = [t.state for t in study.trials]
n_failed = sum(1 for s in states if s == "failed")
"#,
        );
        let raised: String = module.getattr("raised").unwrap().extract().unwrap();
        let n_failed: usize = module.getattr("n_failed").unwrap().extract().unwrap();
        assert!(raised.contains("boom"), "propagated message was {raised:?}");
        assert!(n_failed >= 1, "the failing trial must be recorded failed");
    });
}

#[test]
fn process_control_exceptions_bypass_catch_and_fail_the_trial() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"process_control_exception",
            cr#"
import atune
study = atune.create_study(seed=0)
def objective(trial):
    trial.suggest_float("x", 0.0, 1.0)
    raise KeyboardInterrupt("stop now")
try:
    study.optimize(objective, n_trials=5, n_jobs=1, catch=(BaseException,))
except KeyboardInterrupt as error:
    raised = str(error)
else:
    raised = "swallowed"
states = [trial.state for trial in study.trials]
"#,
        );
        let raised: String = module.getattr("raised").unwrap().extract().unwrap();
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        assert_eq!(raised, "stop now");
        assert_eq!(states, vec!["failed"]);
    });
}

/// A callback failure preserves the original Python exception and traceback
/// after the run finishes, then releases the study for a later optimize call.
#[test]
fn callback_exception_preserves_exception_and_traceback_after_run() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"callback_exception_continuation",
            cr#"
import atune
study = atune.create_study(seed=0)
objective_trials = []
class CallbackFailure(Exception):
    pass
failure = CallbackFailure("callback boom")
original_traceback = None
def objective(trial):
    objective_trials.append(trial.number)
    return 1.0
def callback(study, trial):
    global original_traceback
    if trial.number == 0:
        try:
            raise failure
        except CallbackFailure as error:
            original_traceback = error.__traceback__
            raise
try:
    study.optimize(objective, n_trials=4, callbacks=[callback])
except CallbackFailure as error:
    propagated = error
    tb = error.__traceback__
    traceback_preserved = False
    while tb is not None:
        if tb is original_traceback:
            traceback_preserved = True
            break
        tb = tb.tb_next
else:
    propagated = None
    traceback_preserved = False
first_run_trials = objective_trials.copy()
study.optimize(objective, n_trials=1)
states = [trial.state for trial in study.trials]
"#,
        );
        let objective_trials: Vec<usize> = module
            .getattr("objective_trials")
            .unwrap()
            .extract()
            .unwrap();
        let first_run_trials: Vec<usize> = module
            .getattr("first_run_trials")
            .unwrap()
            .extract()
            .unwrap();
        let states: Vec<String> = module.getattr("states").unwrap().extract().unwrap();
        let propagated = module.getattr("propagated").unwrap();
        let failure = module.getattr("failure").unwrap();
        let same_exception = propagated.is(&failure);
        let traceback_preserved: bool = module
            .getattr("traceback_preserved")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(first_run_trials, [0, 1, 2, 3]);
        assert_eq!(objective_trials, [0, 1, 2, 3, 4]);
        assert_eq!(states, vec!["complete".to_owned(); 5]);
        assert!(
            same_exception,
            "the original exception object must be re-raised"
        );
        assert!(
            traceback_preserved,
            "the original traceback must be retained"
        );
    });
}

/// 6. `optimize(..., n_jobs=4)` completes and records exactly `n_trials`.
#[test]
fn n_jobs_completes_all_trials() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"n_jobs",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    return x * x
study.optimize(objective, n_trials=20, n_jobs=4)
n_trials = len(study.trials)
has_best = study.best_trial is not None
"#,
        );
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        let has_best: bool = module.getattr("has_best").unwrap().extract().unwrap();
        assert_eq!(n_trials, 20, "four workers must run exactly 20 trials");
        assert!(has_best, "a best trial must exist");
    });
}

/// 8. The pruned-but-returned interaction bug (the must-fix): a study with a real pruning
///    scheduler whose objective CATCHES `atune.Pruned` and returns a normal
///    float is still recorded `pruned`, not `complete` — the loop consults the
///    context, mirroring core's `run_trial` (`TrialCtx::is_pruned`).
///
/// This BITES: with the consult reverted, every caught-and-returned trial is
/// recorded `complete` and `n_pruned` is `0` (verified by hand — see the report).
#[test]
fn catching_pruned_and_returning_still_records_pruned() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"catch_pruned",
            cr#"
import atune
sched = atune.schedulers.Median(n_startup_trials=1, n_min_trials=1)
study = atune.create_study(direction="minimize", scheduler=sched, seed=0)
count = {"n": 0}
def objective(trial):
    trial.suggest_float("x", 0.0, 1.0)
    n = count["n"]
    count["n"] += 1
    # The first three trials report a good (low) curve and complete, forming the
    # baseline; every later trial reports a much worse curve and is pruned.
    base = 0.0 if n < 3 else 100.0
    for step in range(1, 6):
        try:
            trial.report(base + float(step), step)
        except atune.Pruned:
            break  # caught: the objective still returns a normal value below
    return 0.0
study.optimize(objective, n_trials=8)
states = [t.state for t in study.trials]
n_pruned = sum(1 for s in states if s == "pruned")
n_complete = sum(1 for s in states if s == "complete")
"#,
        );
        let n_pruned: usize = module.getattr("n_pruned").unwrap().extract().unwrap();
        let n_complete: usize = module.getattr("n_complete").unwrap().extract().unwrap();
        assert!(
            n_pruned >= 1,
            "a trial the scheduler pruned must be recorded pruned even though the objective \
             caught atune.Pruned and returned a value (got {n_pruned} pruned)"
        );
        assert_eq!(n_complete, 3, "only the baseline trials complete");
    });
}

/// 9. A pruning scheduler that the objective lets propagate prunes at least one
///    trial over N (Asha, `atune.Pruned` propagates naturally).
#[test]
fn asha_prunes_at_least_one_trial() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"asha_prune",
            cr#"
import atune
study = atune.create_study(direction="minimize",
                           scheduler=atune.schedulers.Asha(1, 27), seed=0)
def objective(trial):
    x = trial.suggest_float("x", 0.0, 10.0)
    value = x
    for step in range(1, 28):
        trial.report(x * float(step), step)  # bad x -> high, pruned at a rung
        value = x * float(step)
    return value
study.optimize(objective, n_trials=30)
states = [t.state for t in study.trials]
n_pruned = sum(1 for s in states if s == "pruned")
n_total = len(states)
"#,
        );
        let n_pruned: usize = module.getattr("n_pruned").unwrap().extract().unwrap();
        let n_total: usize = module.getattr("n_total").unwrap().extract().unwrap();
        assert_eq!(n_total, 30);
        assert!(n_pruned >= 1, "ASHA must prune at least one weak trial");
    });
}

/// The load-per-`optimize` resume path accumulates trials and is deterministic
/// with a *stateful* sampler (CMA-ES). Two `optimize` calls on one study must
/// **continue** the evolution (16 trials total, not a restart), and two
/// identical split schedules under the same seed must reproduce bit-for-bit —
/// which holds only if `load` restores the persisted sampler state exactly
/// (the contract the delegated `optimize` rests on).
#[test]
fn split_optimize_accumulates_and_is_deterministic() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"split_optimize",
            cr#"
import atune

def bowl(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    y = trial.suggest_float("y", -5.0, 5.0)
    return (x - 0.3) ** 2 + (y + 1.0) ** 2

def split_run():
    s = atune.create_study(direction="minimize",
                           sampler=atune.samplers.CmaEs(), seed=7)
    s.optimize(bowl, n_trials=8)   # first half
    s.optimize(bowl, n_trials=8)   # resumes: continues the CMA-ES evolution
    return s

b = split_run()
c = split_run()
count = len(b.trials)
best_b = (b.best_trial.params["x"], b.best_trial.params["y"], b.best_trial.value)
best_c = (c.best_trial.params["x"], c.best_trial.params["y"], c.best_trial.value)
identical = best_b == best_c
"#,
        );
        let count: usize = module.getattr("count").unwrap().extract().unwrap();
        let identical: bool = module.getattr("identical").unwrap().extract().unwrap();
        assert_eq!(
            count, 16,
            "two optimize(8) calls must accumulate to 16 trials, not restart"
        );
        assert!(
            identical,
            "the split/resume path must be deterministic (load restores CMA-ES state exactly)"
        );
    });
}

/// `create_study(resource_unit=...)` persists the unit a reopen reads back and
/// refuses a conflicting one, and `optimize(max_resource=...)` stops admitting
/// trials once this call's charge reaches the amount, counted per call on top
/// of what the study already spent.
#[test]
fn resource_unit_persists_and_max_resource_stops_each_call() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"resource_budget",
            cr#"
import os
import tempfile
import atune

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    for step in range(1, 11):
        trial.report(x * x, step)
    return x * x

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "budget.atj")
study = atune.create_study(direction="minimize", storage=path, name="budget",
                           seed=3, resource_unit="episodes")
unit = study.resource_unit
study.optimize(objective, max_resource=35)
first = (len(study.trials), study.resource_ledger().total)
study.optimize(objective, max_resource=20)
second = (len(study.trials), study.resource_ledger().total)
del study

reopened = atune.create_study(direction="minimize", storage=path, name="budget",
                              seed=3, load_if_exists=True)
reopened_unit = (reopened.resource_unit, reopened.resource_ledger().unit)
del reopened

errors = []
for call in (
    lambda: atune.create_study(direction="minimize", storage=path, name="budget",
                               seed=3, load_if_exists=True, resource_unit="steps"),
    lambda: atune.create_study(resource_unit=""),
    lambda: atune.create_study().optimize(objective, max_resource=0),
):
    try:
        call()
        errors.append("accepted")
    except atune.AtuneError as error:
        errors.append(str(error))

defaults = [atune.create_study(resource_unit=name).resource_unit
            for name in (None, "steps", "walltime", "walltime_ms", "tokens")]
"#,
        );
        let unit: String = module.getattr("unit").unwrap().extract().unwrap();
        assert_eq!(unit, "episodes");
        let first: (usize, u64) = module.getattr("first").unwrap().extract().unwrap();
        assert_eq!(
            first,
            (4, 40),
            "admission stops once the charge reaches 35; the crossing trial finishes"
        );
        let second: (usize, u64) = module.getattr("second").unwrap().extract().unwrap();
        assert_eq!(
            second,
            (6, 60),
            "the second call adds its own 20 on top of the 40 already spent"
        );
        let reopened_unit: (String, String) =
            module.getattr("reopened_unit").unwrap().extract().unwrap();
        assert_eq!(
            reopened_unit,
            ("episodes".to_owned(), "episodes".to_owned()),
            "a reopen without resource_unit= keeps the stored unit"
        );
        let errors: Vec<String> = module.getattr("errors").unwrap().extract().unwrap();
        let [first, second, third] = errors.as_slice() else {
            panic!("expected three resource-unit errors");
        };
        assert!(
            first.contains("resource_unit=\"steps\"") && first.contains("\"episodes\""),
            "a conflicting unit names both, got {first:?}"
        );
        assert!(second.contains("resource_unit="), "got {second:?}");
        assert!(third.contains("max_resource="), "got {third:?}");
        let defaults: Vec<String> = module.getattr("defaults").unwrap().extract().unwrap();
        assert_eq!(
            defaults,
            ["steps", "steps", "walltime_ms", "walltime_ms", "tokens"]
        );
    });
}
