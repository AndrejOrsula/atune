//! Run control: timeouts, stop, callbacks, `catch`, targets and re-entry.

use pyo3::prelude::*;

use super::run;

/// A nested optimize is rejected without resetting the outer run's stop flag;
/// the slot is released so a later optimize starts normally.
#[test]
fn nested_optimize_is_rejected_without_clearing_outer_stop() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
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
        let module = run(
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
        let module = run(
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
        let module = run(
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

/// 46. `Study.stop()` from inside a **callback** ends the run, with
///     `n_trials=None` — the two features that only compose if the callback runs
///     before the next `ask`.
#[test]
fn stop_from_a_callback_ends_the_run() {
    crate::init_python();
    Python::attach(|py| {
        let module = run(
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
        let module = run(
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
        let module = run(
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
        let module = run(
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
        let module = run(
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
        let module = run(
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
        let module = run(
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
