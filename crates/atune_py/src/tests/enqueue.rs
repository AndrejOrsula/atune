//! `Study.enqueue`: the template queue and how runs consume it.

use pyo3::prelude::{PyAnyMethods, Python};

use super::support;

/// 36. `Study.enqueue` makes the enqueued configuration the next
///     trial's parameters, ahead of anything the sampler would have drawn.
///
/// The warm-start verb Optuna spells `enqueue_trial`. The bug this pins is
/// subtle and was found while writing it: the template queue belongs to the
/// **handle**, and `optimize` runs on a freshly `load`ed one — so a template
/// pushed onto the creating handle's queue would never be consumed, and the
/// enqueued configuration would be silently ignored.
#[test]
fn enqueue_fixes_the_next_trials_parameters() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"enqueue_config",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
study.enqueue({"x": 0.125, "k": 3, "flag": True})
study.enqueue({"x": -0.5, "k": 1, "flag": False})

seen = []

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    k = trial.suggest_int("k", 1, 4)
    flag = trial.suggest_bool("flag")
    seen.append((x, k, flag))
    return x * x

study.optimize(objective, n_trials=5)
first_two = seen[:2]

# A categorical goes in as its label, resolved against the choices the study has
# already recorded; an unknown parameter's choices cannot be resolved and say so.
def outcome(call):
    try:
        call()
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    except BaseException as error:
        return "other:" + type(error).__name__
    return "accepted"

cat_study = atune.create_study(direction="minimize", seed=0)
def cat_objective(trial):
    opt = trial.suggest_categorical("opt", ["adam", "sgd"])
    return 1.0 if opt == "adam" else 0.0
cat_study.optimize(cat_objective, n_trials=4)
cat_accepted = outcome(lambda: cat_study.enqueue({"opt": "sgd"}))
cat_study.optimize(cat_objective, n_trials=1)
enqueued_choice = cat_study.trials[4].params["opt"]

unknown = outcome(lambda: cat_study.enqueue({"never_seen": "x"}))
not_a_choice = outcome(lambda: cat_study.enqueue({"opt": "rmsprop"}))

"#,
        );
        let first_two: Vec<(f64, i64, bool)> =
            module.getattr("first_two").unwrap().extract().unwrap();
        assert_eq!(
            first_two,
            vec![(0.125, 3, true), (-0.5, 1, false)],
            "the two enqueued configurations are the first two trials, in FIFO order"
        );
        let cat_accepted: String = module.getattr("cat_accepted").unwrap().extract().unwrap();
        assert_eq!(cat_accepted, "accepted", "a known categorical enqueues");
        let choice: String = module
            .getattr("enqueued_choice")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(choice, "sgd", "and it is what the next trial evaluates");
        let unknown: String = module.getattr("unknown").unwrap().extract().unwrap();
        assert!(
            unknown.starts_with("atune-error:") && unknown.contains("no recorded choices"),
            "a categorical the study has never seen must say so, got {unknown:?}"
        );
        let not_a_choice: String = module.getattr("not_a_choice").unwrap().extract().unwrap();
        assert!(
            not_a_choice.starts_with("atune-error:") && not_a_choice.contains("recorded choices"),
            "a label outside the choice set must name the choices, got {not_a_choice:?}"
        );
    });
}

/// Callback enqueue is visible to the next ask of the same optimize run and
/// keeps FIFO order with the template that was already waiting.
#[test]
fn callback_enqueue_reaches_the_next_trial_of_the_active_run() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"callback_enqueue_active_run",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
seen = []

def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    seen.append((trial.number, x))
    return x

def callback(current, trial):
    if trial.number == 0:
        current.enqueue({"x": 0.123})

study.optimize(objective, n_trials=2, callbacks=[callback])
active_values = seen[:]
"#,
        );
        let active_values: Vec<(u64, f64)> =
            module.getattr("active_values").unwrap().extract().unwrap();
        assert_eq!(
            active_values.len(),
            2,
            "the requested run must make two asks"
        );
        assert_eq!(active_values[0].0, 0, "the first trial keeps its number");
        assert_eq!(active_values[1], (1, 0.123));
    });
}

/// Stopping or failing a run consumes only the issued template; later entry
/// points retain the rest of the shared in-process FIFO queue.
#[test]
fn queue_retains_unconsumed_templates_after_stop_and_error() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"queue_retention",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
seen = []
study.enqueue({"x": 0.11})
study.enqueue({"x": 0.22})

def stop_objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    seen.append(x)
    study.stop()
    return x

study.optimize(stop_objective, n_trials=10)

def normal_objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    seen.append(x)
    return x

study.optimize(normal_objective, n_trials=1)
study.enqueue({"x": 0.33})
study.enqueue({"x": 0.44})

def failing_objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    seen.append(x)
    raise ValueError("expected failure")

try:
    study.optimize(failing_objective, n_trials=1)
except ValueError:
    pass
study.optimize(normal_objective, n_trials=1)

study.enqueue({"x": 0.55})
trial = study.ask()
manual_value = trial.suggest_float("x", 0.0, 1.0)
study.tell(trial, manual_value)
"#,
        );
        let seen: Vec<f64> = module.getattr("seen").unwrap().extract().unwrap();
        assert_eq!(seen[0], 0.11);
        assert_eq!(seen[1], 0.22);
        assert_eq!(seen[2], 0.33);
        assert_eq!(seen[3], 0.44);
        assert_eq!(
            module
                .getattr("manual_value")
                .unwrap()
                .extract::<f64>()
                .unwrap(),
            0.55
        );
    });
}

#[test]
fn enqueue_matches_categorical_label_and_scalar_type() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"enqueue_categorical_type",
            cr#"
import atune

def outcome(call):
    try:
        call()
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    return "accepted"

# A categorical integer remains a Cat index; enqueue must not classify it as an
# ordinary integer parameter.
num_study = atune.create_study(direction="minimize", seed=0)
def num_objective(trial):
    return float(trial.suggest_categorical("n", [16, 32]))
num_study.optimize(num_objective, n_trials=2)
numeric_accepted = outcome(lambda: num_study.enqueue({"n": 32}))
num_study.optimize(num_objective, n_trials=1)
numeric_choice = num_study.trials[2].params["n"]

# The integer 1 and string "1" share a label but not a payload. No label parsing
# may let the integer match the recorded string choice.
string_study = atune.create_study(direction="minimize", seed=0)
def string_objective(trial):
    return float(trial.suggest_categorical("s", ["1", "2"]))
string_study.optimize(string_objective, n_trials=2)
numeric_does_not_match_string = outcome(lambda: string_study.enqueue({"s": 1}))
string_accepted = outcome(lambda: string_study.enqueue({"s": "1"}))
"#,
        );
        assert_eq!(
            module
                .getattr("numeric_accepted")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            "accepted"
        );
        assert_eq!(
            module
                .getattr("numeric_choice")
                .unwrap()
                .extract::<i64>()
                .unwrap(),
            32
        );
        let wrong_type = module
            .getattr("numeric_does_not_match_string")
            .unwrap()
            .extract::<String>()
            .unwrap();
        assert!(wrong_type.starts_with("atune-error:"), "{wrong_type}");
        assert_eq!(
            module
                .getattr("string_accepted")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            "accepted"
        );
    });
}
