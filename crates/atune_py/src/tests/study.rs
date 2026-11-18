//! Study and live-trial accessors exposed to Python.

use pyo3::prelude::{PyAnyMethods, Python};

use super::support;

/// 33. `Trial.number` and `Trial.params` mid-objective — and a
///     categorical read through `Trial.params` has the **same type** as through
///     `FrozenTrial.params`.
///
/// `trial.number` is the identity Optuna objectives use constantly (checkpoint
/// directories, run names, log lines) and had no equivalent at all. `params` is
/// the other half: the configuration the objective has resolved so far. The type
/// assertion is the part that could rot — two resolution rules for one
/// categorical would let `trial.params["n"]` and `best_trial.params["n"]`
/// disagree, which is test 26's categorical-readback defect reintroduced one
/// level down.
#[test]
fn trial_exposes_its_number_and_the_params_it_has_suggested() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"trial_identity",
            cr#"
import atune
study = atune.create_study(direction="minimize", seed=0)

seen_numbers = []
growth = []
inside_types = set()

def objective(trial):
    seen_numbers.append(trial.number)
    # Empty before the first suggest: `params` is what this trial has resolved.
    before = dict(trial.params)
    x = trial.suggest_float("x", -5.0, 5.0)
    after_x = dict(trial.params)
    n = trial.suggest_categorical("n", [16, 32, 64])
    flag = trial.suggest_bool("flag")
    k = trial.suggest_int("k", 1, 4)
    final = dict(trial.params)
    growth.append((len(before), len(after_x), len(final)))
    inside_types.add((type(final["x"]).__name__, type(final["n"]).__name__,
                      type(final["flag"]).__name__, type(final["k"]).__name__))
    # The values are the ones the objective was handed.
    assert after_x["x"] == x, "params must report the value suggest returned"
    assert final["n"] == n and final["flag"] == flag and final["k"] == k
    return x * x

study.optimize(objective, n_trials=4)

shapes = sorted(set(growth))
inside = sorted(inside_types)
frozen = study.best_trial.params
frozen_types = (type(frozen["x"]).__name__, type(frozen["n"]).__name__,
                type(frozen["flag"]).__name__, type(frozen["k"]).__name__)
"#,
        );
        let numbers: Vec<u64> = module.getattr("seen_numbers").unwrap().extract().unwrap();
        assert_eq!(
            numbers,
            [0, 1, 2, 3],
            "the objective sees the per-study trial number"
        );
        let shapes: Vec<Vec<usize>> = module.getattr("shapes").unwrap().extract().unwrap();
        assert_eq!(
            shapes,
            vec![vec![0, 1, 4]],
            "params grows as the objective suggests, and starts empty"
        );
        let inside: Vec<Vec<String>> = module.getattr("inside").unwrap().extract().unwrap();
        let frozen_types: Vec<String> = module.getattr("frozen_types").unwrap().extract().unwrap();
        assert_eq!(inside, vec![vec!["float", "int", "bool", "int"]]);
        assert_eq!(
            frozen_types, inside[0],
            "Trial.params and FrozenTrial.params must resolve a categorical the same way"
        );
    });
}

/// 34. `Study.best_params` and `Study.best_value` — the two
///     accessors in Optuna's own quickstart — and what they answer when there is
///     no best trial.
///
/// The choice pinned here: **`None`**, the same answer
/// [`best_trial`](crate::study::Study) already gives for the same situation,
/// rather than the `ValueError` Optuna raises. A multi-objective study has no
/// single best either, so it answers `None` too and sends the reader to
/// `best_trials`.
#[test]
fn best_params_and_best_value_mirror_the_best_trial() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"best_accessors",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)

# No trial yet: both are None rather than an exception.
empty_params = study.best_params
empty_value = study.best_value

def objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    n = trial.suggest_categorical("n", [16, 32])
    return (x - 1.0) ** 2 + n

study.optimize(objective, n_trials=8)

params = study.best_params
value = study.best_value
same_as_best_trial = (params == study.best_trial.params
                      and value == study.best_trial.value)
param_types = sorted((name, type(v).__name__) for name, v in params.items())

# A multi-objective study has no single best, so neither has a value.
multi = atune.create_study(direction=["minimize", "minimize"], seed=0)
multi.optimize(lambda t: [t.suggest_float("x", 0.0, 1.0), 1.0], n_trials=4)
multi_params = multi.best_params
multi_value = multi.best_value
n_front = len(multi.best_trials)
"#,
        );
        assert!(
            module.getattr("empty_params").unwrap().is_none(),
            "best_params is None before any trial completes"
        );
        assert!(
            module.getattr("empty_value").unwrap().is_none(),
            "best_value is None before any trial completes"
        );
        assert!(
            module
                .getattr("same_as_best_trial")
                .unwrap()
                .extract::<bool>()
                .unwrap(),
            "both must agree with best_trial, which is what they are shorthand for"
        );
        let param_types: Vec<(String, String)> =
            module.getattr("param_types").unwrap().extract().unwrap();
        assert_eq!(
            param_types,
            vec![
                ("n".to_owned(), "int".to_owned()),
                ("x".to_owned(), "float".to_owned())
            ],
            "best_params inherits the categorical type rule, so Model(**best_params) is safe"
        );
        assert!(
            module.getattr("multi_params").unwrap().is_none()
                && module.getattr("multi_value").unwrap().is_none(),
            "a multi-objective study has no single best"
        );
        let n_front: usize = module.getattr("n_front").unwrap().extract().unwrap();
        assert!(n_front >= 1, "but it does have a front to read instead");
    });
}

/// 42. `Study.trials` is a **property**, and `get_trials(states=…)`
///     is the filtered read a property cannot be.
///
/// This BITES on the breaking change it pins. `trials` was a *method*, so every
/// migrated `len(study.trials)` measured a bound method — a `TypeError` if you
/// were lucky and a truthy, iterable-looking nothing if you were not. The
/// callability assertion is what keeps a later refactor from quietly turning it
/// back into a method.
#[test]
fn trials_is_a_property_and_get_trials_filters_by_state() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"trials_property",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
count = {"n": 0}

def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    count["n"] += 1
    if count["n"] % 3 == 0:
        raise atune.Pruned()
    if count["n"] % 5 == 0:
        raise ValueError("boom")
    return x

try:
    study.optimize(objective, n_trials=9)
except ValueError:
    pass

n_trials = len(study.trials)
is_a_list = isinstance(study.trials, list)
callable_trials = callable(study.trials)

all_states = sorted(t.state for t in study.trials)
complete = study.get_trials(states=["complete"])
pruned = study.get_trials(states=["pruned"])
failed = study.get_trials(states=["failed"])
pair = study.get_trials(states=["pruned", "failed"])
unfiltered = study.get_trials()
numbers = [t.number for t in pair]

def outcome(call):
    try:
        call()
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    except BaseException as error:
        return "other:" + type(error).__name__
    return "accepted"

typo = outcome(lambda: study.get_trials(states=["COMPLETE"]))
empty = len(study.get_trials(states=[]))
"#,
        );
        let flag = |name: &str| module.getattr(name).unwrap().extract::<bool>().unwrap();
        let n_trials: usize = module.getattr("n_trials").unwrap().extract().unwrap();
        assert_eq!(n_trials, 9, "len() over the property is the trial count");
        assert!(flag("is_a_list"), "study.trials is the list itself");
        assert!(
            !flag("callable_trials"),
            "and not a bound method: the old `study.trials()` call form is gone"
        );
        let all_states: Vec<String> = module.getattr("all_states").unwrap().extract().unwrap();
        let counted = |state: &str| all_states.iter().filter(|item| *item == state).count();
        for state in ["complete", "pruned", "failed"] {
            let filtered = module.getattr(state).unwrap().len().unwrap();
            assert_eq!(
                filtered,
                counted(state),
                "get_trials(states=[{state:?}]) must return exactly the {state} trials"
            );
        }
        assert_eq!(
            module.getattr("pair").unwrap().len().unwrap(),
            counted("pruned") + counted("failed"),
            "several states are a union"
        );
        assert_eq!(
            module.getattr("unfiltered").unwrap().len().unwrap(),
            n_trials,
            "no states= is every state"
        );
        let numbers: Vec<u64> = module.getattr("numbers").unwrap().extract().unwrap();
        let mut sorted = numbers.clone();
        sorted.sort_unstable();
        assert_eq!(
            numbers, sorted,
            "and the filtered list stays in number order"
        );
        let typo: String = module.getattr("typo").unwrap().extract().unwrap();
        assert!(
            typo.starts_with("atune-error:")
                && typo.contains("\"complete\"")
                && typo.contains("\"waiting\""),
            "an unknown state must raise and name the valid ones, got {typo:?}"
        );
        assert_eq!(
            module.getattr("empty").unwrap().extract::<usize>().unwrap(),
            0,
            "an explicitly empty states= list is a filter that matches nothing, unlike None"
        );
    });
}

/// 43. A study can be asked about itself: `name`, `direction`,
///     `directions` and `metric_names`, single- and multi-objective.
///
/// Generic code — a logger, a dashboard, an `if study.direction == "minimize"`
/// branch — could not ask any of these before. `direction` **raises** for a
/// multi-objective study rather than answering `None`, because a `None` there
/// would make that very comparison read as "maximize".
#[test]
fn a_study_reports_its_own_name_directions_and_metric_names() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"study_accessors",
            cr#"
import os
import tempfile

import atune

single = atune.create_study(direction="maximize", seed=0, name="single-study")
single_name = single.name
single_direction = single.direction
single_directions = single.directions
single_metrics = single.metric_names

multi = atune.create_study(direction=["minimize", "maximize"], seed=0,
                           name="multi-study", metric_names=["loss", "reward"])
multi_name = multi.name
multi_directions = multi.directions
multi_metrics = multi.metric_names

def outcome(call):
    try:
        call()
    except atune.AtuneError as error:
        return "atune-error:" + str(error)
    except BaseException as error:
        return "other:" + type(error).__name__
    return "accepted"

multi_direction = outcome(lambda: multi.direction)

# The accessors read through storage, so a reopened study answers the same way.
path = os.path.join(tempfile.mkdtemp(), "accessors.atj")
created = atune.create_study(direction="minimize", storage=path, seed=3,
                             name="on-disk", metric_names=["loss"])
del created
reopened = atune.load_study(path)
reopened_name = reopened.name
reopened_direction = reopened.direction
reopened_metrics = reopened.metric_names
"#,
        );
        let text = |name: &str| module.getattr(name).unwrap().extract::<String>().unwrap();
        let list = |name: &str| {
            module
                .getattr(name)
                .unwrap()
                .extract::<Vec<String>>()
                .unwrap()
        };
        assert_eq!(text("single_name"), "single-study");
        assert_eq!(text("single_direction"), "maximize");
        assert_eq!(
            list("single_directions"),
            vec!["maximize".to_owned()],
            "directions is a one-entry list for a single-objective study"
        );
        assert!(
            module.getattr("single_metrics").unwrap().is_none(),
            "metric_names is None when none were declared"
        );
        assert_eq!(text("multi_name"), "multi-study");
        assert_eq!(
            list("multi_directions"),
            vec!["minimize".to_owned(), "maximize".to_owned()],
            "one label per objective, in objective order"
        );
        assert_eq!(
            list("multi_metrics"),
            vec!["loss".to_owned(), "reward".to_owned()]
        );
        let multi_direction = text("multi_direction");
        assert!(
            multi_direction.starts_with("atune-error:") && multi_direction.contains("`directions`"),
            "a multi-objective study has no single direction and must say what to read instead, \
             got {multi_direction:?}"
        );
        assert_eq!(text("reopened_name"), "on-disk", "read back out of storage");
        assert_eq!(text("reopened_direction"), "minimize");
        assert_eq!(list("reopened_metrics"), vec!["loss".to_owned()]);
    });
}
