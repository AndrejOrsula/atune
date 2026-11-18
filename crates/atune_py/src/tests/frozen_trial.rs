//! `FrozenTrial` record accessors and value semantics.

use pyo3::prelude::{Bound, Py, PyAnyMethods, Python};

use super::support;
use crate::frozen::FrozenTrial;
use atune_facade::space::Assignment;
use atune_facade::trial;
use atune_facade::trial::{Intermediate, TrialState};

#[test]
fn categorical_labels_preserve_custom_rust_labels_and_selected_index() {
    use atune_facade::space::{CatChoiceValue, CatChoices, Distribution, ParamValue};
    crate::init_python();
    let mut trial = fabricated_trial();
    trial.params = Assignment::new();
    trial.distributions.clear();
    trial.params.insert("flag", ParamValue::Cat(1));
    trial.distributions.insert(
        "flag".into(),
        Distribution::new_with_categorical_choices(
            CatChoices::try_new_with_typed_choices([
                ("disabled", CatChoiceValue::Bool(false)),
                ("off", CatChoiceValue::Bool(false)),
            ])
            .unwrap(),
        ),
    );
    Python::attach(|py| {
        let frozen = Py::new(py, FrozenTrial::new(trial)).unwrap();
        let labels = frozen.bind(py).getattr("categorical_labels").unwrap();
        let flag: (Vec<String>, String) = labels.get_item("flag").unwrap().extract().unwrap();
        assert_eq!(flag, (vec!["disabled".into(), "off".into()], "off".into()));
        let params = frozen.bind(py).getattr("params").unwrap();
        assert!(!params.get_item("flag").unwrap().extract::<bool>().unwrap());
    });
}

/// A fabricated core trial with known timestamps, multi-objective intermediates
/// and one distribution of each kind.
///
/// The `FrozenTrial` record accessors cannot be pinned exactly by a real run: its timestamps
/// come from the wall clock, and its intermediates cannot carry more than one
/// value because `Trial.report` takes a single float. So the record is built from
/// core's own public data and read back through the pyclass, which is the very
/// path a user's `study.trials[i]` takes.
///
/// Created at 2023-11-14T22:13:20.123Z and finished 1500 ms later; the `.123` is
/// the millisecond a `millis / 1000` float division would round away.
fn fabricated_trial() -> trial::FrozenTrial {
    use std::collections::BTreeMap;

    use atune_facade::id::{StudyId, TrialId, TrialNumber};
    use atune_facade::space::Distribution;

    let mut core = trial::FrozenTrial::new(
        TrialId::new(1),
        TrialNumber::new(0),
        StudyId::new(0),
        1_700_000_000_123,
    );
    core.state = TrialState::Complete;
    core.finished_at_millis = Some(1_700_000_001_623);
    core.values = Some(vec![0.25, 0.75]);
    // Deliberately out of step order, and with one step reported twice.
    core.intermediates = vec![
        Intermediate {
            step: 20,
            values: vec![0.4, 0.6],
        },
        Intermediate {
            step: 10,
            values: vec![0.7, 0.3],
        },
        Intermediate {
            step: 20,
            values: vec![0.5, 0.5],
        },
    ];
    let mut distributions = BTreeMap::new();
    distributions.insert(
        "lr".to_owned(),
        Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
    );
    distributions.insert(
        "n".to_owned(),
        Distribution::try_new_with_stepped_int(2, 8, 2).unwrap(),
    );
    distributions.insert(
        "opt".to_owned(),
        Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap(),
    );
    distributions.insert("amp".to_owned(), Distribution::Bool);
    core.distributions = distributions;
    core
}

/// `FrozenTrial.constraints` is an optional typed list: a declared vector
/// survives the Python boundary, while an empty vector means undeclared.
#[test]
fn frozen_trial_constraints_are_typed_and_optional() {
    crate::init_python();
    Python::attach(|py| {
        let mut constrained = fabricated_trial();
        constrained.constraints = vec![1.0, -0.5];
        let constrained = Bound::new(py, FrozenTrial::new(constrained)).unwrap();
        let undeclared = Bound::new(py, FrozenTrial::new(fabricated_trial())).unwrap();
        let module = support::run(
            py,
            c"frozen_constraints",
            c"
def inspect(constrained, undeclared):
    return (
        constrained.constraints,
        undeclared.constraints,
        type(constrained.constraints).__name__,
    )
",
        );
        let seen = module
            .getattr("inspect")
            .unwrap()
            .call1((&constrained, &undeclared))
            .unwrap();
        let (constraints, empty, type_name): (Option<Vec<f64>>, Option<Vec<f64>>, String) =
            seen.extract().unwrap();
        assert_eq!(constraints, Some(vec![1.0, -0.5]));
        assert_eq!(empty, None);
        assert_eq!(type_name, "list");
    });
}

/// 37. `datetime_start`, `datetime_complete` and `duration` are real
///     `datetime` objects: aware UTC, millisecond-exact, and `duration` **is**
///     the difference of the other two.
///
/// It BITES on the two ways a hand-rolled conversion goes wrong: a millisecond
/// dropped by a `millis / 1000` float division, and a naive `datetime` that
/// invites a local-time reading of an instant that is UTC.
#[test]
fn frozen_trial_timestamps_are_aware_utc_datetimes_and_duration_is_their_difference() {
    crate::init_python();
    Python::attach(|py| {
        let frozen = Bound::new(py, FrozenTrial::new(fabricated_trial())).unwrap();
        let module = support::run(
            py,
            c"frozen_times",
            cr#"
import datetime

def inspect(trial):
    return {
        "start_iso": trial.datetime_start.isoformat(),
        "complete_iso": trial.datetime_complete.isoformat(),
        "aware": trial.datetime_start.tzinfo is datetime.timezone.utc,
        "is_datetime": isinstance(trial.datetime_start, datetime.datetime),
        "is_timedelta": isinstance(trial.duration, datetime.timedelta),
        "duration_seconds": trial.duration.total_seconds(),
        "consistent": trial.duration == trial.datetime_complete - trial.datetime_start,
    }
"#,
        );
        let seen = module
            .getattr("inspect")
            .unwrap()
            .call1((&frozen,))
            .unwrap();
        let text = |key: &str| seen.get_item(key).unwrap().extract::<String>().unwrap();
        let flag = |key: &str| seen.get_item(key).unwrap().extract::<bool>().unwrap();
        assert_eq!(
            text("start_iso"),
            "2023-11-14T22:13:20.123000+00:00",
            "the millisecond must survive the conversion"
        );
        assert_eq!(text("complete_iso"), "2023-11-14T22:13:21.623000+00:00");
        assert!(
            flag("aware"),
            "tzinfo is datetime.timezone.utc, not None — a naive value would read as local time"
        );
        assert!(
            flag("is_datetime") && flag("is_timedelta"),
            "the objects Python's own datetime module makes, not integers dressed up as compatible"
        );
        assert_eq!(
            seen.get_item("duration_seconds")
                .unwrap()
                .extract::<f64>()
                .unwrap(),
            1.5,
            "1500 ms between the two timestamps"
        );
        assert!(
            flag("consistent"),
            "duration must *be* complete - start, not merely non-None"
        );
    });
}

/// 38. `last_step` is the largest step, and a multi-objective
///     trial's `intermediate_values` keeps every component.
///
/// The fabricated reports are out of order and repeat step 20, which is what
/// separates "the largest step" from "the last report" and shows the one thing
/// the dict cannot do that the list can.
#[test]
fn last_step_is_the_largest_and_intermediate_values_keeps_every_component() {
    crate::init_python();
    Python::attach(|py| {
        let frozen = Bound::new(py, FrozenTrial::new(fabricated_trial())).unwrap();
        let module = support::run(
            py,
            c"frozen_steps",
            cr#"
def inspect(trial):
    return {
        "last_step": trial.last_step,
        "values": list(trial.intermediate_values.items()),
        "list_form": trial.intermediates,
    }
"#,
        );
        let seen = module
            .getattr("inspect")
            .unwrap()
            .call1((&frozen,))
            .unwrap();
        assert_eq!(
            seen.get_item("last_step")
                .unwrap()
                .extract::<u64>()
                .unwrap(),
            20,
            "the largest step, even though step 10 was reported last"
        );
        let values: Vec<(u64, Vec<f64>)> = seen.get_item("values").unwrap().extract().unwrap();
        assert_eq!(
            values,
            vec![(20, vec![0.5, 0.5]), (10, vec![0.7, 0.3])],
            "every component survives — dropping all but one would have kept the annotation \
             shorter and the data wrong — and a repeated step keeps its last value"
        );
        let list_form: Vec<(u64, Vec<f64>)> =
            seen.get_item("list_form").unwrap().extract().unwrap();
        assert_eq!(
            list_form,
            vec![
                (20, vec![0.4, 0.6]),
                (10, vec![0.7, 0.3]),
                (20, vec![0.5, 0.5])
            ],
            "and the list still holds both reports of step 20, which is why it stays beside the \
             dict rather than being replaced by it"
        );
    });
}

/// 39. `distributions` has the documented per-kind shape.
///
/// atune's own shape, not Optuna's `BaseDistribution` objects, so the docstring is
/// the specification and this is what holds it to it — including the `choices`
/// entries carrying the types `params` gives them.
#[test]
fn distributions_describe_each_kind_with_its_bounds_or_choices() {
    crate::init_python();
    Python::attach(|py| {
        let frozen = Bound::new(py, FrozenTrial::new(fabricated_trial())).unwrap();
        let dists = frozen.getattr("distributions").unwrap();
        let entry = |name: &str| dists.get_item(name).unwrap();
        let kind = |name: &str| {
            entry(name)
                .get_item("kind")
                .unwrap()
                .extract::<String>()
                .unwrap()
        };

        assert_eq!(kind("lr"), "float");
        let float = entry("lr");
        assert_eq!(
            float.get_item("low").unwrap().extract::<f64>().unwrap(),
            1e-5
        );
        assert_eq!(
            float.get_item("high").unwrap().extract::<f64>().unwrap(),
            1e-1
        );
        assert!(float.get_item("log").unwrap().extract::<bool>().unwrap());
        assert!(
            float.get_item("step").unwrap().is_none(),
            "a continuous float has no step, and says so with None rather than 0.0"
        );

        assert_eq!(kind("n"), "int");
        let int = entry("n");
        assert_eq!(int.get_item("low").unwrap().extract::<i64>().unwrap(), 2);
        assert_eq!(int.get_item("step").unwrap().extract::<i64>().unwrap(), 2);

        assert_eq!(kind("opt"), "categorical");
        assert_eq!(
            entry("opt")
                .get_item("choices")
                .unwrap()
                .extract::<Vec<String>>()
                .unwrap(),
            vec!["adam".to_owned(), "sgd".to_owned()],
            "the choices carry the types `params` gives them, through the same helper"
        );

        assert_eq!(kind("amp"), "bool");
        assert_eq!(
            entry("amp").len().unwrap(),
            1,
            "a bool carries nothing but its kind"
        );
    });
}

/// 40. The same fields on a **real** run: populated for a
///     finished trial, and `intermediate_values` is the dict Python's own
///     `dict(trial.intermediates)` builds.
#[test]
fn a_finished_trial_from_a_real_run_carries_its_times_and_reports() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"frozen_real",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)

def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    for step in range(3):
        trial.report(x + step, step)
    return x

study.optimize(objective, n_trials=3)

done = study.trials[0]
started = done.datetime_start is not None
finished = done.datetime_complete is not None
ordered = done.datetime_start <= done.datetime_complete
consistent = done.duration == done.datetime_complete - done.datetime_start
non_negative = done.duration.total_seconds() >= 0.0
last_step = done.last_step
dict_form = list(done.intermediate_values.items())
list_form = done.intermediates
agree = done.intermediate_values == dict(list_form)
dist_kinds = sorted((name, dist["kind"]) for name, dist in done.distributions.items())
"#,
        );
        let flag = |name: &str| module.getattr(name).unwrap().extract::<bool>().unwrap();
        assert!(
            flag("started") && flag("finished"),
            "a completed trial has both timestamps"
        );
        assert!(flag("ordered"), "it finished no earlier than it started");
        assert!(
            flag("consistent"),
            "duration must equal complete - start, not merely be non-None"
        );
        assert!(flag("non_negative"), "and it must not be negative");
        assert_eq!(
            module
                .getattr("last_step")
                .unwrap()
                .extract::<u64>()
                .unwrap(),
            2,
            "three reports, at steps 0, 1 and 2"
        );
        let dict_form: Vec<(u64, f64)> = module.getattr("dict_form").unwrap().extract().unwrap();
        let list_form: Vec<(u64, f64)> = module.getattr("list_form").unwrap().extract().unwrap();
        assert_eq!(
            dict_form, list_form,
            "on a single-objective trial the dict is the list, keyed by step"
        );
        assert!(
            flag("agree"),
            "and `dict(trial.intermediates)` must build the very same dict"
        );
        let dist_kinds: Vec<(String, String)> =
            module.getattr("dist_kinds").unwrap().extract().unwrap();
        assert_eq!(
            dist_kinds,
            vec![("x".to_owned(), "float".to_owned())],
            "the distributions hold exactly the parameters the trial suggested"
        );
    });
}

/// 41. The `None` cases: a `running` trial has no completion and no
///     duration, and a pre-start failed reservation has no start or duration.
///
/// These are what an "expose the millis and be done" implementation gets wrong.
/// Core stamps `created_at_millis` on **every** record, including one no worker
/// has claimed, so handing that field back as `datetime_start` would give a
/// never-started trial a start time — and Optuna answers `None` there.
#[test]
fn an_unfinished_trial_and_a_pre_start_failure_expose_exact_times() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"frozen_none",
            cr#"
import atune

# A `running` trial: asked for, never told.
running = atune.create_study(direction="minimize", seed=0)
handle = running.ask()
handle.suggest_float("x", 0.0, 1.0)
live = running.trials[-1]
live_state = live.state
live_started = live.datetime_start is not None
live_complete = live.datetime_complete
live_duration = live.duration
live_last_step = live.last_step

# A pre-start `failed` trial: the grid runs out, and the durable reservation
# that discovered it is terminalized without ever being claimed.
grid = atune.samplers.Grid(search_space={"opt": ["a", "b"]})
exhausted = atune.create_study(direction="minimize", sampler=grid, seed=0)
def cat_objective(trial):
    return 1.0 if trial.suggest_categorical("opt", ["a", "b"]) == "a" else 0.0
exhausted.optimize(cat_objective, n_trials=4)
idle = [t for t in exhausted.trials if t.state == "failed"]
n_idle = len(idle)
idle_start = idle[0].datetime_start if idle else "missing"
idle_complete = idle[0].datetime_complete if idle else "missing"
idle_duration = idle[0].duration if idle else "missing"
"#,
        );
        assert_eq!(
            module
                .getattr("live_state")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            "running"
        );
        assert!(
            module
                .getattr("live_started")
                .unwrap()
                .extract::<bool>()
                .unwrap(),
            "a running trial has started, so it has a start time"
        );
        assert!(
            module.getattr("live_complete").unwrap().is_none()
                && module.getattr("live_duration").unwrap().is_none(),
            "but it has not finished, so it has neither a completion nor a duration"
        );
        assert!(
            module.getattr("live_last_step").unwrap().is_none(),
            "and nothing was reported, so there is no last step"
        );
        assert_eq!(
            module
                .getattr("n_idle")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            1,
            "grid exhaustion leaves exactly one diagnosable pre-start failure"
        );
        assert!(
            module.getattr("idle_start").unwrap().is_none()
                && !module.getattr("idle_complete").unwrap().is_none()
                && module.getattr("idle_duration").unwrap().is_none(),
            "a pre-start failure has no start or duration, but does have its terminal time; the \
             record's creation time is never dressed up as a start"
        );
    });
}

/// 52. `FrozenTrial` is a **value**: two reads of one trial compare equal, hash
///     alike, and work as a `dict` key or in a `set`; a trial that has changed
///     state does not.
///
/// It BITES on the identity comparison this replaced. Every read builds fresh
/// wrappers, so `study.trials[0] == study.trials[0]` was `False` — `best in
/// study.trials` was always `False` too, and a `set` of trials deduplicated
/// nothing. It also BITES the other way: hashing a field that changes as a trial
/// finishes would lose the key in the dict it was put in, so the hash is taken
/// over the identity a value-equal pair always shares.
#[test]
fn a_frozen_trial_is_a_value_not_an_identity() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"frozen_equality",
            cr#"
import atune

study = atune.create_study(direction="minimize", seed=0)
def objective(trial):
    return trial.suggest_float("x", 0.0, 1.0)
study.optimize(objective, n_trials=3)

first, again = study.trials[0], study.trials[0]
same = first == again
same_hash = hash(first) == hash(again)
distinct = study.trials[0] != study.trials[1]
best_is_in = study.best_trial in study.trials
deduplicated = len({trial for trial in study.trials} | {trial for trial in study.trials})
keyed = {trial: trial.number for trial in study.trials}[study.trials[2]]
not_a_trial = study.trials[0] == "not a trial"

# One `tp_richcompare` slot backs all six comparisons, so `__lt__` and friends
# exist — and refuse, as `object`'s do. A trial is a value, not an order.
try:
    study.trials[0] < study.trials[1]
    ordered = "accepted"
except TypeError as error:
    ordered = str(error)

# A snapshot is of a moment: the same trial in flight and finished differ.
live = atune.create_study(direction="minimize", seed=0)
trial = live.ask()
mid_flight = live.trials[0]
live.tell(trial, 0.5)
finished = live.trials[0]
changed = mid_flight != finished
"#,
        );
        let flag = |name: &str| module.getattr(name).unwrap().extract::<bool>().unwrap();
        assert!(flag("same"), "two reads of one trial must compare equal");
        assert!(flag("same_hash"), "equal trials must hash alike");
        assert!(
            flag("distinct"),
            "two different trials must not compare equal"
        );
        assert!(flag("best_is_in"), "`best_trial in study.trials` must hold");
        assert!(
            flag("changed"),
            "a snapshot taken in flight must not equal the finished record"
        );
        assert!(
            !flag("not_a_trial"),
            "comparing against a non-trial must be False, not an error"
        );
        assert_eq!(
            module
                .getattr("deduplicated")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            3,
            "a set of two reads of the same three trials must hold three"
        );
        assert_eq!(
            module.getattr("keyed").unwrap().extract::<u64>().unwrap(),
            2,
            "a trial must work as a dict key"
        );
        let ordered: String = module.getattr("ordered").unwrap().extract().unwrap();
        assert!(
            ordered.contains("not supported"),
            "`<` on two trials must refuse rather than invent an order; got {ordered:?}"
        );
    });
}
