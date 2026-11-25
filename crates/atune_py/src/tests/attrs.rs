//! User attributes on studies and trials, and the reserved `atune:` namespace.

use pyo3::prelude::{PyAnyMethods, Python};

use super::support;

/// User attributes cross the binding as JSON-shaped Python values and survive
/// the ask/tell terminal transition.
#[test]
fn user_attrs_round_trip() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"user_attrs",
            cr#"
import atune

study = atune.create_study(direction="minimize")
study.set_user_attr("dataset", {"sha": "abc", "folds": [1, None, True]})
study.set_user_attr("threshold", 0.25)
study_attrs = study.user_attrs
study_round_trip = study_attrs == {"dataset": {"sha": "abc", "folds": [1, None, True]},
                                  "threshold": 0.25}

trial = study.ask()
trial.set_user_attr("metrics", {"losses": (1, 2), "ok": True})
trial_attrs = trial.user_attrs
trial_round_trip = trial_attrs == {"metrics": {"losses": [1, 2], "ok": True}}
study.tell(trial, 1.0)
frozen_attrs = study.trials[0].user_attrs
frozen_round_trip = frozen_attrs == {"metrics": {"losses": [1, 2], "ok": True}}
"#,
        );
        let study_attrs: String = module
            .getattr("study_attrs")
            .unwrap()
            .repr()
            .unwrap()
            .extract()
            .unwrap();
        let trial_attrs: String = module
            .getattr("trial_attrs")
            .unwrap()
            .repr()
            .unwrap()
            .extract()
            .unwrap();
        let frozen_attrs: String = module
            .getattr("frozen_attrs")
            .unwrap()
            .repr()
            .unwrap()
            .extract()
            .unwrap();
        assert!(
            module
                .getattr("study_round_trip")
                .unwrap()
                .extract::<bool>()
                .unwrap()
        );
        assert!(
            module
                .getattr("trial_round_trip")
                .unwrap()
                .extract::<bool>()
                .unwrap()
        );
        assert!(
            module
                .getattr("frozen_round_trip")
                .unwrap()
                .extract::<bool>()
                .unwrap()
        );
        assert!(
            study_attrs.contains("abc"),
            "study attrs were {study_attrs:?}"
        );
        assert!(
            study_attrs.contains("folds"),
            "study attrs were {study_attrs:?}"
        );
        assert!(
            trial_attrs.contains("losses"),
            "trial attrs were {trial_attrs:?}"
        );
        assert!(
            frozen_attrs.contains("losses"),
            "frozen attrs were {frozen_attrs:?}"
        );
    });
}

/// Nested JSON attrs report failure paths and enforce the nesting limit.
#[test]
fn nested_non_json_user_attrs_report_full_paths() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"nested_non_json_user_attrs",
            cr#"
import atune

study = atune.create_study(direction="minimize")
errors = []
for key, value in [
    ("sequence", {"measurements": [0.25, object()]}),
    ("object", {"settings": {"invalid": object()}}),
]:
    try:
        study.set_user_attr(key, value)
    except atune.AtuneError as error:
        errors.append(str(error))

deep_sequence = object()
for _ in range(129):
    deep_sequence = [deep_sequence]
try:
    study.set_user_attr("deep_sequence", deep_sequence)
except atune.AtuneError as error:
    errors.append(str(error))

deep_object = object()
for _ in range(130):
    deep_object = {"branch": deep_object}
try:
    study.set_user_attr("deep_object", deep_object)
except atune.AtuneError as error:
    errors.append(str(error))
"#,
        );
        let errors: Vec<String> = module.getattr("errors").unwrap().extract().unwrap();

        assert_eq!(
            &errors[..2],
            [
                "user attribute value at $.measurements[1] must be JSON-compatible: unsupported Python type object",
                "user attribute value at $.settings.invalid must be JSON-compatible: unsupported Python type object",
            ]
        );
        assert_eq!(
            errors[2],
            format!(
                "user attribute value at ${} must be JSON-compatible: nesting is deeper than 128 levels",
                "[0]".repeat(129)
            )
        );
        assert_eq!(
            errors[3],
            format!(
                "user attribute value at ${} must be JSON-compatible: nesting is deeper than 128 levels",
                ".branch".repeat(129)
            )
        );
    });
}

/// Study and trial user attributes reject the reserved `atune:` namespace.
#[test]
fn reserved_user_attrs_are_rejected() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"reserved_user_attrs",
            cr#"
import atune

study = atune.create_study(direction="minimize")
study_reserved = ""
try:
    study.set_user_attr("atune:generated", 1)
except atune.AtuneError as error:
    study_reserved = str(error)

trial_reserved = ""
trial = study.ask()
try:
    trial.set_user_attr("atune:generated", 1)
except atune.AtuneError as error:
    trial_reserved = str(error)
study.tell(trial, 2.0)
"#,
        );
        let study_reserved: String = module.getattr("study_reserved").unwrap().extract().unwrap();
        let trial_reserved: String = module.getattr("trial_reserved").unwrap().extract().unwrap();
        assert!(
            study_reserved.contains("atune:"),
            "error was {study_reserved:?}"
        );
        assert!(
            trial_reserved.contains("atune:"),
            "error was {trial_reserved:?}"
        );
    });
}

/// Objective-created trial attrs use the live `TrialCtx` path and are visible
/// from the immutable trial snapshot after the objective returns.
#[test]
fn objective_trial_attrs_round_trip() {
    crate::init_python();
    Python::attach(|py| {
        let module = support::run(
            py,
            c"objective_user_attrs",
            cr#"
import atune

study = atune.create_study(direction="minimize")
def objective(trial):
    trial.set_user_attr("model", {"layers": [32, 16], "activation": "relu"})
    return 0.5

study.optimize(objective, n_trials=1)
objective_attrs = study.trials[0].user_attrs
"#,
        );
        let attrs: String = module
            .getattr("objective_attrs")
            .unwrap()
            .repr()
            .unwrap()
            .extract()
            .unwrap();
        assert!(attrs.contains("layers"), "objective attrs were {attrs:?}");
        assert!(attrs.contains("relu"), "objective attrs were {attrs:?}");
    });
}
