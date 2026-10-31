//! The exact atune → Optuna value mappings.
//!
//! Every function here is a total, pure translation of one atune concept into
//! the shape Optuna's journal reader expects. They are the load-bearing half of
//! the export: get these wrong and Optuna either refuses the file or shows the
//! wrong numbers.
//!
//! **An open search space exports its trials, not its policy.** A grown
//! study's trials are exported faithfully — each carries the distribution it
//! was actually drawn from (the per-trial `CREATE_TRIAL` shape below is what
//! lets drifted ranges through) — but the space policy itself (`Open`: the
//! sides, the limit, the growth knobs) has no Optuna counterpart and is
//! **dropped**. The export stays lossless about what happened and silent
//! about what was declared: a re-imported study is a closed one, which is
//! also the honest shape — a policy is write-once at first declaration, and
//! an import is a new study, not a resumed one.
use std::collections::HashSet;

use atune_core::space::{CatChoiceValue, CatChoices, Distribution, ParamValue};
use atune_core::study::Direction;
use atune_core::trial::TrialState;

use super::json::Json;

/// Optuna `JournalOperation.CREATE_STUDY`.
pub(crate) const OP_CREATE_STUDY: i64 = 0;
/// Optuna `JournalOperation.SET_STUDY_USER_ATTR`.
pub(crate) const OP_SET_STUDY_USER_ATTR: i64 = 2;
/// Optuna `JournalOperation.CREATE_TRIAL`.
///
/// The export writes a whole trial as one `CREATE_TRIAL` op carrying its state,
/// value(s), distributions, params, attrs and intermediate values — the same
/// "template trial" shape `optuna.study.Study.add_trial` uses. This sidesteps
/// Optuna's cross-trial `SET_TRIAL_PARAM` distribution-compatibility check, so a
/// study whose per-trial distributions drift (define-by-run) exports each trial
/// with its own recorded distribution rather than dropping the drifted params.
pub(crate) const OP_CREATE_TRIAL: i64 = 4;

/// The `worker_id` stamped on every exported op.
///
/// It is a fixed, non-UUID string, so it never matches the `worker_id` a
/// loading Optuna process computes for itself. That matters: Optuna's replay
/// only *raises* on a conflicting op when the op was "issued by this worker";
/// for every foreign op it silently skips instead. A constant foreign id
/// therefore guarantees a clean load.
pub const EXPORT_WORKER_ID: &str = "atune-export";

/// Optuna's `StudyDirection` integer value.
///
/// `MINIMIZE = 1`, `MAXIMIZE = 2` (`NOT_SET = 0` is never emitted).
pub(crate) const fn direction_code(direction: Direction) -> i64 {
    match direction {
        Direction::Minimize => 1,
        Direction::Maximize => 2,
    }
}

/// Optuna's `TrialState` integer value.
///
/// `RUNNING = 0`, `COMPLETE = 1`, `PRUNED = 2`, `FAIL = 3`, `WAITING = 4`.
///
/// Optuna has **no paused state**: a scheduler-suspended atune trial has partial
/// results worth showing, so it maps to `RUNNING` (the state a dashboard renders
/// as an in-progress curve) rather than `WAITING` (which shows nothing). This is
/// the one state atune can hold that Optuna cannot represent exactly.
pub(crate) const fn state_code(state: TrialState) -> i64 {
    match state {
        TrialState::Running | TrialState::Paused => 0,
        TrialState::Complete => 1,
        TrialState::Pruned => 2,
        TrialState::Failed => 3,
        TrialState::Waiting => 4,
    }
}

/// The Optuna distribution JSON *string* for an atune distribution.
///
/// The result is the value Optuna stores under a trial's `distributions[name]`:
/// itself a JSON document, embedded in the op as a string
/// (`distribution_to_json` in Optuna). Key order inside the document is
/// irrelevant to Optuna's reader, which reconstructs the class by keyword
/// arguments.
///
/// | atune | Optuna |
/// |---|---|
/// | `Float { low, high, log, step }` | `FloatDistribution(low, high, log, step)` |
/// | `Int { low, high, log, step }` | `IntDistribution(low, high, log, step)` |
/// | `Cat { choices }` | `CategoricalDistribution(choices)`, each choice its typed payload ([`optuna_choices`]) |
/// | `Bool` | `CategoricalDistribution([false, true])` |
pub(crate) fn distribution_json(dist: &Distribution) -> String {
    named_distribution(dist).to_line()
}

/// The `{"name": ..., "attributes": {...}}` object for a distribution.
fn named_distribution(dist: &Distribution) -> Json {
    let (name, attributes) = match dist {
        Distribution::Float {
            low,
            high,
            log,
            step,
        } => (
            "FloatDistribution",
            vec![
                ("low".into(), Json::Float(*low)),
                ("high".into(), Json::Float(*high)),
                ("log".into(), Json::Bool(*log)),
                ("step".into(), step.map_or(Json::Null, Json::Float)),
            ],
        ),
        Distribution::Int {
            low,
            high,
            log,
            step,
        } => (
            "IntDistribution",
            vec![
                ("low".into(), Json::Int(*low)),
                ("high".into(), Json::Int(*high)),
                ("log".into(), Json::Bool(*log)),
                ("step".into(), Json::Int(*step)),
            ],
        ),
        Distribution::Cat { choices } => (
            "CategoricalDistribution",
            vec![("choices".into(), Json::Array(optuna_choices(choices)))],
        ),
        Distribution::Bool => (
            "CategoricalDistribution",
            // atune `Bool` is index 0 = false, 1 = true; Optuna's idiomatic form
            // is a categorical over the two JSON booleans.
            vec![(
                "choices".into(),
                Json::Array(vec![Json::Bool(false), Json::Bool(true)]),
            )],
        ),
    };
    Json::Object(vec![
        ("name".into(), Json::Str(name.into())),
        ("attributes".into(), Json::Object(attributes)),
    ])
}

/// A categorical's choices as Optuna holds them: each choice's typed payload,
/// so `[32, 64]` stays a list of integers.
///
/// Optuna maps a value back to its index with `choices.index(value)`, which
/// compares with Python's `==`. A set with two payloads Python counts as equal
/// (`1`, `True` and `1.0`; `0.0` and `-0.0`; or one payload under two labels,
/// which only a Rust space can build) would resolve both to the first, so it
/// exports its labels instead.
fn optuna_choices(choices: &CatChoices) -> Vec<Json> {
    let mut seen = HashSet::new();
    if !choices
        .values()
        .iter()
        .all(|value| seen.insert(python_key(value)))
    {
        return choices
            .iter()
            .map(|label| Json::Str(label.clone()))
            .collect();
    }
    choices
        .values()
        .iter()
        .map(|value| match value {
            CatChoiceValue::Bool(value) => Json::Bool(*value),
            CatChoiceValue::I64(value) => Json::Int(*value),
            CatChoiceValue::F64(value) => Json::Float(*value),
            CatChoiceValue::String(value) => Json::Str(value.clone()),
        })
        .collect()
}

/// A payload's Python equality class. `bool`, `int` and an integral `float`
/// compare by numeric value, so each keys as the exact decimal integer it
/// equals; an integral float formats exactly at `{:.0}`.
#[derive(PartialEq, Eq, Hash)]
enum PythonKey<'a> {
    Integer(String),
    Float(u64),
    Text(&'a str),
}

fn python_key(value: &CatChoiceValue) -> PythonKey<'_> {
    match value {
        CatChoiceValue::Bool(value) => PythonKey::Integer(u8::from(*value).to_string()),
        CatChoiceValue::I64(value) => PythonKey::Integer(value.to_string()),
        // `-0.0 == 0` holds in Python, and `{:.0}` would print `-0`.
        CatChoiceValue::F64(value) if *value == 0.0 => PythonKey::Integer("0".to_owned()),
        CatChoiceValue::F64(value) if value.fract() == 0.0 => {
            PythonKey::Integer(format!("{value:.0}"))
        }
        CatChoiceValue::F64(value) => PythonKey::Float(value.to_bits()),
        CatChoiceValue::String(value) => PythonKey::Text(value),
    }
}

/// Optuna's internal (float) representation of a param value under `dist`.
///
/// Optuna stores every param as a float `param_value_internal` and recovers the
/// external value with `distribution.to_external_repr`:
///
/// - `FloatDistribution`: identity — the float itself;
/// - `IntDistribution`: `float(value)`, recovered as `int(...)`;
/// - `CategoricalDistribution`: the **choice index** as a float, recovered as
///   `choices[int(...)]` — i.e. the label, exactly matching atune's index model;
/// - `Bool`: `0.0`/`1.0`, recovered as the Python booleans `False`/`True`.
///
/// Returns `None` only if the value's kind does not match the distribution's,
/// which an atune-produced study never does — the caller drops such a param
/// rather than emit an inconsistent one.
#[expect(
    clippy::cast_precision_loss,
    reason = "i64 -> f64 is Optuna's own internal repr; the >2^53 loss is the \
              framework-wide wide-integer limitation documented on `Distribution::Int`"
)]
pub(crate) fn internal_repr(dist: &Distribution, value: &ParamValue) -> Option<f64> {
    match (dist, value) {
        (Distribution::Float { .. }, ParamValue::F64(v)) => Some(*v),
        (Distribution::Int { .. }, ParamValue::I64(v)) => Some(*v as f64),
        (Distribution::Cat { .. }, ParamValue::Cat(index)) => Some(f64::from(*index)),
        (Distribution::Bool, ParamValue::Bool(flag)) => Some(if *flag { 1.0 } else { 0.0 }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{direction_code, distribution_json, internal_repr, state_code};
    use atune_core::space::{CatChoices, Distribution, ParamValue};
    use atune_core::study::Direction;
    use atune_core::trial::TrialState;

    #[test]
    fn direction_and_state_codes_match_optuna() {
        assert_eq!(direction_code(Direction::Minimize), 1);
        assert_eq!(direction_code(Direction::Maximize), 2);
        assert_eq!(state_code(TrialState::Running), 0);
        assert_eq!(state_code(TrialState::Paused), 0);
        assert_eq!(state_code(TrialState::Complete), 1);
        assert_eq!(state_code(TrialState::Pruned), 2);
        assert_eq!(state_code(TrialState::Failed), 3);
        assert_eq!(state_code(TrialState::Waiting), 4);
    }

    #[test]
    fn float_distribution_json() {
        // Parse rather than byte-match: the exact shortest float rendering
        // (`1e-5` vs `0.00001`) is `serde_json`'s call, and Optuna reads either.
        let dist = Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap();
        let value: serde_json::Value = serde_json::from_str(&distribution_json(&dist)).unwrap();
        assert_eq!(value["name"], "FloatDistribution");
        assert_eq!(value["attributes"]["low"], 1e-5);
        assert_eq!(value["attributes"]["high"], 0.01);
        assert_eq!(value["attributes"]["log"], true);
        assert!(value["attributes"]["step"].is_null());
    }

    #[test]
    fn int_and_categorical_and_bool_json() {
        let int: serde_json::Value = serde_json::from_str(&distribution_json(
            &Distribution::try_new_with_log_int(1, 512).unwrap(),
        ))
        .unwrap();
        assert_eq!(int["name"], "IntDistribution");
        assert_eq!(int["attributes"]["low"], 1);
        assert_eq!(int["attributes"]["high"], 512);
        assert_eq!(int["attributes"]["log"], true);
        assert_eq!(int["attributes"]["step"], 1);

        let cat = Distribution::new_with_categorical_choices(
            CatChoices::try_new(["adam", "sgd"]).unwrap(),
        );
        let cat: serde_json::Value = serde_json::from_str(&distribution_json(&cat)).unwrap();
        assert_eq!(cat["name"], "CategoricalDistribution");
        assert_eq!(
            cat["attributes"]["choices"],
            serde_json::json!(["adam", "sgd"])
        );

        let boolean: serde_json::Value =
            serde_json::from_str(&distribution_json(&Distribution::Bool)).unwrap();
        assert_eq!(
            boolean["attributes"]["choices"],
            serde_json::json!([false, true])
        );
    }

    /// each choice exports as its typed payload, unless two
    /// payloads are equal in Python, where Optuna's index lookup would confuse
    /// them; such a set keeps its labels.
    #[test]
    fn categorical_choices_export_as_their_scalars() {
        use atune_core::space::CatChoiceValue;
        let choices = |typed: Vec<(&str, CatChoiceValue)>| {
            let dist = Distribution::new_with_categorical_choices(
                CatChoices::try_new_with_typed_choices(typed).unwrap(),
            );
            let json: serde_json::Value = serde_json::from_str(&distribution_json(&dist)).unwrap();
            json["attributes"]["choices"].clone()
        };
        assert_eq!(
            choices(vec![
                ("32", CatChoiceValue::I64(32)),
                ("True", CatChoiceValue::Bool(true)),
                ("0.5", CatChoiceValue::F64(0.5)),
                ("100.0", CatChoiceValue::F64(100.0)),
                ("64", CatChoiceValue::String("64".to_owned())),
            ]),
            serde_json::json!([32, true, 0.5, 100.0, "64"])
        );
        assert!(
            choices(vec![("x", CatChoiceValue::F64(100.0))])[0].is_f64(),
            "an integral float stays a float"
        );
        for colliding in [
            vec![
                ("one", CatChoiceValue::I64(1)),
                ("yes", CatChoiceValue::Bool(true)),
            ],
            vec![
                ("int", CatChoiceValue::I64(2)),
                ("float", CatChoiceValue::F64(2.0)),
            ],
            vec![
                ("zero", CatChoiceValue::F64(0.0)),
                ("negative zero", CatChoiceValue::F64(-0.0)),
            ],
            vec![
                ("off", CatChoiceValue::Bool(false)),
                ("disabled", CatChoiceValue::Bool(false)),
            ],
        ] {
            let labels: Vec<_> = colliding.iter().map(|(label, _)| *label).collect();
            assert_eq!(choices(colliding), serde_json::json!(labels));
        }
    }

    #[test]
    fn internal_repr_matches_optuna_to_internal_repr() {
        let float = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        assert_eq!(internal_repr(&float, &ParamValue::F64(0.25)), Some(0.25));

        let int = Distribution::try_new_with_int(1, 10).unwrap();
        assert_eq!(internal_repr(&int, &ParamValue::I64(7)), Some(7.0));

        let cat = Distribution::new_with_categorical_choices(
            CatChoices::try_new(["a", "b", "c"]).unwrap(),
        );
        assert_eq!(internal_repr(&cat, &ParamValue::Cat(2)), Some(2.0));

        assert_eq!(
            internal_repr(&Distribution::Bool, &ParamValue::Bool(true)),
            Some(1.0)
        );
        assert_eq!(
            internal_repr(&Distribution::Bool, &ParamValue::Bool(false)),
            Some(0.0)
        );

        // A kind mismatch is dropped, never mis-encoded.
        assert_eq!(internal_repr(&float, &ParamValue::I64(1)), None);
    }
}
