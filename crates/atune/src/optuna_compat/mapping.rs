//! The exact atune ↔ Optuna value mappings.
//!
//! Every function here is a pure translation of one concept between atune and
//! Optuna: trial states, study directions, objective values, parameters,
//! intermediate values and categorical choices. The journal export, the RDB
//! export and the journal import all convert through these, so the three
//! cannot drift apart: get one wrong and Optuna either refuses the file or
//! shows the wrong numbers, or an import reads them back wrong.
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
// Optuna interop uses converters only.

use std::collections::HashSet;

use atune_core::space::{CatChoiceValue, CatChoices, Distribution, ParamValue};
use atune_core::study::Direction;
use atune_core::trial::{FrozenTrial, Intermediate, TrialState};
use serde_json::Value;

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

/// The atune direction an Optuna `StudyDirection` integer names: the inverse
/// of [`direction_code`], `None` for `NOT_SET` or an unknown code.
pub(crate) fn direction_from_code(code: i64) -> Option<Direction> {
    [Direction::Minimize, Direction::Maximize]
        .into_iter()
        .find(|direction| direction_code(*direction) == code)
}

/// Optuna `TrialState.RUNNING`.
pub(crate) const STATE_RUNNING: i64 = 0;
/// Optuna `TrialState.COMPLETE`.
pub(crate) const STATE_COMPLETE: i64 = 1;
/// Optuna `TrialState.PRUNED`.
pub(crate) const STATE_PRUNED: i64 = 2;
/// Optuna `TrialState.FAIL`.
pub(crate) const STATE_FAIL: i64 = 3;
/// Optuna `TrialState.WAITING`.
pub(crate) const STATE_WAITING: i64 = 4;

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
        TrialState::Running | TrialState::Paused => STATE_RUNNING,
        TrialState::Complete => STATE_COMPLETE,
        TrialState::Pruned => STATE_PRUNED,
        TrialState::Failed => STATE_FAIL,
        TrialState::Waiting => STATE_WAITING,
    }
}

/// The real state label of a trial whose objective vector contains a `NaN`, or
/// `None` when the trial exports normally.
///
/// A `NaN` objective cannot be represented in Optuna's RDB `trial_values`
/// table, and Optuna's own `tell` marks such a trial `FAIL` rather than
/// writing a value. Both writers do the same: the journal and RDB exports
/// write the trial as `FAIL` ([`exported_state`]) with no value
/// ([`exported_objective`]) and record the degradation in
/// `atune:original_state` / `atune:objective_not_finite`. Only `Complete` and
/// `Pruned` trials have an objective vector, so the label is `"complete"` or
/// `"pruned"`.
pub(crate) fn nan_objective_degrade(trial: &FrozenTrial) -> Option<&'static str> {
    let values = trial.objective_value()?;
    values
        .iter()
        .any(|value| value.is_nan())
        .then_some(match trial.state {
            TrialState::Pruned => "pruned",
            _ => "complete",
        })
}

/// The state both exports write for `trial`: its own, or `Failed` once a
/// `NaN` objective degrades it ([`nan_objective_degrade`]).
pub(crate) fn exported_state(trial: &FrozenTrial) -> TrialState {
    if nan_objective_degrade(trial).is_some() {
        TrialState::Failed
    } else {
        trial.state
    }
}

/// The objective vector both exports write for `trial`, if any.
///
/// It is [`objective_value`](FrozenTrial::objective_value), so a pruned trial
/// without values contributes its last intermediate value; a degraded trial
/// ([`nan_objective_degrade`]) writes none.
pub(crate) fn exported_objective(trial: &FrozenTrial) -> Option<&[f64]> {
    if nan_objective_degrade(trial).is_some() {
        None
    } else {
        trial.objective_value()
    }
}

/// The params both exports write for `trial`, each with its recorded
/// distribution and Optuna internal value ([`internal_repr`]), in name order.
///
/// A param without a recorded distribution, or whose kind disagrees with it,
/// cannot be reconstructed by Optuna and is dropped rather than emitted as an
/// inconsistent record. An atune-produced study never hits this.
pub(crate) fn exported_params(
    trial: &FrozenTrial,
) -> impl Iterator<Item = (&String, &Distribution, f64)> {
    trial.params.iter().filter_map(|(name, param)| {
        let dist = trial.distributions.get(name)?;
        Some((name, dist, internal_repr(dist, param)?))
    })
}

/// The `(step, value)` intermediate values both exports write.
///
/// Optuna stores one float per step; for a multi-objective study only objective
/// 0's curve is kept (Optuna has no multi-objective intermediate values), and a
/// step with no value is skipped.
pub(crate) fn exported_intermediates(
    intermediates: &[Intermediate],
) -> impl Iterator<Item = (u64, f64)> + '_ {
    intermediates
        .iter()
        .filter_map(|Intermediate { step, values }| values.first().map(|first| (*step, *first)))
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
enum PythonKey<'choice> {
    Integer(String),
    Float(u64),
    Text(&'choice str),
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

/// `true` if the choices are exactly the two JSON booleans `[false, true]` — the
/// idiomatic form atune's `Bool` exports as.
pub(crate) fn is_boolean_choices(choices: &[Value]) -> bool {
    matches!(choices, [Value::Bool(false), Value::Bool(true)])
}

/// A categorical choice as atune's typed payload, labelled as Python's `str()`
/// labels it: the label `suggest_categorical` records for the same choice, so
/// imported trials share a schema with the trials a Python study adds.
/// JSON `null` has no payload and stays the string choice `None`; an
/// integer outside `i64`, an array or an object is incompatible.
pub(crate) fn typed_choice(choice: &Value) -> Result<(String, CatChoiceValue), String> {
    match choice {
        Value::String(text) => Ok((text.clone(), CatChoiceValue::String(text.clone()))),
        Value::Bool(flag) => {
            let label = if *flag { "True" } else { "False" };
            Ok((label.to_owned(), CatChoiceValue::Bool(*flag)))
        }
        Value::Number(number) => {
            if let Some(integer) = number.as_i64() {
                Ok((integer.to_string(), CatChoiceValue::I64(integer)))
            } else if number.is_f64()
                && let Some(float) = number.as_f64()
            {
                Ok((python_float_str(float), CatChoiceValue::F64(float)))
            } else {
                Err(format!(
                    "categorical integer choice {number} is outside i64"
                ))
            }
        }
        Value::Null => Ok(("None".to_owned(), CatChoiceValue::String("None".to_owned()))),
        Value::Array(_) | Value::Object(_) => Err("categorical choice is not a scalar".to_owned()),
    }
}

/// Python's `str()` of a finite float: the shortest digits that read back
/// exactly, the nearer candidate on an exact tie, positional from `1e-04` up to
/// `1e16` with at least one fractional digit, else scientific with a signed
/// exponent of at least two digits (`1e-05`, `1e+16`).
pub(crate) fn python_float_str(value: f64) -> String {
    let magnitude = value.abs();
    // `{:e}` gives the shortest digits that round-trip, but breaks an exact tie
    // between two of them upward; the correctly rounded string of the same
    // length breaks it to even, as Python does, whenever it round-trips too.
    let shortest = format!("{magnitude:e}");
    let length = shortest.split('e').next().map_or(1, |mantissa| {
        mantissa.bytes().filter(u8::is_ascii_digit).count()
    });
    let nearest = format!("{magnitude:.*e}", length.saturating_sub(1));
    let formatted = if nearest.parse::<f64>() == Ok(magnitude) {
        nearest
    } else {
        shortest
    };
    let (mantissa, exponent) = formatted.split_once('e').unwrap_or((&formatted, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if !(-5 < exponent && exponent < 16) {
        let (lead, rest) = digits.split_at(1);
        let fraction = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        return format!(
            "{sign}{lead}{fraction}e{exponent_sign}{:02}",
            exponent.unsigned_abs()
        );
    }
    // The decimal point sits `exponent + 1` digits into `digits`, which is in
    // `-3..=16` here.
    let point = exponent + 1;
    if point <= 0 {
        let zeros = "0".repeat(usize::try_from(-point).unwrap_or(0));
        return format!("{sign}0.{zeros}{digits}");
    }
    let point = usize::try_from(point).unwrap_or(0);
    if digits.len() <= point {
        let zeros = "0".repeat(point - digits.len());
        format!("{sign}{digits}{zeros}.0")
    } else {
        let (whole, fraction) = digits.split_at(point);
        format!("{sign}{whole}.{fraction}")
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
    use atune_core::space::{CatChoices, Distribution, ParamValue};
    use atune_core::study::Direction;
    use atune_core::trial::TrialState;

    #[test]
    fn direction_and_state_codes_match_optuna() {
        assert_eq!(super::direction_code(Direction::Minimize), 1);
        assert_eq!(super::direction_code(Direction::Maximize), 2);
        assert_eq!(super::state_code(TrialState::Running), 0);
        assert_eq!(super::state_code(TrialState::Paused), 0);
        assert_eq!(super::state_code(TrialState::Complete), 1);
        assert_eq!(super::state_code(TrialState::Pruned), 2);
        assert_eq!(super::state_code(TrialState::Failed), 3);
        assert_eq!(super::state_code(TrialState::Waiting), 4);
    }

    #[test]
    fn float_distribution_json() {
        // Parse rather than byte-match: the exact shortest float rendering
        // (`1e-5` vs `0.00001`) is `serde_json`'s call, and Optuna reads either.
        let dist = Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap();
        let value: serde_json::Value =
            serde_json::from_str(&super::distribution_json(&dist)).unwrap();
        assert_eq!(value["name"], "FloatDistribution");
        assert_eq!(value["attributes"]["low"], 1e-5);
        assert_eq!(value["attributes"]["high"], 0.01);
        assert_eq!(value["attributes"]["log"], true);
        assert!(value["attributes"]["step"].is_null());
    }

    #[test]
    fn int_and_categorical_and_bool_json() {
        let int: serde_json::Value = serde_json::from_str(&super::distribution_json(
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
        let cat: serde_json::Value = serde_json::from_str(&super::distribution_json(&cat)).unwrap();
        assert_eq!(cat["name"], "CategoricalDistribution");
        assert_eq!(
            cat["attributes"]["choices"],
            serde_json::json!(["adam", "sgd"])
        );

        let boolean: serde_json::Value =
            serde_json::from_str(&super::distribution_json(&Distribution::Bool)).unwrap();
        assert_eq!(
            boolean["attributes"]["choices"],
            serde_json::json!([false, true])
        );
    }

    /// Each choice exports as its typed payload, unless two
    /// payloads are equal in Python, where Optuna's index lookup would confuse
    /// them; such a set keeps its labels.
    #[test]
    fn categorical_choices_export_as_their_scalars() {
        use atune_core::space::CatChoiceValue;
        let choices = |typed: Vec<(&str, CatChoiceValue)>| {
            let dist = Distribution::new_with_categorical_choices(
                CatChoices::try_new_with_typed_choices(typed).unwrap(),
            );
            let json: serde_json::Value =
                serde_json::from_str(&super::distribution_json(&dist)).unwrap();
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
        assert_eq!(
            super::internal_repr(&float, &ParamValue::F64(0.25)),
            Some(0.25)
        );

        let int = Distribution::try_new_with_int(1, 10).unwrap();
        assert_eq!(super::internal_repr(&int, &ParamValue::I64(7)), Some(7.0));

        let cat = Distribution::new_with_categorical_choices(
            CatChoices::try_new(["a", "b", "c"]).unwrap(),
        );
        assert_eq!(super::internal_repr(&cat, &ParamValue::Cat(2)), Some(2.0));

        assert_eq!(
            super::internal_repr(&Distribution::Bool, &ParamValue::Bool(true)),
            Some(1.0)
        );
        assert_eq!(
            super::internal_repr(&Distribution::Bool, &ParamValue::Bool(false)),
            Some(0.0)
        );

        // A kind mismatch is dropped, never mis-encoded.
        assert_eq!(super::internal_repr(&float, &ParamValue::I64(1)), None);
    }
}
