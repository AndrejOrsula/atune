//! Detached terminal trials and lifecycle-backed history ingestion.

use std::collections::BTreeMap;

use atune_facade::clock::SystemClock;
use atune_facade::id::{StudyId, TrialId, TrialNumber};
use atune_facade::space::{CatChoices, Distribution, ParamValue, Scale};
use atune_facade::storage::Storage;
use atune_facade::trial::TrialState;
use pyo3::prelude::{Bound, PyAny, PyAnyMethods, PyDictMethods, PyResult, pyfunction};
use pyo3::types::PyDict;

use crate::constraints::{self, KEYS_ATTR};
use crate::errors::{self, AtuneError};
use crate::frozen::FrozenTrial;
use crate::{convert, dto};
use atune_facade::atune_core::attrs;
use atune_facade::space::{ParamSpec, SpaceSchema};
use atune_facade::trial::Intermediate;
use atune_facade::{storage, trial};

fn required<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| AtuneError::new_err(format!("distribution requires {key:?}")))
}

/// The inverse of the public `FrozenTrial` distribution description.
/// Unknown fields fail closed rather than silently changing a specification.
pub(crate) fn distribution_from_py(value: &Bound<'_, PyAny>) -> PyResult<Distribution> {
    let dict = value.cast::<PyDict>()?;
    let kind: String = required(dict, "kind")?.extract()?;
    let allowed = distribution_fields(&kind)?;
    validate_distribution_fields(dict, &kind, allowed)?;
    let log = dict
        .get_item("log")?
        .map(|value| value.extract::<bool>())
        .transpose()?
        .unwrap_or(false);
    distribution_from_fields(dict, &kind, log)
}

fn distribution_from_fields(
    dict: &Bound<'_, PyDict>,
    kind: &str,
    log: bool,
) -> PyResult<Distribution> {
    match kind {
        "float" => float_distribution_from_py(dict, log),
        "int" => int_distribution_from_py(dict, log),
        "categorical" => categorical_distribution_from_py(dict),
        "bool" => Ok(Distribution::Bool),
        _ => Err(AtuneError::new_err("invalid distribution kind")),
    }
}

fn distribution_fields(kind: &str) -> PyResult<&'static [&'static str]> {
    let fields: &'static [&'static str] = match kind {
        "float" | "int" => &["kind", "low", "high", "log", "step"],
        "categorical" => &["kind", "choices"],
        "bool" => &["kind"],
        _ => {
            return Err(AtuneError::new_err(format!(
                "unknown distribution kind {kind:?}"
            )));
        }
    };
    Ok(fields)
}

fn validate_distribution_fields(
    dict: &Bound<'_, PyDict>,
    kind: &str,
    allowed: &[&str],
) -> PyResult<()> {
    for key in dict.keys() {
        let key: String = key.extract()?;
        if !allowed.contains(&key.as_str()) {
            return Err(AtuneError::new_err(format!(
                "unexpected {kind} distribution field {key:?}"
            )));
        }
    }
    Ok(())
}

fn float_distribution_from_py(dict: &Bound<'_, PyDict>, log: bool) -> PyResult<Distribution> {
    Distribution::try_new_with_float_options(
        required(dict, "low")?.extract()?,
        required(dict, "high")?.extract()?,
        if log { Scale::Log } else { Scale::Linear },
        dict.get_item("step")?
            .map(|value| value.extract::<Option<f64>>())
            .transpose()?
            .flatten(),
    )
    .map_err(errors::err_to_py)
}

fn int_distribution_from_py(dict: &Bound<'_, PyDict>, log: bool) -> PyResult<Distribution> {
    Distribution::try_new_with_int_options(
        required(dict, "low")?.extract()?,
        required(dict, "high")?.extract()?,
        if log { Scale::Log } else { Scale::Linear },
        dict.get_item("step")?
            .map(|value| value.extract::<i64>())
            .transpose()?
            .unwrap_or(1),
    )
    .map_err(errors::err_to_py)
}

fn categorical_distribution_from_py(dict: &Bound<'_, PyDict>) -> PyResult<Distribution> {
    let choices: Vec<_> = required(dict, "choices")?
        .try_iter()?
        .map(|choice| convert::categorical_choice(&choice?))
        .collect::<PyResult<_>>()?;
    CatChoices::try_new_with_typed_choices(choices)
        .map(Distribution::new_with_categorical_choices)
        .map_err(errors::err_to_py)
}

/// An insertion-ordered description dict as a fixed core space.
pub(crate) fn space_from_py(search_space: &Bound<'_, PyDict>) -> PyResult<SpaceSchema> {
    let mut specs = Vec::with_capacity(search_space.len());
    for (name, description) in search_space {
        specs.push(
            ParamSpec::try_new(
                name.extract::<String>()?,
                distribution_from_py(&description)?,
            )
            .map_err(errors::err_to_py)?,
        );
    }
    SpaceSchema::try_new(specs).map_err(errors::err_to_py)
}

pub(crate) fn parameter_from_py(
    value: &Bound<'_, PyAny>,
    distribution: &Distribution,
) -> PyResult<ParamValue> {
    let value = match distribution {
        Distribution::Float { .. } => ParamValue::F64(value.extract()?),
        Distribution::Int { .. } => ParamValue::I64(value.extract()?),
        Distribution::Bool => ParamValue::Bool(value.extract()?),
        Distribution::Cat { choices } => categorical_parameter_from_py(value, choices)?,
    };
    validate_parameter_value(distribution, value)
}

fn validate_parameter_value(
    distribution: &Distribution,
    value: ParamValue,
) -> PyResult<ParamValue> {
    if distribution.contains(&value) {
        return Ok(value);
    }
    Err(AtuneError::new_err("parameter is outside its distribution"))
}

fn categorical_parameter_from_py(
    value: &Bound<'_, PyAny>,
    choices: &CatChoices,
) -> PyResult<ParamValue> {
    let (label, payload) = convert::categorical_choice(value)?;
    let index = choices
        .index_of_typed(&label, &payload)
        .ok_or_else(|| AtuneError::new_err("parameter is not in its categorical choices"))?;
    Ok(ParamValue::Cat(index))
}

/// The explicit objective vector a created terminal record may carry.
fn terminal_values(
    state: TrialState,
    value: Option<f64>,
    values: Option<Vec<f64>>,
) -> PyResult<Option<Vec<f64>>> {
    if !matches!(
        state,
        TrialState::Complete | TrialState::Pruned | TrialState::Failed
    ) {
        return Err(AtuneError::new_err(
            "create_trial supports only complete, pruned, and failed terminal states",
        ));
    }
    if value.is_some() && values.is_some() {
        return Err(AtuneError::new_err(
            "value= and values= are mutually exclusive",
        ));
    }
    let values = value.map(|v| vec![v]).or(values);
    let usable = |values: &[f64]| !values.is_empty() && !values.iter().any(|v| v.is_nan());
    match (state, values.as_deref()) {
        (TrialState::Complete, v) if !v.is_some_and(usable) => Err(AtuneError::new_err(
            "a complete trial requires nonempty, non-NaN values",
        )),
        (TrialState::Pruned, Some(v)) if !usable(v) => Err(AtuneError::new_err(
            "a pruned trial's explicit values must be nonempty, non-NaN",
        )),
        (TrialState::Failed, Some(_)) => Err(AtuneError::new_err(
            "failed trials cannot carry explicit values",
        )),
        _ => Ok(values),
    }
}

/// Fills distributions, then parameters checked against them; keys must match.
fn fill_params(
    trial: &mut trial::FrozenTrial,
    params: Option<&Bound<'_, PyDict>>,
    distributions: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    if let Some(distributions) = distributions {
        for spec in &space_from_py(distributions)? {
            trial
                .distributions
                .insert(spec.name().to_owned(), spec.distribution().clone());
        }
    }
    let parameter_entries = params.into_iter().flatten();
    for (name, value) in parameter_entries {
        let name: String = name.extract()?;
        let distribution = trial.distributions.get(&name).ok_or_else(|| {
            AtuneError::new_err(format!("parameter {name:?} has no distribution"))
        })?;
        trial
            .params
            .insert(name, parameter_from_py(&value, distribution)?);
    }
    if trial.params.len() != trial.distributions.len() {
        return Err(AtuneError::new_err(
            "params and distributions must have identical keys",
        ));
    }
    Ok(())
}

/// Step-ordered single-value intermediate reports from a `{step: value}` dict.
fn intermediates_from_py(intermediates: &Bound<'_, PyDict>) -> PyResult<Vec<Intermediate>> {
    let mut sorted = BTreeMap::new();
    for (step, value) in intermediates {
        sorted.insert(step.extract::<u64>()?, vec![value.extract::<f64>()?]);
    }
    Ok(sorted
        .into_iter()
        .map(|(step, values)| Intermediate { step, values })
        .collect())
}

/// Fills JSON user attributes, refusing the binding-owned constraint-key slot.
fn fill_user_attrs(
    trial: &mut trial::FrozenTrial,
    user_attrs: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let Some(attrs) = user_attrs else {
        return Ok(());
    };
    for (key, value) in attrs {
        let key: String = key.extract()?;
        attrs::validate_user_attr_key(&key).map_err(errors::err_to_py)?;
        if key == KEYS_ATTR {
            return Err(AtuneError::new_err(
                "atune_py.constraint_keys is binding-owned metadata",
            ));
        }
        trial.user_attrs.insert(key, dto::json_from_py(&value)?);
    }
    Ok(())
}

/// Creates an immutable terminal trial record without running an objective.
///
/// Pass either `value` or `values`, not both. Complete trials require a
/// nonempty objective vector without NaN. `params` and `distributions` must have
/// identical keys, and distributions use atune description dicts rather than
/// Optuna objects. Named `constraints` must be finite and are ordered
/// numerically, then lexically.
///
/// Supported states are complete, pruned, and failed. A pruned trial may keep
/// explicit values, validated as for a complete trial; otherwise its
/// value comes from the last intermediate. Failed records cannot have values.
/// User attributes must be JSON-compatible; there is no `system_attrs` field.
/// The detached trial number is -1. Adding it assigns a destination number and
/// timestamp, and the returned record remains immutable.
#[pyfunction]
#[pyo3(signature = (*, state="complete", value=None, values=None, params=None, distributions=None, user_attrs=None, intermediate_values=None, constraints=None))]
#[expect(
    clippy::too_many_arguments,
    reason = "Optuna-familiar trial construction keywords"
)]
pub(crate) fn create_trial(
    state: &str,
    value: Option<f64>,
    values: Option<Vec<f64>>,
    params: Option<&Bound<'_, PyDict>>,
    distributions: Option<&Bound<'_, PyDict>>,
    user_attrs: Option<&Bound<'_, PyDict>>,
    intermediate_values: Option<&Bound<'_, PyDict>>,
    constraints: Option<&Bound<'_, PyDict>>,
) -> PyResult<FrozenTrial> {
    use atune_facade::clock::Clock;

    let state = convert::state_from_str(state)?;
    let values = terminal_values(state, value, values)?;
    let now = SystemClock::new().now_millis();
    let mut trial =
        trial::FrozenTrial::new(TrialId::new(0), TrialNumber::new(0), StudyId::new(0), now);
    trial.state = state;
    trial.values = values;
    trial.finished_at_millis = Some(now);
    fill_params(&mut trial, params, distributions)?;
    fill_user_attrs(&mut trial, user_attrs)?;
    if let Some(intermediates) = intermediate_values {
        trial.intermediates = intermediates_from_py(intermediates)?;
    }
    let (keys, values) = constraints::ordered(&constraints::from_dict(constraints)?);
    if !keys.is_empty() {
        trial
            .user_attrs
            .insert(KEYS_ATTR.to_owned(), serde_json::json!(keys));
        trial.constraints = values;
    }
    Ok(FrozenTrial::new_with_detached_trial(trial))
}

/// Named schema retained on a copied Python trial, or positional decimal keys
/// for a canonical Rust/imported vector that carries no Python names.
pub(crate) fn constraint_keys(trial: &trial::FrozenTrial) -> PyResult<Vec<String>> {
    let keys = match trial.user_attrs.get(KEYS_ATTR) {
        Some(value) => serde_json::from_value::<Vec<String>>(value.clone())
            .map_err(|_| AtuneError::new_err("invalid trial constraint-key metadata"))?,
        None => (0..trial.constraints.len())
            .map(|i| i.to_string())
            .collect(),
    };
    if keys.len() != trial.constraints.len() {
        return Err(AtuneError::new_err(
            "constraint-key metadata does not match the canonical vector",
        ));
    }
    Ok(keys)
}

/// Appends via reserve/claim/fenced writes/terminal intent under held study
/// finalization (core's lifecycle sequence). No sampler draws, queue
/// consumption, scheduler reports, or objective evaluations occur.
pub(crate) fn append(
    storage: &dyn Storage,
    study: StudyId,
    trial: &trial::FrozenTrial,
) -> atune_facade::Result<()> {
    storage::append_terminal_trial(storage, study, trial, &SystemClock::new())
}

#[cfg(test)]
mod tests {
    use crate::test_support::TempDir;
    use pyo3::prelude::Python;
    use pyo3::types::PyModule;
    use std::ffi::CString;

    /// `add_trial`/`add_trials` through the real module on memory and journal
    /// storage: numbering, states, side data, durability, sequential batches.
    #[test]
    fn add_trials_appends_terminal_history() {
        let dir = TempDir::new("py-history");
        let journal = dir.join("h.atj");
        crate::init_python();
        for storage in [":memory:".to_owned(), journal.display().to_string()] {
            let code = format!(
                r#"
import atune
STORAGE = {storage:?}
s = atune.create_study(storage=STORAGE, seed=7)
d = {{"x": {{"kind": "float", "low": 0, "high": 1}}}}
frozen = atune.create_trial(value=1.5, params={{"x": 0.5}}, distributions=d, intermediate_values={{2: 2.0, 1: 3.0}}, user_attrs={{"source": ["prior", 1]}}, constraints={{"limit": -1}})
s.add_trial(frozen)
s.add_trials(iter([atune.create_trial(state=atune.TrialState.PRUNED, params={{"x": 0.2}}, distributions=d, intermediate_values={{1: 4.0}}), atune.create_trial(state="failed")]))
assert [t.number for t in s.trials] == [0, 1, 2]
assert [t.state for t in s.trials] == ["complete", "pruned", "failed"]
assert s.trials[0].user_attrs["source"] == ["prior", 1]
assert s.trials[0].constraints == [-1]
assert s.trials[0].intermediate_values == {{1: 3.0, 2: 2.0}}
assert s.trials[1].value == 4
assert frozen.number == -1
if STORAGE != ":memory:":
    s = atune.load_study(STORAGE)
    assert s.trials[0].constraints == [-1]
    assert [t.state for t in s.trials] == ["complete", "pruned", "failed"]
batch = atune.create_study()
try:
    batch.add_trials([atune.create_trial(value=1), atune.create_trial(values=[1, 2])])
except atune.AtuneError:
    pass
else:
    raise AssertionError("invalid batch accepted")
assert len(batch.trials) == 1
"#
            );
            let code = CString::new(code).unwrap();
            Python::attach(|py| {
                PyModule::from_code(py, &code, c"history_test.py", c"history_test")
                    .unwrap_or_else(|error| panic!("python raised:\n{error}"));
            });
        }
    }
}
