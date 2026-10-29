//! Detached terminal trials and lifecycle-backed history ingestion.

use std::collections::BTreeMap;

use atune_facade::clock::SystemClock;
use atune_facade::id::{StudyId, TrialId, TrialNumber};
use atune_facade::space::{CatChoices, Distribution, ParamValue, Scale};
use atune_facade::storage::Storage;
use atune_facade::trial::TrialState;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::constraints::{self, KEYS_ATTR};
use crate::convert;
use crate::dto;
use crate::errors::{self, AtuneError};
use crate::frozen::FrozenTrial;

fn required<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| AtuneError::new_err(format!("distribution requires {key:?}")))
}

/// The inverse of the public `FrozenTrial` distribution description.
/// Unknown fields fail closed rather than silently changing a specification.
pub(crate) fn distribution_from_py(value: &Bound<'_, PyAny>) -> PyResult<Distribution> {
    let dict = value.cast::<PyDict>()?;
    let kind: String = required(dict, "kind")?.extract()?;
    let allowed: &[&str] = match kind.as_str() {
        "float" | "int" => &["kind", "low", "high", "log", "step"],
        "categorical" => &["kind", "choices"],
        "bool" => &["kind"],
        _ => {
            return Err(AtuneError::new_err(format!(
                "unknown distribution kind {kind:?}"
            )));
        }
    };
    for key in dict.keys() {
        let key: String = key.extract()?;
        if !allowed.contains(&key.as_str()) {
            return Err(AtuneError::new_err(format!(
                "unexpected {kind} distribution field {key:?}"
            )));
        }
    }
    let log = dict
        .get_item("log")?
        .map(|v| v.extract::<bool>())
        .transpose()?
        .unwrap_or(false);
    let result = match kind.as_str() {
        "float" => Distribution::try_new_with_float_options(
            required(dict, "low")?.extract()?,
            required(dict, "high")?.extract()?,
            if log { Scale::Log } else { Scale::Linear },
            dict.get_item("step")?
                .map(|v| v.extract::<Option<f64>>())
                .transpose()?
                .flatten(),
        ),
        "int" => Distribution::try_new_with_int_options(
            required(dict, "low")?.extract()?,
            required(dict, "high")?.extract()?,
            if log { Scale::Log } else { Scale::Linear },
            dict.get_item("step")?
                .map(|v| v.extract::<i64>())
                .transpose()?
                .unwrap_or(1),
        ),
        "categorical" => {
            let choices = required(dict, "choices")?
                .try_iter()?
                .map(|choice| convert::categorical_choice(&choice?))
                .collect::<PyResult<Vec<_>>>()?;
            CatChoices::try_new_with_typed_choices(choices)
                .map(Distribution::new_with_categorical_choices)
        }
        "bool" => Ok(Distribution::Bool),
        _ => return Err(AtuneError::new_err("invalid distribution kind")),
    };
    result.map_err(errors::err_to_py)
}

/// An insertion-ordered description dict as a fixed core space.
pub(crate) fn space_from_py(
    search_space: &Bound<'_, PyDict>,
) -> PyResult<atune_facade::space::SpaceSchema> {
    let mut specs = Vec::with_capacity(search_space.len());
    for (name, description) in search_space {
        specs.push(
            atune_facade::space::ParamSpec::try_new(
                name.extract::<String>()?,
                distribution_from_py(&description)?,
            )
            .map_err(errors::err_to_py)?,
        );
    }
    atune_facade::space::SpaceSchema::try_new(specs).map_err(errors::err_to_py)
}

pub(crate) fn parameter_from_py(
    value: &Bound<'_, PyAny>,
    distribution: &Distribution,
) -> PyResult<ParamValue> {
    let value = match distribution {
        Distribution::Float { .. } => ParamValue::F64(value.extract()?),
        Distribution::Int { .. } => ParamValue::I64(value.extract()?),
        Distribution::Bool => ParamValue::Bool(value.extract()?),
        Distribution::Cat { choices } => {
            let (label, payload) = convert::categorical_choice(value)?;
            ParamValue::Cat(choices.index_of_typed(&label, &payload).ok_or_else(|| {
                AtuneError::new_err("parameter is not in its categorical choices")
            })?)
        }
    };
    if !distribution.contains(&value) {
        return Err(AtuneError::new_err("parameter is outside its distribution"));
    }
    Ok(value)
}

/// Creates immutable terminal history without evaluating an objective.
///
/// `value` and `values` are mutually exclusive. Complete trials require a
/// nonempty, non-NaN objective vector. `params` and `distributions` must have
/// identical keys; distributions use atune description dicts, not Optuna
/// objects. Named `constraints` are finite and use numeric-then-lexical order.
/// Only complete, pruned, and failed states are supported. A pruned value is
/// derived from the last intermediate; explicit values on pruned/failed
/// records are refused. User attributes are JSON-compatible; there is no
/// `system_attrs` junk drawer. The detached number is -1; adding assigns new
/// destination numbers and timestamps. The returned object stays immutable.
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
    if state == TrialState::Complete {
        if values
            .as_ref()
            .is_none_or(|v| v.is_empty() || v.iter().any(|v| v.is_nan()))
        {
            return Err(AtuneError::new_err(
                "a complete trial requires nonempty, non-NaN values",
            ));
        }
    } else if values.is_some() {
        return Err(AtuneError::new_err(
            "pruned/failed trials cannot carry explicit values; pruned values come from intermediate_values",
        ));
    }
    let now = SystemClock::new().now_millis();
    let mut trial = atune_facade::trial::FrozenTrial::new(
        TrialId::new(0),
        TrialNumber::new(0),
        StudyId::new(0),
        now,
    );
    trial.state = state;
    trial.values = values;
    trial.finished_at_millis = Some(now);
    if let Some(distributions) = distributions {
        for spec in &space_from_py(distributions)? {
            trial
                .distributions
                .insert(spec.name().to_owned(), spec.distribution().clone());
        }
    }
    if let Some(params) = params {
        for (name, value) in params {
            let name: String = name.extract()?;
            let distribution = trial.distributions.get(&name).ok_or_else(|| {
                AtuneError::new_err(format!("parameter {name:?} has no distribution"))
            })?;
            trial
                .params
                .insert(name, parameter_from_py(&value, distribution)?);
        }
    }
    if trial.params.len() != trial.distributions.len() {
        return Err(AtuneError::new_err(
            "params and distributions must have identical keys",
        ));
    }
    if let Some(attrs) = user_attrs {
        for (key, value) in attrs {
            let key: String = key.extract()?;
            atune_facade::atune_core::attrs::validate_user_attr_key(&key)
                .map_err(errors::err_to_py)?;
            if key == KEYS_ATTR {
                return Err(AtuneError::new_err(
                    "atune_py.constraint_keys is binding-owned metadata",
                ));
            }
            trial.user_attrs.insert(key, dto::json_from_py(&value)?);
        }
    }
    if let Some(intermediates) = intermediate_values {
        let mut sorted = BTreeMap::new();
        for (step, value) in intermediates {
            sorted.insert(step.extract::<u64>()?, vec![value.extract::<f64>()?]);
        }
        trial.intermediates = sorted.into_iter().collect();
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
pub(crate) fn constraint_keys(trial: &atune_facade::trial::FrozenTrial) -> PyResult<Vec<String>> {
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
    trial: &atune_facade::trial::FrozenTrial,
) -> atune_facade::Result<()> {
    atune_facade::storage::append_terminal_trial(storage, study, trial, &SystemClock::new())
}

#[cfg(test)]
mod tests {
    use pyo3::prelude::*;
    use pyo3::types::PyModule;

    /// `add_trial`/`add_trials` through the real module on memory and journal
    /// storage: numbering, states, side data, durability, sequential batches.
    #[test]
    fn add_trials_appends_terminal_history() {
        let dir = crate::test_support::TempDir::new("py-history");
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
            let code = std::ffi::CString::new(code).unwrap();
            Python::attach(|py| {
                PyModule::from_code(py, &code, c"history_test.py", c"history_test")
                    .unwrap_or_else(|error| panic!("python raised:\n{error}"));
            });
        }
    }
}
