//! Python read-model DTO conversions used by the live and frozen trial views.

use std::collections::BTreeMap;

use atune_facade::objective::TrialCtx;
use atune_facade::space::{CatChoices, Distribution, ParamValue, ValueKind};
use numpy::PyArray1;
use pyo3::prelude::{
    Bound, PyAnyMethods, PyDictMethods, PyErr, PyListMethods, PyResult, PyTupleMethods,
    PyTypeMethods, Python,
};
use pyo3::types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use serde_json::{Map, Value};

use crate::convert;
use crate::errors::AtuneError;
use atune_facade::trial::FrozenTrial;

/// Converts the parameters currently resolved by a live context into the
/// Python dict shape shared with [`FrozenTrial.params`](crate::frozen::FrozenTrial).
pub(crate) fn params_dict<'py>(
    py: Python<'py>,
    ctx: &TrialCtx<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, value) in ctx.params() {
        dict.set_item(name, param_value_to_py(py, ctx, name, value)?)?;
    }
    Ok(dict)
}

fn param_value_to_py<'py>(
    py: Python<'py>,
    ctx: &TrialCtx<'_>,
    name: &str,
    value: &ParamValue,
) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::IntoPyObjectExt;

    match value {
        ParamValue::F64(value) => value.into_bound_py_any(py),
        ParamValue::I64(value) => value.into_bound_py_any(py),
        ParamValue::Bool(value) => value.into_bound_py_any(py),
        ParamValue::Cat(index) => {
            let choices = ctx.distribution(name).and_then(categorical_choices);
            categorical_value_or_index(py, choices, *index)
        }
    }
}

fn categorical_choices(distribution: &Distribution) -> Option<&CatChoices> {
    match distribution {
        Distribution::Cat { choices } => Some(choices),
        _ => None,
    }
}

fn categorical_value_or_index<'py>(
    py: Python<'py>,
    choices: Option<&CatChoices>,
    index: u32,
) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::IntoPyObjectExt;

    match choices {
        Some(choices) => Ok(match convert::categorical_value(py, choices, index)? {
            Some(value) => value,
            // Unreachable while `index` walks the choice set's own
            // length; written as a fallback rather than an `unwrap` so a
            // future change degrades to the index instead of panicking.
            None => index.into_bound_py_any(py)?,
        }),
        None => index.into_bound_py_any(py),
    }
}

/// Converts one categorical parameter into the object column used by
/// `Study.trials_dataframe`.
pub(crate) fn categorical_column<'py>(
    py: Python<'py>,
    trials: &[FrozenTrial],
    name: &str,
) -> PyResult<Bound<'py, PyList>> {
    let column = PyList::empty(py);
    for trial in trials {
        match trial.params.get(name) {
            Some(ParamValue::Cat(index)) => {
                column.append(categorical_value_or_index(
                    py,
                    trial.distributions.get(name).and_then(categorical_choices),
                    *index,
                )?)?;
            }
            _ => column.append(py.None())?,
        }
    }
    Ok(column)
}

/// Adds a numeric parameter column to a dataframe DTO.
pub(crate) fn numeric_column<'py>(
    py: Python<'py>,
    trials: &[FrozenTrial],
    name: &str,
    kind: Option<ValueKind>,
) -> Bound<'py, PyAny> {
    let column: Vec<f64> = if kind == Some(ValueKind::Bool) {
        trials
            .iter()
            .map(|trial| match trial.params.get(name) {
                Some(ParamValue::Bool(value)) => f64::from(u8::from(*value)),
                _ => f64::NAN,
            })
            .collect()
    } else {
        trials
            .iter()
            .map(|trial| match trial.params.get(name) {
                Some(ParamValue::F64(value)) => *value,
                Some(ParamValue::I64(value)) => i64_to_dataframe_f64(*value),
                _ => f64::NAN,
            })
            .collect()
    };
    PyArray1::<f64>::from_vec(py, column).into_any()
}

/// Converts an integer parameter to the `f64` representation required by a
/// homogeneous `NumPy` dataframe column. Values beyond `f64`'s exact integer
/// range intentionally follow Python/NumPy float conversion semantics.
#[expect(
    clippy::cast_precision_loss,
    reason = "the dataframe API requires i64 parameters in its f64 column representation"
)]
fn i64_to_dataframe_f64(value: i64) -> f64 {
    value as f64
}

/// Converts one JSON-compatible Python value into the core JSON value used by
/// study and trial user attributes.
pub(crate) fn json_from_py(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    json_from_py_at(value, "$", 0)
}

fn json_from_py_at(value: &Bound<'_, PyAny>, path: &str, depth: usize) -> PyResult<Value> {
    if depth > 128 {
        return Err(invalid_json_value(
            path,
            "nesting is deeper than 128 levels",
        ));
    }
    if value.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(list) = value.cast::<PyList>() {
        return json_from_sequence(list.iter(), path, depth);
    }
    if let Ok(tuple) = value.cast::<PyTuple>() {
        return json_from_sequence(tuple.iter(), path, depth);
    }
    if let Ok(dict) = value.cast::<PyDict>() {
        return json_from_object(dict, path, depth);
    }
    json_from_scalar(value, path)
}

fn json_from_sequence<'py>(
    values: impl Iterator<Item = Bound<'py, PyAny>>,
    path: &str,
    depth: usize,
) -> PyResult<Value> {
    values
        .enumerate()
        .map(|(index, item)| json_from_py_at(&item, &format!("{path}[{index}]"), depth + 1))
        .collect::<PyResult<Vec<_>>>()
        .map(Value::Array)
}

fn json_from_object(dict: &Bound<'_, PyDict>, path: &str, depth: usize) -> PyResult<Value> {
    let mut object = Map::with_capacity(dict.len());
    for (key, item) in dict {
        let key = key
            .cast::<PyString>()
            .map_err(|_| invalid_json_value(path, "object keys must be strings"))?;
        let key: String = key.extract()?;
        let item_path = format!("{path}.{key}");
        object.insert(key, json_from_py_at(&item, &item_path, depth + 1)?);
    }
    Ok(Value::Object(object))
}

fn json_from_scalar(value: &Bound<'_, PyAny>, path: &str) -> PyResult<Value> {
    if value.is_instance_of::<PyBool>() {
        return Ok(Value::Bool(value.extract()?));
    }
    if let Ok(integer) = value.cast::<PyInt>() {
        return json_integer(integer, path);
    }
    if let Ok(float) = value.cast::<PyFloat>() {
        let float: f64 = float.extract()?;
        let number = serde_json::Number::from_f64(float).ok_or_else(|| {
            invalid_json_value(path, "floating-point values must be finite JSON numbers")
        })?;
        return Ok(Value::Number(number));
    }
    if let Ok(string) = value.cast::<PyString>() {
        return Ok(Value::String(string.extract()?));
    }
    Err(invalid_json_value(
        path,
        &format!("unsupported Python type {}", type_name(value)?),
    ))
}

fn json_integer(integer: &Bound<'_, PyInt>, path: &str) -> PyResult<Value> {
    if let Ok(integer) = integer.extract::<i64>() {
        return Ok(Value::Number(integer.into()));
    }
    if let Ok(integer) = integer.extract::<u64>() {
        return Ok(Value::Number(integer.into()));
    }
    Err(invalid_json_value(
        path,
        "integer is outside JSON's 64-bit range",
    ))
}

fn type_name(value: &Bound<'_, PyAny>) -> PyResult<String> {
    Ok(value.get_type().name()?.to_string())
}

fn invalid_json_value(path: &str, reason: &str) -> PyErr {
    AtuneError::new_err(format!(
        "user attribute value at {path} must be JSON-compatible: {reason}"
    ))
}

/// Converts a core user-attribute map into a fresh Python dict.
pub(crate) fn user_attrs_dict<'py>(
    py: Python<'py>,
    attrs: &BTreeMap<String, Value>,
) -> PyResult<Bound<'py, PyDict>> {
    json_entries_dict(py, attrs.iter())
}

fn json_to_py<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::IntoPyObjectExt;

    match value {
        Value::Null => Ok(py.None().into_bound(py)),
        Value::Bool(value) => value.into_bound_py_any(py),
        Value::Number(value) => json_number_to_py(py, value),
        Value::String(value) => value.into_bound_py_any(py),
        Value::Array(values) => json_array_to_py(py, values),
        Value::Object(values) => json_object_to_py(py, values),
    }
}

fn json_number_to_py<'py>(
    py: Python<'py>,
    number: &serde_json::Number,
) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::IntoPyObjectExt;

    if let Some(value) = number.as_i64() {
        value.into_bound_py_any(py)
    } else if let Some(value) = number.as_u64() {
        value.into_bound_py_any(py)
    } else if let Some(value) = number.as_f64() {
        value.into_bound_py_any(py)
    } else {
        Err(AtuneError::new_err(
            "stored user attribute contains an invalid JSON number",
        ))
    }
}

fn json_array_to_py<'py>(py: Python<'py>, values: &[Value]) -> PyResult<Bound<'py, PyAny>> {
    let list = PyList::empty(py);
    for value in values {
        list.append(json_to_py(py, value)?)?;
    }
    Ok(list.into_any())
}

fn json_object_to_py<'py>(
    py: Python<'py>,
    values: &Map<String, Value>,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(json_entries_dict(py, values.iter())?.into_any())
}

fn json_entries_dict<'py, 'a>(
    py: Python<'py>,
    values: impl Iterator<Item = (&'a String, &'a Value)>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (key, value) in values {
        dict.set_item(key, json_to_py(py, value)?)?;
    }
    Ok(dict)
}
