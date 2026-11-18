//! Named Python constraints projected onto core's positional finite vector.

use std::collections::BTreeMap;

use pyo3::prelude::{Bound, PyAny, PyAnyMethods, PyDictMethods, PyResult};
use pyo3::types::PyDict;

use crate::errors::{self, AtuneError};
use atune_facade::{Study, constraint_order};
use pyo3::exceptions::PyValueError;
use pyo3::types::PyFloat;

/// Binding-owned metadata, portable through the existing user-attribute seam.
pub(crate) const KEYS_ATTR: &str = "atune_py.constraint_keys";

/// Sorts names and values together, without a numeric-width limit on names,
/// in the key order the Optuna importer uses
/// ([`compare_keys`](atune_facade::constraint_order::compare_keys)).
pub(crate) fn ordered(values: &BTreeMap<String, f64>) -> (Vec<String>, Vec<f64>) {
    let mut entries: Vec<_> = values.iter().collect();
    entries.sort_by(|(a, _), (b, _)| constraint_order::compare_keys(a, b));
    entries
        .into_iter()
        .map(|(key, value)| (key.clone(), *value))
        .unzip()
}

/// Applies Python's `float`, including numeric strings and `__float__`, then
/// enforces core's finite JSON-state contract. Optuna also refuses NaN, but
/// permits infinities; this binding deliberately refuses both.
pub(crate) fn finite_float(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    let number = value
        .py()
        .get_type::<PyFloat>()
        .call1((value,))?
        .extract::<f64>()?;
    if !number.is_finite() {
        return Err(PyValueError::new_err(
            "constraint value must be finite; NaN and infinity are not allowed",
        ));
    }
    Ok(number)
}

/// Converts a named dictionary before any study or trial is mutated.
pub(crate) fn from_dict(values: Option<&Bound<'_, PyDict>>) -> PyResult<BTreeMap<String, f64>> {
    values.map_or_else(
        || Ok(BTreeMap::new()),
        |values| {
            values
                .iter()
                .map(|(key, value)| Ok((key.extract::<String>()?, finite_float(&value)?)))
                .collect()
        },
    )
}

/// Validates a declaration against the persistent study schema. A pre-existing
/// Rust/imported positional vector has decimal index keys until named metadata
/// exists. Calls run under the GIL; initialize once before independent writers.
pub(crate) fn validate_keys(study: &Study, keys: &[String]) -> PyResult<()> {
    if keys.is_empty() {
        return Ok(());
    }
    let mut attrs = study.user_attrs().map_err(errors::err_to_py)?;
    let expected = if let Some(value) = attrs.remove(KEYS_ATTR) {
        Some(
            serde_json::from_value::<Vec<String>>(value)
                .map_err(|_| AtuneError::new_err("invalid atune_py.constraint_keys metadata"))?,
        )
    } else {
        study
            .snapshot()
            .map_err(errors::err_to_py)?
            .view()
            .all()
            .find_map(|trial| {
                trial
                    .declared_constraints()
                    .map(|values| (0..values.len()).map(|i| i.to_string()).collect::<Vec<_>>())
            })
    };
    if let Some(expected) = expected
        && expected != keys
    {
        return Err(AtuneError::new_err(format!(
            "inconsistent constraint key set: expected {expected:?}, got {keys:?}"
        )));
    }
    Ok(())
}

/// Freezes the initial schema through the existing study metadata setter.
pub(crate) fn remember_keys(study: &Study, keys: &[String]) -> PyResult<()> {
    if !keys.is_empty()
        && !study
            .user_attrs()
            .map_err(errors::err_to_py)?
            .contains_key(KEYS_ATTR)
    {
        study
            .set_user_attr(KEYS_ATTR, serde_json::json!(keys))
            .map_err(errors::err_to_py)?;
    }
    Ok(())
}
