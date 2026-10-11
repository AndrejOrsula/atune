//! Named Python constraints projected onto core's positional finite vector.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::{AtuneError, err_to_py};

/// Binding-owned metadata, portable through the existing user-attribute seam.
pub(crate) const KEYS_ATTR: &str = "atune_py.constraint_keys";

/// Exactly the ordering used by Optuna 5's named-constraint importer:
/// arbitrary-length unsigned decimals first, numeric value then lexical tie.
fn key_cmp(a: &str, b: &str) -> Ordering {
    let numeric = |key: &str| !key.is_empty() && key.bytes().all(|byte| byte.is_ascii_digit());
    match (numeric(a), numeric(b)) {
        (true, true) => {
            let left = a.trim_start_matches('0');
            let right = b.trim_start_matches('0');
            left.len()
                .cmp(&right.len())
                .then_with(|| left.cmp(right))
                .then_with(|| a.cmp(b))
        }
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a.cmp(b),
    }
}

/// Sorts names and values together, without a numeric-width limit on names.
pub(crate) fn ordered(values: &BTreeMap<String, f64>) -> (Vec<String>, Vec<f64>) {
    let mut entries: Vec<_> = values.iter().collect();
    entries.sort_by(|(a, _), (b, _)| key_cmp(a, b));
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
        .get_type::<pyo3::types::PyFloat>()
        .call1((value,))?
        .extract::<f64>()?;
    if !number.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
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
pub(crate) fn validate_keys(study: &atune_facade::Study, keys: &[String]) -> PyResult<()> {
    if keys.is_empty() {
        return Ok(());
    }
    let attrs = study.user_attrs().map_err(err_to_py)?;
    let expected = if let Some(value) = attrs.get(KEYS_ATTR) {
        Some(
            serde_json::from_value::<Vec<String>>(value.clone())
                .map_err(|_| AtuneError::new_err("invalid atune_py.constraint_keys metadata"))?,
        )
    } else {
        study
            .snapshot()
            .map_err(err_to_py)?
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
pub(crate) fn remember_keys(study: &atune_facade::Study, keys: &[String]) -> PyResult<()> {
    if !keys.is_empty()
        && !study
            .user_attrs()
            .map_err(err_to_py)?
            .contains_key(KEYS_ATTR)
    {
        study
            .set_user_attr(KEYS_ATTR, serde_json::json!(keys))
            .map_err(err_to_py)?;
    }
    Ok(())
}
