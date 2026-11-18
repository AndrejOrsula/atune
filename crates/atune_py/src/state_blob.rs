//! Compact JSON transport shared by Python stateful-controller snapshots.

use atune_facade::atune_core::storage::StateBlob;
use pyo3::prelude::{Bound, PyBytesMethods, PyResult, Python};
use pyo3::types::PyBytes;

use crate::errors::AtuneError;

pub(crate) fn encode<'py>(
    py: Python<'py>,
    blob: &StateBlob,
    what: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = serde_json::to_vec(blob)
        .map_err(|error| AtuneError::new_err(format!("{what} snapshot: {error}")))?;
    Ok(PyBytes::new(py, &bytes))
}

pub(crate) fn decode(snapshot: &Bound<'_, PyBytes>, what: &str) -> PyResult<StateBlob> {
    serde_json::from_slice(snapshot.as_bytes()).map_err(|error| {
        AtuneError::new_err(format!("{what} snapshot: invalid StateBlob: {error}"))
    })
}
