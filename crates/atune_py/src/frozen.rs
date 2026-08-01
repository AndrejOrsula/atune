//! The read-only `FrozenTrial` wrapper.

use atune_facade::space::{Distribution, ParamValue};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::convert::state_label;

/// An immutable snapshot of a finished (or in-flight) trial, as Python sees it.
///
/// Mirrors `atune_facade::trial::FrozenTrial`, resolving categorical values to
/// their **labels** — categoricals cross the boundary by label, never by index
/// (see [Search spaces](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/)).
#[pyclass(name = "FrozenTrial", frozen, module = "atune")]
pub(crate) struct FrozenTrial {
    inner: atune_facade::trial::FrozenTrial,
}

impl FrozenTrial {
    /// Wraps a core frozen trial.
    pub(crate) const fn new(inner: atune_facade::trial::FrozenTrial) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl FrozenTrial {
    /// The per-study trial number — the determinism key.
    #[getter]
    fn number(&self) -> u64 {
        self.inner.number.get()
    }

    /// The trial's life-cycle state as a lowercase string
    /// (`waiting`/`running`/`paused`/`complete`/`pruned`/`failed`).
    #[getter]
    fn state(&self) -> &'static str {
        state_label(self.inner.state)
    }

    /// The single objective value, or `None` if the trial has none yet or is
    /// multi-objective (use [`values`](FrozenTrial::values)).
    #[getter]
    fn value(&self) -> Option<f64> {
        self.inner.single_objective_value()
    }

    /// Every objective value, or `None` if the trial has none yet.
    #[getter]
    fn values(&self) -> Option<Vec<f64>> {
        self.inner.objective_value().map(<[f64]>::to_vec)
    }

    /// The failure message for a `failed` trial, else `None`. Preserved on
    /// purpose — a failed trial keeps the most interesting data a run produces.
    #[getter]
    fn error(&self) -> Option<String> {
        self.inner.error.clone()
    }

    /// The sampled parameters as a dict, with categoricals resolved to their
    /// original labels.
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (name, value) in &self.inner.params {
            match value {
                ParamValue::F64(v) => dict.set_item(name, *v)?,
                ParamValue::I64(v) => dict.set_item(name, *v)?,
                ParamValue::Bool(v) => dict.set_item(name, *v)?,
                ParamValue::Cat(index) => {
                    let label = self
                        .inner
                        .distributions
                        .get(name)
                        .and_then(|dist| match dist {
                            Distribution::Cat { choices } => choices.label(*index),
                            _ => None,
                        });
                    match label {
                        Some(label) => dict.set_item(name, label)?,
                        // No recorded choice set to resolve against: fall back to
                        // the raw index rather than dropping the parameter.
                        None => dict.set_item(name, *index)?,
                    }
                }
            }
        }
        Ok(dict)
    }

    /// The intermediate reports as a list of `(step, value)` tuples.
    ///
    /// For a single-objective trial each entry is `(int, float)`; for a
    /// multi-objective one (any report carrying more than one value) each entry
    /// is `(int, list[float])`, so the list has a single, consistent shape.
    #[getter]
    fn intermediates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let multi = self
            .inner
            .intermediates
            .iter()
            .any(|(_, values)| values.len() > 1);
        let list = PyList::empty(py);
        for (step, values) in &self.inner.intermediates {
            if multi {
                list.append((*step, values.clone()))?;
            } else {
                let value = values.first().copied().unwrap_or(f64::NAN);
                list.append((*step, value))?;
            }
        }
        Ok(list)
    }

    /// A short repr naming the trial number and state.
    fn __repr__(&self) -> String {
        format!(
            "<atune.FrozenTrial number={} state={}>",
            self.inner.number.get(),
            state_label(self.inner.state)
        )
    }
}
