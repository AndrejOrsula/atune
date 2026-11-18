//! Trial-count stopping on the existing callback seam.

use atune_facade::trial::TrialState;
use pyo3::prelude::{
    Bound, Py, PyAny, PyAnyMethods, PyDictMethods, PyResult, Python, pyfunction, wrap_pyfunction,
};
use pyo3::types::PyDict;

use crate::convert;
use crate::frozen::FrozenTrial;
use crate::study::Study;

/// Creates a callback stopping after `n_trials` records in `states`, including
/// existing history. The returned callable takes `(study, frozen_trial)`.
///
/// The default counts complete trials; `states=None` counts every state, and
/// an empty sequence counts none. As with all callbacks, `n_jobs=1` is required.
/// A threshold already reached stops after the next callback, not before the
/// next evaluation, matching Optuna's callback semantics. This is a factory
/// for an opaque callable rather than Optuna's callback class.
#[pyfunction]
#[pyo3(name = "MaxTrialsCallback", signature = (n_trials, states=Some(vec!["complete".to_owned()])), text_signature = "(n_trials, states=('complete',))")]
pub(crate) fn max_trials_callback(
    py: Python<'_>,
    n_trials: usize,
    states: Option<Vec<String>>,
) -> PyResult<Py<PyAny>> {
    let states = states
        .map(|states| {
            states
                .iter()
                .map(|state| convert::state_from_str(state).map(TrialState::as_str))
                .collect::<PyResult<Vec<_>>>()
        })
        .transpose()?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("n_trials", n_trials)?;
    kwargs.set_item("states", states)?;
    let callback = wrap_pyfunction!(stop_at_count, py)?;
    Ok(py
        .import("functools")?
        .getattr("partial")?
        .call((callback,), Some(&kwargs))?
        .unbind())
}

/// Private native callable bound by the public factory. Partial retains only
/// immutable count/filter values, never a Study or active-run graph.
#[pyfunction]
fn stop_at_count(
    study: &Bound<'_, Study>,
    trial: &Bound<'_, FrozenTrial>,
    n_trials: usize,
    states: Option<Vec<String>>,
) -> PyResult<()> {
    let _ = trial;
    let py = study.py();
    let study = study.borrow();
    let states: Option<Vec<TrialState>> = states
        .map(|states| {
            states
                .iter()
                .map(|state| convert::state_from_str(state))
                .collect()
        })
        .transpose()?;
    if study.callback_trial_count(py, states.as_deref())? >= n_trials {
        study.stop()?;
    }
    Ok(())
}
