//! Value conversions across the FFI boundary.

use atune_facade::objective::Outcome;
use atune_facade::study::Direction;
use atune_facade::trial::TrialState;
use pyo3::prelude::*;
use pyo3::types::PyAny;

use crate::errors::AtuneError;

/// The lowercase label of a study direction, as `create_study` and the reports
/// spell it.
pub(crate) const fn direction_label(direction: Direction) -> &'static str {
    match direction {
        Direction::Minimize => "minimize",
        Direction::Maximize => "maximize",
    }
}

/// Parses a single `"minimize"`/`"maximize"` string into a [`Direction`].
///
/// # Errors
///
/// [`AtuneError`] naming the offending string when it is neither label.
pub(crate) fn direction_from_str(direction: &str) -> PyResult<Direction> {
    match direction {
        "minimize" => Ok(Direction::Minimize),
        "maximize" => Ok(Direction::Maximize),
        other => Err(AtuneError::new_err(format!(
            "unknown direction {other:?}: expected \"minimize\" or \"maximize\""
        ))),
    }
}

/// Interprets an objective's Python return value as an [`Outcome`].
///
/// A single `float` (or `int`, which Python promotes) is a single-objective
/// result; a `list`/`tuple` of floats is the multi-objective vector. Anything
/// else is rejected with a message rather than guessed at — values crossing the
/// boundary must not be silently coerced.
///
/// # Errors
///
/// Returns the human-readable reason string when the value is neither a float
/// nor a sequence of floats; the caller turns it into a failed trial.
pub(crate) fn outcome_from_py(value: &Bound<'_, PyAny>) -> Result<Outcome, String> {
    if let Ok(single) = value.extract::<f64>() {
        return Ok(Outcome::from(single));
    }
    if let Ok(values) = value.extract::<Vec<f64>>() {
        return Ok(Outcome::new(values));
    }
    Err(format!(
        "objective must return a float or a sequence of floats, got a {}",
        value
            .get_type()
            .name()
            .map_or_else(|_| "value".to_owned(), |name| name.to_string())
    ))
}

/// The lowercase label of a trial state, as `FrozenTrial.state` exposes it.
pub(crate) const fn state_label(state: TrialState) -> &'static str {
    match state {
        TrialState::Waiting => "waiting",
        TrialState::Running => "running",
        TrialState::Paused => "paused",
        TrialState::Complete => "complete",
        TrialState::Pruned => "pruned",
        TrialState::Failed => "failed",
    }
}

/// The canonical string label of a categorical choice.
///
/// `suggest_categorical` accepts native Python scalars (`str`/`int`/`float`/
/// `bool`) and stores each as its `str(x)`. The stored label only has to be
/// stable and distinct within a study — the *original* Python object is handed
/// back to the caller by index, so the label never has to round-trip.
/// Two choices that stringify identically
/// collide, and the core categorical constructor rejects the duplicate.
///
/// # Errors
///
/// Propagates any error from Python's `str()`.
pub(crate) fn choice_label(value: &Bound<'_, PyAny>) -> PyResult<String> {
    value.str()?.extract::<String>()
}
