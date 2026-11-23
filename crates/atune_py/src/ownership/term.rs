//! Parse and validate terminal actions for Python `tell()`.

use atune_facade::objective::Outcome;
use pyo3::prelude::{Bound, PyAnyMethods, PyResult};
use pyo3::types::PyAny;

use crate::convert;
use crate::errors::AtuneError;

/// The terminal action parsed before a parked owner is touched.
#[derive(Debug)]
pub(crate) enum Term {
    /// Complete with objective values.
    Complete(Outcome),
    /// Record a prune.
    Pruned,
    /// Record a failure with a message.
    Failed(String),
}

/// Parses and validates the public `tell` terminal arguments.
pub(crate) fn parse_term(
    values: Option<&Bound<'_, PyAny>>,
    state: Option<&str>,
    expected_objectives: usize,
) -> PyResult<Term> {
    match state {
        // An explicit `"complete"` is the default completion, with the same
        // value validation.
        None | Some("complete") => parse_complete(values, expected_objectives),
        Some("pruned") => Ok(Term::Pruned),
        Some("failed") => parse_failed(values),
        Some(other) => Err(AtuneError::new_err(format!(
            "unknown tell state {other:?}: expected \"complete\", \"pruned\" or \"failed\""
        ))),
    }
}

fn parse_complete(values: Option<&Bound<'_, PyAny>>, expected_objectives: usize) -> PyResult<Term> {
    let values = values.ok_or_else(|| {
        AtuneError::new_err("tell() needs a value unless a terminal state= is given")
    })?;
    let outcome = convert::outcome_from_py(values).map_err(AtuneError::new_err)?;
    if outcome.len() != expected_objectives {
        return Err(AtuneError::new_err(format!(
            "terminal complete: study declares {expected_objectives} objective(s), got {}",
            outcome.len()
        )));
    }
    Ok(Term::Complete(outcome))
}

fn parse_failed(values: Option<&Bound<'_, PyAny>>) -> PyResult<Term> {
    let message = match values {
        Some(value) => value.str()?.extract::<String>()?,
        None => "trial failed".to_owned(),
    };
    Ok(Term::Failed(message))
}
