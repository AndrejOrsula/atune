//! Reading a trial's objective back out of a child's output.
//!
//! The [result protocol](super#the-result-protocol) is deliberately small so
//! that *any* program in *any* language can speak it with a single `print`:
//!
//! 1. the child writes its objective on the **last non-empty line of stdout**;
//! 2. that line is either a bare number (`0.37`, `-1e3`, `NaN`) or a JSON
//!    object carrying `value` (one objective) or `values` (several).
//!
//! Parsing is **total**: any bytes at all resolve to either a vector of
//! objective values or a descriptive error string. Garbage on an otherwise
//! successful exit is a clean failure, never a panic.

use serde::Deserialize;

/// A JSON result object: `{"value": 0.37}` or `{"values": [0.37, 12.0]}`.
///
/// Both fields are optional and unknown fields are ignored, so a child may add
/// its own annotations (`{"value": 0.37, "note": "converged"}`) without
/// breaking the protocol.
#[derive(Debug, Deserialize)]
struct ResultJson {
    /// A single objective value.
    #[serde(default)]
    value: Option<f64>,
    /// Several objective values, for a multi-objective study.
    #[serde(default)]
    values: Option<Vec<f64>>,
}

/// Parses the objective values from a child's captured stdout.
///
/// Reads the last non-empty line and interprets it as JSON (`value`/`values`)
/// or, failing that, as a single number. The values are returned verbatim,
/// including a non-finite one — a `NaN` objective is a real observation about a
/// diverging run, and the study loop and samplers already treat it safely.
///
/// # Errors
///
/// Returns a human-readable message (not an [`Error`](crate::error::Error), so
/// the caller can wrap it with the exit context it alone has) when stdout is
/// empty, when the last line is neither a number nor a `value`/`values` object,
/// or when a `values` array is empty.
pub(crate) fn parse_objective(stdout: &[u8]) -> Result<Vec<f64>, String> {
    let text = String::from_utf8_lossy(stdout);
    let Some(line) = text.lines().map(str::trim).rev().find(|l| !l.is_empty()) else {
        return Err(
            "the child exited successfully but printed nothing; a numeric objective was \
             expected on the last line of stdout"
                .to_owned(),
        );
    };

    // A JSON object wins if it parses and carries the expected field, so that a
    // child which prints structured output is never misread as a bare number.
    if let Ok(parsed) = serde_json::from_str::<ResultJson>(line) {
        if let Some(values) = parsed.values {
            if values.is_empty() {
                return Err(format!("the `values` array was empty in `{line}`"));
            }
            return Ok(values);
        }
        if let Some(value) = parsed.value {
            return Ok(vec![value]);
        }
        return Err(format!(
            "the JSON object on the last line of stdout has neither a `value` nor a \
             `values` field: `{line}`"
        ));
    }

    match line.parse::<f64>() {
        Ok(value) => Ok(vec![value]),
        Err(_) => Err(format!(
            "could not read a numeric objective from the last line of stdout: `{line}`"
        )),
    }
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod tests {
    use super::parse_objective;

    #[test]
    fn a_bare_number_on_the_last_line_is_the_objective() {
        assert_eq!(parse_objective(b"0.37\n").unwrap(), vec![0.37]);
        assert_eq!(parse_objective(b"-1e3").unwrap(), vec![-1000.0]);
    }

    #[test]
    fn only_the_last_non_empty_line_matters() {
        let stdout = b"epoch 1 loss 0.9\nepoch 2 loss 0.4\n0.4\n\n";
        assert_eq!(parse_objective(stdout).unwrap(), vec![0.4]);
    }

    #[test]
    fn a_json_object_carries_one_or_many_values() {
        assert_eq!(parse_objective(br#"{"value": 0.37}"#).unwrap(), vec![0.37]);
        assert_eq!(
            parse_objective(br#"{"values": [0.37, 12.0]}"#).unwrap(),
            vec![0.37, 12.0]
        );
        // Extra fields are ignored.
        assert_eq!(
            parse_objective(br#"{"value": 1.0, "note": "ok"}"#).unwrap(),
            vec![1.0]
        );
    }

    #[test]
    fn a_non_finite_objective_is_reported_verbatim() {
        assert!(parse_objective(b"NaN").unwrap()[0].is_nan());
        assert_eq!(parse_objective(b"inf").unwrap(), vec![f64::INFINITY]);
    }

    #[test]
    fn garbage_is_a_clean_error_not_a_panic() {
        assert!(parse_objective(b"").is_err());
        assert!(parse_objective(b"   \n  \n").is_err());
        assert!(parse_objective(b"not a number").is_err());
        assert!(parse_objective(br#"{"unexpected": true}"#).is_err());
        assert!(parse_objective(br#"{"values": []}"#).is_err());
        // A bare JSON array is not a `value`/`values` object.
        assert!(parse_objective(b"[1, 2]").is_err());
    }
}
