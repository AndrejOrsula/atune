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
// Design provenance:
// the checkpoint contract — `docs/extending/objective-and-executor.md`.

use serde::Deserialize;

/// A JSON result object: `{"value": 0.37}` or `{"values": [0.37, 12.0]}`.
///
/// All fields are optional and unknown fields are ignored, so a child may add
/// its own annotations (`{"value": 0.37, "note": "converged"}`) without
/// breaking the protocol. A child that writes a checkpoint reports it as
/// `{"value": 0.37, "checkpoint": "runs/ppo/3", "step": 30000}` — a *reference*,
/// never bytes — which atune records so a later
/// fork or resume can hand it back.
#[derive(Debug, Deserialize)]
struct ResultJson {
    /// A single objective value.
    #[serde(default)]
    value: Option<f64>,
    /// Several objective values, for a multi-objective study.
    #[serde(default)]
    values: Option<Vec<f64>>,
    /// A checkpoint **reference** (a run-dir path, an artifact id) the child
    /// wrote, recorded verbatim and never interpreted.
    #[serde(default)]
    checkpoint: Option<String>,
    /// The resource step the checkpoint was written at; defaults to `0`.
    #[serde(default)]
    step: Option<u64>,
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
/// when a `values` array is empty, or when a line that opens a JSON object
/// (`{`) does not parse as one — that message carries the JSON error, because
/// the numeric reading it would otherwise fall back to cannot succeed and
/// would only hide what is wrong with the object.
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
    match serde_json::from_str::<ResultJson>(line) {
        Ok(parsed) => {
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
        // No number starts with `{`, so the fallback below could only report
        // "not a number" for what is plainly a broken result object.
        Err(error) if line.starts_with('{') => {
            return Err(format!(
                "the last line of stdout opens a JSON object but is not a valid result \
                 object ({error}): `{line}`"
            ));
        }
        Err(_) => {}
    }

    match line.parse::<f64>() {
        Ok(value) => Ok(vec![value]),
        Err(_) => Err(format!(
            "could not read a numeric objective from the last line of stdout: `{line}`"
        )),
    }
}

/// Reads a checkpoint **reference** from a child's captured stdout, if it
/// reported one.
///
/// A child that wrote a checkpoint reports it as a `checkpoint` field on the
/// same last-line JSON object the objective is read from, optionally with the
/// `step` it was written at (default `0`). Returns `(step, reference)` when
/// present, `None` otherwise — a bare-number result, or JSON without a
/// `checkpoint`, simply records nothing. The reference is kept verbatim; atune
/// never reads what it points at.
pub(crate) fn parse_checkpoint(stdout: &[u8]) -> Option<(u64, String)> {
    let text = String::from_utf8_lossy(stdout);
    let line = text.lines().map(str::trim).rev().find(|l| !l.is_empty())?;
    let parsed = serde_json::from_str::<ResultJson>(line).ok()?;
    let reference = parsed.checkpoint?;
    Some((parsed.step.unwrap_or(0), reference))
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_bare_number_on_the_last_line_is_the_objective() {
        assert_eq!(super::parse_objective(b"0.37\n").unwrap(), vec![0.37]);
        assert_eq!(super::parse_objective(b"-1e3").unwrap(), vec![-1000.0]);
    }

    #[test]
    fn only_the_last_non_empty_line_matters() {
        let stdout = b"epoch 1 loss 0.9\nepoch 2 loss 0.4\n0.4\n\n";
        assert_eq!(super::parse_objective(stdout).unwrap(), vec![0.4]);
    }

    #[test]
    fn a_json_object_carries_one_or_many_values() {
        assert_eq!(
            super::parse_objective(br#"{"value": 0.37}"#).unwrap(),
            vec![0.37]
        );
        assert_eq!(
            super::parse_objective(br#"{"values": [0.37, 12.0]}"#).unwrap(),
            vec![0.37, 12.0]
        );
        // Extra fields are ignored.
        assert_eq!(
            super::parse_objective(br#"{"value": 1.0, "note": "ok"}"#).unwrap(),
            vec![1.0]
        );
    }

    #[test]
    fn a_non_finite_objective_is_reported_verbatim() {
        assert!(super::parse_objective(b"NaN").unwrap()[0].is_nan());
        assert_eq!(super::parse_objective(b"inf").unwrap(), vec![f64::INFINITY]);
    }

    #[test]
    fn a_checkpoint_reference_is_read_when_present() {
        assert_eq!(
            super::parse_checkpoint(
                br#"{"value": 0.37, "checkpoint": "runs/ppo/3", "step": 30000}"#
            ),
            Some((30_000, "runs/ppo/3".to_owned()))
        );
        // No `step` defaults to 0.
        assert_eq!(
            super::parse_checkpoint(br#"{"value": 1.0, "checkpoint": "runs/a"}"#),
            Some((0, "runs/a".to_owned()))
        );
        // A bare number, or JSON without a checkpoint, records nothing.
        assert_eq!(super::parse_checkpoint(b"0.5"), None);
        assert_eq!(super::parse_checkpoint(br#"{"value": 0.5}"#), None);
        assert_eq!(super::parse_checkpoint(b""), None);
    }

    /// a line that opens a JSON object reports the JSON error, not the
    /// numeric fallback's "not a number"; a bare number still parses.
    #[test]
    fn a_malformed_json_object_reports_the_json_error() {
        for (line, detail) in [
            (&br#"{"value": 0.5"#[..], "EOF while parsing"),
            (&br#"{"value": "fast"}"#[..], "invalid type: string"),
            (&br#"{"values": [1.0, 2.0,]}"#[..], "trailing comma"),
        ] {
            let error =
                super::parse_objective(line).expect_err("a malformed object must be rejected");
            assert!(
                error.contains("opens a JSON object") && error.contains(detail),
                "{error}"
            );
            assert!(
                !error.contains("numeric objective"),
                "the numeric fallback must not mask the JSON error: {error}"
            );
        }
        assert_eq!(super::parse_objective(b"0.5\n").unwrap(), vec![0.5]);
        assert_eq!(super::parse_objective(b"  -2  ").unwrap(), vec![-2.0]);
    }

    #[test]
    fn garbage_is_a_clean_error_not_a_panic() {
        super::parse_objective(b"").expect_err("empty objective must be rejected");
        super::parse_objective(b"   \n  \n").expect_err("whitespace objective must be rejected");
        super::parse_objective(b"not a number")
            .expect_err("non-numeric objective must be rejected");
        super::parse_objective(br#"{"unexpected": true}"#)
            .expect_err("unknown object must be rejected");
        super::parse_objective(br#"{"values": []}"#).expect_err("empty values must be rejected");
        // A bare JSON array is not a `value`/`values` object.
        super::parse_objective(b"[1, 2]").expect_err("bare array must be rejected");
    }
}
