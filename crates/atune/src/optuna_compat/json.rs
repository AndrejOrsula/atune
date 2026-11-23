//! A tiny insertion-ordered JSON writer with Python-faithful non-finite floats.
//!
//! The Optuna journal is written by Python's `json.dumps(log,
//! separators=(",", ":"))`, one object per line. Two properties of that output
//! are load-bearing for interop and neither is offered by `serde_json::Value`:
//!
//! - **Insertion order is preserved.** An op is a hand-written object; keeping
//!   the keys in a deterministic, readable order makes the exported file
//!   diff-stable and easy to eyeball. (`serde_json::Map` without the
//!   `preserve_order` feature sorts keys; order does not affect Optuna's reader,
//!   which is dict-keyed, but a stable order is worth having.)
//! - **Non-finite floats render as the *bare* tokens `NaN` / `Infinity` /
//!   `-Infinity`.** That is exactly what Python's `json` module emits and what
//!   Optuna's `json.loads` reader accepts. `serde_json` cannot represent a
//!   non-finite float in a `Number` at all (it maps them to `null`), so a
//!   diverged replicate value would be silently lost. This writer keeps them.
//!
//! Finite floats are rendered through [`serde_json::Number`], whose `ryu`-based
//! `Display` is the shortest decimal that round-trips *and* is always
//! float-shaped (`3.0`, never the integer `3`, so a `FloatDistribution` value
//! reloads as a Python `float`).

use core::fmt::{self, Write as _};

/// A JSON value in an exported Optuna op line.
///
/// Purpose-built for this module: insertion-ordered objects and faithful
/// non-finite floats (see the module documentation).
pub(crate) enum Json {
    /// JSON `null`.
    Null,
    /// A JSON boolean.
    Bool(bool),
    /// A JSON integer (rendered without a decimal point).
    Int(i64),
    /// A non-negative JSON integer that does not fit in [`i64`].
    UInt(u64),
    /// A JSON float. Non-finite values render as `NaN` / `Infinity` /
    /// `-Infinity`, matching Python's `json` module.
    Float(f64),
    /// A JSON string (escaped on render).
    Str(String),
    /// A JSON array.
    Array(Vec<Self>),
    /// A JSON object, rendered in the given field order.
    Object(Vec<(String, Self)>),
}

impl Json {
    /// Renders compactly (`separators=(",", ":")`), appending to `out`.
    pub(crate) fn render(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(value) => render_bool(out, *value),
            Self::Int(value) => render_integer(out, *value),
            Self::UInt(value) => render_integer(out, *value),
            Self::Float(value) => render_f64(out, *value),
            Self::Str(value) => escape(out, value),
            Self::Array(items) => render_array(out, items),
            Self::Object(fields) => render_object(out, fields),
        }
    }

    /// Renders to a fresh `String`.
    pub(crate) fn to_line(&self) -> String {
        let mut out = String::new();
        self.render(&mut out);
        out
    }
}

fn render_bool(out: &mut String, value: bool) {
    out.push_str(if value { "true" } else { "false" });
}

fn render_integer<T: fmt::Display>(out: &mut String, value: T) {
    // Writing an integer into a `String` is infallible.
    let _ = write!(out, "{value}");
}

fn render_array(out: &mut String, items: &[Json]) {
    out.push('[');
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        item.render(out);
    }
    out.push(']');
}

fn render_object(out: &mut String, fields: &[(String, Json)]) {
    out.push('{');
    for (index, (key, value)) in fields.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        escape(out, key);
        out.push(':');
        value.render(out);
    }
    out.push('}');
}

/// Renders one `f64`: a finite value through `serde_json`'s shortest
/// round-tripping form, a non-finite value as the bare Python-JSON token.
fn render_f64(out: &mut String, value: f64) {
    match serde_json::Number::from_f64(value) {
        Some(number) => {
            // `Number`'s `Display` never fails when written into a `String`.
            let _ = write!(out, "{number}");
        }
        None => out.push_str(if value.is_nan() {
            "NaN"
        } else if value < 0.0 {
            "-Infinity"
        } else {
            "Infinity"
        }),
    }
}

/// Writes `value` as a quoted, escaped JSON string.
///
/// Escapes the JSON-mandatory characters (`"`, `\`, control characters) using
/// the short escapes where they exist and `\u00XX` otherwise. Non-ASCII
/// characters are emitted verbatim as UTF-8 (valid JSON; Optuna reads UTF-8).
fn escape(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        escape_char(out, ch);
    }
    out.push('"');
}

fn escape_char(out: &mut String, ch: char) {
    if let Some(short) = short_escape(ch) {
        out.push_str(short);
    } else if (ch as u32) < 0x20 {
        // Control character with no short escape: `\u00XX`.
        let _ = write!(out, "\\u{:04x}", ch as u32);
    } else {
        out.push(ch);
    }
}

fn short_escape(ch: char) -> Option<&'static str> {
    match ch {
        '"' => Some("\\\""),
        '\\' => Some("\\\\"),
        '\n' => Some("\\n"),
        '\r' => Some("\\r"),
        '\t' => Some("\\t"),
        '\u{08}' => Some("\\b"),
        '\u{0c}' => Some("\\f"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::Json;

    #[test]
    fn renders_scalars() {
        assert_eq!(Json::Null.to_line(), "null");
        assert_eq!(Json::Bool(true).to_line(), "true");
        assert_eq!(Json::UInt(u64::MAX).to_line(), u64::MAX.to_string());
        assert_eq!(Json::Int(-7).to_line(), "-7");
        assert_eq!(Json::Float(3.0).to_line(), "3.0");
        assert_eq!(Json::Str("a\"b\n".into()).to_line(), "\"a\\\"b\\n\"");
    }

    #[test]
    fn renders_all_short_string_escapes() {
        assert_eq!(
            Json::Str("\"\\\n\r\t\u{08}\u{0c}".into()).to_line(),
            "\"\\\"\\\\\\n\\r\\t\\b\\f\""
        );
    }

    #[test]
    fn non_finite_floats_use_python_tokens() {
        assert_eq!(Json::Float(f64::NAN).to_line(), "NaN");
        assert_eq!(Json::Float(f64::INFINITY).to_line(), "Infinity");
        assert_eq!(Json::Float(f64::NEG_INFINITY).to_line(), "-Infinity");
    }

    #[test]
    fn renders_nested_in_key_order() {
        let value = Json::Object(vec![
            ("b".into(), Json::Int(1)),
            ("a".into(), Json::Array(vec![Json::Bool(false), Json::Null])),
        ]);
        assert_eq!(value.to_line(), r#"{"b":1,"a":[false,null]}"#);
    }

    #[test]
    fn finite_floats_round_trip_bit_for_bit() {
        for value in [0.1_f64, 1e-5, 1e20, -0.0, 0.3, f64::MIN_POSITIVE] {
            let line = Json::Float(value).to_line();
            let back: f64 = serde_json::from_str(&line).unwrap();
            assert_eq!(back.to_bits(), value.to_bits(), "{value} -> {line}");
        }
    }
}
