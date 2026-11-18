//! The DSL renderer: [`Display`](core::fmt::Display) for a [`Distribution`]
//! and [`render_growing`] for a distribution with its growth policy.

#[cfg(doc)]
use super::{parse, parse_growing};
use crate::space::{Distribution, Open, Sides};
use core::fmt::{self, Display, Formatter, Write as _};

// ------------------------------------------------------------------- display

/// Renders a distribution and its optional growth policy in the string DSL.
///
/// The counterpart of [`parse_growing`], and what makes its round trip
/// expressible at all: `Open` is deliberately not part of [`Distribution`], so
/// [`Display`](core::fmt::Display) alone cannot carry a policy.
///
/// `render_growing(d, None)` renders identically to `d.to_string()`. With
/// `Some(open)`, the base form renders exactly as [`Display`](core::fmt::Display)
/// would, followed by `open`/`open=up`/`open=down` (from [`Open::sides`]) and
/// then `limit=<n>..`/`limit=..=<n>` for whichever side of [`Open::limit_low`]/
/// [`Open::limit_high`] is set -- the same order [`parse_growing`] accepts and
/// the module documentation's grammar table shows. `factor` and
/// `max_expansions` never reach text (see the module documentation): they keep
/// their defaults, reachable only from the [`Open`] builder in Rust.
///
/// ```
/// use atune_core::space::{dsl, Distribution, Open};
///
/// let dist = Distribution::try_new_with_log_float(1e-5, 1e-2)?;
/// let open = Open::new(dist.clone()).up().limit(..=1.0);
/// assert_eq!(
///     dsl::render_growing(&dist, Some(&open)),
///     "loguniform(0.00001, 0.01, open=up, limit=..=1)"
/// );
/// assert_eq!(dsl::render_growing(&dist, None), dist.to_string());
/// # Ok::<(), atune_core::Error>(())
/// ```
#[must_use]
pub fn render_growing(dist: &Distribution, open: Option<&Open>) -> String {
    let base = dist.to_string();
    let Some(open) = open else {
        return base;
    };
    let mut suffix = String::new();
    suffix.push_str(match open.sides() {
        Sides::Both => ", open",
        Sides::Up => ", open=up",
        Sides::Down => ", open=down",
    });
    if let Some(low) = open.limit_low() {
        suffix.push_str(", limit=");
        let _ = write_arg_float(&mut suffix, low);
        suffix.push_str("..");
    }
    if let Some(high) = open.limit_high() {
        suffix.push_str(", limit=..=");
        let _ = write_arg_float(&mut suffix, high);
    }
    match base.strip_suffix(')') {
        Some(prefix) => format!("{prefix}{suffix})"),
        None => format!("{base}{suffix}"),
    }
}

impl Display for Distribution {
    /// Renders a human-readable representation in the string DSL.
    ///
    /// For distributions produced by [`parse`], the output re-parses to an
    /// equal distribution (see the [module documentation](super)). This is not
    /// lossless serialization for arbitrary hand-built distributions: choice
    /// syntax cannot represent empty labels, commas, or leading or trailing
    /// whitespace, and omits typed choice payloads. Quotes and backslashes are
    /// ordinary label characters, not escape syntax. Use serialization that
    /// preserves payloads when those must be retained.
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            // A degenerate continuous float is a fixed value: render the bare
            // number, forced to float syntax so it does not re-read as an int.
            Self::Float {
                low,
                high,
                log: false,
                step: None,
            } if is_fixed_point(*low, *high) => write_fixed_float(f, *low),
            Self::Float {
                low,
                high,
                log: false,
                step: None,
            } => {
                f.write_str("uniform(")?;
                write_arg_float(f, *low)?;
                f.write_str(", ")?;
                write_arg_float(f, *high)?;
                f.write_char(')')
            }
            Self::Float {
                low,
                high,
                log: true,
                ..
            } => {
                // A stepped log float is invalid (a valid one never has a step);
                // the step is dropped in the best-effort rendering.
                f.write_str("loguniform(")?;
                write_arg_float(f, *low)?;
                f.write_str(", ")?;
                write_arg_float(f, *high)?;
                f.write_char(')')
            }
            Self::Float {
                low,
                high,
                log: false,
                step: Some(step),
            } => {
                f.write_str("uniform(")?;
                write_arg_float(f, *low)?;
                f.write_str(", ")?;
                write_arg_float(f, *high)?;
                f.write_str(", ")?;
                write_arg_float(f, *step)?;
                f.write_char(')')
            }
            // A fixed integer renders as the bare integer.
            Self::Int {
                low,
                high,
                log: false,
                step: 1,
            } if low == high => write!(f, "{low}"),
            Self::Int {
                low,
                high,
                log: false,
                step: 1,
            } => write!(f, "int({low}, {high})"),
            Self::Int {
                low,
                high,
                log: true,
                ..
            } => write!(f, "int({low}, {high}, log)"),
            Self::Int {
                low, high, step, ..
            } => write!(f, "int({low}, {high}, step={step})"),
            Self::Cat { choices } => {
                f.write_str("choice(")?;
                for (i, label) in choices.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    f.write_str(label)?;
                }
                f.write_char(')')
            }
            Self::Bool => f.write_str("bool"),
        }
    }
}

/// `true` if a numeric range has collapsed to a single point (a fixed value).
///
/// Exact bound equality is the intended test: a range is fixed only when its
/// bounds are the very same value. A tolerance would misclassify a genuine
/// narrow range as fixed and silently drop its width.
#[expect(
    clippy::float_cmp,
    reason = "a degenerate range is identified by exact bound equality, not by a tolerance"
)]
fn is_fixed_point(low: f64, high: f64) -> bool {
    low == high
}

/// `true` if the shortest-form string of a float has no float syntax — i.e. it
/// would be re-read as an integer literal (`"5"`, `"1000…0"`), not a float.
fn looks_like_integer(shortest: &str) -> bool {
    !shortest
        .bytes()
        .any(|b| matches!(b, b'.' | b'e' | b'E' | b'n' | b'N' | b'i'))
}

/// Writes a fixed float, always in float syntax so it re-parses as a float.
fn write_fixed_float(f: &mut Formatter<'_>, v: f64) -> fmt::Result {
    let shortest = format!("{v}");
    if looks_like_integer(&shortest) {
        write!(f, "{shortest}.0")
    } else {
        f.write_str(&shortest)
    }
}

/// Writes a float bound or step.
///
/// A small integer-valued float is left bare (`uniform(0, 1)` reads better than
/// `uniform(0.0, 1.0)`, and an integer literal is widened on re-parse). Only a
/// magnitude too large for `i64` — which would otherwise re-read as an
/// overflowing integer literal — is forced to float syntax.
///
/// Generic over `impl fmt::Write` (not just `fmt::Formatter`) so
/// [`render_growing`] can share it when building a keyword suffix in a
/// plain `String`.
fn write_arg_float(f: &mut impl fmt::Write, v: f64) -> fmt::Result {
    let shortest = format!("{v}");
    if looks_like_integer(&shortest) && shortest.parse::<i64>().is_err() {
        write!(f, "{shortest}.0")
    } else {
        f.write_str(&shortest)
    }
}
