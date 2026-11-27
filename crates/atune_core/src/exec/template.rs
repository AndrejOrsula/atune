//! The command template: a program and its arguments, with `{token}` holes.
//!
//! Substitution is **argv-level and shell-free**: each argument is a template
//! string in which `{name}` is replaced by the
//! rendered value of the parameter called `name`, and the result becomes one
//! element of the child's `argv`. A `{token}` therefore occupies exactly one
//! argument position (`{lr}`) or is spliced into one argument string
//! (`--lr={lr}`); it can never introduce a new word, an argument boundary, or a
//! shell metacharacter, because the argument vector is handed to
//! [`std::process::Command`] directly and no shell is ever invoked. See the
//! [module documentation](super) for the full trust model.
//!
//! # Escaping
//!
//! A literal brace is written doubled: `{{` renders `{` and `}}` renders `}`.
//! Parsing returns an error for an unbalanced or unterminated brace instead of
//! silently truncating the argument.
// Design provenance:
// the execution model — `docs/extending/objective-and-executor.md`.

use crate::error::{Error, Result};
use crate::space::{Distribution, ParamValue};
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::iter::Peekable;
use std::mem;

/// One piece of a parsed argument template.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Segment {
    /// Text copied verbatim into the rendered argument.
    Literal(String),
    /// A `{name}` hole, filled by the value of the parameter `name`.
    Placeholder(String),
}

/// One argument of a [`CommandTemplate`], parsed into literal and hole segments.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ArgTemplate {
    /// The ordered segments that render this argument.
    segments: Vec<Segment>,
    /// The original text, kept for diagnostics.
    raw: String,
}

impl ArgTemplate {
    /// Parses one argument string into segments.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for an unterminated `{`, an empty `{}`, or an
    /// unbalanced `}`.
    fn parse(raw: &str) -> Result<Self> {
        let mut segments = Vec::new();
        let mut literal = String::new();
        let mut chars = raw.chars().peekable();
        while let Some(ch) = chars.next() {
            match ch {
                '{' => parse_open_brace(&mut chars, raw, &mut literal, &mut segments)?,
                '}' => parse_close_brace(&mut chars, raw, &mut literal)?,
                other => literal.push(other),
            }
        }
        if !literal.is_empty() {
            segments.push(Segment::Literal(literal));
        }
        Ok(Self {
            segments,
            raw: raw.to_owned(),
        })
    }

    /// Renders the argument, substituting each placeholder from `values`.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownParam`] if a placeholder names a parameter that `values`
    /// does not provide.
    fn render(&self, values: &BTreeMap<String, String>) -> Result<OsString> {
        let mut rendered = String::new();
        for segment in &self.segments {
            match segment {
                Segment::Literal(text) => rendered.push_str(text),
                Segment::Placeholder(name) => {
                    let value = values
                        .get(name)
                        .ok_or_else(|| Error::UnknownParam(name.clone()))?;
                    rendered.push_str(value);
                }
            }
        }
        Ok(OsString::from(rendered))
    }

    /// The placeholder names this argument references, in order.
    fn placeholders(&self) -> impl Iterator<Item = &str> {
        self.segments.iter().filter_map(|segment| match segment {
            Segment::Placeholder(name) => Some(name.as_str()),
            Segment::Literal(_) => None,
        })
    }
}

fn parse_open_brace(
    chars: &mut Peekable<impl Iterator<Item = char>>,
    raw: &str,
    literal: &mut String,
    segments: &mut Vec<Segment>,
) -> Result<()> {
    if chars.peek() == Some(&'{') {
        chars.next();
        literal.push('{');
        return Ok(());
    }
    if !literal.is_empty() {
        segments.push(Segment::Literal(mem::take(literal)));
    }
    segments.push(Segment::Placeholder(parse_placeholder(chars, raw)?));
    Ok(())
}

fn parse_close_brace(
    chars: &mut Peekable<impl Iterator<Item = char>>,
    raw: &str,
    literal: &mut String,
) -> Result<()> {
    if chars.peek() == Some(&'}') {
        chars.next();
        literal.push('}');
        return Ok(());
    }
    Err(Error::InvalidSpace(format!(
        "unbalanced `}}` in argument `{raw}` (write `}}}}` for a literal `}}`)"
    )))
}

fn parse_placeholder(chars: &mut impl Iterator<Item = char>, raw: &str) -> Result<String> {
    let mut name = String::new();
    let mut closed = false;
    for inner in chars {
        if inner == '}' {
            closed = true;
            break;
        }
        name.push(inner);
    }
    if !closed {
        return Err(Error::InvalidSpace(format!(
            "unterminated `{{` in argument `{raw}`: expected a closing `}}`"
        )));
    }
    let name = name.trim();
    if name.is_empty() {
        return Err(Error::InvalidSpace(format!(
            "empty placeholder `{{}}` in argument `{raw}`"
        )));
    }
    Ok(name.to_owned())
}

/// A program plus its argument templates: the recipe for one child process.
///
/// The program is a literal path or name; each argument may embed `{name}`
/// holes that a trial's sampled parameters fill (see the [executor
/// documentation](super) for the substitution rules and the trust model).
///
/// ```
/// use atune_core::exec::CommandTemplate;
///
/// // `./train.sh --lr={lr} --opt {opt}` — three argv elements, two of which
/// // carry a hole. Nothing is a shell string.
/// let template = CommandTemplate::try_new("./train.sh", ["--lr={lr}", "--opt", "{opt}"])?;
/// assert_eq!(template.placeholder_names(), ["lr", "opt"]);
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandTemplate {
    /// The program to spawn; never itself templated.
    program: OsString,
    /// The argument templates, in order.
    args: Vec<ArgTemplate>,
}

impl CommandTemplate {
    /// Builds a command template from a program and its argument templates.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if any argument has an unterminated, empty, or
    /// unbalanced brace.
    pub fn try_new<P, I, S>(program: P, args: I) -> Result<Self>
    where
        P: Into<OsString>,
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let args: Vec<_> = args
            .into_iter()
            .map(|arg| ArgTemplate::parse(arg.as_ref()))
            .collect::<Result<_>>()?;
        Ok(Self {
            program: program.into(),
            args,
        })
    }

    /// The program that will be spawned.
    #[must_use]
    pub fn program(&self) -> &OsStr {
        &self.program
    }

    /// Every placeholder name the arguments reference, in order, deduplicated.
    ///
    /// The executor uses this to check, once, that the template only names
    /// parameters the search space declares.
    #[must_use]
    pub fn placeholder_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for arg in &self.args {
            for name in arg.placeholders() {
                if !names.iter().any(|seen: &String| seen == name) {
                    names.push(name.to_owned());
                }
            }
        }
        names
    }

    /// Renders the full argument vector, substituting `values` into the holes.
    ///
    /// The program is **not** part of the returned vector; spawn it with
    /// [`program`](Self::program) and pass these as the arguments.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownParam`] if a placeholder names a parameter that `values`
    /// does not provide.
    pub(crate) fn substitute(&self, values: &BTreeMap<String, String>) -> Result<Vec<OsString>> {
        self.args.iter().map(|arg| arg.render(values)).collect()
    }
}

/// Renders one sampled value as the exact text a child receives.
///
/// The rendering is deterministic and total:
///
/// | Value | Text |
/// |---|---|
/// | [`ParamValue::F64`] | shortest round-tripping decimal (`0.001`, `1e-5` → `0.00001`) |
/// | [`ParamValue::I64`] | the integer (`64`, `-3`) |
/// | [`ParamValue::Bool`] | `true` / `false` |
/// | [`ParamValue::Cat`] | the **label**, looked up in the distribution — not the index |
///
/// A categorical is rendered as its human-readable label (`adam`), never its
/// storage index, because the child wants `--opt=adam`, not `--opt=0`.
///
/// # Errors
///
/// [`Error::OutOfRange`] if a [`ParamValue::Cat`] index has no label in `dist`,
/// or [`Error::Incompatible`] if a `Cat` value is paired with a non-categorical
/// distribution. Neither is reachable for a value freshly sampled from `dist`;
/// the checks exist so the function is total rather than panicking on a
/// hand-built mismatch.
pub(crate) fn render_value(name: &str, dist: &Distribution, value: ParamValue) -> Result<String> {
    match value {
        ParamValue::F64(v) => Ok(format_f64(v)),
        ParamValue::I64(v) => Ok(v.to_string()),
        ParamValue::Bool(v) => Ok(v.to_string()),
        ParamValue::Cat(index) => {
            match dist {
                Distribution::Cat { choices } => choices
                    .label(index)
                    .map(str::to_owned)
                    .ok_or_else(|| Error::OutOfRange {
                        param: name.to_owned(),
                        detail: format!("categorical index {index} has no label in {dist:?}"),
                    }),
                other => Err(Error::Incompatible {
                    param: name.to_owned(),
                    reason: format!("a categorical value was sampled for a {other:?} distribution"),
                }),
            }
        }
    }
}

/// The shortest decimal string that round-trips to `v`.
///
/// `atune` never produces a non-finite parameter value, so the default
/// `Display` (shortest round-trip) is always a finite, parseable number.
fn format_f64(v: f64) -> String {
    format!("{v}")
}

#[cfg(test)]
mod tests {
    use super::{ArgTemplate, CommandTemplate};
    use crate::space::{Distribution, ParamValue};
    use std::collections::BTreeMap;
    use std::ffi::OsString;

    fn values(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    #[test]
    fn a_hole_is_spliced_into_one_argument() {
        let template = CommandTemplate::try_new("prog", ["--lr={lr}", "{opt}", "--flag"]).unwrap();
        let argv = template
            .substitute(&values(&[("lr", "0.01"), ("opt", "adam")]))
            .unwrap();
        assert_eq!(
            argv,
            vec![
                OsString::from("--lr=0.01"),
                OsString::from("adam"),
                OsString::from("--flag"),
            ]
        );
    }

    #[test]
    fn a_value_with_shell_metacharacters_stays_one_argument() {
        // The whole point of argv-level substitution: this is one literal
        // argument, not a command, a pipe, or three words.
        let template = CommandTemplate::try_new("prog", ["--name={n}"]).unwrap();
        let argv = template
            .substitute(&values(&[("n", "; rm -rf / | cat $HOME")]))
            .unwrap();
        assert_eq!(argv, vec![OsString::from("--name=; rm -rf / | cat $HOME")]);
    }

    #[test]
    fn braces_are_escaped_by_doubling() {
        let template = CommandTemplate::try_new("prog", ["{{literal}}={v}"]).unwrap();
        let argv = template.substitute(&values(&[("v", "7")])).unwrap();
        assert_eq!(argv, vec![OsString::from("{literal}=7")]);
    }

    #[test]
    fn malformed_braces_are_clean_errors() {
        let _ = CommandTemplate::try_new("p", ["{unterminated"])
            .expect_err("unterminated brace must fail");
        let _ = CommandTemplate::try_new("p", ["{}"]).expect_err("empty placeholder must fail");
        let _ =
            CommandTemplate::try_new("p", ["dangling}"]).expect_err("unmatched brace must fail");
        // A doubled brace is fine, a single one is not.
        CommandTemplate::try_new("p", ["ok}}"]).expect("escaped brace must be accepted");
    }

    #[test]
    fn placeholder_names_are_ordered_and_deduplicated() {
        let template = CommandTemplate::try_new("p", ["{a}", "--x={b}", "{a}-{c}"]).unwrap();
        assert_eq!(template.placeholder_names(), ["a", "b", "c"]);
    }

    #[test]
    fn whitespace_inside_a_hole_is_trimmed() {
        let arg = ArgTemplate::parse("--lr={ lr }").unwrap();
        assert_eq!(arg.placeholders().collect::<Vec<_>>(), ["lr"]);
    }

    #[test]
    fn a_missing_value_is_an_unknown_param_error() {
        let template = CommandTemplate::try_new("p", ["{absent}"]).unwrap();
        let _ = template
            .substitute(&values(&[("present", "1")]))
            .expect_err("missing placeholder value must fail");
    }

    #[test]
    fn values_render_to_the_text_a_child_expects() {
        assert_eq!(
            super::render_value(
                "x",
                &Distribution::try_new_with_float(0.0, 1.0).unwrap(),
                ParamValue::F64(0.001)
            )
            .unwrap(),
            "0.001"
        );
        assert_eq!(
            super::render_value(
                "x",
                &Distribution::try_new_with_int(0, 100).unwrap(),
                ParamValue::I64(64)
            )
            .unwrap(),
            "64"
        );
        assert_eq!(
            super::render_value(
                "x",
                &Distribution::new_with_boolean(),
                ParamValue::Bool(true)
            )
            .unwrap(),
            "true"
        );
        // A categorical renders its label, not its index.
        let opt = Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap();
        assert_eq!(
            super::render_value("opt", &opt, ParamValue::Cat(1)).unwrap(),
            "sgd"
        );
        // An index with no label is an error, not a panic.
        let _ = super::render_value("opt", &opt, ParamValue::Cat(9))
            .expect_err("unknown category index must fail");
    }
}
