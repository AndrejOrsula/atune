//! The `atune-parity/1` block: its grammar, its parser, and the comparison.
//!
//! The format is defined by this module's parser and printed by each example
//! itself, in each language, as the last thing it writes:
//!
//! ```text
//! atune-parity/1
//! study: rastrigin
//! seed: 42
//! trials: 256
//! sampler: Random
//! best.number: 151
//! best.value: 1.8650553405295156
//! best.param.x: 1.0340826850426426
//! best.param.y: -0.05372798507453446
//! ```
//!
//! **Why the comparison is over parsed bits and not over text.** Rust's `{}`/`{:e}`
//! and Python's `repr`/`f"{v:e}"` spell the *same* `f64` differently (`e0` against
//! `e+00`, `1` against `1.0`), so a text diff would fail on formatting while a bit
//! comparison asserts exactly the claim being made: the two languages computed the
//! same number. Both arms print floats shortest-round-trip (`{:?}` and `repr`), so
//! the text recovers the exact bits on parse.
//!
//! **Which fields are floats is decided by the key, not by whether the text
//! happens to parse.** `trials: 256` parses as an `f64` perfectly well, and two
//! `best.number`s above 2^53 that differ by one would compare *equal* as floats —
//! a false pass. Only `best.value`, `best.value.<metric>` and `best.param.<name>`
//! are float-valued, and even those fall back to a byte comparison when
//! either side is not a number, because a categorical parameter's value is a
//! label.

use crate::error::{Error, ParityMismatch, Result};

/// The header every block opens with, version included.
pub const HEADER: &str = "atune-parity/1";

/// The header family, used to find unsupported versions and report them clearly.
const HEADER_PREFIX: &str = "atune-parity/";

/// The prefix of the parameter lines, which are sorted and come last.
const PARAM_PREFIX: &str = "best.param.";

/// The single-objective value key.
const VALUE_KEY: &str = "best.value";

/// The multi-objective value prefix, `best.value.<metric-name>`.
const VALUE_PREFIX: &str = "best.value.";

/// The keys every block must carry, whatever the example does.
///
/// A truncated block is a broken printer, and a comparison that merely finds
/// "the same keys" on both sides would pass two identically truncated blocks.
const REQUIRED_KEYS: &[&str] = &["study", "seed", "trials", "sampler", "best.number"];

/// One parsed parity block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// Line 1, verbatim, version included.
    header: String,
    /// The `key: value` lines after the header, in printed order.
    fields: Vec<(String, String)>,
}

/// How two blocks are compared.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Compare {
    /// Every field bit-equal. The default, and the only mode a golden uses.
    ParityBlock,
    /// Trial number and every parameter bit-equal; the objective value(s)
    /// compared to a relative tolerance instead.
    ///
    /// For an objective that genuinely cannot be spelled identically in both
    /// languages — one whose Python arm reduces with numpy, say. The parameters
    /// are the part of the claim that belongs to atune; the value belongs to the
    /// objective.
    ParamsOnly {
        /// The relative tolerance the value(s) must agree to.
        tolerance: f64,
    },
}

/// One side of a comparison: what it is, and what it printed.
#[derive(Debug, Clone)]
pub struct Side {
    /// How the failure message names it, e.g. `the Rust arm`.
    pub label: String,
    /// Its block.
    pub block: Block,
}

impl Block {
    /// Parses the block out of everything `source` printed.
    ///
    /// The block is the *last* thing an example prints, so the scan starts at the
    /// last header line and everything above it is ignored — an example is free to
    /// print a reader-friendly summary first.
    ///
    /// # Errors
    ///
    /// [`Error::Arm`] naming `origin` when there is no block, when a line is not
    /// `key: value` with exactly one space after the colon, when a key repeats,
    /// when its header uses an unsupported version, when a required key is absent,
    /// or when the `best.param.*` lines are not last and ascending. Every one of
    /// those is a printer that does not meet the format, and a lenient parser here
    /// would turn a broken printer into a green gate.
    pub fn parse(source: &str, origin: &str) -> Result<Self> {
        let lines: Vec<&str> = source.lines().collect();
        let start = lines
            .iter()
            .rposition(|line| line.starts_with(HEADER_PREFIX))
            .ok_or_else(|| {
                Error::arm(
                    origin.to_owned(),
                    format!(
                        "printed no `{HEADER}` block\nhint: a parity example ends by printing the \
                         block, and the header line must start at column 1\nhint: what it printed \
                         ended with: {}",
                        tail(source)
                    ),
                )
            })?;

        if lines[start] != HEADER {
            return Err(Error::arm(
                origin.to_owned(),
                format!(
                    "unsupported parity block header `{}`; expected `{HEADER}`",
                    lines[start]
                ),
            ));
        }

        let mut fields: Vec<(String, String)> = Vec::new();
        for (offset, line) in lines[start + 1..].iter().enumerate() {
            let number = start + offset + 2;
            let (key, value) = split_field(line, origin, number)?;
            if fields.iter().any(|(seen, _)| seen == key) {
                return Err(Error::arm(
                    origin.to_owned(),
                    format!("line {number}: `{key}` appears twice in the block"),
                ));
            }
            fields.push((key.to_owned(), value.to_owned()));
        }

        let block = Self {
            header: lines[start].to_owned(),
            fields,
        };
        block.check_shape(origin)?;
        Ok(block)
    }

    /// The block's canonical text: the header, the fields, one trailing newline.
    ///
    /// A round trip through [`parse`](Self::parse) is the identity on a valid
    /// block, which is what lets a golden be written from a parsed block and
    /// re-read without normalisation.
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = String::with_capacity(64 + self.fields.len() * 32);
        out.push_str(&self.header);
        out.push('\n');
        for (key, value) in &self.fields {
            out.push_str(key);
            out.push_str(": ");
            out.push_str(value);
            out.push('\n');
        }
        out
    }

    /// How many fields the block carries, for the progress line.
    #[must_use]
    pub fn field_count(&self) -> usize {
        self.fields.len()
    }

    /// Enforces the parts of the format that are properties of the whole block.
    fn check_shape(&self, origin: &str) -> Result<()> {
        self.check_required_keys(origin)?;
        self.check_value_line(origin)?;
        self.check_parameter_lines(origin)
    }

    fn check_required_keys(&self, origin: &str) -> Result<()> {
        for required in REQUIRED_KEYS {
            if !self.fields.iter().any(|(key, _)| key == required) {
                return Err(Error::arm(
                    origin.to_owned(),
                    format!("its parity block has no `{required}` line"),
                ));
            }
        }
        Ok(())
    }

    fn check_value_line(&self, origin: &str) -> Result<()> {
        if !self
            .fields
            .iter()
            .any(|(key, _)| key == VALUE_KEY || key.starts_with(VALUE_PREFIX))
        {
            return Err(Error::arm(
                origin.to_owned(),
                format!(
                    "its parity block has no `{VALUE_KEY}` line (a multi-objective example prints \
                     `{VALUE_PREFIX}<metric>` instead)"
                ),
            ));
        }
        Ok(())
    }

    fn check_parameter_lines(&self, origin: &str) -> Result<()> {
        let mut previous: Option<&str> = None;
        let mut params = 0_usize;
        for (key, _) in &self.fields {
            if let Some(name) = key.strip_prefix(PARAM_PREFIX) {
                params += 1;
                if let Some(previous) = previous
                    && name <= previous
                {
                    return Err(Error::arm(
                        origin.to_owned(),
                        format!(
                            "its parity block lists `{PARAM_PREFIX}{name}` after \
                             `{PARAM_PREFIX}{previous}`\nhint: the printer sorts the parameter \
                             lines by name; it does not rely on the iteration order of the map \
                             that holds them"
                        ),
                    ));
                }
                previous = Some(name);
            } else if previous.is_some() {
                return Err(Error::arm(
                    origin.to_owned(),
                    format!(
                        "its parity block prints `{key}` after a `{PARAM_PREFIX}*` line\nhint: the \
                         parameter lines come last"
                    ),
                ));
            }
        }
        if params == 0 {
            return Err(Error::arm(
                origin.to_owned(),
                format!(
                    "its parity block has no `{PARAM_PREFIX}*` line, so it asserts nothing about \
                     what the sampler chose"
                ),
            ));
        }
        Ok(())
    }
}

/// Compares two blocks, failing on the **first** differing key.
///
/// # Errors
///
/// [`Error::Parity`] naming the pair, that key, and both values — with their bits
/// whenever the field is float-valued.
pub fn compare(pair: &str, left: &Side, right: &Side, mode: Compare) -> Result<()> {
    if left.block.header != right.block.header {
        return Err(mismatch(
            pair,
            left,
            right,
            "header",
            text(&left.block.header),
            text(&right.block.header),
            "the header line carries the block's format version; a format change is a version \
             bump on both arms, never a silent reinterpretation",
        ));
    }

    for index in 0..left.block.fields.len().max(right.block.fields.len()) {
        let mine = left.block.fields.get(index);
        let theirs = right.block.fields.get(index);
        match (mine, theirs) {
            (Some((key, ours)), Some((other_key, others))) if key == other_key => {
                compare_value(pair, left, right, key, ours, others, mode)?;
            }
            // Different keys at the same position: one arm prints a field the
            // other does not, or prints them in a different order. Either way the
            // two blocks are not describing the same run.
            (mine, theirs) => {
                return Err(mismatch(
                    pair,
                    left,
                    right,
                    "<key order>",
                    key_at(mine),
                    key_at(theirs),
                    "both arms print the same keys, in the same order, with the `best.param.*` \
                     lines sorted by name",
                ));
            }
        }
    }
    Ok(())
}

/// Compares one field's value under `mode`.
fn compare_value(
    pair: &str,
    left: &Side,
    right: &Side,
    key: &str,
    ours: &str,
    others: &str,
    mode: Compare,
) -> Result<()> {
    let float = match (
        is_float_key(key),
        ours.parse::<f64>(),
        others.parse::<f64>(),
    ) {
        (true, Ok(ours), Ok(others)) => Some((ours, others)),
        // Not a float-valued key, or a value that is not a number on one of the
        // two sides (a categorical parameter's label). Byte comparison, which is
        // what the parity gate asks of a string-valued field.
        _ => None,
    };

    let Some((ours_float, others_float)) = float else {
        if ours == others {
            return Ok(());
        }
        return Err(mismatch(
            pair,
            left,
            right,
            key,
            text(ours),
            text(others),
            "string-valued fields are compared byte for byte",
        ));
    };

    if let Compare::ParamsOnly { tolerance } = mode
        && (key == VALUE_KEY || key.starts_with(VALUE_PREFIX))
    {
        if within(ours_float, others_float, tolerance) {
            return Ok(());
        }
        return Err(mismatch(
            pair,
            left,
            right,
            key,
            float_text(ours_float),
            float_text(others_float),
            &format!(
                "this pair is `compare = \"params-only\"`, so the value is held to a relative \
                 tolerance of {tolerance:?} — and it is outside it"
            ),
        ));
    }

    if ours_float.to_bits() == others_float.to_bits() {
        return Ok(());
    }
    Err(mismatch(
        pair,
        left,
        right,
        key,
        float_text(ours_float),
        float_text(others_float),
        "float-valued fields are compared as `f64::to_bits` after parsing: the two arms computed \
         different numbers, however similar they print",
    ))
}

/// `true` if the field named `key` holds a float.
fn is_float_key(key: &str) -> bool {
    key == VALUE_KEY || key.starts_with(VALUE_PREFIX) || key.starts_with(PARAM_PREFIX)
}

/// `true` when the two values agree to a relative `tolerance`.
///
/// Relative to the larger magnitude, so the test does not become an absolute one
/// as the values grow; two zeroes agree exactly, which the general formula would
/// divide by.
fn within(ours: f64, others: f64, tolerance: f64) -> bool {
    if ours.to_bits() == others.to_bits() {
        return true;
    }
    let scale = ours.abs().max(others.abs());
    if scale == 0.0 {
        // Both are zero, of differing sign — the bit check above already rejected
        // equal bits, so this is `+0.0` against `-0.0`. Within any tolerance.
        return true;
    }
    (ours - others).abs() / scale <= tolerance
}

/// A string value, as `{:?}` — quoted, so a stray space is visible.
fn text(value: &str) -> String {
    format!("{value:?}")
}

/// A float value, as `{:?}` **and** as its bits.
///
/// Both, always: a diff that shows two identical-looking decimals and no bits is
/// the failure mode that wastes an afternoon.
fn float_text(value: f64) -> String {
    format!("{value:?}  (bits {:#018x})", value.to_bits())
}

/// How a missing or unexpected key at some position is rendered.
fn key_at(field: Option<&(String, String)>) -> String {
    match field {
        Some((key, _)) => format!("`{key}`"),
        None => "<the block ends here>".to_owned(),
    }
}

/// Builds the mismatch error.
fn mismatch(
    pair: &str,
    left: &Side,
    right: &Side,
    key: &str,
    left_value: String,
    right_value: String,
    hint: &str,
) -> Error {
    Error::Parity(Box::new(ParityMismatch {
        pair: pair.to_owned(),
        key: key.to_owned(),
        left_label: left.label.clone(),
        left: left_value,
        right_label: right.label.clone(),
        right: right_value,
        hint: hint.to_owned(),
    }))
}

/// Splits one `key: value` line, rejecting every spelling the format forbids.
fn split_field<'a>(line: &'a str, origin: &str, number: usize) -> Result<(&'a str, &'a str)> {
    let bad = |detail: &str| {
        Error::arm(
            origin.to_owned(),
            format!(
                "line {number} of its parity block is not `key: value`: {detail}\nhint: the line \
                 was {line:?}"
            ),
        )
    };
    if line.is_empty() {
        return Err(bad("it is blank, and a block carries no blank line"));
    }
    let Some((key, rest)) = line.split_once(':') else {
        return Err(bad("it has no colon"));
    };
    let Some(value) = rest.strip_prefix(' ') else {
        return Err(bad("the colon is not followed by exactly one space"));
    };
    if key.is_empty() || key.chars().any(char::is_whitespace) {
        return Err(bad("the key is empty or carries whitespace"));
    }
    if value.is_empty() {
        return Err(bad("the value is empty"));
    }
    if value.starts_with(' ') || value.trim_end() != value {
        return Err(bad("the value is padded with whitespace"));
    }
    Ok((key, value))
}

/// The last few lines of what an arm printed, for a "no block" message.
fn tail(source: &str) -> String {
    let lines: Vec<&str> = source.lines().collect();
    let from = lines.len().saturating_sub(3);
    if lines.is_empty() {
        return "<nothing at all>".to_owned();
    }
    format!("{:?}", lines[from..].join("\n"))
}

#[cfg(test)]
mod tests {
    use super::{Block, Compare, Side};
    use crate::error::Error;

    /// A well-formed block, with `noise` printed above it.
    fn printed(noise: &str, value: &str, x: &str) -> String {
        format!(
            "{noise}atune-parity/1\nstudy: rastrigin\nseed: 42\ntrials: 256\nsampler: \
             Random\nbest.number: 151\nbest.value: {value}\nbest.param.x: {x}\nbest.param.y: \
             -0.5\n"
        )
    }

    /// One side of a comparison.
    fn side(label: &str, text: &str) -> Side {
        Side {
            label: label.to_owned(),
            block: Block::parse(text, label).unwrap(),
        }
    }

    #[test]
    fn parse_ignores_everything_above_the_header() {
        let block = Block::parse(
            &printed("a reader-friendly summary\n", "1.5", "0.25"),
            "test",
        )
        .unwrap();
        assert_eq!(block.render(), printed("", "1.5", "0.25"));
        assert_eq!(block.field_count(), 8);
    }

    #[test]
    fn parse_is_the_inverse_of_render() {
        let once = Block::parse(&printed("", "1.5", "0.25"), "test").unwrap();
        let twice = Block::parse(&once.render(), "test").unwrap();
        assert_eq!(once, twice);
        assert_eq!(once.render(), twice.render());
    }

    #[test]
    fn parse_refuses_output_with_no_block() {
        let error = Block::parse("best trial #151: f = 1.865055\n", "the Rust arm").unwrap_err();
        let Error::Arm { origin, detail } = &error else {
            panic!("expected an arm error, got {error:?}");
        };
        assert_eq!(origin, "the Rust arm");
        assert!(
            detail.contains("printed no `atune-parity/1` block"),
            "{detail}"
        );
        // The tail is quoted, so the message shows what the arm did print.
        assert!(detail.contains("best trial #151"), "{detail}");
    }

    #[test]
    fn parse_refuses_a_precision_limited_line_shape() {
        for (line, needle) in [
            ("best.param.z 0.5", "no colon"),
            ("best.param.z:0.5", "exactly one space"),
            ("best.param.z:  0.5", "padded with whitespace"),
            ("best.param.z: 0.5 ", "padded with whitespace"),
            // A key, a colon, one space, and nothing after it. The parser names
            // the real fault — an empty value — rather than the spacing, which is
            // correct here: the spacing is fine and the value is missing.
            ("best.param.z: ", "the value is empty"),
            ("", "blank"),
        ] {
            let source = format!("{}{line}\n", printed("", "1.5", "0.25"));
            let error = Block::parse(&source, "test").unwrap_err();
            let Error::Arm { detail, .. } = &error else {
                panic!("expected an arm error, got {error:?}");
            };
            assert!(detail.contains(needle), "{line:?} -> {detail}");
        }
    }

    #[test]
    fn parse_refuses_a_repeated_key() {
        let source = format!("{}best.param.y: 0.5\n", printed("", "1.5", "0.25"));
        let error = Block::parse(&source, "test").unwrap_err();
        let Error::Arm { detail, .. } = &error else {
            panic!("expected an arm error, got {error:?}");
        };
        assert!(detail.contains("appears twice"), "{detail}");
    }

    #[test]
    fn parse_refuses_unsorted_parameters() {
        let source = "atune-parity/1\nstudy: s\nseed: 1\ntrials: 1\nsampler: \
                      Random\nbest.number: 0\nbest.value: 1.0\nbest.param.y: 0.5\nbest.param.x: \
                      0.25\n";
        let error = Block::parse(source, "test").unwrap_err();
        let Error::Arm { detail, .. } = &error else {
            panic!("expected an arm error, got {error:?}");
        };
        assert!(detail.contains("after `best.param.y`"), "{detail}");
    }

    #[test]
    fn parse_refuses_a_field_after_the_parameters() {
        let source = format!("{}sampler_note: late\n", printed("", "1.5", "0.25"));
        let error = Block::parse(&source, "test").unwrap_err();
        let Error::Arm { detail, .. } = &error else {
            panic!("expected an arm error, got {error:?}");
        };
        assert!(detail.contains("after a `best.param.*` line"), "{detail}");
    }

    #[test]
    fn parse_refuses_a_truncated_block() {
        for missing in [
            "study: rastrigin\n",
            "sampler: Random\n",
            "best.value: 1.5\n",
        ] {
            let source = printed("", "1.5", "0.25").replace(missing, "");
            let error = Block::parse(&source, "test").unwrap_err();
            let Error::Arm { detail, .. } = &error else {
                panic!("expected an arm error, got {error:?}");
            };
            assert!(detail.contains("has no"), "{missing} -> {detail}");
        }
    }

    #[test]
    fn parse_refuses_a_block_with_no_parameters() {
        let source = "atune-parity/1\nstudy: s\nseed: 1\ntrials: 1\nsampler: \
                      Random\nbest.number: 0\nbest.value: 1.0\n";
        let error = Block::parse(source, "test").unwrap_err();
        let Error::Arm { detail, .. } = &error else {
            panic!("expected an arm error, got {error:?}");
        };
        assert!(detail.contains("asserts nothing"), "{detail}");
    }

    #[test]
    fn floats_compare_by_bits_not_by_text() {
        // The same f64, spelled three ways. A text diff would fail on every one
        // of these; a bit comparison passes, which is the claim being made.
        let left = side("the Rust arm", &printed("", "1.0", "0.25"));
        let right = side("the Python arm", &printed("", "1e0", "2.5e-1"));
        super::compare("rastrigin", &left, &right, Compare::ParityBlock).unwrap();
    }

    #[test]
    fn a_float_mismatch_prints_both_values_and_their_bits() {
        let left = side("the Rust arm", &printed("", "1.8650553405295156", "0.25"));
        let right = side("the Python arm", &printed("", "1.8650553405295158", "0.25"));
        let error = super::compare("rastrigin", &left, &right, Compare::ParityBlock).unwrap_err();
        let Error::Parity(mismatch) = &error else {
            panic!("expected a parity error, got {error:?}");
        };
        assert_eq!(mismatch.pair, "rastrigin");
        assert_eq!(mismatch.key, "best.value");
        let rendered = error.to_string();
        assert!(rendered.contains("0x3ffdd74444ccdee0"), "{rendered}");
        assert!(rendered.contains("0x3ffdd74444ccdee1"), "{rendered}");
        assert!(rendered.contains("the Rust arm"), "{rendered}");
        assert!(rendered.contains("the Python arm"), "{rendered}");
    }

    #[test]
    fn an_unsupported_header_is_rejected_before_comparison() {
        let source = printed("", "1.5", "0.25").replace("atune-parity/1", "atune-parity/2");
        let error = Block::parse(&source, "the Python arm").unwrap_err();
        let Error::Arm { detail, .. } = &error else {
            panic!("expected an arm error, got {error:?}");
        };
        assert!(
            detail.contains("unsupported parity block header"),
            "{detail}"
        );
        assert!(detail.contains("atune-parity/2"), "{detail}");
    }

    #[test]
    fn a_string_mismatch_is_byte_compared() {
        let left = side("the Rust arm", &printed("", "1.5", "0.25"));
        let right = side(
            "the Python arm",
            &printed("", "1.5", "0.25").replace("sampler: Random", "sampler: Tpe"),
        );
        let error = super::compare("rastrigin", &left, &right, Compare::ParityBlock).unwrap_err();
        let Error::Parity(mismatch) = &error else {
            panic!("expected a parity error, got {error:?}");
        };
        assert_eq!(mismatch.key, "sampler");
        assert_eq!(mismatch.left, "\"Random\"");
        assert_eq!(mismatch.right, "\"Tpe\"");
    }

    #[test]
    fn an_extra_key_is_reported_with_the_key_that_is_missing() {
        let left = side(
            "the Rust arm",
            &format!("{}best.param.z: 0.5\n", printed("", "1.5", "0.25")),
        );
        let right = side("the Python arm", &printed("", "1.5", "0.25"));
        let error = super::compare("rastrigin", &left, &right, Compare::ParityBlock).unwrap_err();
        let rendered = error.to_string();
        assert!(rendered.contains("`best.param.z`"), "{rendered}");
        assert!(rendered.contains("<the block ends here>"), "{rendered}");
    }

    #[test]
    fn params_only_holds_the_value_to_a_tolerance_and_the_params_to_bits() {
        let left = side("the Rust arm", &printed("", "1.0", "0.25"));
        let right = side("the Python arm", &printed("", "1.0000000000001", "0.25"));
        let mode = Compare::ParamsOnly { tolerance: 1e-12 };
        super::compare("numpy_objective", &left, &right, mode).unwrap();

        // The parameters are not covered by the tolerance: they are atune's half
        // of the claim, and they stay bit-equal.
        let drifted = side("the Python arm", &printed("", "1.0", "0.2500000000001"));
        let error = super::compare("numpy_objective", &left, &drifted, mode).unwrap_err();
        let Error::Parity(mismatch) = &error else {
            panic!("expected a parity error, got {error:?}");
        };
        assert_eq!(mismatch.key, "best.param.x");

        // And a value outside the tolerance still fails, with the tolerance named.
        let far = side("the Python arm", &printed("", "1.001", "0.25"));
        let error = super::compare("numpy_objective", &left, &far, mode).unwrap_err();
        assert!(error.to_string().contains("params-only"), "{error}");
    }
}
