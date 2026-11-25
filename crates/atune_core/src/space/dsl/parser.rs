//! Parsing for the string search-space DSL.

use super::{GrowingDistribution, GrowingSchema, NamedDistribution};
use crate::error::{Error, Result};
use crate::space::{Distribution, Open, SpacePolicy, SpaceSchema, Spread};

/// Parses a DSL spec into a validated distribution.
///
/// The full grammar and public error contract are documented on the
/// [`crate::space::dsl::parse`] re-export.
///
/// # Errors
///
/// Returns [`Error::InvalidSpace`] if the specification is empty, malformed,
/// or describes an invalid distribution.
pub fn parse(spec: &str) -> Result<Distribution> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err(invalid("empty distribution specification"));
    }
    if let Some(open) = spec.find('(') {
        let name = spec[..open].trim();
        let inner = extract_call_body(spec, open)?;
        let args = split_top_level(inner);
        parse_call(name, &args)
    } else if spec == "bool" {
        Ok(Distribution::new_with_boolean())
    } else if let Some(dist) = try_parse_fixed(spec) {
        dist
    } else {
        Err(invalid(format!(
            "unrecognized distribution `{spec}`: expected a call such as \
             `uniform(0, 1)`, the keyword `bool`, or a fixed number such as `0.001`"
        )))
    }
}

/// Parses a single `name = spec` line into a [`NamedDistribution`].
///
/// The name is everything before the **first** `=` (trimmed); the spec is the
/// rest. A `step=` inside the spec is therefore never mistaken for the
/// separator, because the name is a plain identifier that ends at the first
/// `=`.
///
/// ```
/// use atune_core::space::dsl;
///
/// let parsed = dsl::parse_named("batch = int(16, 512, step=16)")?;
/// assert_eq!(parsed.name, "batch");
/// assert_eq!(parsed.distribution, atune_core::space::Distribution::try_new_with_stepped_int(16, 512, 16)?);
/// # Ok::<(), atune_core::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::InvalidSpace`] if there is no `=`, if the name is empty, or if the
/// spec does not parse (the spec error is prefixed with the parameter name).
pub fn parse_named(entry: &str) -> Result<NamedDistribution> {
    let trimmed = entry.trim();
    let (name, spec) = entry.split_once('=').ok_or_else(|| {
        invalid(format!(
            "expected `name = spec`, but found no `=` in `{trimmed}`"
        ))
    })?;
    let name = name.trim();
    if name.is_empty() {
        return Err(invalid(format!("empty parameter name in `{trimmed}`")));
    }
    let dist = parse(spec).map_err(|err| with_param(name, &err))?;
    Ok(NamedDistribution {
        name: name.to_owned(),
        distribution: dist,
    })
}

/// Parses an ordered sequence of `(name, spec)` pairs into a [`SpaceSchema`].
///
/// This is the entry point the CLI and TOML-driven consumers (for example
/// Oniro's `oniro_tuning`) call: a TOML table or a
/// `--param name=spec` list is exactly a sequence of `(name, spec-string)` pairs.
/// **Declaration order is preserved** (the schema keeps a `Vec` plus a name
/// index), and duplicate names are rejected.
///
/// ```
/// use atune_core::space::dsl;
///
/// let schema = dsl::parse_schema([
///     ("lr", "loguniform(1e-5, 1e-2)"),
///     ("batch", "int(16, 512, step=16)"),
///     ("amp", "bool"),
/// ])?;
/// assert_eq!(schema.names().collect::<Vec<_>>(), ["lr", "batch", "amp"]);
/// # Ok::<(), atune_core::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::InvalidSpace`] if any spec fails to parse (prefixed with its
/// parameter name), a name is empty, or a name is declared twice.
pub fn parse_schema<I, N, S>(entries: I) -> Result<SpaceSchema>
where
    I: IntoIterator<Item = (N, S)>,
    N: Into<String>,
    S: AsRef<str>,
{
    let mut schema = SpaceSchema::new();
    for (name, spec) in entries {
        let name: String = name.into();
        let dist = parse(spec.as_ref()).map_err(|err| with_param(&name, &err))?;
        schema.declare(name, dist)?;
    }
    Ok(schema)
}

/// Parses a block of `name = spec` lines into a [`SpaceSchema`].
///
/// Blank (whitespace-only) lines and lines whose first non-blank character is
/// `#` are skipped, so a plain-text configuration file can be fed in directly.
/// Declaration order is preserved and duplicate names are rejected.
///
/// ```
/// use atune_core::space::dsl;
///
/// let schema = dsl::parse_schema_lines([
///     "# learning rate",
///     "lr = loguniform(1e-5, 1e-2)",
///     "",
///     "epochs = int(1, 16)",
/// ])?;
/// assert_eq!(schema.len(), 2);
/// # Ok::<(), atune_core::Error>(())
/// ```
///
/// # Errors
///
/// As [`parse_named`] and [`parse_schema`]: a malformed line, an empty name, or
/// a duplicate name.
pub fn parse_schema_lines<I, S>(lines: I) -> Result<SpaceSchema>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut schema = SpaceSchema::new();
    for line in lines {
        let line = line.as_ref();
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parsed = parse_named(line)?;
        schema.declare(parsed.name, parsed.distribution)?;
    }
    Ok(schema)
}

// ------------------------------------------------------------------- growing

/// Parses a growing DSL spec into a distribution and its optional growth
/// policy.
///
/// The **parallel** entry point that adds `open`, `open=up`, `open=down`,
/// `limit=<range>` and `around(...)` on top of everything [`parse`] already
/// accepts -- see the [public DSL module documentation](crate::space::dsl) for the full grammar.
/// [`parse`] itself is untouched: a spec with no growth keyword parses to the
/// identical [`Distribution`], with `open` set to `None`.
///
/// ```
/// use atune_core::space::{dsl, Distribution};
///
/// let parsed = dsl::parse_growing("loguniform(1e-5, 1e-2, open=up, limit=..=1.0)")?;
/// assert_eq!(parsed.distribution, Distribution::try_new_with_log_float(1e-5, 1e-2)?);
/// assert!(parsed.open.is_some());
///
/// // A closed line is unaffected -- identical to `dsl::parse`.
/// let parsed2 = dsl::parse_growing("int(2, 512, log)")?;
/// assert_eq!(parsed2.distribution, dsl::parse("int(2, 512, log)")?);
/// assert!(parsed2.open.is_none());
/// # Ok::<(), atune_core::Error>(())
/// ```
///
/// # Errors
///
/// Everything [`parse`] can return, plus [`Error::InvalidSpace`] for a
/// malformed growth keyword and whatever [`Open::validate`] rejects (a
/// categorical or boolean seed surfaces as [`Error::Unsupported`]).
pub fn parse_growing(spec: &str) -> Result<GrowingDistribution> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(invalid("empty distribution specification"));
    }
    let Some(open_paren) = trimmed.find('(') else {
        return Ok(GrowingDistribution {
            distribution: parse(trimmed)?,
            open: None,
        });
    };
    let name = trimmed[..open_paren].trim();
    let inner = extract_call_body(trimmed, open_paren)?;
    let args = split_top_level(inner);
    let (distribution, open) = parse_call_growing(name, &args)?;
    Ok(GrowingDistribution { distribution, open })
}

/// Parses an ordered sequence of `(name, spec)` pairs into a [`GrowingSchema`].
///
/// The growing counterpart of [`parse_schema`]. A parameter whose spec carries
/// no growth keyword contributes nothing to the returned policy.
///
/// ```
/// use atune_core::space::dsl;
///
/// let parsed = dsl::parse_schema_growing([
///     ("lr", "loguniform(1e-5, 1e-2, open=up, limit=..=1.0)"),
///     ("batch", "int(16, 512, step=16)"),
/// ])?;
/// assert_eq!(parsed.schema.names().collect::<Vec<_>>(), ["lr", "batch"]);
/// assert!(parsed.policy.get("lr").is_some());
/// assert!(parsed.policy.get("batch").is_none());
/// # Ok::<(), atune_core::Error>(())
/// ```
///
/// # Errors
///
/// As [`parse_schema`], plus whatever [`parse_growing`] and [`Open::validate`]
/// reject.
pub fn parse_schema_growing<I, N, S>(entries: I) -> Result<GrowingSchema>
where
    I: IntoIterator<Item = (N, S)>,
    N: Into<String>,
    S: AsRef<str>,
{
    let mut schema = SpaceSchema::new();
    let mut policy = SpacePolicy::new();
    for (name, spec) in entries {
        let name: String = name.into();
        let parsed = parse_growing(spec.as_ref()).map_err(|err| with_param(&name, &err))?;
        schema.declare(name.clone(), parsed.distribution)?;
        let open = parsed.open;
        if let Some(open) = open {
            policy = policy.insert(name, open)?;
        }
    }
    Ok(GrowingSchema { schema, policy })
}

/// Parses a block of `name = spec` lines into a [`GrowingSchema`].
///
/// The growing counterpart of [`parse_schema_lines`]. Blank lines and
/// `#`-comments are skipped, exactly as [`parse_schema_lines`] skips them.
///
/// ```
/// use atune_core::space::dsl;
///
/// let parsed = dsl::parse_schema_lines_growing([
///     "lr = loguniform(1e-5, 1e-2, open)",
///     "epochs = int(1, 16)",
/// ])?;
/// assert_eq!(parsed.schema.len(), 2);
/// assert!(parsed.policy.get("lr").is_some());
/// # Ok::<(), atune_core::Error>(())
/// ```
///
/// # Errors
///
/// As [`parse_schema_lines`], plus whatever [`parse_growing`] and
/// [`Open::validate`] reject.
pub fn parse_schema_lines_growing<I, S>(lines: I) -> Result<GrowingSchema>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut schema = SpaceSchema::new();
    let mut policy = SpacePolicy::new();
    for line in lines {
        let line = line.as_ref();
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let (name, dist, open) = parse_named_growing(line)?;
        schema.declare(name.clone(), dist)?;
        if let Some(open) = open {
            policy = policy.insert(name, open)?;
        }
    }
    Ok(GrowingSchema { schema, policy })
}

// ----------------------------------------------------------------- internals

/// A numeric literal, tagged by how it was written.
///
/// The tag is what lets an `int` bound reject a float literal while a `uniform`
/// bound accepts either.
#[derive(Debug, Clone, Copy)]
enum Num {
    /// Written with no decimal point and no exponent.
    Int(i64),
    /// Written with a decimal point or an exponent.
    Float(f64),
}

impl Num {
    /// The value as an `f64`, widening an integer literal.
    fn as_f64(self) -> f64 {
        match self {
            Self::Int(v) => int_literal_to_f64(v),
            Self::Float(v) => v,
        }
    }

    /// The value as an `i64`, or an error if it was written as a float.
    fn as_i64(self, role: &str) -> Result<i64> {
        match self {
            Self::Int(v) => Ok(v),
            Self::Float(v) => Err(invalid(format!(
                "the {role} must be an integer literal, got the float `{v}`"
            ))),
        }
    }
}

/// Extracts the argument list of a call `name(...)`, given the index of the
/// opening `(`.
///
/// Verifies that the parentheses balance and that the matching `)` is the last
/// non-blank character, so trailing junk (`uniform(0,1) x`) and unbalanced
/// input (`uniform(0,1`) are both clean errors rather than silent truncation.
fn extract_call_body(spec: &str, open: usize) -> Result<&str> {
    let mut depth = 0_usize;
    let mut close = None;
    for (offset, ch) in spec[open..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                // `depth` is at least 1 here: the loop starts on the opening
                // `(`, which sets it to 1 before any `)` is seen.
                depth -= 1;
                if depth == 0 {
                    close = Some(open + offset);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(close) = close else {
        return Err(invalid(format!(
            "unbalanced parentheses in `{spec}`: `(` is never closed"
        )));
    };
    let rest = spec[close + 1..].trim();
    if !rest.is_empty() {
        return Err(invalid(format!(
            "unexpected trailing text after the closing `)` in `{spec}`: `{rest}`"
        )));
    }
    Ok(&spec[open + 1..close])
}

/// Splits a call body on top-level commas, trimming each argument.
///
/// Commas nested inside parentheses stay with their argument, so a mistaken
/// nested call (`uniform(int(0,1), 2)`) surfaces as one argument (`int(0,1)`)
/// that then fails to read as a number, rather than being torn apart. An
/// all-blank body yields no arguments (so `bool()` and `choice()` are seen as
/// zero-argument calls).
fn split_top_level(body: &str) -> Vec<&str> {
    if body.trim().is_empty() {
        return Vec::new();
    }
    let mut args = Vec::new();
    let mut depth = 0_usize;
    let mut start = 0_usize;
    for (offset, ch) in body.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                args.push(body[start..offset].trim());
                start = offset + 1;
            }
            _ => {}
        }
    }
    args.push(body[start..].trim());
    args
}

/// Dispatches a parsed call to the matching constructor.
fn parse_call(name: &str, args: &[&str]) -> Result<Distribution> {
    match name {
        "uniform" => parse_uniform(args),
        "loguniform" => parse_loguniform(args),
        "int" => parse_int(args),
        "choice" => parse_choice(args),
        "bool" => {
            if args.is_empty() {
                Ok(Distribution::new_with_boolean())
            } else {
                Err(invalid(format!(
                    "`bool` takes no arguments, got {}",
                    args.len()
                )))
            }
        }
        other => Err(invalid(format!(
            "unknown distribution function `{other}`: \
             expected `uniform`, `loguniform`, `int`, `choice`, or `bool`"
        ))),
    }
}

/// `uniform(low, high)` or `uniform(low, high, step)`.
fn parse_uniform(args: &[&str]) -> Result<Distribution> {
    match args {
        [low, high] => Distribution::try_new_with_float(
            number(low, "`uniform` lower bound")?.as_f64(),
            number(high, "`uniform` upper bound")?.as_f64(),
        ),
        [low, high, step] => Distribution::try_new_with_stepped_float(
            number(low, "`uniform` lower bound")?.as_f64(),
            number(high, "`uniform` upper bound")?.as_f64(),
            step_value(step)?.as_f64(),
        ),
        _ => Err(invalid(format!(
            "`uniform` expects 2 or 3 arguments (low, high[, step]), got {}",
            args.len()
        ))),
    }
}

/// `loguniform(low, high)` — never stepped.
fn parse_loguniform(args: &[&str]) -> Result<Distribution> {
    match args {
        [low, high] => Distribution::try_new_with_log_float(
            number(low, "`loguniform` lower bound")?.as_f64(),
            number(high, "`loguniform` upper bound")?.as_f64(),
        ),
        _ => Err(invalid(format!(
            "`loguniform` expects exactly 2 arguments (low, high); \
             a logarithmic range cannot be stepped, got {}",
            args.len()
        ))),
    }
}

/// `int(low, high)`, `int(low, high, log)`, or `int(low, high, step=<n>)`.
fn parse_int(args: &[&str]) -> Result<Distribution> {
    let (low, high) = parse_int_bounds(args)?;
    match args {
        [_, _] => Distribution::try_new_with_int(low, high),
        [_, _, third] if *third == "log" => Distribution::try_new_with_log_int(low, high),
        [_, _, third] => parse_int_step(low, high, third),
        // Unreachable: the arity was validated above.
        _ => Err(invalid("`int` expects 2 or 3 arguments")),
    }
}

fn parse_int_bounds(args: &[&str]) -> Result<(i64, i64)> {
    match args {
        [low, high] | [low, high, _] => Ok((
            number(low, "`int` lower bound")?.as_i64("`int` lower bound")?,
            number(high, "`int` upper bound")?.as_i64("`int` upper bound")?,
        )),
        _ => Err(invalid(format!(
            "`int` expects 2 or 3 arguments (low, high[, log | step=<n>]), got {}",
            args.len()
        ))),
    }
}

fn parse_int_step(low: i64, high: i64, third: &str) -> Result<Distribution> {
    let value = strip_step_keyword(third).ok_or_else(|| {
        invalid(format!(
            "`int`'s third argument must be `log` or `step=<n>`, got `{third}`"
        ))
    })?;
    let step = number(value, "`int` step")?.as_i64("`int` step")?;
    Distribution::try_new_with_stepped_int(low, high, step)
}

/// `choice(a, b, c)` — one label per argument, in order.
fn parse_choice(args: &[&str]) -> Result<Distribution> {
    if args.iter().any(|label| label.is_empty()) {
        return Err(invalid(
            "`choice` contains an empty label (check for a leading, trailing, or doubled comma)",
        ));
    }
    Distribution::try_new_with_categorical_labels(args.iter().copied())
}

/// Reads a `uniform` step argument: a bare number or the explicit `step=<v>`.
fn step_value(arg: &str) -> Result<Num> {
    number(strip_step_keyword(arg).unwrap_or(arg), "`uniform` step")
}

/// If `arg` is `step = <value>` (spaces optional), returns the trimmed value.
fn strip_step_keyword(arg: &str) -> Option<&str> {
    let (key, value) = arg.split_once('=')?;
    (key.trim() == "step").then(|| value.trim())
}

/// Parses one numeric literal, tagging it integer or float by its syntax.
///
/// A token carrying a decimal point or an exponent (`e`/`E`) is a float; every
/// other token is an integer. Non-finite results (`inf`, an overflowing
/// exponent) are rejected, as are `NaN`/`inf` spellings (which land on the
/// integer path and fail to parse there).
fn number(token: &str, role: &str) -> Result<Num> {
    let token = token.trim();
    if token.is_empty() {
        return Err(invalid(format!(
            "expected a number for {role}, but the argument is empty"
        )));
    }
    if token.bytes().any(|b| matches!(b, b'.' | b'e' | b'E')) {
        let value: f64 = token
            .parse()
            .map_err(|_| invalid(format!("invalid float literal `{token}` for {role}")))?;
        if !value.is_finite() {
            return Err(invalid(format!("the {role} must be finite, got `{token}`")));
        }
        Ok(Num::Float(value))
    } else {
        let value: i64 = token
            .parse()
            .map_err(|_| invalid(format!("invalid integer literal `{token}` for {role}")))?;
        Ok(Num::Int(value))
    }
}

/// Tries to read `spec` as a bare fixed value; `None` if it is not numeric-looking.
///
/// Returning `None` (rather than an error) lets [`parse`] fall through to its
/// "unrecognized distribution" message for a bareword like `adam`, while a
/// numeric-looking token such as `1.2.3` still produces the precise
/// numeric-literal error.
fn try_parse_fixed(spec: &str) -> Option<Result<Distribution>> {
    let first = spec.trim_start_matches(['+', '-']).bytes().next()?;
    if !(first.is_ascii_digit() || first == b'.') {
        return None;
    }
    Some(match number(spec, "fixed value") {
        Ok(Num::Int(v)) => Distribution::try_new_with_int(v, v),
        Ok(Num::Float(v)) => Distribution::try_new_with_float(v, v),
        Err(err) => Err(err),
    })
}

/// Builds an [`Error::InvalidSpace`] from a message.
fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidSpace(message.into())
}

/// Prefixes an error with the offending parameter name.
fn with_param(name: &str, err: &Error) -> Error {
    invalid(format!("parameter `{name}`: {err}"))
}

/// Widens an integer literal to `f64` for a float-typed slot.
#[expect(
    clippy::cast_precision_loss,
    reason = "a DSL integer literal used where a float is wanted mirrors the transform layer; \
              magnitudes beyond 2^53 lose resolution by design"
)]
fn int_literal_to_f64(v: i64) -> f64 {
    v as f64
}

// --------------------------------------------------------- growing internals

/// One trailing keyword argument recognized by the growing entry points,
/// classified by key only -- [`apply_growth_token`] validates the value.
#[derive(Debug, Clone, Copy)]
enum GrowthToken<'argument> {
    /// The bare keyword `open` (`Sides::Both`).
    Open,
    /// `open=<value>` -- `<value>` is checked (`up`/`down`) when applied.
    OpenSide(&'argument str),
    /// `limit=<value>` -- `<value>` is parsed as a range when applied.
    Limit(&'argument str),
}

/// Classifies one already-trimmed call argument as a growth keyword, by key
/// only. `None` means "not shaped like a growth keyword at all", which is
/// what lets [`split_growth_suffix`] tell a trailing `open`/`limit=...` run
/// apart from a base form's own arguments: a bare `log`, a `step=<n>`, or a
/// plain number all return `None` here and stay in the base form.
fn classify_growth_token(arg: &str) -> Option<GrowthToken<'_>> {
    if arg == "open" {
        return Some(GrowthToken::Open);
    }
    let (key, value) = arg.split_once('=')?;
    match key.trim() {
        "open" => Some(GrowthToken::OpenSide(value.trim())),
        "limit" => Some(GrowthToken::Limit(value.trim())),
        _ => None,
    }
}

/// Splits a call's arguments into the base form's own arguments and a
/// trailing run of growth keywords, by peeling [`classify_growth_token`]
/// matches off the end. Peeling from the end (rather than requiring a fixed
/// position) is what lets `open`/`limit=...` follow *any* base form -- a
/// 2-argument `uniform`, a 3-argument stepped `uniform`, a 2-or-3-argument
/// `int` -- without the growing grammar needing to special-case each form's
/// own arity; whatever is left is handed to the same [`parse_call`] the
/// closed grammar uses, so a bad core argument count is reported by the exact
/// message [`parse`] already gives for it.
fn split_growth_suffix<'argument, 'arguments>(
    args: &'arguments [&'argument str],
) -> (&'arguments [&'argument str], Vec<GrowthToken<'argument>>) {
    let mut peeled = 0_usize;
    for arg in args.iter().rev() {
        if classify_growth_token(arg).is_none() {
            break;
        }
        peeled += 1;
    }
    let split = args.len().saturating_sub(peeled);
    let tokens: Vec<GrowthToken<'_>> = args[split..]
        .iter()
        .filter_map(|arg| classify_growth_token(arg))
        .collect();
    (&args[..split], tokens)
}

/// Applies one classified growth keyword to an in-progress [`Open`] builder.
fn apply_growth_token(open: Open, token: GrowthToken<'_>) -> Result<Open> {
    match token {
        GrowthToken::Open => Ok(open),
        GrowthToken::OpenSide(side) => match side {
            "up" => Ok(open.up()),
            "down" => Ok(open.down()),
            other => Err(invalid(format!(
                "`open` accepts `up` or `down`, got `{other}`"
            ))),
        },
        GrowthToken::Limit(range) => apply_limit(open, range),
    }
}

/// Parses a `limit=<range>` value and applies it to `open`.
///
/// Exactly two shapes are accepted, both inclusive/attainable per the DSL's
/// one spelling for a hard bound: `..=<n>` (a high limit) and `<n>..` (a low
/// limit); the two may be given in separate `limit=` arguments to set both
/// sides, exactly as [`Open::limit`] merges across two calls. The exclusive
/// spelling `..<n>` is rejected by name, since a limit that cannot be reached
/// is not what a limit means here.
fn apply_limit(open: Open, range: &str) -> Result<Open> {
    let range = range.trim();
    if let Some(value) = range.strip_prefix("..=") {
        let high = number(value, "`limit` bound")?.as_f64();
        return Ok(open.limit(..=high));
    }
    if let Some(rest) = range.strip_prefix("..") {
        return Err(invalid(format!(
            "a `limit` must be inclusive: write `..={rest}`, not `..{rest}` \
             (a limit that cannot be reached is not a limit)"
        )));
    }
    if let Some(value) = range.strip_suffix("..") {
        let low = number(value, "`limit` bound")?.as_f64();
        return Ok(open.limit(low..));
    }
    Err(invalid(format!(
        "invalid `limit` range `{range}`: expected `..=<n>` (a high bound) or `<n>..` (a low \
         bound)"
    )))
}

/// Reads a `key=<value>` argument whose key is exactly `key`, trimmed on both
/// sides -- the shape behind `times=`/`plus=`. Kept separate from
/// [`strip_step_keyword`] (`step`'s own copy of the same shape) so neither
/// caller can accidentally change the other keyword's behavior.
fn strip_keyword<'argument>(arg: &'argument str, key: &str) -> Option<&'argument str> {
    let (found, value) = arg.split_once('=')?;
    (found.trim() == key).then(|| value.trim())
}

/// `around`'s second argument: `times=<n>` (multiplicative) or `plus=<n>`
/// (additive) -- see `Open::new_with_around`.
fn parse_spread(arg: &str) -> Result<Spread> {
    if let Some(value) = strip_keyword(arg, "times") {
        Ok(Spread::Times(number(value, "`around` `times`")?.as_f64()))
    } else if let Some(value) = strip_keyword(arg, "plus") {
        Ok(Spread::Plus(number(value, "`around` `plus`")?.as_f64()))
    } else {
        Err(invalid(format!(
            "`around`'s second argument must be `times=<n>` or `plus=<n>`, got `{arg}`"
        )))
    }
}

/// `around(center, times=<n>|plus=<n>[, open|open=<side>|limit=<range>, ...])`
/// -- the one growing form with no closed-form meaning: there is no plain
/// [`Distribution`] for "no idea yet", so [`parse`] does not know this name
/// and this function always returns a policy. Built on `Open::new_with_around` itself
/// (not a re-derivation of its center/spread arithmetic), so the returned
/// seed is exactly what calling it from Rust would produce. `step=` is not
/// one of the accepted trailing keywords -- `around ... times` lowers to a
/// logarithmic seed, which cannot be stepped, so it is refused rather than
/// silently accepted.
fn parse_around(args: &[&str]) -> Result<(Distribution, Option<Open>)> {
    let (center_arg, spread_arg, rest) = match args {
        [center, spread, rest @ ..] => (*center, *spread, rest),
        _ => {
            return Err(invalid(format!(
                "`around` expects at least 2 arguments (center, times=<n> or plus=<n>[, open | \
                 open=<side> | limit=<range>, ...]), got {}",
                args.len()
            )));
        }
    };
    let center = number(center_arg, "`around` center")?.as_f64();
    let spread = parse_spread(spread_arg)?;
    let mut open = Open::new_with_around(center, spread);
    for &arg in rest {
        let Some(token) = classify_growth_token(arg) else {
            return Err(invalid(format!(
                "unknown keyword argument `{arg}` for `around`: expected `open`, `open=up`, \
                 `open=down`, or `limit=<range>` (a log range cannot be stepped, so `step=` is \
                 not one of them)"
            )));
        };
        open = apply_growth_token(open, token)?;
    }
    open.validate()?;
    let dist = open.seed().clone();
    Ok((dist, Some(open)))
}

/// Dispatches one growing call to the matching form, peeling any trailing
/// growth keywords first (see [`split_growth_suffix`]). `around` is checked
/// first, since it has no closed-form counterpart for [`split_growth_suffix`]
/// to peel keywords away from.
fn parse_call_growing(name: &str, args: &[&str]) -> Result<(Distribution, Option<Open>)> {
    if name == "around" {
        return parse_around(args);
    }
    let (core_args, tokens) = split_growth_suffix(args);
    let dist = parse_call(name, core_args)?;
    if tokens.is_empty() {
        return Ok((dist, None));
    }
    let mut open = Open::new(dist.clone());
    for token in tokens {
        open = apply_growth_token(open, token)?;
    }
    open.validate()?;
    Ok((dist, Some(open)))
}

/// Parses a single growing `name = spec` line -- the growing counterpart of
/// [`parse_named`], used by [`parse_schema_lines_growing`].
fn parse_named_growing(entry: &str) -> Result<(String, Distribution, Option<Open>)> {
    let trimmed = entry.trim();
    let (name, spec) = entry.split_once('=').ok_or_else(|| {
        invalid(format!(
            "expected `name = spec`, but found no `=` in `{trimmed}`"
        ))
    })?;
    let name = name.trim();
    if name.is_empty() {
        return Err(invalid(format!("empty parameter name in `{trimmed}`")));
    }
    let parsed = parse_growing(spec).map_err(|err| with_param(name, &err))?;
    Ok((name.to_owned(), parsed.distribution, parsed.open))
}

#[cfg(test)]
#[expect(
    clippy::float_cmp,
    reason = "DSL round trips are exact by construction"
)]
mod tests {
    use super::Open;
    use crate::error::Error;
    use crate::seed;
    use crate::space::dsl::parser;
    use crate::space::{Distribution, ParamValue, Sides, ValueKind, dsl};
    use rand::RngExt;
    use rand_chacha::ChaCha8Rng;

    // --------------------------------------------------------------- lowering

    #[test]
    fn every_grammar_form_lowers_to_the_right_constructor() {
        assert_eq!(
            parser::parse("uniform(0, 1)").unwrap(),
            Distribution::try_new_with_float(0.0, 1.0).unwrap()
        );
        assert_eq!(
            parser::parse("uniform(0, 1, 0.25)").unwrap(),
            Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap()
        );
        assert_eq!(
            parser::parse("uniform(0, 1, step=0.25)").unwrap(),
            Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap(),
            "the explicit step= form is accepted for floats too"
        );
        assert_eq!(
            parser::parse("loguniform(1e-5, 1e-2)").unwrap(),
            Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap()
        );
        assert_eq!(
            parser::parse("int(2, 512)").unwrap(),
            Distribution::try_new_with_int(2, 512).unwrap()
        );
        assert_eq!(
            parser::parse("int(2, 512, log)").unwrap(),
            Distribution::try_new_with_log_int(2, 512).unwrap()
        );
        assert_eq!(
            parser::parse("int(0, 10, step=2)").unwrap(),
            Distribution::try_new_with_stepped_int(0, 10, 2).unwrap()
        );
        assert_eq!(
            parser::parse("choice(adam, sgd, rmsprop)").unwrap(),
            Distribution::try_new_with_categorical_labels(["adam", "sgd", "rmsprop"]).unwrap()
        );
        assert_eq!(
            parser::parse("bool").unwrap(),
            Distribution::new_with_boolean()
        );
        assert_eq!(
            parser::parse("bool()").unwrap(),
            Distribution::new_with_boolean()
        );
    }

    #[test]
    fn whitespace_is_insignificant() {
        let spaced = parser::parse("  int (  2 ,  512 , step = 4 )  ").unwrap();
        assert_eq!(
            spaced,
            Distribution::try_new_with_stepped_int(2, 512, 4).unwrap()
        );
        assert_eq!(
            parser::parse("\tbool\n").unwrap(),
            Distribution::new_with_boolean()
        );
    }

    #[test]
    fn numeric_literals_infer_int_vs_float_and_signs_and_exponents() {
        assert_eq!(
            parser::parse("42").unwrap(),
            Distribution::try_new_with_int(42, 42).unwrap()
        );
        assert_eq!(
            parser::parse("-7").unwrap(),
            Distribution::try_new_with_int(-7, -7).unwrap()
        );
        assert_eq!(
            parser::parse("0.001").unwrap(),
            Distribution::try_new_with_float(0.001, 0.001).unwrap()
        );
        assert_eq!(
            parser::parse("1e-5").unwrap(),
            Distribution::try_new_with_float(1e-5, 1e-5).unwrap()
        );
        assert_eq!(
            parser::parse("-2.5E3").unwrap(),
            Distribution::try_new_with_float(-2500.0, -2500.0).unwrap()
        );
        // A bare float is NOT single-valued; a bare int is.
        assert!(parser::parse("42").unwrap().is_single_valued());
        assert!(!parser::parse("0.001").unwrap().is_single_valued());
        // ...but both pin the value through the transform.
        assert_eq!(
            parser::parse("0.001").unwrap().from_unit(0.73).unwrap(),
            ParamValue::F64(0.001)
        );
    }

    #[test]
    fn fixed_values_carry_the_literal_kind() {
        assert_eq!(
            parser::parse("uniform(0, 1)").unwrap().value_kind(),
            ValueKind::F64
        );
        // int bound rejects a float literal, uniform accepts an int literal.
        let _ = parser::parse("int(2.5, 3)").unwrap_err();
        assert_eq!(
            parser::parse("uniform(0, 100)").unwrap(),
            Distribution::try_new_with_float(0.0, 100.0).unwrap()
        );
    }

    // ----------------------------------------------------------- error quality

    #[test]
    fn errors_name_what_and_where() {
        let cases: &[(&str, &[&str])] = &[
            ("", &["empty"]),
            ("uniform(0)", &["uniform", "2 or 3"]),
            ("uniform(0, 1, 2, 3)", &["uniform", "2 or 3"]),
            ("loguniform(1, 2, 3)", &["loguniform", "2"]),
            ("loguniform(-1, 1)", &["positive", "-1"]),
            ("int(0, 10, nope)", &["log", "step=<n>", "nope"]),
            ("int(2.5, 3)", &["integer literal", "int"]),
            ("frobnicate(1, 2)", &["unknown", "frobnicate"]),
            ("bool(1)", &["bool", "no arguments"]),
            ("uniform(0, 1", &["unbalanced"]),
            ("uniform(0, 1) junk", &["trailing"]),
            ("uniform(nan, 1)", &["nan"]),
            ("uniform(1, inf)", &["inf"]),
            ("choice(a, , b)", &["empty label"]),
            ("choice(a, a)", &["duplicate"]),
            ("uniform(1e999, 2)", &["finite"]),
            ("adam", &["unrecognized"]),
        ];
        for (input, needles) in cases {
            let err = parser::parse(input).unwrap_err().to_string();
            for needle in *needles {
                assert!(
                    err.contains(needle),
                    "parse({input:?}) error {err:?} is missing {needle:?}"
                );
            }
        }
    }

    #[test]
    fn constructor_errors_are_surfaced_not_duplicated() {
        // `int(5, 4)` — the constructor's own "low must not exceed high".
        assert!(
            parser::parse("int(5, 4)")
                .unwrap_err()
                .to_string()
                .contains("high")
        );
        // log + step is impossible to even express (int uses `log` XOR `step=`).
        let _ = parser::parse("loguniform(0, 1)").expect_err("log needs low > 0");
    }

    // ------------------------------------------------------------- round trip

    /// The headline guarantee: `parse(display(d)) == d` for every kind.
    #[test]
    fn display_round_trips_over_generated_distributions() {
        let mut rng = seed::rng_from_seed(0xa71e_5eed);
        for _ in 0..4000 {
            let d = random_distribution(&mut rng);
            let text = d.to_string();
            let back = parser::parse(&text).unwrap_or_else(|e| {
                panic!("parse({text:?}) failed for {d:?}: {e}");
            });
            assert_eq!(back, d, "round trip changed {d:?} via {text:?}");
        }
    }

    #[test]
    fn display_canonical_forms_are_stable() {
        assert_eq!(
            parser::parse("uniform(0, 1)").unwrap().to_string(),
            "uniform(0, 1)"
        );
        assert_eq!(
            parser::parse("loguniform(1e-5, 1e-2)").unwrap().to_string(),
            "loguniform(0.00001, 0.01)"
        );
        assert_eq!(
            parser::parse("int(2, 512, log)").unwrap().to_string(),
            "int(2, 512, log)"
        );
        assert_eq!(
            parser::parse("int(2, 512)").unwrap().to_string(),
            "int(2, 512)"
        );
        assert_eq!(
            parser::parse("int(0, 10, step=3)").unwrap().to_string(),
            "int(0, 9, step=3)"
        );
        assert_eq!(
            parser::parse("choice(a, b, c)").unwrap().to_string(),
            "choice(a, b, c)"
        );
        assert_eq!(parser::parse("bool").unwrap().to_string(), "bool");
        // Fixed values keep their kind through Display.
        assert_eq!(parser::parse("42").unwrap().to_string(), "42");
        assert_eq!(parser::parse("5.0").unwrap().to_string(), "5.0");
        assert_eq!(parser::parse("0.001").unwrap().to_string(), "0.001");
        // A large integer-valued float bound is forced to float syntax so it
        // does not re-read as an overflowing integer literal.
        let big = Distribution::try_new_with_float(0.0, 1e308).unwrap();
        assert!(big.to_string().ends_with(".0)"));
        assert_eq!(parser::parse(&big.to_string()).unwrap(), big);
    }

    /// A single-valued float written with an explicit step still round-trips
    /// (it is not collapsed to a bare number, because it carries a step).
    #[test]
    fn single_valued_stepped_float_round_trips_without_collapsing() {
        let d = Distribution::try_new_with_stepped_float(5.0, 5.0, 2.0).unwrap();
        assert!(d.is_single_valued());
        let text = d.to_string();
        assert!(text.starts_with("uniform("), "{text}");
        assert_eq!(parser::parse(&text).unwrap(), d);
    }

    // --------------------------------------------------------------- schemas

    #[test]
    fn parse_named_splits_on_the_first_equals() {
        let parsed = parser::parse_named("batch = int(16, 512, step=16)").unwrap();
        assert_eq!(parsed.name, "batch");
        assert_eq!(
            parsed.distribution,
            Distribution::try_new_with_stepped_int(16, 512, 16).unwrap()
        );
        let _ = parser::parse_named("no separator").unwrap_err();
        let _ = parser::parse_named("= bool").unwrap_err();
    }

    #[test]
    fn parse_schema_preserves_order_and_reports_the_named_param() {
        let schema = parser::parse_schema([
            ("lr", "loguniform(1e-5, 1e-2)"),
            ("batch", "int(16, 512, step=16)"),
            ("amp", "bool"),
        ])
        .unwrap();
        assert_eq!(schema.names().collect::<Vec<_>>(), ["lr", "batch", "amp"]);
        assert_eq!(
            schema.distribution("lr"),
            Some(&Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap())
        );

        let err = parser::parse_schema([("lr", "loguniform(-1, 1)")])
            .unwrap_err()
            .to_string();
        assert!(err.contains("lr"), "{err}");

        assert!(
            parser::parse_schema([("x", "bool"), ("x", "bool")]).is_err(),
            "duplicate names are rejected"
        );
    }

    #[test]
    fn parse_schema_lines_skips_blanks_and_comments() {
        let schema = parser::parse_schema_lines([
            "# comment",
            "  ",
            "lr = loguniform(1e-5, 1e-2)",
            "epochs = int(1, 16)",
        ])
        .unwrap();
        assert_eq!(schema.names().collect::<Vec<_>>(), ["lr", "epochs"]);
    }

    // -------------------------------------------------------------- growing

    #[test]
    fn growing_closed_line_parses_identically_through_both() {
        let specs = [
            "uniform(0, 1)",
            "uniform(0, 1, 0.25)",
            "uniform(0, 1, step=0.25)",
            "loguniform(1e-5, 1e-2)",
            "int(2, 512)",
            "int(2, 512, log)",
            "int(0, 10, step=2)",
            "choice(adam, sgd)",
            "bool",
            "bool()",
            "42",
            "-7",
            "0.001",
        ];
        for spec in specs {
            let expected = parser::parse(spec).unwrap();
            let parsed = parser::parse_growing(spec).unwrap();
            assert_eq!(parsed.distribution, expected, "spec {spec:?}");
            assert!(
                parsed.open.is_none(),
                "spec {spec:?} should carry no policy, got {:?}",
                parsed.open
            );
        }
    }

    #[test]
    fn growing_bare_open_defaults_to_sides_both_with_no_limit() {
        let parsed = parser::parse_growing("loguniform(1e-5, 1e-2, open)").unwrap();
        assert_eq!(
            parsed.distribution,
            Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap()
        );
        let open = parsed.open.unwrap();
        assert_eq!(open.sides(), Sides::Both);
        assert_eq!(open.limit_low(), None);
        assert_eq!(open.limit_high(), None);
    }

    #[test]
    fn growing_open_up_and_down_set_sides() {
        let up = parser::parse_growing("uniform(0, 1, open=up)").unwrap();
        assert_eq!(up.open.unwrap().sides(), Sides::Up);
        let down = parser::parse_growing("uniform(0, 1, open=down)").unwrap();
        assert_eq!(down.open.unwrap().sides(), Sides::Down);
    }

    #[test]
    fn growing_limit_high_and_low_forms_are_accepted_and_two_calls_merge() {
        let parsed = parser::parse_growing("loguniform(1e-5, 1e-2, open, limit=..=1.0)").unwrap();
        let open = parsed.open.unwrap();
        assert_eq!(open.limit_high(), Some(1.0));
        assert_eq!(open.limit_low(), None);

        let parsed = parser::parse_growing("loguniform(1e-5, 1e-2, open, limit=1e-8..)").unwrap();
        let open = parsed.open.unwrap();
        assert_eq!(open.limit_low(), Some(1e-8));
        assert_eq!(open.limit_high(), None);

        let parsed =
            parser::parse_growing("loguniform(1e-5, 1e-2, open, limit=1e-8.., limit=..=1.0)")
                .unwrap();
        let open = parsed.open.unwrap();
        assert_eq!(open.limit_low(), Some(1e-8));
        assert_eq!(open.limit_high(), Some(1.0));
    }

    #[test]
    fn growing_limit_alone_implies_open_both_sides() {
        // `limit=` needs no separate `open` keyword to take effect: it is
        // sufficient by itself, exactly as if bare `open` (`Sides::Both`) had
        // also been written. Unlike the derive's own "`limit` without `open`"
        // rule (Sec 6.2), this can never silently do nothing here, because
        // every growth keyword routes through `Open::new` (default
        // `Sides::Both`) before `Open::validate` ever runs.
        let parsed = parser::parse_growing("loguniform(1e-5, 1e-2, limit=..=1.0)").unwrap();
        let open = parsed.open.unwrap();
        assert_eq!(open.sides(), Sides::Both);
        assert_eq!(open.limit_high(), Some(1.0));
    }

    #[test]
    fn growing_around_times_lowers_to_the_spec_worked_example() {
        let center = 3e-4_f64;
        let factor = 10.0_f64;
        let parsed = parser::parse_growing("around(3e-4, times=10)").unwrap();
        assert_eq!(
            parsed.distribution,
            Distribution::try_new_with_log_float(center / factor, center * factor).unwrap()
        );
        let open = parsed.open.unwrap();
        assert_eq!(open.seed(), &parsed.distribution);
        assert_eq!(open.sides(), Sides::Both);
    }

    #[test]
    fn growing_around_plus_lowers_to_the_spec_worked_example() {
        let center = 0.99_f64;
        let delta = 0.009_f64;
        let parsed = parser::parse_growing("around(0.99, plus=0.009)").unwrap();
        assert_eq!(
            parsed.distribution,
            Distribution::try_new_with_float(center - delta, center + delta).unwrap()
        );
        assert_eq!(parsed.open.unwrap().seed(), &parsed.distribution);
    }

    #[test]
    fn growing_around_accepts_trailing_open_and_limit_keywords() {
        let parsed =
            parser::parse_growing("around(3e-4, times=10, open=up, limit=..=1e-2)").unwrap();
        assert_eq!(
            parsed.distribution,
            Distribution::try_new_with_log_float(3e-4 / 10.0, 3e-4 * 10.0).unwrap()
        );
        let open = parsed.open.unwrap();
        assert_eq!(open.sides(), Sides::Up);
        assert_eq!(open.limit_high(), Some(1e-2));
    }

    #[test]
    fn growing_open_rejects_an_invalid_side() {
        let err = parser::parse_growing("uniform(0, 1, open=sideways)")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("up") && err.contains("down") && err.contains("sideways"),
            "{err}"
        );
    }

    #[test]
    fn growing_limit_rejects_the_exclusive_spelling() {
        // Sec 6.5: `..` is the wrong spelling for an attainable limit; `..=`
        // is the one that survives.
        let err = parser::parse_growing("uniform(0, 1, open, limit=..0.5)")
            .unwrap_err()
            .to_string();
        assert!(err.contains("inclusive") && err.contains("..=0.5"), "{err}");
    }

    #[test]
    fn growing_limit_rejects_a_shapeless_value() {
        let _ = parser::parse_growing("uniform(0, 1, open, limit=5)").unwrap_err();
        let _ = parser::parse_growing("uniform(0, 1, open, limit=)").unwrap_err();
    }

    #[test]
    fn growing_around_rejects_wrong_argument_count() {
        let err0 = parser::parse_growing("around()").unwrap_err().to_string();
        assert!(err0.contains("around") && err0.contains("got 0"), "{err0}");
        let err1 = parser::parse_growing("around(3e-4)")
            .unwrap_err()
            .to_string();
        assert!(err1.contains("around") && err1.contains("got 1"), "{err1}");
    }

    #[test]
    fn growing_around_rejects_an_unrecognized_second_argument() {
        let err = parser::parse_growing("around(3e-4, 10)")
            .unwrap_err()
            .to_string();
        assert!(err.contains("times") && err.contains("plus"), "{err}");
    }

    #[test]
    fn growing_around_times_rejects_a_step_keyword_rather_than_accepting_it() {
        // `around ... times` lowers to a log distribution, which cannot be
        // stepped -- this must be refused, not silently accepted.
        let err = parser::parse_growing("around(3e-4, times=10, step=0.01)")
            .unwrap_err()
            .to_string();
        assert!(err.contains("step=0.01"), "{err}");
        // `around` has no step concept on either scale.
        let _ = parser::parse_growing("around(0.99, plus=0.009, step=0.01)").unwrap_err();
    }

    #[test]
    fn growing_around_rejects_a_degenerate_spread() {
        // `times=0` divides the center by zero; `Open::new_with_around` bakes the
        // spread into the seed's bounds before `Open` stores it, so a
        // non-finite spread surfaces as a non-finite seed bound through the
        // ordinary seed-validation path -- no separate spread check needed
        // here.
        let err = parser::parse_growing("around(3e-4, times=0)").unwrap_err();
        assert!(matches!(err, Error::InvalidSpace(_)), "{err:?}");
        // `times=1` is finite but zero-span (center / 1 == center * 1):
        // caught by the same zero-span rule as any other degenerate seed.
        let err = parser::parse_growing("around(3e-4, times=1)").unwrap_err();
        assert!(matches!(err, Error::InvalidSpace(_)), "{err:?}");
    }

    #[test]
    fn growing_rejects_a_categorical_or_boolean_seed() {
        let err = parser::parse_growing("choice(a, b, open)").unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err:?}");
        let err = parser::parse_growing("bool(open)").unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err:?}");
    }

    #[test]
    fn growing_int_wrong_argument_count_matches_the_closed_message() {
        // The brief's own easy-to-get-wrong case: `int`'s third slot is
        // shared with a bare `log`, so a bad *core* argument count must be
        // reported exactly as `parse` reports it, unaffected by however many
        // growth keywords followed.
        let closed = parser::parse("int(64)").unwrap_err().to_string();
        let growing = parser::parse_growing("int(64, open=up)")
            .unwrap_err()
            .to_string();
        assert_eq!(closed, growing);
    }

    #[test]
    fn render_growing_with_none_matches_display() {
        for spec in [
            "uniform(0, 1)",
            "loguniform(1e-5, 1e-2)",
            "int(2, 512, log)",
            "bool",
            "42",
        ] {
            let dist = parser::parse(spec).unwrap();
            assert_eq!(dsl::render_growing(&dist, None), dist.to_string());
        }
    }

    #[test]
    fn render_growing_orders_open_before_limit_low_before_high() {
        let dist = Distribution::try_new_with_float(0.2, 0.8).unwrap();
        let open = Open::new(dist.clone()).limit(0.0..).limit(..=1.0);
        assert_eq!(
            dsl::render_growing(&dist, Some(&open)),
            "uniform(0.2, 0.8, open, limit=0.., limit=..=1)"
        );
    }

    #[test]
    fn growing_round_trips_through_render_growing() {
        let mut rng = seed::rng_from_seed(0x6e0b_7157);
        for _ in 0..2000 {
            let seed = random_growable_distribution(&mut rng);
            let open = if rng.random_range(0..10_u8) < 7 {
                Some(random_open_for(&mut rng, &seed))
            } else {
                None
            };
            let text = dsl::render_growing(&seed, open.as_ref());
            let parsed = parser::parse_growing(&text).unwrap_or_else(|e| {
                panic!("parse_growing({text:?}) failed for seed {seed:?}, open {open:?}: {e}");
            });
            assert_eq!(
                parsed.distribution, seed,
                "distribution round trip changed via {text:?}"
            );
            assert_eq!(parsed.open, open, "policy round trip changed via {text:?}");
        }
    }

    #[test]
    fn schema_growing_collects_a_policy_only_for_open_parameters() {
        let parsed = parser::parse_schema_growing([
            ("lr", "loguniform(1e-5, 1e-2, open=up, limit=..=1.0)"),
            ("batch", "int(16, 512, step=16)"),
            ("width", "around(256, times=2)"),
        ])
        .unwrap();
        assert_eq!(
            parsed.schema.names().collect::<Vec<_>>(),
            ["lr", "batch", "width"]
        );
        assert!(parsed.policy.get("lr").is_some());
        assert!(parsed.policy.get("batch").is_none());
        assert!(parsed.policy.get("width").is_some());
        assert_eq!(
            parsed.schema.distribution("width"),
            Some(&Distribution::try_new_with_log_float(128.0, 512.0).unwrap())
        );
    }

    #[test]
    fn schema_lines_growing_skips_blanks_and_comments_like_the_closed_version() {
        let parsed = parser::parse_schema_lines_growing([
            "# comment",
            "  ",
            "lr = loguniform(1e-5, 1e-2, open)",
            "epochs = int(1, 16)",
        ])
        .unwrap();
        assert_eq!(parsed.schema.names().collect::<Vec<_>>(), ["lr", "epochs"]);
        assert!(parsed.policy.get("lr").is_some());
        assert!(parsed.policy.get("epochs").is_none());
    }

    #[test]
    fn schema_growing_reports_the_named_param_on_error() {
        let err = parser::parse_schema_growing([("lr", "loguniform(1e-5, 1e-2, open=sideways)")])
            .unwrap_err()
            .to_string();
        assert!(err.contains("lr"), "{err}");

        let err =
            parser::parse_schema_lines_growing(["lr = loguniform(1e-5, 1e-2, open, limit=..1.0)"])
                .unwrap_err()
                .to_string();
        assert!(err.contains("lr"), "{err}");
    }

    // ------------------------------------------------------- fuzz / robustness

    /// Nothing — no adversarial or random byte sequence — makes `parse` panic
    /// or hang. Every input returns `Ok` or a clean `Err`.
    #[test]
    fn parse_is_total_over_adversarial_and_random_input() {
        let adversarial = [
            "",
            " ",
            "(",
            ")",
            "()",
            "((((",
            "))))",
            "uniform(",
            "uniform()",
            "uniform(1",
            "uniform(1,",
            "uniform(1,2,",
            "uniform(1,2,3,4)",
            "uniform(int(0,1),2)",
            "uniform(uniform(uniform(0,1),1),1)",
            "int(1,2,",
            "int(0,1,log,step=2)",
            "int(,)",
            "int(,,)",
            "loguniform(-1,1)",
            "loguniform(1,2,3)",
            "bool(1)",
            "bool(bool)",
            "uniform(nan,1)",
            "uniform(1,inf)",
            "uniform(-inf,inf)",
            "int(1e999,2)",
            "uniform(1e400,2)",
            "int(99999999999999999999999,0)",
            "choice(",
            "choice()",
            "choice(a,,b)",
            "choice(a,a)",
            "=",
            "x=",
            "step=1",
            "STEP=1",
            "Uniform(0,1)",
            "BOOL",
            "log",
            "🦀",
            "uniform(∞)",
            "choice(🦀, 🚀, ✨)",
            "\0\0\0",
            "int(0x1f, 2)",
            "1.2.3",
            "1e1e1",
            "--5",
            "+.",
            ".",
            "1_000",
        ];
        for input in adversarial {
            // A panic here fails the test; we only require that it returns.
            let _ = parser::parse(input);
        }

        // Random strings from a structure-rich charset, plus fully random
        // Unicode scalar values.
        let charset: Vec<char> = "uniloguxchoiceb0123456789.,()= \t-+eE_ntsp🦀"
            .chars()
            .collect();
        let mut rng = seed::rng_from_seed(0x5eed_f0ff);
        for _ in 0..20_000 {
            let len = rng.random_range(0..40_usize);
            let mut s = String::new();
            for _ in 0..len {
                if rng.random_range(0..8_u8) == 0 {
                    // Occasionally splice a fully arbitrary scalar value.
                    let cp = rng.random_range(0..0x11_0000_u32);
                    if let Some(ch) = char::from_u32(cp) {
                        s.push(ch);
                    }
                } else {
                    s.push(charset[rng.random_range(0..charset.len())]);
                }
            }
            let _ = parser::parse(&s);
        }
    }

    // --------------------------------------------------------------- helpers

    /// Draws a random valid distribution of a random kind for the round-trip
    /// property. Every value is chosen so the underlying constructor succeeds
    /// and the shortest-form Display re-parses exactly.
    fn random_distribution(rng: &mut ChaCha8Rng) -> Distribution {
        match rng.random_range(0..10_u8) {
            0 => {
                // fixed int
                let n = rng.random_range(-1_000_000..1_000_000_i64);
                Distribution::try_new_with_int(n, n).unwrap()
            }
            1 => {
                // fixed float
                let x = finite_f64(rng);
                Distribution::try_new_with_float(x, x).unwrap()
            }
            2 => {
                // uniform
                let (low, high) = ordered_pair(rng);
                Distribution::try_new_with_float(low, high).unwrap()
            }
            3 => {
                // loguniform (both bounds strictly positive)
                let a = positive_f64(rng);
                let b = positive_f64(rng);
                let (low, high) = if a <= b { (a, b) } else { (b, a) };
                Distribution::try_new_with_log_float(low, high).unwrap()
            }
            4 => {
                // stepped uniform
                let low = rng.random_range(-100.0..100.0_f64);
                let high = low + rng.random_range(0.0..100.0_f64);
                let step = rng.random_range(0.01..5.0_f64);
                Distribution::try_new_with_stepped_float(low, high, step).unwrap()
            }
            5 => {
                // int
                let a = rng.random_range(-10_000..10_000_i64);
                let b = rng.random_range(-10_000..10_000_i64);
                Distribution::try_new_with_int(a.min(b), a.max(b)).unwrap()
            }
            6 => {
                // stepped int
                let low = rng.random_range(-1000..1000_i64);
                let high = low + rng.random_range(0..1000_i64);
                let step = rng.random_range(1..50_i64);
                Distribution::try_new_with_stepped_int(low, high, step).unwrap()
            }
            7 => {
                // log int (low >= 1)
                let a = rng.random_range(1..100_000_i64);
                let b = rng.random_range(1..100_000_i64);
                Distribution::try_new_with_log_int(a.min(b), a.max(b)).unwrap()
            }
            8 => {
                // choice with distinct labels from a safe charset
                let count = rng.random_range(1..6_usize);
                let mut labels: Vec<String> = Vec::new();
                while labels.len() < count {
                    let label = random_label(rng);
                    if !labels.contains(&label) {
                        labels.push(label);
                    }
                }
                Distribution::try_new_with_categorical_labels(labels).unwrap()
            }
            _ => Distribution::new_with_boolean(),
        }
    }

    /// A finite `f64` covering the whole exponent range, including subnormals.
    fn finite_f64(rng: &mut ChaCha8Rng) -> f64 {
        loop {
            let bits = rng.random::<u64>();
            let value = f64::from_bits(bits);
            if value.is_finite() {
                return value;
            }
        }
    }

    /// A strictly positive finite `f64`.
    fn positive_f64(rng: &mut ChaCha8Rng) -> f64 {
        loop {
            let value = finite_f64(rng).abs();
            if value > 0.0 {
                return value;
            }
        }
    }

    /// Two finite `f64`s, in order.
    fn ordered_pair(rng: &mut ChaCha8Rng) -> (f64, f64) {
        let a = finite_f64(rng);
        let b = finite_f64(rng);
        if a <= b { (a, b) } else { (b, a) }
    }

    /// A non-empty label of safe characters (no whitespace, comma, or parens).
    fn random_label(rng: &mut ChaCha8Rng) -> String {
        const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_";
        let len = rng.random_range(1..7_usize);
        (0..len)
            .map(|_| ALPHABET[rng.random_range(0..ALPHABET.len())] as char)
            .collect()
    }

    /// Draws a random growable seed: the [`Distribution`] kinds
    /// [`Open::validate`] can accept (float or int, always non-zero span) --
    /// [`random_distribution`]'s fixed (kinds 0/1) and categorical/boolean
    /// (kinds 8/9) draws are excluded by retrying.
    fn random_growable_distribution(rng: &mut ChaCha8Rng) -> Distribution {
        loop {
            let d = random_distribution(rng);
            let excluded = match &d {
                Distribution::Float { low, high, .. } => *low == *high,
                Distribution::Int { low, high, .. } => low == high,
                Distribution::Cat { .. } | Distribution::Bool => true,
            };
            if !excluded {
                return d;
            }
        }
    }

    /// Draws a random, always-valid [`Open`] for `seed` -- covering the sides
    /// and limit space the growing DSL can spell (never `factor`/
    /// `max_expansions`: the DSL cannot spell them, so [`dsl::render_growing`]
    /// never needs to round-trip them). Any limit drawn sits strictly outside
    /// `seed`'s own bounds, so `Open::validate`'s "limit excludes the seed"
    /// rule never fires here.
    #[expect(
        clippy::unreachable,
        reason = "seed always comes from `random_growable_distribution`, which never returns \
                  Cat/Bool -- a hard failure here is more informative than a silent fallback \
                  value if that invariant ever changed"
    )]
    fn random_open_for(rng: &mut ChaCha8Rng, seed: &Distribution) -> Open {
        let (low, high) = match seed {
            Distribution::Float { low, high, .. } => (*low, *high),
            Distribution::Int { low, high, .. } => (
                parser::int_literal_to_f64(*low),
                parser::int_literal_to_f64(*high),
            ),
            Distribution::Cat { .. } | Distribution::Bool => {
                unreachable!("random_growable_distribution only returns Float/Int")
            }
        };
        let margin = (high - low).max(1.0);
        let mut open = Open::new(seed.clone());
        match rng.random_range(0..3_u8) {
            0 => {
                open = open.up();
                if rng.random_range(0..2_u8) == 0 {
                    open = open.limit(..=(high + margin));
                }
            }
            1 => {
                open = open.down();
                if rng.random_range(0..2_u8) == 0 {
                    open = open.limit((low - margin)..);
                }
            }
            _ => {
                if rng.random_range(0..2_u8) == 0 {
                    open = open.limit(..=(high + margin));
                }
                if rng.random_range(0..2_u8) == 0 {
                    open = open.limit((low - margin)..);
                }
            }
        }
        open
    }
}
