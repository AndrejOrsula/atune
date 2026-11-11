//! The string DSL: a compact text notation for a [`Distribution`].
//!
//! This is the **zero-code path** ([two ways to write a space, and a third for
//! configuration files](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/)): any
//! TOML-configured or CLI-driven program becomes tunable by writing a
//! distribution as text, without a Rust type. The same notation is shared by
//! the CLI (`atune run --param lr=loguniform(1e-5,1e-2)`) and external
//! TOML-driven consumers such as Oniro's `oniro_tuning`, so it is **total** — every byte sequence maps to either a
//! [`Distribution`] or a descriptive [`Error`], and nothing here can panic.
//!
//! Everything lowers to the existing [`Distribution`] constructors; the DSL
//! invents no parallel types and duplicates none of their validation — it
//! surfaces the constructors' own errors.
//!
//! # Grammar
//!
//! Whitespace (ASCII or Unicode) between tokens and around arguments is
//! insignificant; spaces inside a choice label are part of the label. Function names
//! and the keywords `bool`, `log`, `step`, `open`, `limit`, `times`, `plus`,
//! `up` and `down` are lower-case and case-sensitive.
//!
//! | Form | Lowers to | Notes |
//! |---|---|---|
//! | `uniform(low, high)` | [`Distribution::try_new_with_float`] | continuous linear float |
//! | `uniform(low, high, step)` | [`Distribution::try_new_with_stepped_float`] | third arg is the step; `step=<v>` is also accepted |
//! | `loguniform(low, high)` | [`Distribution::try_new_with_log_float`] | a log range cannot be stepped |
//! | `int(low, high)` | [`Distribution::try_new_with_int`] | unit-step integer |
//! | `int(low, high, log)` | [`Distribution::try_new_with_log_int`] | the bare keyword `log` |
//! | `int(low, high, step=<n>)` | [`Distribution::try_new_with_stepped_int`] | the step keyword is required for ints |
//! | `choice(a, b, c)` | [`Distribution::try_new_with_categorical_labels`] | labels in order, stable indices |
//! | `bool` | [`Distribution::new_with_boolean`] | also written `bool()` |
//! | `<number>` | a fixed value (see below) | e.g. `0.001`, `42`, `1e-5` |
//!
//! ## Numeric literals
//!
//! A literal is read as an **integer** when it is written with no decimal point
//! and no exponent (`42`, `-7`), and as a **float** otherwise (`0.1`, `1e-5`,
//! `-2.5E3`). This is exactly the "integer vs float inferred from the literal"
//! rule: it decides the *type* of a bare fixed value and of an `int` bound, and
//! it is why `int(2.5, 3)` is rejected (an `int` bound must be an integer
//! literal) while `uniform(0, 1)` is fine (an integer literal is accepted
//! wherever a float is wanted, and widened). Negative numbers and scientific
//! notation are accepted; `NaN` and `inf` literals are **rejected** (they can
//! only ever name an invalid distribution).
//!
//! ## The step syntax
//!
//! The step is written differently for the two numeric kinds, on purpose:
//!
//! - `uniform` takes the step as its **third positional argument**
//!   (`uniform(0, 1, 0.25)`); the explicit `uniform(0, 1, step=0.25)` is
//!   accepted too and means the same thing.
//! - `int` requires the **`step=<n>`** keyword (`int(2, 512, step=4)`), because
//!   an `int`'s third slot is shared with the bare `log` keyword and a bare
//!   number there would read ambiguously.
//!
//! ## Fixed values
//!
//! A bare number is a parameter that is present but **not tuned** — it always
//! takes that one value. It lowers to the degenerate range of the matching
//! numeric kind:
//!
//! - an integer literal `n` → [`Distribution::try_new_with_int(n, n)`](Distribution::try_new_with_int),
//!   which is [single-valued](Distribution::is_single_valued) (the study loop
//!   assigns it without sampling);
//! - a float literal `x` → [`Distribution::try_new_with_float(x, x)`](Distribution::try_new_with_float),
//!   a degenerate *continuous* range. This is **not**
//!   [`is_single_valued`](Distribution::is_single_valued) (a continuous float
//!   reports no cardinality), but its transform pins every unit coordinate to
//!   `x`, so the independent-sampling path returns the constant just the same.
//!   A single-valued float would require a fabricated step, which would then
//!   have to be invented on every round trip; the degenerate continuous range
//!   avoids that and still yields the constant.
//!
//! ## Growing declarations
//!
//! [`parse_growing`], [`parse_schema_growing`] and [`parse_schema_lines_growing`]
//! are a **parallel** set of entry points -- `parse` and its own three callers
//! are untouched -- that accept everything above plus zero or more trailing
//! keyword arguments declaring an [`Open`] growth policy. [`render_growing`] is
//! the counterpart that renders a distribution back through them, since `Open`
//! is deliberately not part of [`Distribution`] and `Display` cannot carry it.
//!
//! | Form | Adds | Notes |
//! |---|---|---|
//! | `<form>, open` | an [`Open`] with [`Sides::Both`] | any form above, plus a bare `open` |
//! | `<form>, open=up` | an [`Open`] with [`Sides::Up`] | only the upper bound may grow |
//! | `<form>, open=down` | an [`Open`] with [`Sides::Down`] | only the lower bound may grow |
//! | `<form>, limit=..=<n>` | a high [`Open::limit`] | inclusive; `..<n>` (exclusive) is rejected |
//! | `<form>, limit=<n>..` | a low [`Open::limit`] | inclusive; the two `limit=` forms combine |
//! | `around(c, times=<n>)` | [`Distribution::try_new_with_log_float`] seed `[c/n, c*n]`, plus an [`Open`] | multiplicative "no idea" declaration |
//! | `around(c, plus=<n>)` | [`Distribution::try_new_with_float`] seed `[c-n, c+n]`, plus an [`Open`] | additive "no idea" declaration |
//!
//! `open`, `open=up`, `open=down` and `limit=<range>` may follow **any** call
//! form above (`uniform`, `loguniform`, `int`) or an `around(...)`, in any
//! combination and any order, after that form's own arguments -- which is why
//! `loguniform(1e-5, 1e-2, open=up, limit=..=1.0)` has four arguments where
//! [`parse`] accepts exactly two. `around` has no closed-form meaning (there is
//! no plain [`Distribution`] for "no idea yet"), so it is recognized only by
//! [`parse_growing`] and always produces a policy, with or without additional
//! `open`/`limit` keywords. `limit` is independently optional per side, exactly
//! as [`Open::limit`] is; setting the same side twice keeps the later value.
//! `around ... times` lowers to a logarithmic seed, which cannot be stepped
//! (compare [`Distribution::try_new_with_log_float`]), so a `step=` keyword after `around`
//! is rejected outright rather than silently accepted.
//!
//! What reaches text is **only** the seed, the sides and the limit -- `factor`
//! and `max_expansions` keep their defaults in text and are reachable only from
//! the [`Open`] builder in Rust.
//!
//! # Round trip
//!
//! [`Distribution`] implements [`Display`](core::fmt::Display) as a
//! human-readable DSL representation. `parse(&d.to_string())` reconstructs an
//! **equal** distribution for every distribution `parse` can produce (a
//! property test in this module asserts it across every kind). Such output is
//! one of the grammar forms above; floats are rendered in the shortest form
//! that round-trips and always carry float syntax where a bare integer would
//! otherwise be re-read as an `int`. Display is not lossless serialization for
//! arbitrary hand-built distributions: choice syntax has no escaping, so empty
//! labels, commas, and leading or trailing whitespace cannot round-trip, and
//! typed choice payloads are omitted. Quotes and backslashes are ordinary
//! label characters, not escape syntax. Use serialization that preserves
//! payloads when those must be retained.
//!
//! [`render_growing`] extends the same guarantee to a growth policy:
//! `parse_growing(&render_growing(&d, open.as_ref()))` reconstructs equal
//! [`GrowingDistribution`] fields for every result `parse_growing` can produce.
//! `render_growing(&d, None)` renders identically to `d.to_string()`,
//! since `Open` -- not [`Distribution`] -- is the only thing it adds.
//!
//! # Whole spaces
//!
//! [`parse_schema`] turns an ordered sequence of `(name, spec)` pairs (a TOML
//! table, a map, CLI `--param` pairs) into a [`SpaceSchema`], preserving
//! declaration order; [`parse_named`] parses a single `name = spec` line; and
//! [`parse_schema_lines`] parses a block of such lines (blank and `#`-comment
//! lines are skipped).
//!
//! [`parse_schema_growing`] and [`parse_schema_lines_growing`] are the growing
//! counterparts: each returns a [`SpacePolicy`] alongside the [`SpaceSchema`],
//! holding one [`Open`] per parameter whose spec carried a growth keyword. A
//! spec with none contributes nothing to the policy, so the returned
//! `SpacePolicy` only ever names parameters that actually declared themselves
//! open.

#[cfg(doc)]
use crate::error::{Error, Result};
#[cfg(doc)]
use crate::space::{Distribution, Open, Sides, SpacePolicy, SpaceSchema};

mod growing_distribution;
mod growing_schema;
mod named_distribution;
mod parser;
mod render;

pub use growing_distribution::GrowingDistribution;
pub use growing_schema::GrowingSchema;
pub use named_distribution::NamedDistribution;
pub use render::render_growing;

/// Parses a DSL spec into a [`Distribution`].
///
/// See the [module documentation](self) for the full grammar. The parse is
/// total: it never panics on any input and always returns either a validated
/// distribution or a descriptive error.
///
/// ```
/// use atune_core::space::{dsl, Distribution};
///
/// assert_eq!(dsl::parse("loguniform(1e-5, 1e-2)")?, Distribution::try_new_with_log_float(1e-5, 1e-2)?);
/// assert_eq!(dsl::parse("int(2, 512, log)")?, Distribution::try_new_with_log_int(2, 512)?);
/// assert_eq!(dsl::parse("int(0, 10, step=2)")?, Distribution::try_new_with_stepped_int(0, 10, 2)?);
/// assert_eq!(dsl::parse("choice(adam, sgd)")?, Distribution::try_new_with_categorical_labels(["adam", "sgd"])?);
/// assert_eq!(dsl::parse("bool")?, Distribution::new_with_boolean());
/// assert_eq!(dsl::parse("42")?, Distribution::try_new_with_int(42, 42)?);            // fixed int
/// assert_eq!(dsl::parse("0.001")?, Distribution::try_new_with_float(0.001, 0.001)?); // fixed float
/// dsl::parse("loguniform(-1, 1)").unwrap_err();
/// # Ok::<(), atune_core::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::InvalidSpace`] with a message naming what was expected and where,
/// for empty input, an unknown function, the wrong argument count, a malformed
/// or non-finite numeric literal, unbalanced parentheses, or any distribution
/// the underlying constructors reject (`low > high`, a non-positive `loguniform`
/// bound, a duplicate categorical label, …).
pub use parser::parse;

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
pub use parser::parse_named;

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
pub use parser::parse_schema;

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
pub use parser::parse_schema_lines;

// ------------------------------------------------------------------- growing

/// Parses a growing DSL spec into a distribution and its optional growth
/// policy.
///
/// The **parallel** entry point that adds `open`, `open=up`, `open=down`,
/// `limit=<range>` and `around(...)` on top of everything [`parse`] already
/// accepts -- see the [module documentation](self) for the full grammar.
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
pub use parser::parse_growing;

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
pub use parser::parse_schema_growing;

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
pub use parser::parse_schema_lines_growing;
