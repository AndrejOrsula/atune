//! Derive macros for `atune` search spaces.
//!
//! `#[derive(Space)]` maps a named-field configuration struct to the same
//! `SpaceSchema`, `Distribution`, and `Assignment` model as the string DSL.
//! Depend on the `atune` facade, which re-exports the derive and trait. If the
//! dependency is renamed, set `#[space(crate = ::alias)]` on the struct; other
//! `#[space(...)]` options belong on fields.
//!
//! [`Space`]: https://docs.rs/atune/latest/atune/trait.Space.html
//!
//! # The attribute grammar
//!
//! Every field needs at least one `#[space(...)]` attribute. Options may be
//! split across attributes, but duplicates are errors.
//!
//! | Attribute | Field types | Lowers to |
//! |---|---|---|
//! | `#[space(range = LOW..=HIGH)]` | `f32`/`f64`, integers | `Float` / `Int` |
//! | `#[space(log, range = LOW..=HIGH)]` | numeric | logarithmic `Float` / `Int` |
//! | `#[space(range = LOW..=HIGH, step = S)]` | numeric | stepped `Float` / `Int` |
//! | `#[space(range = LOW..=HIGH, open)]` | numeric | open on both sides |
//! | `#[space(range = LOW..=HIGH, open = up/down)]` | numeric | open on one side |
//! | `#[space(range = LOW..=HIGH, open, limit = LOW..=HIGH)]` | numeric | inclusive growth limits |
//! | `#[space(around = CENTRE, times = FACTOR)]` | `f32`/`f64` | multiplicative open seed |
//! | `#[space(around = CENTRE, plus = DELTA)]` | `f32`/`f64` | additive open seed |
//! | `#[space(choices = [A, B, C])]` | integers, enums, other supported types | `Cat` |
//! | `#[space]` | `bool` | `Bool` |
//! | `#[space(fixed)]` or `#[space(fixed = EXPR)]` | any | excluded from schema |
//!
//! Ranges are inclusive. Float fields require float literals and integer fields
//! integer literals. `log` and `step` cannot be combined. `open` may accompany
//! `step`; a `limit` requires `open`, applies only to a growing side, and any
//! upper bound must be inclusive. `around` requires exactly one of `times` or
//! `plus`; it implies `open`, with `times` logarithmic and `plus` linear, and
//! cannot be combined with `range`, `log`, or `step`.
//!
//! `choices` maps values to categorical indices in declaration order and stores
//! each label from its source expression. The type must support equality;
//! encoding a value outside the choices uses index zero, while decoding an
//! invalid index is an error. Bare enum variant enumeration is not supported.
//! A bare `fixed` field decodes from [`Default`]; `fixed = EXPR` supplies the
//! value directly.
//!
//! # Type mapping
//!
//! | Rust field type | Distribution kind |
//! |---|---|
//! | `f32`, `f64` | `Float` |
//! | `i8`…`i64`, `u8`…`u64`, `isize`, `usize` | `Int` |
//! | `bool` | `Bool` |
//! | a `choices = [...]` list | `Cat` |
//!
//! Decoding an integer outside its field type returns an error. `u64` and
//! `usize` encode with saturation rather than wrapping. An `f32` field narrows
//! the stored `f64`; for a closed range, the result is adjusted to stay inside
//! its bounds after rounding. Open-range values beyond the original bounds
//! narrow unchanged.
//!
//! # What is a compile error
//!
//! Malformed attributes produce a spanned [`compile_error!`]:
//!
//! - unknown keys, non-inclusive ranges, repeated options, or a missing field
//!   attribute;
//! - `choices` on a floating-point field; `range` on a boolean or non-numeric
//!   field; or a bare non-boolean field with no `range`, `choices`, or `fixed`;
//! - `log` with `step`, or `fixed` with `range`, `choices`, `log`, or `step`;
//! - `open` on a boolean, choices, or fixed field; `limit` without `open`, on a
//!   closed side, or with an exclusive upper bound;
//! - `around` on a non-float field, with zero or two spreads, or combined with
//!   `range`, `log`, or `step`; `times`/`plus` without `around`;
//! - tuple, unit, or unsupported item types (only named-field structs work).
//!
//! Invalid values such as `low > high`, non-positive log bounds, or non-positive
//! steps return an error from [`Space::schema`], not a panic.
//!
//! [`Space::schema`]: https://docs.rs/atune/latest/atune/trait.Space.html#tymethod.schema

use proc_macro::TokenStream;
use syn::{DeriveInput, parse_macro_input};

mod emit;
mod parse;

/// Derives [`Space`](https://docs.rs/atune/latest/atune/trait.Space.html) for a flat configuration struct.
///
/// See the crate-level documentation for the full attribute grammar and the
/// list of compile-time errors.
#[proc_macro_derive(Space, attributes(space))]
pub fn derive_space(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    emit::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

#[cfg(test)]
mod tests;
