#![forbid(unsafe_code)]
// Google Rust Style Guide: library assertions carry a context string that
// names the broken contract. Clippy exempts test code from this lint.
#![warn(clippy::missing_assert_message)]
//! Procedural macros for `atune`.
//!
//! This crate provides `#[derive(Space)]`, which turns a flat configuration
//! struct into a typed search space ([two ways to write a
//! space](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/)). It is the
//! static, well-lit counterpart of the string DSL: both lower to the *same*
//! `atune_core::space::{SpaceSchema, Distribution, Assignment}` engine — the
//! derive invents no parallel model.
//!
//! Do not depend on this crate directly. The generated code names the `atune`
//! facade (`::atune::…`), which re-exports both the [`Space`] trait and this
//! derive, so a crate using `#[derive(Space)]` must have `atune` in scope.
//! If it is in scope under another name — a dependency renamed in `Cargo.toml`,
//! `tuner = { package = "atune" }` — say so once on the struct:
//! `#[space(crate = ::tuner)]`. That is the only `#[space(...)]` key a struct
//! takes; every key in the table below belongs on a field.
//!
//! [`Space`]: https://docs.rs/atune/latest/atune/trait.Space.html
//!
//! # The attribute grammar
//!
//! Every field carries at least one `#[space(...)]` attribute (a field with no
//! attribute is a compile error, so nothing is silently dropped). Its options
//! may be split across several attributes, but an option given twice is an
//! error. The forms:
//!
//! | Attribute | Field types | Lowers to |
//! |---|---|---|
//! | `#[space(range = LOW..=HIGH)]` | `f32`/`f64`, any integer | `Float` / `Int` |
//! | `#[space(log, range = LOW..=HIGH)]` | ditto | logarithmic `Float`/`Int` |
//! | `#[space(range = LOW..=HIGH, step = S)]` | ditto | stepped `Float`/`Int` |
//! | `#[space(range = LOW..=HIGH, open)]` | numeric | open on both sides |
//! | `#[space(range = LOW..=HIGH, open = up)]` | numeric | open above the seed |
//! | `#[space(range = LOW..=HIGH, open = down)]` | numeric | open below the seed |
//! | `#[space(range = LOW..=HIGH, open, limit = LOW..=HIGH)]` | numeric | open with inclusive growth limits |
//! | `#[space(around = CENTRE, times = FACTOR)]` | `f32`/`f64` | multiplicative open seed |
//! | `#[space(around = CENTRE, plus = DELTA)]` | `f32`/`f64` | additive open seed |
//! | `#[space(choices = [A, B, C])]` | any integer, an enum, … | `Cat` (value ↔ index) |
//! | `#[space]` | `bool` only | `Bool` |
//! | `#[space(fixed)]` | any | *excluded from the schema* |
//! | `#[space(fixed = EXPR)]` | any | *excluded from the schema* |
//!
//! - **`range`** is always **inclusive** (`low..=high`). Float ranges take
//!   float literals (`1e-5..=1e-2`), integer ranges take integer literals
//!   (`1..=16`); a mismatched literal is a plain type error from the generated
//!   constructor call.
//! - **`log` and `step` cannot be combined** (a logarithmic *and* uniformly
//!   stepped grid is ill-defined — Optuna rejects it too).
//! - **`choices`** maps the listed values to categorical indices in order: the
//!   labels stored in the schema are the source text of each choice
//!   (`64`, `Optimizer::Adam`, …), so an enum is expressed as
//!   `#[space(choices = [Enum::A, Enum::B])]`. `encode` finds a value's index
//!   with `==`, so a choice field's type must be `PartialEq`. If the field
//!   contains a value outside the listed choices, `encode` uses choice index
//!   `0`; `decode` rejects an index outside the list. Automatic
//!   enumeration of a bare enum field's variants (the companion
//!   `#[derive(Categorical)]`) is not implemented.
//! - **`fixed`** is a field that is present on the decoded value but **not
//!   tuned**: it is excluded from the schema and never appears in an encoded
//!   point. On `decode` a bare `#[space(fixed)]` takes the field from the
//!   struct's [`Default`] (so the struct must implement `Default`), and
//!   `#[space(fixed = EXPR)]` takes the given expression.
//! - **`open`** opts a numeric `range` into growth. Bare `open` grows both
//!   sides; `open = up` or `open = down` grows only that side. It may accompany
//!   `step`. `limit` optionally caps either growing side and accepts `low..`,
//!   `..=high`, or `low..=high`; any upper bound must be inclusive. A limit on a
//!   side closed by `open = up`/`down` is rejected, as is `limit` without
//!   `open`.
//! - **`around`** declares a floating-point seed by centre and exactly one
//!   spread: `times = FACTOR` for multiplicative growth or `plus = DELTA` for
//!   additive growth. Bare `open` is implied; `open = up`/`down` and `limit`
//!   refine it. `times` implies a logarithmic seed, while `plus` implies a
//!   linear seed. `around` cannot be combined with `range`, `log`, or `step`.
//!   `times` and `plus` are only valid with `around`, and cannot both be given.
//!
//! # Type mapping
//!
//! | Rust field type | Distribution kind |
//! |---|---|
//! | `f32`, `f64` | `Float` |
//! | `i8`…`i64`, `u8`…`u64`, `isize`, `usize` | `Int` |
//! | `bool` | `Bool` |
//! | a `choices = [...]` list (integers, enum variants) | `Cat` |
//!
//! An integer that does not fit its field type on `decode` (for example a
//! stored `-1` for a `u32` field) is a clean `Err`, never a panic. `encode`
//! is total: an integer field wider than `i64` (only `u64`/`usize`) saturates
//! rather than wrapping — a value HPO ranges never reach.
//!
//! An `f32` field narrows the stored `f64` on `decode`. For a `range` field,
//! a stored value inside `LOW..=HIGH` that would round past a bound becomes
//! the adjacent `f32` inside it, so the decoded value stays inside the
//! declared range; a value an `open` range reached by growing past a declared
//! bound narrows unchanged.
//!
//! # What is a compile error
//!
//! Malformed *attributes* are rejected at compile time with a spanned
//! [`compile_error!`], never a panic in the macro:
//!
//! - an unknown key (`#[space(foo = 1)]`);
//! - a non-inclusive range (`#[space(range = 0..1)]`);
//! - `choices` on a floating-point field, or `range` on a `bool` field;
//! - `range` on a non-numeric field, or a bare non-`bool` field with no
//!   `range`/`choices`/`fixed`;
//! - `log` and `step` together, or `fixed` combined with any of
//!   `range`/`choices`/`log`/`step`;
//! - `open` on a `bool`, choices, or fixed field; `limit` without `open`, or a
//!   limit on a closed side; an upper `limit` bound written exclusively;
//! - `around` on a non-float field, without exactly one of `times`/`plus`, or
//!   combined with `range`/`log`/`step`; `times`/`plus` without `around`;
//! - any option repeated, including across multiple field attributes;
//! - a field with no `#[space(...)]` attribute at all;
//! - a tuple struct, unit struct, enum or union (only named-field structs).
//!
//! Malformed *values* (`low > high`, a logarithmic range with a non-positive
//! lower bound, a non-positive step, …) are surfaced at run time as an `Err`
//! from [`Space::schema`], because they flow through the fallible
//! `Distribution` constructors and a library path must not panic.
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
mod tests {
    use super::{emit, parse};
    use syn::parse_quote;

    #[test]
    fn choice_labels_preserve_literal_whitespace_and_normalize_non_literals() {
        let spaced: syn::Expr = parse_quote! { "a b" };
        let tabbed: syn::Expr = parse_quote! { r"a	b" };
        let compact: syn::Expr = parse_quote! { "ab" };

        let spaced_label = parse::label_of(&spaced);
        let tabbed_label = parse::label_of(&tabbed);
        let compact_label = parse::label_of(&compact);
        assert_eq!(spaced_label, "\"a b\"");
        assert_ne!(spaced_label, compact_label);
        assert_ne!(tabbed_label, compact_label);

        let integer: syn::Expr = parse_quote! { 64 };
        let path: syn::Expr = parse_quote! { Optimizer :: Adam };
        assert_eq!(parse::label_of(&integer), "64");
        assert_eq!(parse::label_of(&path), "Optimizer::Adam");
    }

    #[test]
    fn tab_characters_inside_literal_tokens_are_preserved() {
        let tabbed_source = format!(r#"r"a{}b""#, '\t');
        let tabbed: syn::Expr = syn::parse_str(&tabbed_source).unwrap();
        let compact: syn::Expr = parse_quote! { r"ab" };
        let tabbed_label = parse::label_of(&tabbed);

        assert!(
            tabbed_label.contains('\t'),
            "tab literal lost its tab: {tabbed_label:?}"
        );
        assert_ne!(tabbed_label, parse::label_of(&compact));
    }

    #[test]
    fn f32_decode_rejects_nonfinite_narrowing() {
        let input: syn::DeriveInput = parse_quote! {
            struct Config {
                #[space(range = 0.0..=1.0)]
                value: f32,
            }
        };
        let generated = emit::expand(&input).unwrap().to_string();
        assert!(generated.contains("__narrowed"));
        assert!(generated.contains("is_finite"));
        assert!(generated.contains("OutOfRange"));
    }

    #[test]
    fn f32_decode_clamps_only_inside_the_declared_bounds() {
        let input: syn::DeriveInput = parse_quote! {
            struct Config {
                #[space(range = 0.7..=0.99999999)]
                value: f32,
            }
        };
        let generated = emit::expand(&input).unwrap().to_string();
        assert!(generated.contains("let __low : f64 = 0.7"), "{generated}");
        assert!(generated.contains("let __high : f64 = 0.99999999"));
        assert!(generated.contains("__low <= __x && __x <= __high && __wide > __high"));
        assert!(generated.contains("__narrowed . next_down ()"));
        assert!(generated.contains("__narrowed . next_up ()"));
    }

    #[test]
    fn generated_schema_uses_the_current_distribution_constructors() {
        let input: syn::DeriveInput = parse_quote! {
            struct Config {
                #[space(range = 0.0..=1.0)]
                value: f64,
                #[space(log, range = 1.0..=8.0)]
                logarithmic: f64,
                #[space(range = 1..=8)]
                count: i64,
                #[space(log, range = 1..=8)]
                logarithmic_count: i64,
                #[space]
                enabled: bool,
                #[space(choices = [1, 2])]
                choice: i32,
                #[space(around = 1.0, times = 2.0)]
                growing: f64,
            }
        };
        let generated = emit::expand(&input).unwrap().to_string();
        for constructor in [
            "try_new_with_float_options",
            "try_new_with_int_options",
            "new_with_boolean",
            "try_new_with_categorical_labels",
        ] {
            assert!(
                generated.contains(constructor),
                "missing {constructor}: {generated}"
            );
        }
        for scale in ["Scale :: Linear", "Scale :: Log"] {
            assert!(generated.contains(scale), "missing {scale}: {generated}");
        }
        for constructor in ["SpaceSchema :: new", "Open :: new_with_around"] {
            assert!(
                generated.contains(constructor),
                "missing {constructor}: {generated}"
            );
        }
        assert!(
            !generated.contains(", false ,") && !generated.contains(", true ,"),
            "distribution options must emit Scale variants, not Boolean flags: {generated}"
        );
        for legacy in [
            "Distribution :: new_float",
            "Distribution :: new_int",
            "Distribution :: boolean",
            "Distribution :: cat_labels",
            "SpaceSchema :: empty",
            "Open :: around",
        ] {
            assert!(!generated.contains(legacy), "legacy {legacy}: {generated}");
        }
    }

    /// The message a rejected struct produces, as the user would read it.
    fn rejection(input: &syn::DeriveInput) -> String {
        emit::expand(input)
            .expect_err("this struct must not expand")
            .to_string()
    }

    #[test]
    fn the_facade_is_named_once_and_reached_through_an_alias() {
        // The property that makes the escape hatch below a one-line change
        // rather than a rewrite: the generated body says `__atune`, and the
        // single `use` at the top is what binds it.
        let input: syn::DeriveInput = parse_quote! {
            struct Config {
                #[space(range = 0.0..=1.0)]
                value: f64,
            }
        };
        let generated = emit::expand(&input).unwrap().to_string();
        assert_eq!(
            generated.matches(":: atune").count(),
            1,
            "exactly one mention of the facade, in the alias: {generated}"
        );
        assert!(
            generated.contains("use :: atune as __atune"),
            "and it is the alias binding: {generated}"
        );
    }

    #[test]
    fn a_renamed_dependency_is_reachable_through_the_crate_attribute() {
        // `tuner = { package = "atune" }` in a downstream `Cargo.toml` makes
        // `::atune` a name that does not resolve, and the derive has no way to
        // learn the new one on its own.
        let input: syn::DeriveInput = parse_quote! {
            #[space(crate = ::tuner)]
            struct Config {
                #[space(range = 0.0..=1.0)]
                value: f64,
            }
        };
        let generated = emit::expand(&input).unwrap().to_string();
        assert!(
            generated.contains("use :: tuner as __atune"),
            "the override is what the alias binds: {generated}"
        );
        assert!(
            !generated.contains(":: atune ::"),
            "and nothing still reaches the default path: {generated}"
        );
    }

    #[test]
    fn a_container_attribute_other_than_crate_is_refused_by_name() {
        let input: syn::DeriveInput = parse_quote! {
            #[space(range = 0.0..=1.0)]
            struct Config {
                #[space(range = 0.0..=1.0)]
                value: f64,
            }
        };
        assert!(
            rejection(&input).contains("the only `#[space(...)]` key on a struct is `crate`"),
            "a field key on the struct says so rather than being ignored: {}",
            rejection(&input)
        );
    }

    // The messages below are a public surface: they are what a user sees when
    // the derive rejects their struct, and nothing else in the tree compiles a
    // rejected struct to check them. Pinned by text, so rewording one is a
    // deliberate edit rather than a silent change to the worst moment of using
    // this macro.

    #[test]
    fn a_non_struct_shape_is_rejected_with_the_way_out_named() {
        // Each shape gets its own way out rather than one generic refusal, and
        // that is the part worth keeping: a user who wrote an enum wants to be
        // told about `choices`, not about named-field structs in the abstract.
        let enum_input: syn::DeriveInput = parse_quote! {
            enum Config { A, B }
        };
        assert!(
            rejection(&enum_input).contains("`#[space(choices = [...])]`"),
            "an enum is pointed at the attribute that does accept it: {}",
            rejection(&enum_input)
        );
        let tuple_input: syn::DeriveInput = parse_quote! {
            struct Config(#[space(range = 0.0..=1.0)] f64);
        };
        assert!(
            rejection(&tuple_input).contains("named"),
            "a tuple struct is told fields must be named: {}",
            rejection(&tuple_input)
        );
    }

    #[test]
    fn a_field_with_no_attribute_is_rejected_rather_than_dropped() {
        let input: syn::DeriveInput = parse_quote! {
            struct Config {
                #[space(range = 0.0..=1.0)]
                tuned: f64,
                forgotten: f64,
            }
        };
        let message = rejection(&input);
        assert!(
            message.contains("#[space"),
            "the message names the attribute that is missing: {message}"
        );
    }

    #[test]
    fn an_unknown_key_lists_the_keys_that_exist() {
        let input: syn::DeriveInput = parse_quote! {
            struct Config {
                #[space(foo = 1)]
                value: f64,
            }
        };
        let message = rejection(&input);
        for key in [
            "range", "log", "step", "choices", "fixed", "open", "limit", "around", "times", "plus",
        ] {
            assert!(
                message.contains(key),
                "the message offers `{key}` instead of only refusing: {message}"
            );
        }
    }

    #[test]
    fn duplicate_field_options_are_rejected_instead_of_overwritten() {
        let cases: [syn::DeriveInput; 11] = [
            parse_quote! { struct C { #[space(range = 0.0..=1.0, range = 2.0..=3.0)] value: f64, } },
            parse_quote! { struct C { #[space(choices = [1, 2], choices = [3, 4])] value: i32, } },
            parse_quote! { struct C { #[space(range = 0..=10, step = 2, step = 3)] value: i32, } },
            parse_quote! { struct C { #[space(range = 0.0..=1.0, log, log)] value: f64, } },
            parse_quote! { struct C { #[space(fixed = 1, fixed = 2)] value: i32, } },
            parse_quote! { struct C { #[space(range = 0.0..=1.0, open = up, open = down)] value: f64, } },
            parse_quote! { struct C { #[space(range = 0.0..=1.0, open, limit = ..=2.0, limit = ..=3.0)] value: f64, } },
            parse_quote! { struct C { #[space(around = 1.0, around = 2.0, times = 2.0)] value: f64, } },
            parse_quote! { struct C { #[space(around = 1.0, times = 2.0, times = 3.0)] value: f64, } },
            parse_quote! { struct C { #[space(around = 1.0, plus = 2.0, plus = 3.0)] value: f64, } },
            parse_quote! { struct C { #[space(range = 0.0..=1.0)] #[space(range = 2.0..=3.0)] value: f64, } },
        ];

        for input in cases {
            let message = rejection(&input);
            assert!(
                message.contains("duplicate") || message.contains("more than once"),
                "expected a duplicate-option diagnostic, got: {message}"
            );
        }
    }

    #[test]
    fn distinct_options_may_be_split_across_field_attributes() {
        let input: syn::DeriveInput = parse_quote! {
            struct Config {
                #[space(range = 0.0..=1.0)]
                #[space(step = 0.25, open = up)]
                value: f64,
            }
        };
        emit::expand(&input).expect("distinct field options across attributes remain supported");
    }

    /// The rejected openness combinations, each with a spanned
    /// `compile_error!` — including the ones an implementer would not think
    /// to add, plus the `around` family's own arity rules. The one *legal*
    /// combination that is easy to over-restrict (`open` with `step`) is
    /// asserted at the end.
    #[test]
    fn the_open_family_rejections_each_name_their_reason() {
        let cases: [(syn::DeriveInput, &str); 10] = [
            (
                parse_quote! { struct C { #[space(open)] flag: bool, } },
                "cannot grow",
            ),
            (
                parse_quote! { struct C { #[space(choices = ["a", "b"], open)] pick: String, } },
                "cannot grow",
            ),
            (
                parse_quote! { struct C { #[space(fixed, open)] pinned: f64, } },
                "`fixed`",
            ),
            (
                parse_quote! { struct C { #[space(around = 3e-4, range = 1e-5..=1e-2, times = 10.0)] lr: f64, } },
                "two ways of saying the same seed",
            ),
            (
                parse_quote! { struct C { #[space(range = 1e-5..=1e-2, open = up, limit = 1e-8..)] lr: f64, } },
                "contradicts `open = up`",
            ),
            (
                parse_quote! { struct C { #[space(range = 1e-5..=1e-2, limit = ..=1.0)] lr: f64, } },
                "`limit` without `open`",
            ),
            (
                parse_quote! { struct C { #[space(around = 3e-4, times = 10.0, log)] lr: f64, } },
                "already implies",
            ),
            (
                parse_quote! { struct C { #[space(around = 3e-4, times = 10.0, step = 0.1)] lr: f64, } },
                "`step` cannot be combined",
            ),
            (
                parse_quote! { struct C { #[space(around = 3e-4)] lr: f64, } },
                "needs its spread",
            ),
            (
                parse_quote! { struct C { #[space(range = 1..=512, times = 2.0)] width: i64, } },
                "`around`'s spread",
            ),
        ];
        for (input, expected) in cases {
            let message = rejection(&input);
            assert!(
                message.contains(expected),
                "expected the rejection to mention `{expected}`, got: {message}"
            );
        }

        // Legal: an open *stepped* range — growth handles stepped supports, so
        // the derive must not over-restrict it by symmetry with `around`.
        let stepped_open: syn::DeriveInput = parse_quote! {
            struct C {
                #[space(range = 0.0..=1.0, step = 0.25, open = up)]
                q: f64,
            }
        };
        emit::expand(&stepped_open).expect("an open stepped range is legal");
    }

    #[test]
    fn an_exclusive_range_is_rejected_with_the_inclusive_form_shown() {
        let input: syn::DeriveInput = parse_quote! {
            struct Config {
                #[space(range = 0.0..1.0)]
                value: f64,
            }
        };
        assert!(
            rejection(&input).contains("low..=high"),
            "the message shows the form to write: {}",
            rejection(&input)
        );
    }

    #[test]
    fn the_name_value_spelling_of_the_attribute_is_corrected() {
        let input: syn::DeriveInput = parse_quote! {
            struct Config {
                #[space = 1]
                value: f64,
            }
        };
        assert!(
            rejection(&input).contains("use `#[space(...)]`, not `#[space = ...]`"),
            "{}",
            rejection(&input)
        );
    }
}
