#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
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
//!
//! [`Space`]: https://docs.rs/atune/latest/atune/trait.Space.html
//!
//! # The attribute grammar
//!
//! Every field carries exactly one `#[space(...)]` attribute (a field with no
//! attribute is a compile error, so nothing is silently dropped). The forms:
//!
//! | Attribute | Field types | Lowers to |
//! |---|---|---|
//! | `#[space(range = LOW..=HIGH)]` | `f32`/`f64`, any integer | `Float` / `Int` |
//! | `#[space(log, range = LOW..=HIGH)]` | ditto | logarithmic `Float`/`Int` |
//! | `#[space(range = LOW..=HIGH, step = S)]` | ditto | stepped `Float`/`Int` |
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
//!   with `==`, so a choice field's type must be `PartialEq`. Automatic
//!   enumeration of a bare enum field's variants (the companion
//!   `#[derive(Categorical)]`) is a later slice.
//! - **`fixed`** is a field that is present on the decoded value but **not
//!   tuned**: it is excluded from the schema and never appears in an encoded
//!   point. On `decode` a bare `#[space(fixed)]` takes the field from the
//!   struct's [`Default`] (so the struct must implement `Default`), and
//!   `#[space(fixed = EXPR)]` takes the given expression.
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
use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::punctuated::Punctuated;
use syn::token::Comma;
use syn::{
    Data, DataStruct, DeriveInput, Expr, ExprArray, ExprRange, Field, Fields, FieldsNamed, Meta,
    RangeLimits, Type, parse_macro_input,
};

/// Derives [`Space`](https://docs.rs/atune/latest/atune/trait.Space.html) for a flat configuration struct.
///
/// See the crate-level documentation for the full attribute grammar and the
/// list of compile-time errors.
#[proc_macro_derive(Space, attributes(space))]
pub fn derive_space(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Expands the derive, or returns a spanned error to be rendered as
/// [`compile_error!`].
fn expand(input: &DeriveInput) -> syn::Result<TokenStream2> {
    let fields = named_fields(input)?;
    let plans = fields
        .iter()
        .map(FieldPlan::parse)
        .collect::<syn::Result<Vec<_>>>()?;

    let ident = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let declares = plans.iter().filter_map(FieldPlan::declare);
    let decodes = plans.iter().map(FieldPlan::decode);
    let encodes = plans.iter().filter_map(FieldPlan::encode);

    let default_binding = if plans.iter().any(FieldPlan::needs_struct_default) {
        quote! { let __default = <Self as ::core::default::Default>::default(); }
    } else {
        TokenStream2::new()
    };

    Ok(quote! {
        #[automatically_derived]
        #[allow(
            unused_qualifications,
            clippy::used_underscore_binding,
            clippy::cast_possible_truncation,
            clippy::unnecessary_wraps,
            clippy::too_many_lines,
        )]
        impl #impl_generics ::atune::space::Space for #ident #ty_generics #where_clause {
            fn schema() -> ::atune::Result<::atune::space::SpaceSchema> {
                let mut __schema = ::atune::space::SpaceSchema::empty();
                #( #declares )*
                ::core::result::Result::Ok(__schema)
            }

            fn decode(__assignment: &::atune::space::Assignment) -> ::atune::Result<Self> {
                #default_binding
                ::core::result::Result::Ok(Self {
                    #( #decodes )*
                })
            }

            fn encode(&self) -> ::atune::space::Assignment {
                let mut __params = ::atune::space::Assignment::new();
                #( #encodes )*
                __params
            }
        }
    })
}

/// Extracts the named fields of a struct, or errors for every other shape.
fn named_fields(input: &DeriveInput) -> syn::Result<&Punctuated<Field, Comma>> {
    match &input.data {
        Data::Struct(DataStruct {
            fields: Fields::Named(FieldsNamed { named, .. }),
            ..
        }) => Ok(named),
        Data::Struct(_) => Err(syn::Error::new_spanned(
            &input.ident,
            "#[derive(Space)] requires a struct with named fields (tuple and unit structs are not supported)",
        )),
        Data::Enum(_) => Err(syn::Error::new_spanned(
            &input.ident,
            "#[derive(Space)] cannot be derived for an enum; put the enum in a struct field and annotate it with `#[space(choices = [...])]`",
        )),
        Data::Union(_) => Err(syn::Error::new_spanned(
            &input.ident,
            "#[derive(Space)] cannot be derived for a union",
        )),
    }
}

/// How a fixed field obtains its value on `decode`.
enum FixedSource {
    /// From the struct's [`Default`] (`#[space(fixed)]`).
    StructDefault,
    /// From a provided expression (`#[space(fixed = EXPR)]`).
    Expr(Expr),
}

/// The `i64` ⇆ field-type conversion an integer field needs, chosen so the
/// generated code stays free of `useless_conversion` / `unnecessary_fallible`
/// clippy lints.
enum IntConv {
    /// The field is exactly `i64`; no conversion.
    Identity,
    /// The field widens infallibly to `i64` (`i8`…`i32`, `u8`…`u32`).
    Widening,
    /// The field needs a checked/saturating conversion (`u64`/`usize`/`isize`).
    Checked,
}

/// The lowered plan for one field's kind.
///
/// The variants differ in size (an AST `Expr` is large); this type is built
/// once per field during expansion, so the size difference does not matter.
#[allow(clippy::large_enum_variant)]
enum PlanKind {
    /// A `Float` distribution; `is_f32` narrows on decode.
    Float {
        low: Expr,
        high: Expr,
        log: bool,
        step: Option<Expr>,
        is_f32: bool,
    },
    /// An `Int` distribution over a concrete integer field type.
    Int {
        low: Expr,
        high: Expr,
        log: bool,
        step: Option<Expr>,
        ty: Type,
        conv: IntConv,
    },
    /// A `Bool` distribution.
    Bool,
    /// A `Cat` distribution: labels are choice source text, values are the
    /// choice expressions (mapped to their index).
    Cat {
        labels: Vec<String>,
        values: Vec<Expr>,
    },
    /// A field excluded from the schema.
    Fixed(FixedSource),
}

/// One field's fully-resolved plan.
struct FieldPlan {
    ident: syn::Ident,
    name: String,
    kind: PlanKind,
}

impl FieldPlan {
    /// Parses and validates one field's `#[space(...)]` attribute.
    fn parse(field: &Field) -> syn::Result<Self> {
        let Some(ident) = field.ident.clone() else {
            return Err(syn::Error::new_spanned(
                field,
                "#[derive(Space)] supports only named fields",
            ));
        };
        let raw = RawSpace::parse(field)?;
        if !raw.present {
            return Err(syn::Error::new_spanned(
                &ident,
                format!(
                    "field `{ident}` needs a `#[space(...)]` attribute; use `#[space(fixed)]` for a field that is present but not tuned"
                ),
            ));
        }
        let kind = resolve_kind(&ident, &field.ty, raw)?;
        let name = ident.to_string();
        Ok(Self { ident, name, kind })
    }

    /// `true` if `decode` must materialize the struct's [`Default`].
    fn needs_struct_default(&self) -> bool {
        matches!(self.kind, PlanKind::Fixed(FixedSource::StructDefault))
    }

    /// The `schema()` statement declaring this field, or `None` for a fixed
    /// field.
    fn declare(&self) -> Option<TokenStream2> {
        let name = &self.name;
        let dist = match &self.kind {
            PlanKind::Float {
                low,
                high,
                log,
                step,
                ..
            } => {
                let step = step.as_ref().map_or_else(
                    || quote! { ::core::option::Option::None },
                    |step| quote! { ::core::option::Option::Some(#step) },
                );
                quote! { ::atune::space::Distribution::new_float(#low, #high, #log, #step)? }
            }
            PlanKind::Int {
                low,
                high,
                log,
                step,
                ..
            } => {
                let step = step
                    .as_ref()
                    .map_or_else(|| quote! { 1i64 }, |step| quote! { #step });
                quote! { ::atune::space::Distribution::new_int(#low, #high, #log, #step)? }
            }
            PlanKind::Bool => quote! { ::atune::space::Distribution::boolean() },
            PlanKind::Cat { labels, .. } => {
                quote! { ::atune::space::Distribution::cat_labels([#(#labels),*])? }
            }
            PlanKind::Fixed(_) => return None,
        };
        Some(quote! { __schema.declare(#name, #dist)?; })
    }

    /// The `decode` field initializer (`ident: <expr>,`).
    fn decode(&self) -> TokenStream2 {
        let ident = &self.ident;
        let name = &self.name;
        let value = match &self.kind {
            PlanKind::Float { is_f32: false, .. } => {
                let body = quote! {
                    ::atune::space::ParamValue::F64(__x) => __x,
                };
                decode_match(name, "float", &body)
            }
            PlanKind::Float { is_f32: true, .. } => {
                let body = quote! {
                    ::atune::space::ParamValue::F64(__x) => {
                        let __narrowed = __x as f32;
                        if __x.is_finite() && __narrowed.is_finite() {
                            __narrowed
                        } else {
                            return ::core::result::Result::Err(::atune::Error::OutOfRange {
                                param: ::std::string::String::from(#name),
                                detail: ::std::format!("{} is out of range for `f32`", __x),
                            });
                        }
                    },
                };
                decode_match(name, "float", &body)
            }
            PlanKind::Int {
                conv: IntConv::Identity,
                ..
            } => {
                let body = quote! {
                    ::atune::space::ParamValue::I64(__x) => __x,
                };
                decode_match(name, "integer", &body)
            }
            PlanKind::Int { ty, .. } => {
                let ty_str = quote!(#ty).to_string();
                let body = quote! {
                    ::atune::space::ParamValue::I64(__x) => <#ty as ::core::convert::TryFrom<i64>>::try_from(__x)
                        .map_err(|_| ::atune::Error::OutOfRange {
                            param: ::std::string::String::from(#name),
                            detail: ::std::format!("{} is out of range for `{}`", __x, #ty_str),
                        })?,
                };
                decode_match(name, "integer", &body)
            }
            PlanKind::Bool => {
                let body = quote! {
                    ::atune::space::ParamValue::Bool(__x) => __x,
                };
                decode_match(name, "boolean", &body)
            }
            PlanKind::Cat { values, .. } => {
                let count = values.len();
                let arms = values.iter().enumerate().map(|(index, value)| {
                    let index = u32::try_from(index).unwrap_or(u32::MAX);
                    quote! { #index => #value, }
                });
                let cat = quote! {
                    ::atune::space::ParamValue::Cat(__idx) => match __idx {
                        #( #arms )*
                        __bad => return ::core::result::Result::Err(::atune::Error::OutOfRange {
                            param: ::std::string::String::from(#name),
                            detail: ::std::format!("choice index {} is out of range 0..{}", __bad, #count),
                        }),
                    },
                };
                decode_match(name, "categorical", &cat)
            }
            PlanKind::Fixed(FixedSource::StructDefault) => {
                return quote! { #ident: __default.#ident, };
            }
            PlanKind::Fixed(FixedSource::Expr(expr)) => {
                return quote! { #ident: #expr, };
            }
        };
        quote! { #ident: #value, }
    }

    /// The `encode` statement inserting this field, or `None` for a fixed
    /// field.
    fn encode(&self) -> Option<TokenStream2> {
        let ident = &self.ident;
        let name = &self.name;
        let insert = match &self.kind {
            PlanKind::Float { is_f32: false, .. } => {
                quote! { ::atune::space::ParamValue::F64(self.#ident) }
            }
            PlanKind::Float { is_f32: true, .. } => {
                quote! { ::atune::space::ParamValue::F64(::core::convert::From::from(self.#ident)) }
            }
            PlanKind::Int {
                conv: IntConv::Identity,
                ..
            } => quote! { ::atune::space::ParamValue::I64(self.#ident) },
            PlanKind::Int {
                conv: IntConv::Widening,
                ..
            } => {
                quote! { ::atune::space::ParamValue::I64(::core::convert::From::from(self.#ident)) }
            }
            PlanKind::Int {
                conv: IntConv::Checked,
                ty,
                ..
            } => quote! {
                ::atune::space::ParamValue::I64(
                    <i64 as ::core::convert::TryFrom<#ty>>::try_from(self.#ident).unwrap_or(i64::MAX)
                )
            },
            PlanKind::Bool => quote! { ::atune::space::ParamValue::Bool(self.#ident) },
            PlanKind::Cat { values, .. } => {
                let index = cat_encode_index(ident, values);
                quote! { ::atune::space::ParamValue::Cat(#index) }
            }
            PlanKind::Fixed(_) => return None,
        };
        Some(quote! { __params.insert(#name, #insert); })
    }
}

/// Builds the `decode` block that looks a value up and matches its kind.
fn decode_match(name: &str, kind: &str, value_arm: &TokenStream2) -> TokenStream2 {
    let expected = format!("expected a {kind} value, got {{:?}}");
    quote! {
        {
            let __value = match __assignment.get(#name) {
                ::core::option::Option::Some(__found) => __found,
                ::core::option::Option::None => return ::core::result::Result::Err(::atune::Error::OutOfRange {
                    param: ::std::string::String::from(#name),
                    detail: ::std::string::String::from("not present in the assignment"),
                }),
            };
            match *__value {
                #value_arm
                __other => return ::core::result::Result::Err(::atune::Error::OutOfRange {
                    param: ::std::string::String::from(#name),
                    detail: ::std::format!(#expected, __other),
                }),
            }
        }
    }
}

/// Builds the `encode`-side value-to-index expression for a categorical field.
fn cat_encode_index(ident: &syn::Ident, values: &[Expr]) -> TokenStream2 {
    if values.len() == 1 {
        // The field can only hold the single choice, so its index is `0`.
        return quote! { 0u32 };
    }
    let branches = values.iter().enumerate().map(|(index, value)| {
        let index = u32::try_from(index).unwrap_or(u32::MAX);
        quote! { if self.#ident == #value { #index } }
    });
    // `if … {i} else if … {j} else { 0u32 }`. The final arm is a total
    // fallback for a value outside the choice set (never produced by this
    // `Space`); it deliberately mirrors index `0`.
    quote! { #( #branches else )* { 0u32 } }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "tests may panic on an invalid expansion"
)]
mod tests {
    use super::expand;
    use syn::parse_quote;

    #[test]
    fn f32_decode_rejects_nonfinite_narrowing() {
        let input: syn::DeriveInput = parse_quote! {
            struct Config {
                #[space(range = 0.0..=1.0)]
                value: f32,
            }
        };
        let generated = expand(&input).unwrap().to_string();
        assert!(generated.contains("__narrowed"));
        assert!(generated.contains("is_finite"));
        assert!(generated.contains("OutOfRange"));
    }
}

/// The raw, unvalidated contents of a field's `#[space(...)]` attributes.
#[derive(Default)]
struct RawSpace {
    present: bool,
    log: bool,
    range: Option<(Expr, Expr)>,
    step: Option<Expr>,
    choices: Option<Vec<Expr>>,
    fixed: Option<FixedSource>,
}

impl RawSpace {
    /// Collects every `#[space(...)]` attribute on a field.
    fn parse(field: &Field) -> syn::Result<Self> {
        let mut raw = Self::default();
        for attr in &field.attrs {
            if !attr.path().is_ident("space") {
                continue;
            }
            raw.present = true;
            match &attr.meta {
                Meta::Path(_) => {} // bare `#[space]`
                Meta::List(_) => attr.parse_nested_meta(|meta| raw.absorb(&meta))?,
                Meta::NameValue(_) => {
                    return Err(syn::Error::new_spanned(
                        &attr.meta,
                        "use `#[space(...)]`, not `#[space = ...]`",
                    ));
                }
            }
        }
        Ok(raw)
    }

    /// Absorbs one `key` / `key = value` inside `#[space(...)]`.
    fn absorb(&mut self, meta: &syn::meta::ParseNestedMeta<'_>) -> syn::Result<()> {
        if meta.path.is_ident("log") {
            self.log = true;
            Ok(())
        } else if meta.path.is_ident("range") {
            let range: ExprRange = meta.value()?.parse()?;
            self.range = Some(range_bounds(&range)?);
            Ok(())
        } else if meta.path.is_ident("step") {
            self.step = Some(meta.value()?.parse()?);
            Ok(())
        } else if meta.path.is_ident("choices") {
            let array: ExprArray = meta.value()?.parse()?;
            self.choices = Some(array.elems.into_iter().collect());
            Ok(())
        } else if meta.path.is_ident("fixed") {
            self.fixed = Some(if meta.input.peek(syn::Token![=]) {
                FixedSource::Expr(meta.value()?.parse()?)
            } else {
                FixedSource::StructDefault
            });
            Ok(())
        } else {
            Err(meta.error(
                "unknown `#[space(...)]` key (expected `range`, `log`, `step`, `choices`, or `fixed`)",
            ))
        }
    }
}

/// Extracts the inclusive bounds of a `range = low..=high` attribute.
fn range_bounds(range: &ExprRange) -> syn::Result<(Expr, Expr)> {
    if !matches!(range.limits, RangeLimits::Closed(_)) {
        return Err(syn::Error::new_spanned(
            range,
            "a `#[space(range = ...)]` must be inclusive: write `low..=high`",
        ));
    }
    let low = range.start.as_deref().cloned().ok_or_else(|| {
        syn::Error::new_spanned(range, "`range` needs a lower bound: `low..=high`")
    })?;
    let high = range.end.as_deref().cloned().ok_or_else(|| {
        syn::Error::new_spanned(range, "`range` needs an upper bound: `low..=high`")
    })?;
    Ok((low, high))
}

/// Resolves a validated [`PlanKind`] from a field's type and raw attributes.
fn resolve_kind(ident: &syn::Ident, ty: &Type, raw: RawSpace) -> syn::Result<PlanKind> {
    let kind = TyKind::classify(ty);

    if let Some(source) = raw.fixed {
        if raw.range.is_some() || raw.choices.is_some() || raw.log || raw.step.is_some() {
            return Err(syn::Error::new_spanned(
                ident,
                "`fixed` cannot be combined with `range`, `choices`, `log`, or `step`",
            ));
        }
        return Ok(PlanKind::Fixed(source));
    }

    if let Some(choices) = raw.choices {
        if raw.range.is_some() || raw.log || raw.step.is_some() {
            return Err(syn::Error::new_spanned(
                ident,
                "`choices` cannot be combined with `range`, `log`, or `step`",
            ));
        }
        match kind {
            TyKind::Float { .. } => {
                return Err(syn::Error::new_spanned(
                    ident,
                    "`choices` is not valid on a floating-point field; a categorical over floats has no stable meaning — use `range`",
                ));
            }
            TyKind::Bool => {
                return Err(syn::Error::new_spanned(
                    ident,
                    "a `bool` field is already a two-valued space; drop `choices` and write a bare `#[space]`",
                ));
            }
            _ => {}
        }
        if choices.is_empty() {
            return Err(syn::Error::new_spanned(
                ident,
                "`choices` needs at least one value",
            ));
        }
        let labels = choices.iter().map(label_of).collect();
        return Ok(PlanKind::Cat {
            labels,
            values: choices,
        });
    }

    if let Some((low, high)) = raw.range {
        match kind {
            TyKind::Bool => {
                return Err(syn::Error::new_spanned(
                    ident,
                    "`range` is not valid on a `bool` field; a bool is already a full space — write a bare `#[space]`",
                ));
            }
            TyKind::Other => {
                return Err(syn::Error::new_spanned(
                    ident,
                    "`range` requires a numeric field; a non-numeric field must use `choices` or `fixed`",
                ));
            }
            _ => {}
        }
        if raw.log && raw.step.is_some() {
            return Err(syn::Error::new_spanned(
                ident,
                "`log` and `step` cannot be combined: a logarithmic *and* uniformly stepped grid is ill-defined",
            ));
        }
        return Ok(match kind {
            TyKind::Float { is_f32 } => PlanKind::Float {
                low,
                high,
                log: raw.log,
                step: raw.step,
                is_f32,
            },
            _ => PlanKind::Int {
                low,
                high,
                log: raw.log,
                step: raw.step,
                ty: ty.clone(),
                conv: kind.int_conv(),
            },
        });
    }

    if raw.log || raw.step.is_some() {
        return Err(syn::Error::new_spanned(
            ident,
            "`log` and `step` require a `range`",
        ));
    }

    match kind {
        TyKind::Bool => Ok(PlanKind::Bool),
        _ => Err(syn::Error::new_spanned(
            ident,
            format!(
                "field `{ident}` needs `range`, `choices`, or `fixed` (only a `bool` field may use a bare `#[space]`)"
            ),
        )),
    }
}

/// The label stored in the schema for a categorical choice: its source text
/// with insignificant whitespace removed (`64`, `Optimizer::Adam`).
fn label_of(expr: &Expr) -> String {
    quote!(#expr).to_string().split_whitespace().collect()
}

/// A field type coarsely classified by the distribution it maps to.
enum TyKind {
    Float { is_f32: bool },
    IntIdentity,
    IntWidening,
    IntChecked,
    Bool,
    Other,
}

impl TyKind {
    /// Classifies a field type by the identifier of its last path segment.
    fn classify(ty: &Type) -> Self {
        let Type::Path(path) = ty else {
            return Self::Other;
        };
        let Some(segment) = path.path.segments.last() else {
            return Self::Other;
        };
        match segment.ident.to_string().as_str() {
            "f64" => Self::Float { is_f32: false },
            "f32" => Self::Float { is_f32: true },
            "i64" => Self::IntIdentity,
            "i8" | "i16" | "i32" | "u8" | "u16" | "u32" => Self::IntWidening,
            "u64" | "usize" | "isize" => Self::IntChecked,
            "bool" => Self::Bool,
            _ => Self::Other,
        }
    }

    /// The integer conversion strategy for an already-classified integer type.
    fn int_conv(&self) -> IntConv {
        match self {
            Self::IntWidening => IntConv::Widening,
            Self::IntChecked => IntConv::Checked,
            _ => IntConv::Identity,
        }
    }
}
