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
//!   `#[derive(Categorical)]`) is not implemented.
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
use proc_macro2::{Delimiter, TokenStream as TokenStream2, TokenTree};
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
    let krate = crate_path(input)?;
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
    let policies: Vec<TokenStream2> = plans.iter().filter_map(FieldPlan::policy_insert).collect();
    // `policy()` is generated only when a field opts in, so a derive without
    // `open`/`around` expands to exactly the tokens it always has and takes
    // the trait's empty default.
    let policy_fn = if policies.is_empty() {
        TokenStream2::new()
    } else {
        quote! {
            fn policy() -> __atune::Result<__atune::space::SpacePolicy> {
                let mut __policy = __atune::space::SpacePolicy::new();
                #( #policies )*
                ::core::result::Result::Ok(__policy)
            }
        }
    };

    let default_binding = if plans.iter().any(FieldPlan::needs_struct_default) {
        quote! { let __default = <Self as ::core::default::Default>::default(); }
    } else {
        TokenStream2::new()
    };

    // Every generated path goes through the `__atune` alias bound right here,
    // so the facade is named in exactly ONE place. The wrapping `const _` is
    // what makes that legal without leaking the alias into the caller's module:
    // an `impl` inside a const item is a normal item, and the `use` dies with
    // the block.
    Ok(quote! {
        const _: () = {
            use #krate as __atune;

            #[automatically_derived]
            #[allow(
                unused_qualifications,
                clippy::used_underscore_binding,
                clippy::cast_possible_truncation,
                clippy::unnecessary_wraps,
                clippy::too_many_lines,
                reason = "generated for the caller's struct: whether each lint fires depends on \
                          its fields, so an `expect` would be unfulfilled for some structs"
            )]
            impl #impl_generics __atune::space::Space for #ident #ty_generics #where_clause {
                fn schema() -> __atune::Result<__atune::space::SpaceSchema> {
                    let mut __schema = __atune::space::SpaceSchema::empty();
                    #( #declares )*
                    ::core::result::Result::Ok(__schema)
                }

                fn decode(__assignment: &__atune::space::Assignment) -> __atune::Result<Self> {
                    #default_binding
                    ::core::result::Result::Ok(Self {
                        #( #decodes )*
                    })
                }

                fn encode(&self) -> __atune::space::Assignment {
                    let mut __params = __atune::space::Assignment::new();
                    #( #encodes )*
                    __params
                }

                #policy_fn
            }
        };
    })
}

/// The path the generated code reaches the facade through.
///
/// Defaults to `::atune`, which is right for every ordinary user: the facade
/// re-exports both this derive and the `Space` trait it implements.
///
/// `#[space(crate = some::path)]` on the **struct** overrides it, for the two
/// situations where `::atune` is not a name that resolves — a dependency renamed
/// in `Cargo.toml` (`tuner = { package = "atune" }`), and code generated inside
/// the facade's own tree. Without the escape hatch the derive is simply
/// unusable in both, with a "failed to resolve: use of unresolved crate
/// `atune`" that names a crate the user never wrote.
fn crate_path(input: &DeriveInput) -> syn::Result<syn::Path> {
    let mut path: Option<syn::Path> = None;
    for attr in &input.attrs {
        if !attr.path().is_ident("space") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            if !meta.path.is_ident("crate") {
                // Deliberately narrow: a *container* `#[space(...)]` has exactly
                // one key. Naming the field-level keys here would suggest they
                // do something on a struct, and they do not.
                return Err(meta.error(
                    "the only `#[space(...)]` key on a struct is `crate` (every other key \
                     belongs on a field)",
                ));
            }
            if path.is_some() {
                return Err(meta.error("`#[space(crate = ...)]` is given more than once"));
            }
            path = Some(meta.value()?.parse()?);
            Ok(())
        })?;
    }
    Ok(path.unwrap_or_else(|| syn::parse_quote!(::atune)))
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
#[expect(
    clippy::large_enum_variant,
    reason = "built once per field during expansion; boxing the `Expr` variants buys nothing"
)]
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
    /// A float field declared by centre and spread (`around`): the
    /// seed distribution is *computed* by [`Open::around`] at schema time,
    /// so the derive stores the ingredients rather than bounds.
    Around { is_f32: bool },
}

/// A field's growth declaration (`open` / `around` / `limit`), carried
/// beside its [`PlanKind`] because openness never changes how a value is
/// decoded or encoded — only what `policy()` reports and how `schema()`
/// seeds an `around` field.
struct Openness {
    sides: SidesSpec,
    limit: (Option<Expr>, Option<Expr>),
    around: Option<AroundPlan>,
}

/// The `around = centre` ingredients.
struct AroundPlan {
    center: Expr,
    spread: SpreadPlan,
}

/// Exactly one of `times = …` / `plus = …` (multiplicative or additive spread).
enum SpreadPlan {
    Times(Expr),
    Plus(Expr),
}

/// One field's fully-resolved plan.
struct FieldPlan {
    ident: syn::Ident,
    name: String,
    kind: PlanKind,
    openness: Option<Openness>,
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
        let mut raw = RawSpace::parse(field)?;
        if !raw.present {
            return Err(syn::Error::new_spanned(
                &ident,
                format!(
                    "field `{ident}` needs a `#[space(...)]` attribute; use `#[space(fixed)]` for a field that is present but not tuned"
                ),
            ));
        }
        let openness = resolve_openness(&ident, &field.ty, &mut raw)?;
        let kind = if let Some(Openness {
            around: Some(_), ..
        }) = &openness
        {
            match TyKind::classify(&field.ty) {
                TyKind::Float { is_f32 } => PlanKind::Around { is_f32 },
                _ => {
                    return Err(syn::Error::new_spanned(
                        &ident,
                        "`around` declares a continuous float seed; use `range = low..=high` with `open` for an integer field",
                    ));
                }
            }
        } else {
            resolve_kind(&ident, &field.ty, raw)?
        };
        if openness.is_some()
            && matches!(
                kind,
                PlanKind::Bool | PlanKind::Cat { .. } | PlanKind::Fixed(_)
            )
        {
            return Err(syn::Error::new_spanned(
                &ident,
                match kind {
                    PlanKind::Fixed(_) => {
                        "`open` cannot be combined with `fixed`: a fixed field is not sampled at all"
                    }
                    _ => {
                        "`open` is not valid on a `bool` or `choices` field: a categorical cannot grow (adding a choice is a different parameter)"
                    }
                },
            ));
        }
        let name = ident.to_string();
        Ok(Self {
            ident,
            name,
            kind,
            openness,
        })
    }

    /// `true` if `decode` must materialize the struct's [`Default`].
    fn needs_struct_default(&self) -> bool {
        matches!(self.kind, PlanKind::Fixed(FixedSource::StructDefault))
    }

    /// The `schema()` statement declaring this field, or `None` for a fixed
    /// field.
    fn declare(&self) -> Option<TokenStream2> {
        let name = &self.name;
        let Some(dist) = self.dist_tokens() else {
            // `Fixed` declares nothing; `Around` declares the seed its own
            // `Open` computes, so schema and policy cannot drift.
            if !matches!(self.kind, PlanKind::Around { .. }) {
                return None;
            }
            let open = self.open_tokens()?;
            return Some(quote! {
                {
                    let __open = #open;
                    __schema.declare(#name, __open.seed().clone())?;
                }
            });
        };
        Some(quote! { __schema.declare(#name, #dist)?; })
    }

    /// The `Distribution` constructor tokens for a range/choices/bool field —
    /// `None` for `Fixed` (no declaration) and `Around` (seed computed by
    /// [`Open::around`], see `declare`).
    fn dist_tokens(&self) -> Option<TokenStream2> {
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
                quote! { __atune::space::Distribution::new_float(#low, #high, #log, #step)? }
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
                quote! { __atune::space::Distribution::new_int(#low, #high, #log, #step)? }
            }
            PlanKind::Bool => quote! { __atune::space::Distribution::boolean() },
            PlanKind::Cat { labels, .. } => {
                quote! { __atune::space::Distribution::cat_labels([#(#labels),*])? }
            }
            PlanKind::Fixed(_) | PlanKind::Around { .. } => return None,
        };
        Some(dist)
    }

    /// The `Open` builder expression for this field, or `None` when it is
    /// closed — shared by `schema()`'s `around` seeding and `policy()`.
    fn open_tokens(&self) -> Option<TokenStream2> {
        let openness = self.openness.as_ref()?;
        let base = if let Some(AroundPlan { center, spread }) = &openness.around {
            let spread = match spread {
                SpreadPlan::Times(times) => quote! { __atune::space::Spread::Times(#times) },
                SpreadPlan::Plus(plus) => quote! { __atune::space::Spread::Plus(#plus) },
            };
            quote! { __atune::space::Open::around(#center, #spread) }
        } else {
            let dist = self.dist_tokens()?;
            quote! { __atune::space::Open::new(#dist) }
        };
        let sides = match openness.sides {
            SidesSpec::Up => quote! { .up() },
            SidesSpec::Down => quote! { .down() },
            SidesSpec::Both => TokenStream2::new(),
        };
        let low = openness
            .limit
            .0
            .as_ref()
            .map_or_else(TokenStream2::new, |low| {
                quote! { .limit(#low..) }
            });
        let high = openness
            .limit
            .1
            .as_ref()
            .map_or_else(TokenStream2::new, |high| quote! { .limit(..=#high) });
        Some(quote! { #base #sides #low #high })
    }

    /// The `policy()` statement declaring this field open, or `None` for a
    /// closed field.
    fn policy_insert(&self) -> Option<TokenStream2> {
        self.openness.as_ref()?;
        let name = &self.name;
        let open = self.open_tokens()?;
        Some(quote! { __policy = __policy.insert(#name, #open)?; })
    }

    /// The `decode` field initializer (`ident: <expr>,`).
    fn decode(&self) -> TokenStream2 {
        let ident = &self.ident;
        let name = &self.name;
        let value = match &self.kind {
            PlanKind::Float { is_f32: false, .. } | PlanKind::Around { is_f32: false } => {
                let body = quote! {
                    __atune::space::ParamValue::F64(__x) => __x,
                };
                decode_match(name, "float", &body)
            }
            PlanKind::Float { is_f32: true, .. } | PlanKind::Around { is_f32: true } => {
                let body = quote! {
                    __atune::space::ParamValue::F64(__x) => {
                        let __narrowed = __x as f32;
                        if __x.is_finite() && __narrowed.is_finite() {
                            __narrowed
                        } else {
                            return ::core::result::Result::Err(__atune::Error::OutOfRange {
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
                    __atune::space::ParamValue::I64(__x) => __x,
                };
                decode_match(name, "integer", &body)
            }
            PlanKind::Int { ty, .. } => {
                let ty_str = quote!(#ty).to_string();
                let body = quote! {
                    __atune::space::ParamValue::I64(__x) => <#ty as ::core::convert::TryFrom<i64>>::try_from(__x)
                        .map_err(|_| __atune::Error::OutOfRange {
                            param: ::std::string::String::from(#name),
                            detail: ::std::format!("{} is out of range for `{}`", __x, #ty_str),
                        })?,
                };
                decode_match(name, "integer", &body)
            }
            PlanKind::Bool => {
                let body = quote! {
                    __atune::space::ParamValue::Bool(__x) => __x,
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
                    __atune::space::ParamValue::Cat(__idx) => match __idx {
                        #( #arms )*
                        __bad => return ::core::result::Result::Err(__atune::Error::OutOfRange {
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
            PlanKind::Float { is_f32: false, .. } | PlanKind::Around { is_f32: false } => {
                quote! { __atune::space::ParamValue::F64(self.#ident) }
            }
            PlanKind::Float { is_f32: true, .. } | PlanKind::Around { is_f32: true } => {
                quote! { __atune::space::ParamValue::F64(::core::convert::From::from(self.#ident)) }
            }
            PlanKind::Int {
                conv: IntConv::Identity,
                ..
            } => quote! { __atune::space::ParamValue::I64(self.#ident) },
            PlanKind::Int {
                conv: IntConv::Widening,
                ..
            } => {
                quote! { __atune::space::ParamValue::I64(::core::convert::From::from(self.#ident)) }
            }
            PlanKind::Int {
                conv: IntConv::Checked,
                ty,
                ..
            } => quote! {
                __atune::space::ParamValue::I64(
                    <i64 as ::core::convert::TryFrom<#ty>>::try_from(self.#ident).unwrap_or(i64::MAX)
                )
            },
            PlanKind::Bool => quote! { __atune::space::ParamValue::Bool(self.#ident) },
            PlanKind::Cat { values, .. } => {
                let index = cat_encode_index(ident, values);
                quote! { __atune::space::ParamValue::Cat(#index) }
            }
            PlanKind::Fixed(_) => return None,
        };
        Some(quote! { __params.insert(#name, #insert); })
    }
}

/// Builds the `decode` block that looks a value up and matches its kind.
#[allow(
    clippy::literal_string_with_formatting_args,
    reason = "the generated `{{:?}}` belongs to a downstream format string"
)]
fn decode_match(name: &str, kind: &str, value_arm: &TokenStream2) -> TokenStream2 {
    let expected = format!("expected a {kind} value, got {{:?}}");
    quote! {
        {
            let __value = match __assignment.get(#name) {
                ::core::option::Option::Some(__found) => __found,
                ::core::option::Option::None => return ::core::result::Result::Err(__atune::Error::OutOfRange {
                    param: ::std::string::String::from(#name),
                    detail: ::std::string::String::from("not present in the assignment"),
                }),
            };
            match *__value {
                #value_arm
                __other => return ::core::result::Result::Err(__atune::Error::OutOfRange {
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
mod tests {
    use super::{expand, label_of};
    use syn::parse_quote;

    #[test]
    fn choice_labels_preserve_literal_whitespace_and_normalize_non_literals() {
        let spaced: syn::Expr = parse_quote! { "a b" };
        let tabbed: syn::Expr = parse_quote! { r"a	b" };
        let compact: syn::Expr = parse_quote! { "ab" };

        let spaced_label = label_of(&spaced);
        let tabbed_label = label_of(&tabbed);
        let compact_label = label_of(&compact);
        assert_eq!(spaced_label, "\"a b\"");
        assert_ne!(spaced_label, compact_label);
        assert_ne!(tabbed_label, compact_label);

        let integer: syn::Expr = parse_quote! { 64 };
        let path: syn::Expr = parse_quote! { Optimizer :: Adam };
        assert_eq!(label_of(&integer), "64");
        assert_eq!(label_of(&path), "Optimizer::Adam");
    }

    #[test]
    fn tab_characters_inside_literal_tokens_are_preserved() {
        let tabbed_source = format!(r#"r"a{}b""#, '\t');
        let tabbed: syn::Expr = syn::parse_str(&tabbed_source).unwrap();
        let compact: syn::Expr = parse_quote! { r"ab" };
        let tabbed_label = label_of(&tabbed);

        assert!(
            tabbed_label.contains('\t'),
            "tab literal lost its tab: {tabbed_label:?}"
        );
        assert_ne!(tabbed_label, label_of(&compact));
    }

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

    /// The message a rejected struct produces, as the user would read it.
    fn rejection(input: &syn::DeriveInput) -> String {
        expand(input)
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
        let generated = expand(&input).unwrap().to_string();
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
        let generated = expand(&input).unwrap().to_string();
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
        expand(&input).expect("distinct field options across attributes remain supported");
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
        expand(&stepped_open).expect("an open stepped range is legal");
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

/// The raw, unvalidated contents of a field's `#[space(...)]` attributes.
#[derive(Default)]
struct RawSpace {
    present: bool,
    log: bool,
    range: Option<(Expr, Expr)>,
    step: Option<Expr>,
    choices: Option<Vec<Expr>>,
    fixed: Option<FixedSource>,
    open: Option<SidesSpec>,
    limit: Option<(Option<Expr>, Option<Expr>)>,
    around: Option<Expr>,
    times: Option<Expr>,
    plus: Option<Expr>,
}

/// Which side(s) an `open` attribute names — `open` bare is both, `open = up`
/// / `open = down` one side, mirroring the DSL.
#[derive(Clone, Copy)]
enum SidesSpec {
    Up,
    Down,
    Both,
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
            reject_duplicate(meta, self.log, "log")?;
            self.log = true;
            Ok(())
        } else if meta.path.is_ident("range") {
            reject_duplicate(meta, self.range.is_some(), "range")?;
            let range: ExprRange = meta.value()?.parse()?;
            self.range = Some(range_bounds(&range)?);
            Ok(())
        } else if meta.path.is_ident("step") {
            reject_duplicate(meta, self.step.is_some(), "step")?;
            self.step = Some(meta.value()?.parse()?);
            Ok(())
        } else if meta.path.is_ident("choices") {
            reject_duplicate(meta, self.choices.is_some(), "choices")?;
            let array: ExprArray = meta.value()?.parse()?;
            self.choices = Some(array.elems.into_iter().collect());
            Ok(())
        } else if meta.path.is_ident("fixed") {
            reject_duplicate(meta, self.fixed.is_some(), "fixed")?;
            self.fixed = Some(if meta.input.peek(syn::Token![=]) {
                FixedSource::Expr(meta.value()?.parse()?)
            } else {
                FixedSource::StructDefault
            });
            Ok(())
        } else if meta.path.is_ident("open") {
            reject_duplicate(meta, self.open.is_some(), "open")?;
            // Bare `open` means both sides — the same peek `fixed` uses for
            // its own bare-versus-`= value` split.
            self.open = Some(if meta.input.peek(syn::Token![=]) {
                let side: syn::Ident = meta.value()?.parse()?;
                match side.to_string().as_str() {
                    "up" => SidesSpec::Up,
                    "down" => SidesSpec::Down,
                    other => {
                        return Err(syn::Error::new_spanned(
                            side,
                            format!(
                                "`open = {other}` is not a side: write `open`, `open = up`, or `open = down`"
                            ),
                        ));
                    }
                }
            } else {
                SidesSpec::Both
            });
            Ok(())
        } else if meta.path.is_ident("limit") {
            reject_duplicate(meta, self.limit.is_some(), "limit")?;
            let range: ExprRange = meta.value()?.parse()?;
            self.limit = Some(limit_bounds(&range)?);
            Ok(())
        } else if meta.path.is_ident("around") {
            reject_duplicate(meta, self.around.is_some(), "around")?;
            self.around = Some(meta.value()?.parse()?);
            Ok(())
        } else if meta.path.is_ident("times") {
            reject_duplicate(meta, self.times.is_some(), "times")?;
            self.times = Some(meta.value()?.parse()?);
            Ok(())
        } else if meta.path.is_ident("plus") {
            reject_duplicate(meta, self.plus.is_some(), "plus")?;
            self.plus = Some(meta.value()?.parse()?);
            Ok(())
        } else {
            Err(meta.error(
                "unknown `#[space(...)]` key (expected `range`, `log`, `step`, `choices`, `fixed`, `open`, `limit`, `around`, `times`, or `plus`)",
            ))
        }
    }
}

/// Refuses repeated keys before their later value can overwrite the first.
fn reject_duplicate(
    meta: &syn::meta::ParseNestedMeta<'_>,
    already_seen: bool,
    key: &str,
) -> syn::Result<()> {
    if already_seen {
        Err(meta.error(format!("`{key}` specified more than once")))
    } else {
        Ok(())
    }
}

/// Extracts the bounds of a `limit = ...` attribute — **deliberately not**
/// [`range_bounds`]: a limit is meaningfully half-bounded (`limit = ..=1.0`
/// caps one side), which `range_bounds` refuses by design, so the obvious
/// reuse would reject the flagship spelling. Inclusive limits only: a
/// ceiling that cannot be reached is not what anyone means by a limit.
fn limit_bounds(range: &ExprRange) -> syn::Result<(Option<Expr>, Option<Expr>)> {
    // An upper bound must be attainable, so it is spelled `..=high` — but a
    // lower-only limit has no end to be inclusive *of*, and its only Rust
    // spelling (`low..`) parses as half-open. Require `..=` exactly when an
    // end exists.
    if range.end.is_some() && !matches!(range.limits, RangeLimits::Closed(_)) {
        return Err(syn::Error::new_spanned(
            range,
            "a `#[space(limit = ...)]` upper bound must be inclusive: write `..=high` or `low..=high`",
        ));
    }
    let low = range.start.as_deref().cloned();
    let high = range.end.as_deref().cloned();
    if low.is_none() && high.is_none() {
        return Err(syn::Error::new_spanned(
            range,
            "`limit` needs at least one bound: `low..`, `..=high`, or `low..=high`",
        ));
    }
    Ok((low, high))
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

/// Resolves a field's growth declaration, consuming the openness keys out of
/// `raw` — every rejected combination fails at compile time with a span.
fn resolve_openness(
    ident: &syn::Ident,
    _ty: &Type,
    raw: &mut RawSpace,
) -> syn::Result<Option<Openness>> {
    let open = raw.open.take();
    let limit = raw.limit.take();
    let around = raw.around.take();
    let times = raw.times.take();
    let plus = raw.plus.take();

    if around.is_none() {
        if let Some(spread) = times.as_ref().or(plus.as_ref()) {
            return Err(syn::Error::new_spanned(
                spread,
                "`times`/`plus` are `around`'s spread: write `around = centre` beside it",
            ));
        }
        if open.is_none() {
            if limit.is_some() {
                return Err(syn::Error::new_spanned(
                    ident,
                    "`limit` without `open` silently does nothing: a limit is only meaningful on a growing side",
                ));
            }
            return Ok(None);
        }
        let sides = open.unwrap_or(SidesSpec::Both);
        let limit = limit.unwrap_or((None, None));
        reject_limit_on_a_closed_side(ident, sides, &limit)?;
        return Ok(Some(Openness {
            sides,
            limit,
            around: None,
        }));
    }

    // The `around` family: no `range`, `log`, or `step`, and exactly one spread.
    let Some(center) = around else {
        return Ok(None);
    };
    if raw.range.is_some() {
        return Err(syn::Error::new_spanned(
            ident,
            "`around` cannot be combined with `range`: they are two ways of saying the same seed",
        ));
    }
    if raw.log {
        return Err(syn::Error::new_spanned(
            ident,
            "`around` cannot be combined with `log`: `around … times` already implies a log seed, and `around … plus` a linear one",
        ));
    }
    if raw.step.is_some() {
        return Err(syn::Error::new_spanned(
            ident,
            "`around` builds its own continuous seed from the centre and spread; `step` cannot be combined with it",
        ));
    }
    let spread = match (times, plus) {
        (Some(times), None) => SpreadPlan::Times(times),
        (None, Some(plus)) => SpreadPlan::Plus(plus),
        (Some(_), Some(_)) => {
            return Err(syn::Error::new_spanned(
                ident,
                "`around` takes exactly one spread: `times = f` (multiplicative) or `plus = d` (additive), not both",
            ));
        }
        (None, None) => {
            return Err(syn::Error::new_spanned(
                ident,
                "`around` needs its spread: add `times = f` (multiplicative) or `plus = d` (additive)",
            ));
        }
    };
    let sides = open.unwrap_or(SidesSpec::Both);
    let limit = limit.unwrap_or((None, None));
    reject_limit_on_a_closed_side(ident, sides, &limit)?;
    Ok(Some(Openness {
        sides,
        limit,
        around: Some(AroundPlan { center, spread }),
    }))
}

/// The limit-side rule at compile time: a limit on a side `sides` never lets
/// move is refused with a span rather than at the first run.
fn reject_limit_on_a_closed_side(
    ident: &syn::Ident,
    sides: SidesSpec,
    limit: &(Option<Expr>, Option<Expr>),
) -> syn::Result<()> {
    if matches!(sides, SidesSpec::Up) && limit.0.is_some() {
        return Err(syn::Error::new_spanned(
            ident,
            "a `limit` lower bound contradicts `open = up`: that side never moves, so its limit could never matter",
        ));
    }
    if matches!(sides, SidesSpec::Down) && limit.1.is_some() {
        return Err(syn::Error::new_spanned(
            ident,
            "a `limit` upper bound contradicts `open = down`: that side never moves, so its limit could never matter",
        ));
    }
    Ok(())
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
/// with insignificant whitespace removed outside literal tokens
/// (`64`, `Optimizer::Adam`).
fn label_of(expr: &Expr) -> String {
    fn compact(stream: TokenStream2) -> String {
        let mut label = String::new();
        for token in stream {
            match token {
                TokenTree::Group(group) => {
                    if let Some((open, close)) = match group.delimiter() {
                        Delimiter::Parenthesis => Some(('(', ')')),
                        Delimiter::Brace => Some(('{', '}')),
                        Delimiter::Bracket => Some(('[', ']')),
                        Delimiter::None => None,
                    } {
                        label.push(open);
                        label.push_str(&compact(group.stream()));
                        label.push(close);
                    } else {
                        label.push_str(&compact(group.stream()));
                    }
                }
                token => label.push_str(&token.to_string()),
            }
        }
        label
    }

    compact(quote!(#expr))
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
