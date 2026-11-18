use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::{DeriveInput, Expr};

use crate::parse::{
    self, AroundPlan, FieldPlan, FixedSource, IntConv, PlanKind, SidesSpec, SpreadPlan,
};
use syn::Ident;

/// Expands the derive, or returns a spanned error to be rendered as
/// [`compile_error!`].
pub(super) fn expand(input: &DeriveInput) -> syn::Result<TokenStream2> {
    let krate = parse::crate_path(input)?;
    let fields = parse::named_fields(input)?;
    let plans: Vec<_> = fields
        .iter()
        .map(FieldPlan::parse)
        .collect::<syn::Result<_>>()?;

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
                    let mut __schema = __atune::space::SpaceSchema::new();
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

impl FieldPlan {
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
    /// [`Open::new_with_around`], see `declare`).
    fn dist_tokens(&self) -> Option<TokenStream2> {
        let dist = match &self.kind {
            PlanKind::Float {
                low,
                high,
                log,
                step,
                ..
            } => {
                let scale = if *log {
                    quote! { __atune::space::Scale::Log }
                } else {
                    quote! { __atune::space::Scale::Linear }
                };
                let step = step.as_ref().map_or_else(
                    || quote! { ::core::option::Option::None },
                    |step| quote! { ::core::option::Option::Some(#step) },
                );
                quote! { __atune::space::Distribution::try_new_with_float_options(#low, #high, #scale, #step)? }
            }
            PlanKind::Int {
                low,
                high,
                log,
                step,
                ..
            } => {
                let scale = if *log {
                    quote! { __atune::space::Scale::Log }
                } else {
                    quote! { __atune::space::Scale::Linear }
                };
                let step = step
                    .as_ref()
                    .map_or_else(|| quote! { 1i64 }, |step| quote! { #step });
                quote! { __atune::space::Distribution::try_new_with_int_options(#low, #high, #scale, #step)? }
            }
            PlanKind::Bool => quote! { __atune::space::Distribution::new_with_boolean() },
            PlanKind::Cat { labels, .. } => {
                quote! { __atune::space::Distribution::try_new_with_categorical_labels([#(#labels),*])? }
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
            quote! { __atune::space::Open::new_with_around(#center, #spread) }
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
            PlanKind::Float {
                is_f32: true,
                low,
                high,
                ..
            } => {
                let body = f32_decode_arm(name, Some((low, high)));
                decode_match(name, "float", &body)
            }
            PlanKind::Around { is_f32: true } => {
                let body = f32_decode_arm(name, None);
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

/// Builds the generated `f32` conversion arm, with the declared inclusive
/// bounds of a float range: a stored value inside `[low, high]` that rounds
/// past a bound while narrowing steps one `f32` back inside, so it stays in
/// the range. A value outside the declared bounds, which an `open`
/// range reaches by growing, narrows unchanged: openness never changes how a
/// value decodes.
fn f32_decode_arm(name: &str, bounds: Option<(&Expr, &Expr)>) -> TokenStream2 {
    let clamp = bounds.map_or_else(
        || quote! { __narrowed },
        |(low, high)| {
            quote! {
                {
                    let __low: f64 = #low;
                    let __high: f64 = #high;
                    let __wide = ::core::convert::Into::<f64>::into(__narrowed);
                    if __low <= __x && __x <= __high && __wide > __high {
                        __narrowed.next_down()
                    } else if __low <= __x && __x <= __high && __wide < __low {
                        __narrowed.next_up()
                    } else {
                        __narrowed
                    }
                }
            }
        },
    );
    quote! {
        __atune::space::ParamValue::F64(__x) => {
            let __narrowed = __x as f32;
            if __x.is_finite() && __narrowed.is_finite() {
                #clamp
            } else {
                return ::core::result::Result::Err(__atune::Error::OutOfRange {
                    param: ::std::string::String::from(#name),
                    detail: ::std::format!("{} is out of range for `f32`", __x),
                });
            }
        },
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
fn cat_encode_index(ident: &Ident, values: &[Expr]) -> TokenStream2 {
    if values.len() == 1 {
        // The field can only hold the single choice, so its index is `0`.
        return quote! { 0u32 };
    }
    let branches = values.iter().enumerate().map(|(index, value)| {
        let index = u32::try_from(index).unwrap_or(u32::MAX);
        quote! { if self.#ident == #value { #index } }
    });
    // `if … {i} else if … {j} else { 0u32 }`. The final arm is a total
    // fallback for a value outside the choice set; this behavior is described
    // in the generated API's crate-level documentation.
    quote! { #( #branches else )* { 0u32 } }
}
