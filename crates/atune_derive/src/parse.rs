use proc_macro2::{Delimiter, TokenStream as TokenStream2, TokenTree};
use quote::quote;
use syn::ext::IdentExt;
use syn::meta::ParseNestedMeta;
use syn::punctuated::Punctuated;
use syn::token::Comma;
use syn::{
    Data, DataStruct, DeriveInput, Expr, ExprArray, ExprRange, Field, Fields, FieldsNamed, Meta,
    RangeLimits, Type,
};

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
pub(super) fn crate_path(input: &DeriveInput) -> syn::Result<syn::Path> {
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
pub(super) fn named_fields(input: &DeriveInput) -> syn::Result<&Punctuated<Field, Comma>> {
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
pub(super) enum FixedSource {
    /// From the struct's [`Default`] (`#[space(fixed)]`).
    StructDefault,
    /// From a provided expression (`#[space(fixed = EXPR)]`).
    Expr(Expr),
}

/// The `i64` ⇆ field-type conversion an integer field needs, chosen so the
/// generated code stays free of `useless_conversion` / `unnecessary_fallible`
/// clippy lints.
pub(super) enum IntConv {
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
pub(super) enum PlanKind {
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
    /// seed distribution is *computed* by [`Open::new_with_around`] at schema time,
    /// so the derive stores the ingredients rather than bounds.
    Around { is_f32: bool },
}

/// A field's growth declaration (`open` / `around` / `limit`), carried
/// beside its [`PlanKind`] because openness never changes how a value is
/// decoded or encoded — only what `policy()` reports and how `schema()`
/// seeds an `around` field.
pub(super) struct Openness {
    pub(super) sides: SidesSpec,
    pub(super) limit: (Option<Expr>, Option<Expr>),
    pub(super) around: Option<AroundPlan>,
}

/// The `around = centre` ingredients.
pub(super) struct AroundPlan {
    pub(super) center: Expr,
    pub(super) spread: SpreadPlan,
}

/// Exactly one of `times = …` / `plus = …` (multiplicative or additive spread).
pub(super) enum SpreadPlan {
    Times(Expr),
    Plus(Expr),
}

/// One field's fully-resolved plan.
pub(super) struct FieldPlan {
    pub(super) ident: syn::Ident,
    pub(super) name: String,
    pub(super) kind: PlanKind,
    pub(super) openness: Option<Openness>,
}

impl FieldPlan {
    /// Parses and validates one field's `#[space(...)]` attribute.
    pub(super) fn parse(field: &Field) -> syn::Result<Self> {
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
        // `r#type` names parameter `type`.
        let name = ident.unraw().to_string();
        Ok(Self {
            ident,
            name,
            kind,
            openness,
        })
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
pub(super) enum SidesSpec {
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
    fn absorb(&mut self, meta: &ParseNestedMeta<'_>) -> syn::Result<()> {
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
fn reject_duplicate(meta: &ParseNestedMeta<'_>, already_seen: bool, key: &str) -> syn::Result<()> {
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
        let labels: Vec<String> = choices.iter().map(label_of).collect();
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
pub(super) fn label_of(expr: &Expr) -> String {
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
pub(super) enum TyKind {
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
