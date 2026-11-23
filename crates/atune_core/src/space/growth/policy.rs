//! Growth policy vocabulary: the per-parameter [`Open`] declaration and its
//! builder, the study-wide [`SpacePolicy`], and the [`Sides`], [`Spread`]
//! and [`GrowthReason`] enums replay, widening and study events share.
//! Re-exported through `crate::space`; nothing here measures or grows.

use crate::error::{Error, Result};
use crate::space::{Distribution, Scale};
use core::iter;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::collections::btree_map::Iter;
use std::ops::{RangeFrom, RangeInclusive, RangeToInclusive};

// ------------------------------------------------------- policy vocabulary

/// Which side(s) of a distribution a growth policy permits to move.
///
/// A deliberately different vocabulary from [`Side`](super::Side):
/// [`Side`](super::Side) names which *bound* a measurement is about
/// (`Low`/`High`); `Sides` names which *direction(s)* a policy lets grow,
/// matching how a user writes the declaration (`open=up` / `open=down` /
/// bare `open` for both).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum Sides {
    /// Only the upper bound may grow.
    Up,
    /// Only the lower bound may grow.
    Down,
    /// Either bound may grow.
    #[default]
    Both,
}

/// How [`Open::new_with_around`]'s seed is derived from a center value -- the DSL's
/// `around`, one function name covering both scales via which keyword it is
/// given.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Spread {
    /// A multiplicative spread: seed `[center / f, center * f]`, sampled
    /// logarithmically. Written `times` on every user-facing surface.
    Times(f64),
    /// An additive spread: seed `[center - d, center + d]`, sampled
    /// linearly. Written `plus` on every user-facing surface.
    Plus(f64),
}

/// Why a growth decision was taken or refused -- the growth brakes and the
/// two outcomes of the failure veto.
///
/// Declared here because replay, widening, and study events share this stable
/// policy vocabulary.
/// This enum may gain variants; downstream matches must handle unknown variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GrowthReason {
    /// A bound moved outward: the top set was crowding it.
    Crowding,
    /// A bound moved back to its previous position and its side froze:
    /// every terminal trial in the added band failed.
    VetoRolledBack,
    /// A side froze without rolling back: a majority, but not all, of the
    /// added band's terminal trials failed.
    VetoFrozen,
    /// The next span would cross the declared `limit`.
    LimitReached,
    /// The side has already used its `max_expansions`.
    CapReached,
    /// A linear side reached zero without crossing it.
    SignBarrier,
    /// The proposed span or bound left its own type.
    NotRepresentable,
}

/// Default `factor`: doubles the span on each growth step.
const DEFAULT_FACTOR: f64 = 2.0;
/// Default `max_expansions`, counted per side.
const DEFAULT_MAX_EXPANSIONS: u32 = 8;
/// The hard cap on `max_expansions` -- a denial-of-service bound, not
/// a meaningful number.
const MAX_MAX_EXPANSIONS: u32 = 64;

/// The two independently-optional hard bounds of an [`Open`] policy -- see
/// [`Open::limit`]. A named struct (not a tuple) so the persisted shape is a
/// self-describing `{"low": ..., "high": ...}` object.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
struct Limit {
    low: Option<f64>,
    high: Option<f64>,
}

/// One side of an [`Open::limit`] call -- which end of the stored limit a
/// range argument sets. Never named by a caller: spelled with `..=`/`..` on
/// the standard range types.
#[derive(Debug)]
pub enum LimitBound {
    /// Sets the lower limit.
    Low(f64),
    /// Sets the upper limit.
    High(f64),
}

impl From<RangeFrom<f64>> for LimitBound {
    fn from(range: RangeFrom<f64>) -> Self {
        Self::Low(range.start)
    }
}

impl From<RangeToInclusive<f64>> for LimitBound {
    fn from(range: RangeToInclusive<f64>) -> Self {
        Self::High(range.end)
    }
}

/// One parameter's declared growth policy: the seed it starts from, which
/// side(s) may move, and the numbers that govern and bound that movement.
///
/// Also the ergonomic builder: [`Open::new_with_log`], [`Open::new_with_linear`],
/// [`Open::new_with_around`], then [`Open::up`] / [`Open::down`] / [`Open::limit`] /
/// [`Open::factor`] / [`Open::max_expansions`]. Every setter is infallible
/// and merely records what it is told -- nothing is validated eagerly, and no
/// growth decision is made by the builder. Call [`Open::validate`] to check the
/// result before passing it to the replay or widening engine.
///
/// ```
/// use atune_core::space::{Open, Spread};
///
/// let lr = Open::new_with_log(1e-5..=1e-2).up().limit(..=1.0);
/// lr.validate().unwrap();
///
/// let width = Open::new_with_around(256.0, Spread::Times(2.0)).down();
/// width.validate().unwrap();
///
/// // A degenerate seed cannot grow -- caught by `validate`, not by
/// // the builder itself.
/// let degenerate = Open::new_with_linear(0.5..=0.5);
/// degenerate.validate().unwrap_err();
/// ```
///
/// `Open` is serialized as a self-describing object -- `seed`, `sides`,
/// `limit` (a named `{"low": ..., "high": ...}` pair, never a bare tuple),
/// `factor` and `max_expansions` -- and compares with [`PartialEq`], not
/// [`Eq`]: it holds `f64` fields, and every one of them is validated finite
/// by [`Open::validate`], so [`PartialEq`] already behaves as a total equality in
/// practice without claiming the stronger trait for a type that holds a
/// float (matching [`crate::space::Assignment`]'s own reasoning).
///
/// Deserialization runs [`Open::validate`], mirroring
/// [`Distribution`]'s own `DistributionRepr` precedent (`space/distribution.rs`):
/// a hand-edited state blob cannot introduce a `factor <= 1.0` or a
/// `max_expansions` above the cap and have it reload silently.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "OpenRepr", into = "OpenRepr")]
pub struct Open {
    /// What the user first wrote; immutable once declared. Study policy
    /// registration enforces write-once equality on subsequent use.
    seed: Distribution,
    /// Which side(s) may move. Default [`Sides::Both`].
    sides: Sides,
    /// Hard bounds, each independently optional. A side with no limit is
    /// bounded only by the expansion cap and the failure veto.
    limit: Limit,
    /// The span multiplier applied on each growth step. Default `2.0`.
    factor: f64,
    /// The expansion cap, counted per side. Default `8`.
    max_expansions: u32,
}

/// Serialization mirror of [`Open`] -- see [`Distribution`]'s own
/// `DistributionRepr`, the precedent this follows exactly: deserialization
/// goes through [`TryFrom`], which runs [`Open::validate`], so a malformed
/// state blob is refused on read rather than reviving a policy that could
/// never have been declared. Not exported; a caller never sees or names it.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct OpenRepr {
    seed: Distribution,
    sides: Sides,
    limit: Limit,
    factor: f64,
    max_expansions: u32,
}

impl TryFrom<OpenRepr> for Open {
    type Error = Error;

    fn try_from(repr: OpenRepr) -> Result<Self> {
        let open = Self {
            seed: repr.seed,
            sides: repr.sides,
            limit: repr.limit,
            factor: repr.factor,
            max_expansions: repr.max_expansions,
        };
        open.validate()?;
        Ok(open)
    }
}

impl From<Open> for OpenRepr {
    fn from(open: Open) -> Self {
        Self {
            seed: open.seed,
            sides: open.sides,
            limit: open.limit,
            factor: open.factor,
            max_expansions: open.max_expansions,
        }
    }
}

/// A study's growth policy: which parameters are open, and how.
///
/// One [`Open`] per name, in [`BTreeMap`] name order for the same determinism
/// reason [`crate::space::Assignment`] documents. Serializes transparently as
/// that name-to-policy map, with no extra wrapper layer.
///
/// ```
/// use atune_core::space::{Open, SpacePolicy};
///
/// let policy = SpacePolicy::new()
///     .insert("lr", Open::new_with_log(1e-5..=1e-2).up().limit(..=1.0))?
///     .insert("width", Open::new_with_linear(64.0..=512.0).down())?;
///
/// assert!(policy.get("lr").is_some());
/// assert_eq!(policy.get("batch_size"), None);
/// # Ok::<(), atune_core::error::Error>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SpacePolicy(BTreeMap<String, Open>);

impl SpacePolicy {
    /// An empty policy: no parameter is open.
    #[must_use]
    pub const fn new() -> Self {
        Self(BTreeMap::new())
    }

    /// Declares `name` open under `open`, validating it first (see
    /// [`Open::validate`]). Chainable; a later call for the
    /// same name replaces the earlier one.
    ///
    /// # Errors
    ///
    /// Whatever [`Open::validate`] returns for `open`.
    pub fn insert(mut self, name: impl Into<String>, open: Open) -> Result<Self> {
        open.validate()?;
        self.0.insert(name.into(), open);
        Ok(self)
    }

    /// The policy declared for `name`, if any.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Open> {
        self.0.get(name)
    }

    /// Every `(name, policy)` pair, in name order — the map's own
    /// deterministic iteration, for the create-time persistence walk and
    /// `widen`'s per-parameter reads.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Open)> {
        self.into_iter()
    }

    /// How many parameters are declared open.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// `true` when no parameter is declared open.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<'a> IntoIterator for &'a SpacePolicy {
    type Item = (&'a str, &'a Open);
    type IntoIter =
        iter::Map<Iter<'a, String, Open>, fn((&'a String, &'a Open)) -> (&'a str, &'a Open)>;

    /// Every `(name, policy)` pair, in name order, as [`SpacePolicy::iter`].
    fn into_iter(self) -> Self::IntoIter {
        let pair: fn((&'a String, &'a Open)) -> (&'a str, &'a Open) =
            |(name, open)| (name.as_str(), open);
        self.0.iter().map(pair)
    }
}

impl Open {
    /// The general constructor: an open policy around an already-built
    /// seed, with [`Sides::Both`], no `limit` on either side, `factor =
    /// 2.0` and `max_expansions = 8`.
    ///
    /// This is what a caller that already has a [`Distribution`] -- an
    /// integer range, a stepped float, a log integer -- reaches for;
    /// [`Open::new_with_log`], [`Open::new_with_linear`] and [`Open::new_with_around`] are sugar over
    /// this for the common continuous-float cases. Nothing is validated
    /// eagerly -- see [`Open::validate`].
    ///
    /// A stepped `seed` is routed back through its own validated
    /// constructor first, so a hand-built, off-grid `high` (legal per
    /// [`Distribution::validate`], but never reachable through
    /// [`Distribution::try_new_with_stepped_float`]/[`Distribution::try_new_with_stepped_int`]) is snapped
    /// onto the grid here rather than surviving until the next
    /// deserialization does it instead -- see `renormalize_seed`, below. An
    /// already-invalid seed is left exactly as given, so
    /// [`Open::validate`], not this constructor, is what reports it.
    #[must_use]
    pub fn new(seed: Distribution) -> Self {
        Self {
            seed: renormalize_seed(seed),
            sides: Sides::Both,
            limit: Limit::default(),
            factor: DEFAULT_FACTOR,
            max_expansions: DEFAULT_MAX_EXPANSIONS,
        }
    }

    /// An open seed sampled uniformly in the logarithm of the value, over
    /// `range` -- sugar for [`Open::new`] with a logarithmic
    /// [`Distribution::Float`]. Mirrors [`Distribution::try_new_with_log_float`]'s
    /// bounds without its up-front validation; call [`Open::validate`] to
    /// check the result.
    #[must_use]
    pub fn new_with_log(range: RangeInclusive<f64>) -> Self {
        let (low, high) = range.into_inner();
        Self::new(Distribution::Float {
            low,
            high,
            log: true,
            step: None,
        })
    }

    /// An open seed sampled uniformly over `range` -- sugar for
    /// [`Open::new`] with a linear [`Distribution::Float`].
    #[must_use]
    pub fn new_with_linear(range: RangeInclusive<f64>) -> Self {
        let (low, high) = range.into_inner();
        Self::new(Distribution::Float {
            low,
            high,
            log: false,
            step: None,
        })
    }

    /// An open seed centered at `center`, spread by `spread` -- the DSL's
    /// `around`, the "no idea at all" declaration. [`Spread::Times`] is
    /// multiplicative and samples logarithmically:
    /// `[center / f, center * f]`. [`Spread::Plus`] is additive and samples
    /// linearly: `[center - d, center + d]`.
    #[must_use]
    pub fn new_with_around(center: f64, spread: Spread) -> Self {
        let (low, high, log) = match spread {
            Spread::Times(factor) => (center / factor, center * factor, true),
            Spread::Plus(delta) => (center - delta, center + delta, false),
        };
        Self::new(Distribution::Float {
            low,
            high,
            log,
            step: None,
        })
    }

    /// [`Open::new_with_around`]'s integer twin: an open **integer** seed centered at
    /// `center`, spread by `spread`. [`Spread::Times`] samples
    /// logarithmically over `[center / f, center * f]`; [`Spread::Plus`]
    /// linearly over `[center - d, center + d]`. Fractional bounds round
    /// **away from the centre** — a spread is a declared uncertainty, and
    /// rounding it inward would quietly shrink what the user asked for.
    ///
    /// This constructor is infallible like its siblings, so an
    /// unrepresentable spread — non-finite, or bounds outside `f64`'s
    /// exact-integer window — is *carried* rather than guessed at: the seed
    /// comes out inverted (`low > high`) and [`Open::validate`] refuses it
    /// at declaration, exactly where a float `around`'s non-finite bound is
    /// refused. Saturating instead would manufacture a legal-looking
    /// `i64::MAX` bound out of an `inf` the user never meant.
    #[must_use]
    pub fn new_with_around_int(center: i64, spread: Spread) -> Self {
        /// `2^53`, the edge of `f64`'s exact-integer window.
        const EXACT: i64 = 1 << 53;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "guarded: finite and inside the exact window before the cast"
        )]
        fn away(value: f64, toward_low: bool) -> Option<i64> {
            let rounded = if toward_low {
                value.floor()
            } else {
                value.ceil()
            };
            #[expect(clippy::cast_precision_loss, reason = "2^53 is exactly representable")]
            let window = EXACT as f64;
            (rounded.is_finite() && rounded.abs() <= window).then_some(rounded as i64)
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "a centre outside the exact window makes `away` decline, which inverts \
                      the seed below"
        )]
        let (low, high, log) = match spread {
            Spread::Times(factor) => {
                let center = center as f64;
                (
                    away(center / factor, true),
                    away(center * factor, false),
                    true,
                )
            }
            Spread::Plus(delta) => {
                let center = center as f64;
                (
                    away(center - delta, true),
                    away(center + delta, false),
                    false,
                )
            }
        };
        let (low, high) = match (low, high) {
            (Some(low), Some(high)) if low <= high => (low, high),
            // Deliberately inverted: `validate` refuses `low > high` with a
            // declaration-time error, which is this constructor's only
            // channel for "that spread does not fit an i64".
            _ => (1, 0),
        };
        Self::new(Distribution::Int {
            low,
            high,
            log,
            step: 1,
        })
    }

    /// Restricts growth to the upper bound only.
    #[must_use]
    pub fn up(mut self) -> Self {
        self.sides = Sides::Up;
        self
    }

    /// Restricts growth to the lower bound only.
    #[must_use]
    pub fn down(mut self) -> Self {
        self.sides = Sides::Down;
        self
    }

    /// Sets a hard bound on one side, merging with whatever the other side
    /// already had. Spelled with `..=`/`..` on the standard range types --
    /// `..=` is the one spelling for a limit, because a limit
    /// is *attainable*: `..=1.0` sets the upper bound at `1.0`, `1e-8..`
    /// sets the lower bound at `1e-8`. Calling this twice, once per side,
    /// sets both.
    #[must_use]
    pub fn limit(mut self, bound: impl Into<LimitBound>) -> Self {
        match bound.into() {
            LimitBound::Low(v) => self.limit.low = Some(v),
            LimitBound::High(v) => self.limit.high = Some(v),
        }
        self
    }

    /// Overrides the default growth factor (`2.0`): the span is multiplied
    /// by this on each growth step. Validated by [`Open::validate`], not
    /// here.
    #[must_use]
    pub fn factor(mut self, factor: f64) -> Self {
        self.factor = factor;
        self
    }

    /// Overrides the default expansion cap (`8`, counted per side).
    /// Validated by [`Open::validate`], not here.
    #[must_use]
    pub fn max_expansions(mut self, max_expansions: u32) -> Self {
        self.max_expansions = max_expansions;
        self
    }

    /// Checks this policy's own declaration-time invariants.
    /// **This is the single function that owns policy
    /// validation.** `#[derive(Space)]` rejects malformed attribute
    /// combinations at compile time, while its generated policy construction
    /// routes values through this runtime validation. The rules below remain
    /// the canonical declaration-time checks:
    ///
    /// - the seed is itself a valid, finite [`Distribution`] --
    ///   [`Distribution::validate`]: both bounds finite (and, for a stepped
    ///   float, a finite positive step), `low <= high`, and a strictly
    ///   positive `low` when logarithmic. This is also where a non-finite
    ///   [`Spread`] is caught: [`Open::new_with_around`] bakes `Spread`'s value into
    ///   the seed's bounds before `Open` ever stores it, so an infinite or
    ///   `NaN` `Spread` surfaces here as a non-finite seed bound, not as a
    ///   separate rule ([`Error::InvalidSpace`]);
    /// - the seed is an ordered distribution -- [`Distribution::Float`] or
    ///   [`Distribution::Int`] ([`Error::Unsupported`] otherwise: a
    ///   categorical or boolean parameter has no bound to grow);
    /// - the seed has non-zero span;
    /// - `factor` is finite and strictly greater than `1.0`;
    /// - `max_expansions` is at most `64`;
    /// - every bound of `limit` is finite, when set;
    /// - no bound of `limit` excludes the seed's own range;
    /// - no bound of `limit` sits on a side `sides` does not permit to move.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] naming the first violated rule above, or
    /// [`Error::Unsupported`] for a categorical or boolean seed.
    ///
    /// ```
    /// use atune_core::error::Error;
    /// use atune_core::space::Open;
    ///
    /// // factor == 1.0 moves no bound while still consuming an expansion.
    /// let no_op_factor = Open::new_with_linear(0.0..=1.0).factor(1.0);
    /// assert!(matches!(no_op_factor.validate(), Err(Error::InvalidSpace(_))));
    ///
    /// // A ceiling below the seed's own high excludes the seed.
    /// let bad_limit = Open::new_with_log(1e-5..=1e-2).limit(..=1e-3);
    /// assert!(matches!(bad_limit.validate(), Err(Error::InvalidSpace(_))));
    /// ```
    pub fn validate(&self) -> Result<()> {
        self.seed.validate()?;
        let (low, high) = growable_bounds(&self.seed)?;
        self.validate_factor()?;
        self.validate_expansions()?;
        self.validate_finite_limits()?;
        self.validate_seed_limits(low, high)?;
        self.validate_movable_limits()?;
        Ok(())
    }

    fn validate_factor(&self) -> Result<()> {
        if !self.factor.is_finite() || self.factor <= 1.0 {
            return Err(Error::InvalidSpace(format!(
                "a policy's `factor` must be finite and strictly greater than 1.0, got {}: \
                 factor == 1.0 would move no bound while still consuming an expansion, and \
                 factor < 1.0 would shrink the range on a growth step",
                self.factor
            )));
        }
        Ok(())
    }

    fn validate_expansions(&self) -> Result<()> {
        if self.max_expansions > MAX_MAX_EXPANSIONS {
            return Err(Error::InvalidSpace(format!(
                "a policy's `max_expansions` must be at most {MAX_MAX_EXPANSIONS}, got {}",
                self.max_expansions
            )));
        }
        Ok(())
    }

    fn validate_finite_limits(&self) -> Result<()> {
        for bound in [self.limit.low, self.limit.high] {
            if bound.is_some_and(|v| !v.is_finite()) {
                return Err(Error::InvalidSpace(
                    "a policy's `limit` bounds must be finite; an unbounded side is spelled by \
                     omitting the limit, never by an infinite value"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    fn validate_seed_limits(&self, low: f64, high: f64) -> Result<()> {
        if let Some(floor) = self.limit.low
            && floor > low
        {
            return Err(Error::InvalidSpace(format!(
                "limit {floor}.. excludes the seed's own low bound {low}: a limit must not be \
                 tighter than the range it is meant to bound"
            )));
        }
        if let Some(ceiling) = self.limit.high
            && ceiling < high
        {
            return Err(Error::InvalidSpace(format!(
                "limit ..={ceiling} excludes the seed's own high bound {high}: a limit must not \
                 be tighter than the range it is meant to bound"
            )));
        }
        Ok(())
    }

    fn validate_movable_limits(&self) -> Result<()> {
        if self.limit.low.is_some() && matches!(self.sides, Sides::Up) {
            return Err(Error::InvalidSpace(
                "a `limit` is set on the low side, but `sides` (Sides::Up) only permits the \
                 high side to grow; a limit on a side that can never move is refused"
                    .into(),
            ));
        }
        if self.limit.high.is_some() && matches!(self.sides, Sides::Down) {
            return Err(Error::InvalidSpace(
                "a `limit` is set on the high side, but `sides` (Sides::Down) only permits the \
                 low side to grow; a limit on a side that can never move is refused"
                    .into(),
            ));
        }

        Ok(())
    }

    // ---------------------------------------------------------- accessors
    //
    // Used by `space::dsl`'s growing entry points (`render_growing` reads
    // `sides`/`limit_low`/`limit_high`; `parse_growing`'s `around(...)` form
    // reads `seed` back out of `Open::new_with_around` rather than re-deriving its
    // center/spread arithmetic). The growth replay reads `factor` and
    // `max_expansions` through their dedicated accessors below.

    /// The seed this policy grows from: what was first declared (or, for
    /// [`Open::new_with_around`], what it computed), before any growth. Immutable once
    /// declared; study policy registration enforces write-once equality.
    #[must_use]
    pub fn seed(&self) -> &Distribution {
        &self.seed
    }

    /// Which side(s) this policy permits to grow.
    #[must_use]
    pub fn sides(&self) -> Sides {
        self.sides
    }

    /// The hard lower bound this policy will not grow past, if any.
    #[must_use]
    pub fn limit_low(&self) -> Option<f64> {
        self.limit.low
    }

    /// The hard upper bound this policy will not grow past, if any.
    #[must_use]
    pub fn limit_high(&self) -> Option<f64> {
        self.limit.high
    }

    /// The growth factor this policy applies per expansion.
    #[must_use]
    pub fn factor_value(&self) -> f64 {
        self.factor
    }

    /// The per-side expansion cap.
    #[must_use]
    pub fn max_expansions_value(&self) -> u32 {
        self.max_expansions
    }
}

/// Routes a hand-built seed back through its own validated constructor when
/// possible, so a stepped range's `high` is snapped onto its grid the same
/// way deserialization would leave it.
///
/// `Distribution`'s own `TryFrom<DistributionRepr>` always normalizes
/// (`space/distribution.rs`), because serialization is a verbatim field
/// copy while deserialization validates and normalizes. Without this,
/// [`Open::new`] could store a hand-built, off-grid `Distribution` --
/// legal per [`Distribution::validate`], which does not check grid
/// alignment, but never reachable through [`Distribution::try_new_with_stepped_float`]/
/// [`Distribution::try_new_with_stepped_int`] -- and that value would then fail to equal
/// itself across a serde round trip: serialize keeps the off-grid `high`
/// verbatim, deserialize snaps it onto the grid via `Distribution`'s own
/// repr. The write-once resume comparison would then report a policy
/// changed when the user never touched it.
///
/// An already-invalid seed (non-finite, `low > high`, …) is returned
/// unchanged: [`Distribution::try_new_with_float_options`]/[`Distribution::try_new_with_int_options`] refuse
/// it, and this function's job is normalization, not validation --
/// [`Open::validate`] is what reports an invalid seed, via
/// [`Distribution::validate`].
fn renormalize_seed(seed: Distribution) -> Distribution {
    match seed {
        Distribution::Float {
            low,
            high,
            log,
            step,
        } => Distribution::try_new_with_float_options(
            low,
            high,
            if log { Scale::Log } else { Scale::Linear },
            step,
        )
        .unwrap_or(Distribution::Float {
            low,
            high,
            log,
            step,
        }),
        Distribution::Int {
            low,
            high,
            log,
            step,
        } => Distribution::try_new_with_int_options(
            low,
            high,
            if log { Scale::Log } else { Scale::Linear },
            step,
        )
        .unwrap_or(Distribution::Int {
            low,
            high,
            log,
            step,
        }),
        other => other,
    }
}

/// The seed's own bounds, widened to `f64` for comparison against `limit` --
/// and the entry point for two of [`Open::validate`]'s checks: that the seed
/// is an ordered distribution at all, and that it has non-zero span.
///
/// Exact bound equality (not a tolerance) is deliberate, checked in each
/// variant's own native type before any widening: a seed is fixed only when
/// its bounds are the very same value, and a tolerance would misclassify a
/// genuinely narrow-but-growable seed as fixed. Mirrors
/// `dsl::is_fixed_point`'s own reasoning for the same question.
fn growable_bounds(seed: &Distribution) -> Result<(f64, f64)> {
    let (low, high, zero_span) = match seed {
        Distribution::Float { low, high, .. } => {
            #[expect(
                clippy::float_cmp,
                reason = "a degenerate seed is identified by exact bound equality, not a \
                          tolerance -- see `dsl::is_fixed_point`"
            )]
            let zero_span = low == high;
            (*low, *high, zero_span)
        }
        Distribution::Int { low, high, .. } => {
            let zero_span = low == high;
            #[expect(
                clippy::cast_precision_loss,
                reason = "widened only to compare against the f64-typed `limit`; the exact \
                          zero-span check above already ran on the native i64s"
            )]
            let widened = (*low as f64, *high as f64);
            (widened.0, widened.1, zero_span)
        }
        Distribution::Cat { .. } | Distribution::Bool => {
            return Err(Error::Unsupported(
                "an open search space policy only applies to an ordered distribution (a float \
                 or an int); a categorical or boolean parameter has no bound to grow"
                    .into(),
            ));
        }
    };
    if zero_span {
        return Err(Error::InvalidSpace(format!(
            "an open seed must have non-zero span in order to grow, got low == high == {low}"
        )));
    }
    Ok((low, high))
}

#[cfg(test)]
#[expect(
    clippy::float_cmp,
    reason = "exact fractions are compared exactly on purpose"
)]
mod tests {
    use super::{GrowthReason, Limit, Open, Sides, SpacePolicy, Spread};
    use crate::error::Error;
    use crate::space::Distribution;

    /// The tripwire for the recorded two-copy seam: the doctor's
    /// `rules::widened` renders **fixed ×2** advice in the `atune` facade,
    /// agreeing with this engine only because the default factor is 2.0. Its
    /// own half of the coupling is pinned there
    /// (`widened_doubles_the_span_in_the_right_coordinates`); this half pins
    /// the factor. If this test reds, do not just edit the number: the advice
    /// and the growth rule are about to drift, and that is the moment the
    /// dedup stops being optional.
    #[test]
    fn the_default_factor_is_the_one_the_doctors_advice_hardcodes() {
        assert!(
            (super::DEFAULT_FACTOR - 2.0).abs() < f64::EPSILON,
            "DEFAULT_FACTOR moved from 2.0: dedup `rules::widened` with `widen` \
             before shipping the new factor"
        );
    }

    // ------------------------------------------------- policy vocabulary

    #[test]
    fn open_validate_rejects_categorical_and_boolean_seeds() {
        assert!(matches!(
            Open::new(Distribution::new_with_boolean()).validate(),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            Open::new(Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap())
                .validate(),
            Err(Error::Unsupported(_))
        ));
    }

    /// `self.seed.validate()?` (bullet 0) is what catches a malformed
    /// seed -- a non-finite bound, an inverted range, a non-positive `log`
    /// low -- and it is also where a non-finite [`Spread`] surfaces, since
    /// [`Open::new_with_around`] bakes `Spread`'s value into the seed's bounds
    /// before `Open` ever stores it. None of these four shapes is caught by
    /// any other rule: `growable_bounds`'s zero-span check does not fire
    /// for any of them (`NaN == x` is always `false`, and none of the other
    /// three has equal bounds either), and `factor`/`max_expansions`/
    /// `limit` are all left at their harmless defaults -- so each assertion
    /// here would flip from `Err` to `Ok` if that delegation were removed.
    #[test]
    fn open_validate_rejects_a_seed_that_fails_distribution_validate() {
        // A NaN seed bound, written directly.
        assert!(matches!(
            Open::new_with_linear(f64::NAN..=1.0).validate(),
            Err(Error::InvalidSpace(_))
        ));
        // A non-finite bound reached through `Spread`, not written directly
        // -- every float in a policy must be finite, `limit` **and**
        // `Spread` included.
        assert!(matches!(
            Open::new_with_around(1.0, Spread::Times(f64::INFINITY)).validate(),
            Err(Error::InvalidSpace(_))
        ));
        // A logarithmic seed whose low bound is not strictly positive.
        assert!(matches!(
            Open::new_with_log(-1.0..=1.0).validate(),
            Err(Error::InvalidSpace(_))
        ));
        // An inverted range (`low > high`).
        assert!(matches!(
            Open::new_with_linear(5.0..=1.0).validate(),
            Err(Error::InvalidSpace(_))
        ));
    }

    /// A degenerate seed cannot grow. All three zero-span shapes
    /// -- a zero-span linear float, a zero-span stepped float, and a
    /// zero-span int -- must be refused alike.
    #[test]
    fn open_validate_rejects_zero_span_seeds() {
        assert!(matches!(
            Open::new_with_linear(0.95..=0.95).validate(),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            Open::new(Distribution::Float {
                low: 0.95,
                high: 0.95,
                log: false,
                step: Some(0.1),
            })
            .validate(),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            Open::new(Distribution::Int {
                low: 3,
                high: 3,
                log: false,
                step: 1,
            })
            .validate(),
            Err(Error::InvalidSpace(_))
        ));
        // A non-zero span of the same shapes must NOT be refused for this
        // reason (sanity check that the rule is not over-firing).
        Open::new_with_linear(0.0..=1.0).validate().unwrap();
    }

    /// `factor` must be finite and strictly greater than `1.0`.
    #[test]
    fn open_validate_rejects_a_bad_factor() {
        for bad in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.0,
            0.5,
            0.0,
            -2.0,
        ] {
            assert!(
                matches!(
                    Open::new_with_linear(0.0..=1.0).factor(bad).validate(),
                    Err(Error::InvalidSpace(_))
                ),
                "factor {bad} should have been refused"
            );
        }
        Open::new_with_linear(0.0..=1.0)
            .factor(2.0)
            .validate()
            .unwrap();
    }

    /// `max_expansions` is capped at 64 -- 64 itself is fine, 65 is
    /// refused.
    #[test]
    fn open_validate_rejects_max_expansions_above_64() {
        Open::new_with_linear(0.0..=1.0)
            .max_expansions(64)
            .validate()
            .expect("max_expansions 64 is valid");
        assert!(matches!(
            Open::new_with_linear(0.0..=1.0)
                .max_expansions(65)
                .validate(),
            Err(Error::InvalidSpace(_))
        ));
    }

    /// Every float in a policy must be finite, `limit` included -- an
    /// unbounded side is spelled by omitting the limit, never by `inf`.
    ///
    /// `+inf` as a low limit and `-inf` as a high limit both *also* satisfy
    /// the "excludes the seed" rule against any finite seed -- an
    /// infinitely-wide bound trivially looks tighter than any finite seed on
    /// the wrong side -- so asserting only `Err(Error::InvalidSpace(_))` for
    /// those two cannot tell which rule fired. This test instead asserts on
    /// the message, and separately exercises the two spellings that
    /// "excludes the seed" does *not* coincidentally catch: `-inf` as a low
    /// limit and `+inf` as a high limit are each *more permissive* than any
    /// finite seed bound, so only the finiteness check can refuse them --
    /// and `..=f64::INFINITY` is exactly the spelling the finiteness rule
    /// exists for (an unbounded side is spelled by omitting the limit, never
    /// by `inf`).
    #[test]
    fn open_validate_rejects_a_non_finite_limit() {
        fn invalid_space_message(open: &Open) -> String {
            match open.validate() {
                Err(Error::InvalidSpace(message)) => message,
                other => panic!("expected Err(Error::InvalidSpace(_)), got {other:?}"),
            }
        }

        for bound in [
            Open::new_with_linear(0.0..=1.0).limit(f64::NAN..),
            Open::new_with_linear(0.0..=1.0).limit(..=f64::NAN),
            Open::new_with_linear(0.0..=1.0).limit(f64::INFINITY..),
            Open::new_with_linear(0.0..=1.0).limit(..=f64::NEG_INFINITY),
            Open::new_with_linear(0.0..=1.0).limit(f64::NEG_INFINITY..),
            Open::new_with_linear(0.0..=1.0).limit(..=f64::INFINITY),
        ] {
            let message = invalid_space_message(&bound);
            assert!(
                message.contains("finite"),
                "expected a finiteness message, got: {message}"
            );
        }
    }

    /// A limit whose side excludes its own seed is refused -- a
    /// ceiling below the seed's own high, or a floor above the seed's own
    /// low.
    #[test]
    fn open_validate_rejects_a_limit_that_excludes_the_seed() {
        // loguniform(1e-5, 1e-2, open, limit=..=1e-3): `Open::validate`'s own example.
        assert!(matches!(
            Open::new_with_log(1e-5..=1e-2).limit(..=1e-3).validate(),
            Err(Error::InvalidSpace(_))
        ));
        // Symmetric on the low side: a floor above the seed's own low.
        assert!(matches!(
            Open::new_with_linear(1.0..=10.0).limit(2.0..).validate(),
            Err(Error::InvalidSpace(_))
        ));
        // A limit that sits exactly on the seed's own bound is attainable,
        // not excluding -- `..=` means the limit is reachable.
        Open::new_with_log(1e-5..=1e-2)
            .limit(..=1e-2)
            .validate()
            .unwrap();
        Open::new_with_linear(1.0..=10.0)
            .limit(1.0..)
            .validate()
            .unwrap();
    }

    /// A limit whose side contradicts the declared `Sides` is
    /// refused -- a limit on a side that can never move.
    #[test]
    fn open_validate_rejects_a_limit_that_contradicts_sides() {
        assert!(
            matches!(
                Open::new_with_linear(0.0..=1.0)
                    .up()
                    .limit(-1.0..)
                    .validate(),
                Err(Error::InvalidSpace(_))
            ),
            "sides only permits the high side to grow, but a low limit was set"
        );
        assert!(
            matches!(
                Open::new_with_linear(0.0..=1.0)
                    .down()
                    .limit(..=2.0)
                    .validate(),
                Err(Error::InvalidSpace(_))
            ),
            "sides only permits the low side to grow, but a high limit was set"
        );
        // The matching side is never a contradiction.
        Open::new_with_linear(0.0..=1.0)
            .up()
            .limit(..=2.0)
            .validate()
            .expect("matching high limit is valid");
        Open::new_with_linear(0.0..=1.0)
            .down()
            .limit(-1.0..)
            .validate()
            .expect("matching low limit is valid");
        // `Sides::Both` never contradicts either limit.
        Open::new_with_linear(0.0..=1.0)
            .limit(-1.0..)
            .limit(..=2.0)
            .validate()
            .expect("both limits are valid");
    }

    /// The documented defaults: `Sides::Both`, no limit on either
    /// side, `factor = 2.0`, `max_expansions = 8`.
    #[test]
    fn open_defaults_match_the_spec() {
        let open = Open::new_with_linear(0.0..=1.0);
        assert_eq!(
            open,
            Open {
                seed: Distribution::Float {
                    low: 0.0,
                    high: 1.0,
                    log: false,
                    step: None,
                },
                sides: Sides::Both,
                limit: Limit {
                    low: None,
                    high: None,
                },
                factor: 2.0,
                max_expansions: 8,
            }
        );
    }

    /// The builder chain must produce exactly the struct literal it sugars
    /// -- no hidden extra state, no default drift.
    #[test]
    fn open_builder_matches_the_struct_literal_it_sugars() {
        let built = Open::new_with_log(1e-5..=1e-2).up().limit(..=1.0);
        let literal = Open {
            seed: Distribution::Float {
                low: 1e-5,
                high: 1e-2,
                log: true,
                step: None,
            },
            sides: Sides::Up,
            limit: Limit {
                low: None,
                high: Some(1.0),
            },
            factor: 2.0,
            max_expansions: 8,
        };
        assert_eq!(built, literal);

        // `.limit()` merges across two calls rather than overwriting.
        let both_limits = Open::new_with_linear(0.0..=1.0).limit(-1.0..).limit(..=2.0);
        assert_eq!(
            both_limits.limit,
            Limit {
                low: Some(-1.0),
                high: Some(2.0),
            }
        );
    }

    /// The worked examples for `around`: `times` is multiplicative
    /// and logarithmic, `plus` is additive and linear.
    #[test]
    fn open_around_matches_the_spec_worked_examples() {
        // Expected bounds are computed with the same arithmetic `around`
        // itself uses (`center / f`, `center * f`), not re-typed decimal
        // literals: `3e-4 / 10.0` is one ULP away from the decimal `3e-5`,
        // and `Open`'s equality is exact (every float finite, no
        // tolerance).
        let times = Open::new_with_around(3e-4, Spread::Times(10.0));
        assert_eq!(
            times,
            Open {
                seed: Distribution::Float {
                    low: 3e-4_f64 / 10.0,
                    high: 3e-4_f64 * 10.0,
                    log: true,
                    step: None,
                },
                sides: Sides::Both,
                limit: Limit::default(),
                factor: 2.0,
                max_expansions: 8,
            }
        );
        times.validate().unwrap();

        let plus = Open::new_with_around(0.99, Spread::Plus(0.009));
        assert_eq!(
            plus,
            Open {
                seed: Distribution::Float {
                    low: 0.99_f64 - 0.009,
                    high: 0.99_f64 + 0.009,
                    log: false,
                    step: None,
                },
                sides: Sides::Both,
                limit: Limit::default(),
                factor: 2.0,
                max_expansions: 8,
            }
        );
        plus.validate().unwrap();
    }

    /// A valid policy of each declared shape round-trips through serde
    /// unchanged -- continuous log, continuous linear, an integer seed via
    /// the general [`Open::new`] constructor, and each `around` flavor.
    #[test]
    fn open_round_trips_through_serde_for_every_shape() {
        let shapes = [
            Open::new_with_log(1e-5..=1e-2).up().limit(..=1.0),
            Open::new_with_linear(0.0..=1.0).down().limit(-1.0..),
            Open::new_with_around(3e-4, Spread::Times(10.0)),
            Open::new_with_around(0.99, Spread::Plus(0.009)),
            Open::new(Distribution::try_new_with_log_int(1, 1000).unwrap())
                .up()
                .limit(..=1_000_000.0),
            Open::new(Distribution::try_new_with_stepped_int(0, 512, 8).unwrap()).factor(1.5),
        ];
        for open in shapes {
            open.validate().expect("fixture must itself be valid");
            let json = serde_json::to_string(&open).unwrap();
            let restored: Open = serde_json::from_str(&json).unwrap();
            assert_eq!(open, restored, "round trip through {json}");
        }
    }

    /// The write-once resume comparison depends on equality being exact,
    /// which depends on every valid `Open` surviving a serde round trip --
    /// including one built from a hand-built, off-grid stepped
    /// `Distribution`. `Distribution::validate` does not check grid
    /// alignment, so `Distribution::Float { high: 11.0, step: Some(3.0),
    /// .. }` passes it even though `9.0` is the true, attainable top grid
    /// point; without normalizing on the way into `Open::new`, this seed
    /// would serialize with `high: 11.0` verbatim and deserialize with
    /// `high: 9.0` (via `Distribution`'s own `TryFrom`), so `policy !=
    /// restored` and the resume check would report a change nobody made.
    #[test]
    fn open_new_normalizes_an_off_grid_stepped_seed_so_it_round_trips() {
        let off_grid = Distribution::Float {
            low: 0.0,
            high: 11.0,
            log: false,
            step: Some(3.0),
        };
        let open = Open::new(off_grid);

        // The seed is snapped onto the grid immediately, not merely on the
        // next deserialization.
        assert!(
            matches!(open.seed(), Distribution::Float { high, .. } if *high == 9.0),
            "expected the seed's high bound to be snapped onto the grid at 9.0, got {:?}",
            open.seed()
        );
        open.validate().unwrap();

        let json = serde_json::to_string(&open).unwrap();
        let restored: Open = serde_json::from_str(&json).unwrap();
        assert_eq!(open, restored, "round trip through {json}");

        // The same protection for an int seed's off-grid `high`.
        let off_grid_int = Distribution::Int {
            low: 0,
            high: 10,
            log: false,
            step: 3,
        };
        let open_int = Open::new(off_grid_int);
        assert!(
            matches!(open_int.seed(), Distribution::Int { high: 9, .. }),
            "expected the seed's high bound to be snapped onto the grid at 9, got {:?}",
            open_int.seed()
        );
        let json_int = serde_json::to_string(&open_int).unwrap();
        let restored_int: Open = serde_json::from_str(&json_int).unwrap();
        assert_eq!(open_int, restored_int, "round trip through {json_int}");
    }

    /// An already-invalid seed is left exactly as given by `Open::new` --
    /// normalization is not silently substituted for the refusal
    /// `Open::validate` (via `Distribution::validate`) is responsible for.
    #[test]
    fn open_new_leaves_an_invalid_seed_for_validate_to_report() {
        let inverted = Distribution::Float {
            low: 5.0,
            high: 1.0,
            log: false,
            step: None,
        };
        let open = Open::new(inverted);
        assert!(
            matches!(open.seed(), Distribution::Float { low, high, .. } if *low == 5.0 && *high == 1.0),
            "expected the inverted bounds to survive unchanged, got {:?}",
            open.seed()
        );
        assert!(matches!(open.validate(), Err(Error::InvalidSpace(_))));
    }

    /// The `limit` field's own JSON shape is a self-describing
    /// `{"low": ..., "high": ...}` object, not an unlabeled two-element
    /// array, and an absent side serializes as `null` -- never `inf`.
    #[test]
    fn open_limit_serializes_as_a_named_low_high_object() {
        let open = Open::new_with_log(1e-5..=1e-2).up().limit(..=1.0);
        let value: serde_json::Value = serde_json::to_value(&open).unwrap();
        assert_eq!(
            value["limit"],
            serde_json::json!({"low": null, "high": 1.0})
        );
    }

    /// [`SpacePolicy::insert`] runs [`Open::validate`] before storing, so a
    /// malformed declaration cannot enter a policy silently.
    #[test]
    fn space_policy_insert_validates_before_storing() {
        let bad = Open::new_with_linear(0.5..=0.5); // zero span
        assert!(matches!(
            SpacePolicy::new().insert("lr", bad),
            Err(Error::InvalidSpace(_))
        ));
    }

    #[test]
    fn space_policy_get_finds_what_was_inserted() {
        let lr = Open::new_with_log(1e-5..=1e-2).up().limit(..=1.0);
        let policy = SpacePolicy::new().insert("lr", lr.clone()).unwrap();
        assert_eq!(policy.get("lr"), Some(&lr));
        assert_eq!(policy.get("width"), None);
    }

    /// A whole [`SpacePolicy`] of several parameters round-trips through
    /// serde unchanged, keyed by name.
    #[test]
    fn space_policy_round_trips_through_serde() {
        let policy = SpacePolicy::new()
            .insert("lr", Open::new_with_log(1e-5..=1e-2).up().limit(..=1.0))
            .unwrap()
            .insert("width", Open::new_with_around(256.0, Spread::Times(2.0)))
            .unwrap()
            .insert(
                "momentum",
                Open::new_with_linear(0.9..=0.99).down().limit(0.5..),
            )
            .unwrap();

        let json = serde_json::to_string(&policy).unwrap();
        let restored: SpacePolicy = serde_json::from_str(&json).unwrap();
        assert_eq!(policy, restored);

        // `#[serde(transparent)]`: the top-level shape is the bare
        // name-to-policy map, not a wrapper object.
        let value: serde_json::Value = serde_json::to_value(&policy).unwrap();
        assert!(value.is_object());
        assert!(value.get("lr").is_some());
        assert!(value.get("width").is_some());
        assert!(value.get("momentum").is_some());
    }

    /// The precedent [`Distribution`]'s own `DistributionRepr`
    /// sets (`space/distribution.rs`): deserialization must run the same
    /// validation the constructors do, so a hand-edited state blob cannot
    /// introduce what [`Open::validate`] would refuse and have it reload
    /// silently. Each JSON literal below is otherwise a valid, well-formed
    /// `Open` -- only the one named field is bad -- so this exercises
    /// `OpenRepr`'s `TryFrom`, not JSON parsing.
    #[test]
    fn open_deserialize_runs_validate() {
        // `max_expansions` above the cap -- exactly the ask-path
        // denial-of-service the cap exists to bound; `u32::MAX` parses as a
        // `u32` without incident, so only `Open::validate` stops it.
        let too_many_expansions = format!(
            r#"{{"seed":{{"Float":{{"low":1e-5,"high":1e-2,"log":true,"step":null}}}},
                "sides":"Both","limit":{{"low":null,"high":null}},"factor":2.0,
                "max_expansions":{}}}"#,
            u32::MAX
        );
        assert!(
            serde_json::from_str::<Open>(&too_many_expansions).is_err(),
            "max_expansions above the cap must not reload silently"
        );

        // `factor == 1.0`: the exact no-op policy validation refuses.
        let no_op_factor = r#"{"seed":{"Float":{"low":0.0,"high":1.0,"log":false,"step":null}},
            "sides":"Both","limit":{"low":null,"high":null},"factor":1.0,"max_expansions":8}"#;
        assert!(
            serde_json::from_str::<Open>(no_op_factor).is_err(),
            "factor == 1.0 must not reload silently"
        );

        // A `limit` that excludes the seed's own high bound -- the
        // same `loguniform(1e-5,1e-2,limit=..=1e-3)` example.
        let excludes_seed = r#"{"seed":{"Float":{"low":1e-5,"high":1e-2,"log":true,"step":null}},
            "sides":"Both","limit":{"low":null,"high":1e-3},"factor":2.0,"max_expansions":8}"#;
        assert!(
            serde_json::from_str::<Open>(excludes_seed).is_err(),
            "a limit excluding the seed must not reload silently"
        );

        // A well-formed control: proves the fixtures above are rejected for
        // the one field changed, not for some unrelated JSON-shape mistake.
        let valid = r#"{"seed":{"Float":{"low":0.0,"high":1.0,"log":false,"step":null}},
            "sides":"Both","limit":{"low":null,"high":null},"factor":2.0,"max_expansions":8}"#;
        serde_json::from_str::<Open>(valid).unwrap();
    }

    /// The same protection through [`SpacePolicy`]'s `#[serde(transparent)]`
    /// wrapper -- proves the fix propagates: a policy blob is refused if any
    /// one of its entries would be individually, not only when `Open` is
    /// deserialized directly. This is the exact failure scenario the review
    /// named: a `StateBlob` under `Scope::Named(study,
    /// "atune.space_policy.<name>")` carrying `"max_expansions": 4294967295`.
    #[test]
    fn space_policy_deserialize_runs_validate_per_entry() {
        let blob = format!(
            r#"{{"lr":{{"seed":{{"Float":{{"low":1e-5,"high":1e-2,"log":true,"step":null}}}},
                "sides":"Both","limit":{{"low":null,"high":null}},"factor":2.0,
                "max_expansions":{}}}}}"#,
            u32::MAX
        );
        assert!(
            serde_json::from_str::<SpacePolicy>(&blob).is_err(),
            "a policy blob with one over-cap entry must not reload silently"
        );
    }

    #[test]
    fn space_policy_new_is_empty() {
        let policy = SpacePolicy::new();
        assert_eq!(policy.get("anything"), None);
        assert_eq!(policy, SpacePolicy::default());
        assert!(policy.is_empty());
        assert_eq!(policy.len(), 0);
    }

    #[test]
    fn space_policy_len_counts_distinct_open_names() {
        let policy = SpacePolicy::new()
            .insert("lr", Open::new_with_linear(0.0..=1.0))
            .unwrap()
            .insert("lr", Open::new_with_linear(0.0..=2.0))
            .unwrap()
            .insert("wd", Open::new_with_linear(0.0..=1.0))
            .unwrap();
        assert_eq!(policy.len(), 2, "a repeated name replaces, it does not add");
        assert_eq!(policy.len(), policy.iter().count());
        assert!(!policy.is_empty());
    }

    /// [`GrowthReason`] is plain, order- and hash-stable vocabulary used by
    /// growth events and `widen()`.
    #[test]
    fn growth_reason_is_a_plain_totally_ordered_enum() {
        use std::collections::BTreeSet;
        let all = [
            GrowthReason::Crowding,
            GrowthReason::VetoRolledBack,
            GrowthReason::VetoFrozen,
            GrowthReason::LimitReached,
            GrowthReason::CapReached,
            GrowthReason::SignBarrier,
            GrowthReason::NotRepresentable,
        ];
        let set: BTreeSet<_> = all.iter().copied().collect();
        assert_eq!(set.len(), all.len(), "all seven variants are distinct");
    }
}
