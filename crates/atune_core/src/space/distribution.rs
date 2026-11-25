//! Distributions and the single transform layer.
//!
//! A [`Distribution`] declares the support of one parameter. It is also the
//! **only** place where numeric erasure happens: samplers that want to think
//! in vectors call [`Distribution::to_unit`] / [`Distribution::from_unit`] and
//! nothing else. Log scaling, step snapping
//! and categorical indexing therefore have exactly one implementation, and a
//! new sampler cannot get them subtly wrong.
//!
//! # Errors and parameter names
//!
//! This layer does not know parameter *names* — a distribution is a value, not
//! a schema entry. Errors raised here use the placeholder name `<unnamed>`;
//! callers that know the name (the suggest API, the schema) are expected to
//! re-map them.
// Design provenance:
// values, distributions and the single transform layer —
// `docs/concepts/search-spaces.md`.

use crate::error::{Error, Result};
use crate::space::value::{CatChoices, ParamValue, ValueKind};
use serde::{Deserialize, Serialize};

/// Maximum float rounding allowance for a value reconstructed from its grid
/// cell. The effective allowance is also bounded by a few ULPs and one quarter
/// of a cell, so it cannot admit a resolvable half-cell.
const GRID_TOLERANCE: f64 = 1e-9;

/// The largest grid [`Distribution::grid_values`] will materialize.
///
/// `2^20` points — roughly 16 MiB of [`ParamValue`] — is far more than a
/// `Grid` sampler could plausibly exhaust, and bounding it is what keeps
/// `grid_values` a *total* function: a distribution such as
/// `Distribution::try_new_with_int(0, i64::MAX)` reports its true
/// [`cardinality`](Distribution::cardinality) but declines to enumerate it,
/// instead of aborting the process on a capacity overflow.
pub const MAX_GRID_POINTS: u64 = 1 << 20;

/// How many whole steps fit between `lo` and `hi`, without forming their span.
///
/// The direct `(hi - lo) / step` overflows to infinity for a perfectly legal
/// pair of finite bounds — `[-f64::MAX, f64::MAX]` is the extreme case, but any
/// range wider than `f64::MAX` does it. That infinity is indistinguishable from
/// the *other* way the quotient goes non-finite (a subnormal `step`, where the
/// grid really is finer than `f64` can index), and the two want opposite
/// answers: an over-wide span has an ordinary, indexable grid, while an
/// over-fine step has none.
///
/// Halving both ends before subtracting keeps the difference inside `f64` (the
/// true span is at most `2·f64::MAX`) and doubling the quotient restores the
/// count, so only a genuinely unindexable grid still comes back non-finite.
/// Every view of one grid — [`Distribution::contains`],
/// [`cardinality`](Distribution::cardinality),
/// [`from_unit`](Distribution::from_unit) and the normalization — divides
/// through here, so they cannot disagree about which cell a value sits in.
fn cells_between(hi: f64, lo: f64, step: f64) -> f64 {
    let span = hi - lo;
    if span.is_finite() {
        span / step
    } else {
        // Scaling by a power of two is exact for every normal operand, so this
        // costs no accuracy the subsequent division does not already cost.
        (hi.mul_add(0.5, -(lo * 0.5)) / step) * 2.0
    }
}

/// The cell count `n` and the exact last grid point of a stepped float range.
///
/// The `high` bound is treated as on-grid when it matches the reconstructed
/// nearest grid point within [`float_grid_match`] — in which case `high` itself
/// is returned verbatim as the last grid point, so no arithmetic can make it
/// drift. Otherwise the count is floored and the last grid point is
/// `low + n * step`.
///
/// Returns `None` when the cell count is not finite: the grid is then finer
/// than `f64` can index, and callers saturate rather than collapse. A span too
/// *wide* for `f64` is not that case and does not land here — see
/// [`cells_between`].
fn float_grid(low: f64, high: f64, step: f64) -> Option<(f64, f64)> {
    let cells = cells_between(high, low, step);
    if !cells.is_finite() {
        return None;
    }
    let rounded = cells.round();
    let reconstructed = rounded.mul_add(step, low);
    if rounded >= 0.0 && float_grid_match(high, reconstructed, step) {
        Some((rounded, high))
    } else {
        let n = cells.floor().max(0.0);
        Some((n, n.mul_add(step, low)))
    }
}

/// Whether `value` is a representational rounding of the grid point.
///
/// Comparing the quotient to an integer with a relative tolerance grows the
/// tolerance in proportion to the cell index, eventually treating a true
/// half-cell as aligned. Reconstructing the candidate and allowing only a few
/// value ULPs avoids that growth. The quarter-cell cap keeps this test strict
/// even when the value's ULP is larger than the grid step.
fn float_grid_match(value: f64, reconstructed: f64, step: f64) -> bool {
    if !value.is_finite() || !reconstructed.is_finite() {
        return false;
    }
    let magnitude = value.abs().max(reconstructed.abs());
    let ulp = if magnitude == 0.0 {
        f64::from_bits(1)
    } else {
        f64::from_bits(magnitude.to_bits() + 1) - magnitude
    };
    let allowance = (ulp * 4.0)
        .min(step * 0.25)
        .min(GRID_TOLERANCE * step.max(1.0));
    (value - reconstructed).abs() <= allowance
}

/// Whether a finite cell coordinate identifies an integer cell.
///
/// This deliberately uses the original strict fractional-cell rule rather than
/// a magnitude-growing tolerance: a relative tolerance eventually accepts a
/// genuine half-cell once the quotient grows large. Coordinates outside
/// `f64`'s exact integer window are refused because their fractional part is no
/// longer evidence that the original real-valued ratio was integral.
fn is_representable_cell(cells: f64) -> bool {
    const MAX_EXACT_INTEGER: f64 = 9_007_199_254_740_992.0; // 2^53
    if !cells.is_finite() || !(0.0..=MAX_EXACT_INTEGER).contains(&cells) {
        return false;
    }
    cells.fract().abs() < f64::EPSILON
}

/// Whether a numeric range is walked linearly or logarithmically.
///
/// This is the ergonomic front end of the `log` flag on
/// [`Distribution::Float`] and [`Distribution::Int`]; the suggest API takes a
/// `Scale` so that call sites read as
/// `suggest_f64("lr", 1e-5..=1e-2, Scale::Log)`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum Scale {
    /// Uniform in the value itself.
    #[default]
    Linear,
    /// Uniform in the logarithm of the value; requires a strictly positive
    /// lower bound.
    Log,
}

impl Scale {
    /// `true` for [`Scale::Log`].
    #[must_use]
    pub const fn is_log(self) -> bool {
        matches!(self, Self::Log)
    }

    /// The scale corresponding to a raw `log` flag.
    #[must_use]
    pub const fn from_log(log: bool) -> Self {
        if log { Self::Log } else { Self::Linear }
    }
}

impl From<bool> for Scale {
    fn from(log: bool) -> Self {
        Self::from_log(log)
    }
}

/// The support of one parameter.
///
/// # Validity
///
/// The variants carry public fields so that the shape matches the frozen seam
/// and pattern matching stays natural. That
/// means a caller *can* build a nonsensical distribution by hand. Every method
/// on this type therefore tolerates an invalid value: transforms return
/// [`Error::InvalidSpace`], and the predicate-style methods return `false` /
/// `None`. Nothing panics. Prefer the fallible constructors
/// ([`Distribution::try_new_with_float`], [`Distribution::try_new_with_int`], …), which validate up
/// front; deserialization validates too.
///
/// # Stepped ranges are normalized
///
/// The constructors and the deserializer **snap a stepped range's `high` down
/// onto the step grid**, because a `high` that is not reachable from `low` in
/// whole steps has no consistent meaning: `contains`, `cardinality`,
/// `grid_values` and `from_unit` would each have to guess. So
/// `Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0)` stores `high == 9.0`, and the
/// *effective* bounds are always the ones the distribution reports. A `high`
/// that reconstructs to the nearest grid point within the bounded
/// float-rounding allowance is kept bit-for-bit:
/// `Distribution::try_new_with_stepped_float(0.0, 0.7, 0.1)` keeps `0.7` and has eight grid
/// points, even though `0.7 / 0.1` is not exact in binary.
///
/// A hand-built variant skips that normalization, so its `high` may sit off
/// the grid. The methods stay consistent regardless — they derive the grid
/// from `low` and `step`, never from an unreachable `high`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "DistributionRepr", into = "DistributionRepr")]
pub enum Distribution {
    /// A floating-point range.
    Float {
        /// Inclusive lower bound.
        low: f64,
        /// Inclusive upper bound. When `step` is set, the constructors snap
        /// this **down to the last grid point** (see the type-level *Stepped
        /// ranges are normalized*); it is then always attainable.
        high: f64,
        /// Sample uniformly in `ln(value)` instead of `value`.
        log: bool,
        /// Discretization step, measured from `low`. `None` is continuous.
        step: Option<f64>,
    },
    /// An integer range.
    Int {
        /// Inclusive lower bound.
        low: i64,
        /// Inclusive upper bound. When `step` exceeds `1`, the constructors
        /// snap this **down to the last grid point**, exactly as for
        /// [`Distribution::Float`].
        high: i64,
        /// Sample uniformly in `ln(value)` instead of `value`.
        log: bool,
        /// Discretization step, measured from `low`; at least `1`, and exactly
        /// `1` when `log` is set.
        step: i64,
    },
    /// A categorical choice.
    Cat {
        /// The stable labels; [`ParamValue::Cat`] indexes them.
        choices: CatChoices,
    },
    /// A boolean, treated throughout as a two-choice categorical
    /// (`false` = index 0, `true` = index 1).
    Bool,
}

impl Distribution {
    // ----------------------------------------------------------------- ctors

    /// A continuous linear float range.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if a bound is not finite or `low > high`.
    pub fn try_new_with_float(low: f64, high: f64) -> Result<Self> {
        Self::try_new_with_float_options(low, high, Scale::Linear, None)
    }

    /// A continuous logarithmic float range.
    ///
    /// # Errors
    ///
    /// As [`Distribution::try_new_with_float`], plus `low` must be strictly positive.
    pub fn try_new_with_log_float(low: f64, high: f64) -> Result<Self> {
        Self::try_new_with_float_options(low, high, Scale::Log, None)
    }

    /// A linear float range discretized to a step grid anchored at `low`.
    ///
    /// ⚠️ **`high` is snapped down onto the grid** when it is not reachable
    /// from `low` in whole steps — see [`Distribution::try_new_with_float_options`].
    ///
    /// ```
    /// use atune_core::space::Distribution;
    ///
    /// // 11.0 is not 0.0 + k * 3.0 for any whole k: the bound moves to 9.0.
    /// let d = Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0).unwrap();
    /// assert!(matches!(d, Distribution::Float { high, .. } if high == 9.0));
    /// assert_eq!(d.cardinality(), Some(4)); // 0, 3, 6, 9
    ///
    /// // 0.7 reconstructs to the nearest grid point, so it is kept.
    /// let e = Distribution::try_new_with_stepped_float(0.0, 0.7, 0.1).unwrap();
    /// assert!(matches!(e, Distribution::Float { high, .. } if high == 0.7));
    /// assert_eq!(e.cardinality(), Some(8));
    /// ```
    ///
    /// # Errors
    ///
    /// As [`Distribution::try_new_with_float`], plus `step` must be finite and positive.
    pub fn try_new_with_stepped_float(low: f64, high: f64, step: f64) -> Result<Self> {
        Self::try_new_with_float_options(low, high, Scale::Linear, Some(step))
    }

    /// The general float constructor.
    ///
    /// # Normalization
    ///
    /// With a `step`, the *stored* `high` is the last grid point rather than
    /// the declared bound. `(high - low) / step` is computed; if the declared
    /// `high` matches the reconstructed nearest grid point within the bounded
    /// float-rounding allowance used by [`contains`](Distribution::contains),
    /// `high` is kept verbatim. Otherwise the cell count is floored and `high`
    /// is rewritten to `low + n * step`. This matches Optuna, which likewise
    /// adjusts `high` for stepped distributions, and it is what makes
    /// [`contains`](Distribution::contains),
    /// [`cardinality`](Distribution::cardinality),
    /// [`grid_values`](Distribution::grid_values) and
    /// [`from_unit`](Distribution::from_unit) agree: the support has exactly
    /// `n + 1` points, the last of which is the reported `high`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if a bound or the step is not finite,
    /// `low > high`, `step <= 0`, `Scale::Log` with `low <= 0`, or logarithmic scale combined
    /// with a step (a logarithmic *and* uniformly stepped grid is
    /// ill-defined; Optuna rejects it too).
    pub fn try_new_with_float_options(
        low: f64,
        high: f64,
        scale: Scale,
        step: Option<f64>,
    ) -> Result<Self> {
        let dist = Self::Float {
            low,
            high,
            log: scale.is_log(),
            step,
        };
        dist.validate()?;
        Ok(dist.normalized())
    }

    /// A linear integer range with unit step.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `low > high`.
    pub fn try_new_with_int(low: i64, high: i64) -> Result<Self> {
        Self::try_new_with_int_options(low, high, Scale::Linear, 1)
    }

    /// A logarithmic integer range (implies unit step).
    ///
    /// # Errors
    ///
    /// As [`Distribution::try_new_with_int`], plus `low` must be strictly positive.
    pub fn try_new_with_log_int(low: i64, high: i64) -> Result<Self> {
        Self::try_new_with_int_options(low, high, Scale::Log, 1)
    }

    /// A linear integer range discretized to a step grid anchored at `low`.
    ///
    /// ⚠️ **`high` is snapped down onto the grid** when it is not reachable
    /// from `low` in whole steps — see [`Distribution::try_new_with_int_options`].
    ///
    /// ```
    /// use atune_core::space::Distribution;
    ///
    /// let d = Distribution::try_new_with_stepped_int(0, 10, 3).unwrap();
    /// assert!(matches!(d, Distribution::Int { high, .. } if high == 9));
    /// assert_eq!(d.cardinality(), Some(4)); // 0, 3, 6, 9
    /// ```
    ///
    /// # Errors
    ///
    /// As [`Distribution::try_new_with_int`], plus `step` must be at least `1`.
    pub fn try_new_with_stepped_int(low: i64, high: i64, step: i64) -> Result<Self> {
        Self::try_new_with_int_options(low, high, Scale::Linear, step)
    }

    /// The general integer constructor.
    ///
    /// # Normalization
    ///
    /// As [`Distribution::try_new_with_float_options`]: with `step > 1` the stored `high`
    /// becomes `low + n * step` where `n = (high - low) / step` (integer
    /// division), so the reported upper bound is always attainable. Integer
    /// arithmetic is exact, so no tolerance is involved.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `low > high`, `step < 1`, logarithmic scale with
    /// `low <= 0`, or logarithmic scale with `step != 1`.
    pub fn try_new_with_int_options(low: i64, high: i64, scale: Scale, step: i64) -> Result<Self> {
        let dist = Self::Int {
            low,
            high,
            log: scale.is_log(),
            step,
        };
        dist.validate()?;
        Ok(dist.normalized())
    }

    /// A categorical distribution over an already-validated choice set.
    #[must_use]
    pub const fn new_with_categorical_choices(choices: CatChoices) -> Self {
        Self::Cat { choices }
    }

    /// A categorical distribution over labels.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the labels are empty or contain duplicates.
    pub fn try_new_with_categorical_labels<I, S>(labels: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Ok(Self::Cat {
            choices: CatChoices::try_new(labels)?,
        })
    }

    /// A boolean distribution.
    #[must_use]
    pub const fn new_with_boolean() -> Self {
        Self::Bool
    }

    /// Snaps a stepped range's `high` down onto its step grid.
    ///
    /// Called by every constructor and by deserialization, always *after*
    /// [`validate`](Distribution::validate) — it assumes `low <= high` and a
    /// positive step. Continuous, categorical and unit-step distributions pass
    /// through untouched. See [`Distribution::try_new_with_float_options`] for the contract.
    fn normalized(self) -> Self {
        match self {
            Self::Float {
                low,
                high,
                log,
                step: Some(step),
            } => Self::Float {
                low,
                // A grid too fine for `f64` to index cannot be normalized;
                // leaving `high` alone is harmless, as every consumer then
                // treats the range as effectively continuous.
                high: float_grid(low, high, step).map_or(high, |(_, last)| last),
                log,
                step: Some(step),
            },
            Self::Int {
                low,
                high,
                log,
                step,
            } if step > 1 => {
                let cells = (i128::from(high) - i128::from(low)) / i128::from(step);
                let last = i128::from(low) + cells * i128::from(step);
                Self::Int {
                    low,
                    // `last` lies in `[low, high]`, so it always fits.
                    high: i64::try_from(last).unwrap_or(high),
                    log,
                    step,
                }
            }
            other => other,
        }
    }

    // ------------------------------------------------------------ inspection

    /// The kind of [`ParamValue`] this distribution produces.
    #[must_use]
    pub const fn value_kind(&self) -> ValueKind {
        match self {
            Self::Float { .. } => ValueKind::F64,
            Self::Int { .. } => ValueKind::I64,
            Self::Cat { .. } => ValueKind::Cat,
            Self::Bool => ValueKind::Bool,
        }
    }

    /// `true` when `self` could have been produced by growing `seed` —
    /// same kind, same `log` flag, same step/choice structure, bounds a
    /// superset, and (for a stepped support) a grid still anchored so that
    /// every point `seed` supported remains supported.
    ///
    /// A *predicate*, deliberately kept off the suggest hot path: the growth
    /// tests are its consumers, the monotonicity property test
    /// `growth_keeps_every_seed_value_supported` (`space/growth/tests.rs`)
    /// among them.
    #[must_use]
    #[expect(
        clippy::similar_names,
        reason = "the seed's fields deliberately mirror the live ones, field for field"
    )]
    pub fn is_expansion_of(&self, seed: &Self) -> bool {
        // This is a public predicate over public enum fields. Do not let an
        // invalid hand-built value reach the arithmetic below: NaN comparisons
        // and infinities can otherwise turn an unrepresentable alignment into
        // a false positive.
        if self.validate().is_err() || seed.validate().is_err() {
            return false;
        }
        match (self, seed) {
            (
                Self::Float {
                    low,
                    high,
                    log,
                    step,
                },
                Self::Float {
                    low: seed_low,
                    high: seed_high,
                    log: seed_log,
                    step: seed_step,
                },
            ) => Self::float_is_expansion(
                (*low, *high, *log, *step),
                (*seed_low, *seed_high, *seed_log, *seed_step),
                self,
            ),
            (
                Self::Int {
                    low,
                    high,
                    log,
                    step,
                },
                Self::Int {
                    low: seed_low,
                    high: seed_high,
                    log: seed_log,
                    step: seed_step,
                },
            ) => Self::int_is_expansion(
                (*low, *high, *log, *step),
                (*seed_low, *seed_high, *seed_log, *seed_step),
            ),
            // A categorical or boolean support cannot grow at all, so
            // the only "expansion" is identity.
            (a, b) => a == b,
        }
    }

    fn float_is_expansion(
        live: (f64, f64, bool, Option<f64>),
        seed: (f64, f64, bool, Option<f64>),
        distribution: &Self,
    ) -> bool {
        let (low, high, log, step) = live;
        let (seed_low, seed_high, baseline_log, seed_step) = seed;
        if log != baseline_log || step.is_some() != seed_step.is_some() {
            return false;
        }
        if low > seed_low || high < seed_high {
            return false;
        }
        match (step, seed_step) {
            (Some(step), Some(seed_step)) => {
                // Same grid pitch (compared as the stored bits, not
                // as arithmetic — the pitch is frozen, never
                // derived), and the anchor moved by a whole number
                // of steps (or not at all). The cell test alone
                // accepts a shift below `f64::EPSILON` of a coarse
                // step, so the live grid must also contain the
                // seed's anchor.
                step.to_bits() == seed_step.to_bits()
                    && is_representable_cell(cells_between(seed_low, low, step))
                    && distribution.contains(&ParamValue::F64(seed_low))
            }
            _ => true,
        }
    }

    fn int_is_expansion(live: (i64, i64, bool, i64), seed: (i64, i64, bool, i64)) -> bool {
        let (low, high, log, step) = live;
        let (seed_low, seed_high, baseline_log, seed_step) = seed;
        log == baseline_log
            && step == seed_step
            && low <= seed_low
            && high >= seed_high
            && (i128::from(seed_low) - i128::from(low)).rem_euclid(i128::from(step.max(1))) == 0
    }

    /// `true` if `log` scaling is in effect.
    #[must_use]
    pub const fn is_log(&self) -> bool {
        match self {
            Self::Float { log, .. } | Self::Int { log, .. } => *log,
            Self::Cat { .. } | Self::Bool => false,
        }
    }

    /// `true` if the support holds exactly one value.
    ///
    /// Single-valued parameters skip sampling entirely: the study loop assigns
    /// the only legal value — the
    /// *enqueued-fixed → single-valued → relative → independent* priority.
    #[must_use]
    pub fn is_single_valued(&self) -> bool {
        self.cardinality() == Some(1)
    }

    /// Checks the distribution's own invariants.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] describing the first violated invariant. See
    /// the constructors for the full list.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Float {
                low,
                high,
                log,
                step,
            } => Self::validate_float(*low, *high, *log, *step),
            Self::Int {
                low,
                high,
                log,
                step,
            } => Self::validate_int(*low, *high, *log, *step),
            // `CatChoices` cannot be constructed empty or with duplicates.
            Self::Cat { .. } | Self::Bool => Ok(()),
        }
    }

    fn validate_float(low: f64, high: f64, log: bool, step: Option<f64>) -> Result<()> {
        if !low.is_finite() || !high.is_finite() {
            return Err(Error::InvalidSpace(format!(
                "float bounds must be finite, got [{low}, {high}]"
            )));
        }
        if low > high {
            return Err(Error::InvalidSpace(format!(
                "float low must not exceed high, got [{low}, {high}]"
            )));
        }
        Self::validate_float_step(log, step)?;
        if log && low <= 0.0 {
            return Err(Error::InvalidSpace(format!(
                "a logarithmic float needs a strictly positive low, got {low}"
            )));
        }
        Ok(())
    }

    fn validate_float_step(log: bool, step: Option<f64>) -> Result<()> {
        if let Some(step) = step {
            if !step.is_finite() || step <= 0.0 {
                return Err(Error::InvalidSpace(format!(
                    "float step must be finite and positive, got {step}"
                )));
            }
            if log {
                return Err(Error::InvalidSpace(
                    "a float distribution cannot be both logarithmic and stepped".into(),
                ));
            }
        }
        Ok(())
    }

    fn validate_int(low: i64, high: i64, log: bool, step: i64) -> Result<()> {
        if low > high {
            return Err(Error::InvalidSpace(format!(
                "int low must not exceed high, got [{low}, {high}]"
            )));
        }
        if step < 1 {
            return Err(Error::InvalidSpace(format!(
                "int step must be at least 1, got {step}"
            )));
        }
        Self::validate_log_int(low, log, step)
    }

    fn validate_log_int(low: i64, log: bool, step: i64) -> Result<()> {
        if !log {
            return Ok(());
        }
        if low <= 0 {
            return Err(Error::InvalidSpace(format!(
                "a logarithmic int needs a strictly positive low, got {low}"
            )));
        }
        if step != 1 {
            return Err(Error::InvalidSpace(format!(
                "a logarithmic int must have step 1, got {step}"
            )));
        }
        Ok(())
    }

    /// `true` if `value` lies in this distribution's support.
    ///
    /// For a stepped distribution the value must also sit **on the grid**
    /// (within the bounded reconstructed float-rounding allowance). An invalid
    /// distribution contains nothing.
    ///
    /// One float grid cannot be indexed at all: when `(v - low) / step`
    /// overflows to infinity — a subnormal `step` — the grid is finer than
    /// `f64` can address, and *every* in-range value counts as on it. That is
    /// the same reading [`cardinality`](Distribution::cardinality) (which
    /// saturates) and [`from_unit`](Distribution::from_unit) (which skips the
    /// snap) already take, so the four views keep describing one grid.
    #[must_use]
    pub fn contains(&self, value: &ParamValue) -> bool {
        if self.validate().is_err() {
            return false;
        }
        match (self, value) {
            (
                Self::Float {
                    low, high, step, ..
                },
                ParamValue::F64(v),
            ) => Self::float_contains(*low, *high, *step, *v),
            (
                Self::Int {
                    low, high, step, ..
                },
                ParamValue::I64(v),
            ) => Self::int_contains(*low, *high, *step, *v),
            (Self::Cat { choices }, ParamValue::Cat(index)) => *index < choices.count(),
            (Self::Bool, ParamValue::Bool(_)) => true,
            _ => false,
        }
    }

    fn float_contains(low: f64, high: f64, step: Option<f64>, value: f64) -> bool {
        if !value.is_finite() || value < low || value > high {
            return false;
        }
        let Some(step) = step else {
            return true;
        };
        // `from_unit` deliberately leaves this range unsnapped:
        // its full cell count cannot be represented, so every
        // in-range f64 belongs to the effective support.
        if float_grid(low, high, step).is_none() {
            return true;
        }
        // `float_grid` found `high - low` indexable, and `value - low` is no
        // wider, so this count is finite too.
        let cells = cells_between(value, low, step);
        float_grid_match(value, cells.round().mul_add(step, low), step)
    }

    fn int_contains(low: i64, high: i64, step: i64, value: i64) -> bool {
        value >= low
            && value <= high
            && (i128::from(value) - i128::from(low)) % i128::from(step) == 0
    }

    /// The number of distinct values, or `None` for a continuous float.
    ///
    /// `None` means "unbounded resolution", nothing else: every other
    /// distribution — including a stepped float — is finite and reports its
    /// count. An invalid distribution reports `None`. Counts **saturate** at
    /// `u64::MAX`: a grid so fine that its cell count overflows is reported as
    /// the largest representable count, never as the smallest.
    #[must_use]
    pub fn cardinality(&self) -> Option<u64> {
        if self.validate().is_err() {
            return None;
        }
        match self {
            Self::Float {
                low, high, step, ..
            } => {
                let step = (*step)?;
                let Some((cells, _)) = float_grid(*low, *high, step) else {
                    // The cell count overflowed `f64`: the grid is enormous,
                    // not empty. Saturate, matching the `Int` arm below.
                    return Some(u64::MAX);
                };
                Some(f64_to_u64_saturating(cells).saturating_add(1))
            }
            Self::Int {
                low, high, step, ..
            } => {
                let span = i128::from(*high) - i128::from(*low);
                let cells = span / i128::from(*step);
                Some(u64::try_from(cells).unwrap_or(u64::MAX).saturating_add(1))
            }
            Self::Cat { choices } => Some(u64::from(choices.count())),
            Self::Bool => Some(2),
        }
    }

    /// Every value of a finite distribution, in ascending order.
    ///
    /// `None` when [`cardinality`](Distribution::cardinality) is `None` (a
    /// continuous float, or an invalid distribution), **or** when the grid
    /// exceeds [`MAX_GRID_POINTS`]. This is the primitive the `Grid` sampler
    /// enumerates.
    ///
    /// The last element is bit-for-bit the reported `high` (for a stepped
    /// range that is the normalized, attainable bound — see the type-level
    /// *Stepped ranges are normalized*), so a caller may compare against the
    /// bound exactly rather than within a tolerance.
    ///
    /// # Allocation
    ///
    /// The returned vector has [`cardinality`](Distribution::cardinality)
    /// elements, which is why the [`MAX_GRID_POINTS`] ceiling exists: an
    /// unbounded range such as `Distribution::try_new_with_int(0, i64::MAX)` returns `None`
    /// rather than attempting — and failing — to allocate its grid. Nothing
    /// here can panic or exhaust memory.
    #[must_use]
    pub fn grid_values(&self) -> Option<Vec<ParamValue>> {
        let count = self.cardinality()?;
        if count > MAX_GRID_POINTS {
            return None;
        }
        let count = usize::try_from(count).ok()?;
        match self {
            Self::Float {
                low, high, step, ..
            } => Self::float_grid_values(*low, *high, *step, count),
            Self::Int { low, step, .. } => Self::int_grid_values(*low, *step, count),
            Self::Cat { choices } => Some((0..choices.count()).map(ParamValue::Cat).collect()),
            Self::Bool => Some(vec![ParamValue::Bool(false), ParamValue::Bool(true)]),
        }
    }

    fn float_grid_values(
        low: f64,
        high: f64,
        step: Option<f64>,
        count: usize,
    ) -> Option<Vec<ParamValue>> {
        let step = step?;
        let (_, last) = float_grid(low, high, step)?;
        let mut values = Vec::with_capacity(count);
        // Every cell but the last is computed from `low`; the last one
        // is taken verbatim so that it cannot drift off the bound.
        for cell in 0..count.saturating_sub(1) {
            // The cast is exact for every `cell` a grid can hold at all
            // (`MAX_GRID_POINTS` is far below 2^53); the clamp keeps the
            // value inside the support regardless of rounding.
            #[expect(
                clippy::cast_precision_loss,
                reason = "bounded grid index; see comment"
            )]
            let value = (cell as f64).mul_add(step, low).min(last);
            values.push(ParamValue::F64(value));
        }
        values.push(ParamValue::F64(last));
        Some(values)
    }

    fn int_grid_values(low: i64, step: i64, count: usize) -> Option<Vec<ParamValue>> {
        let mut values = Vec::with_capacity(count);
        for cell in 0..count {
            let value = i128::from(low) + (cell as i128) * i128::from(step);
            values.push(ParamValue::I64(i64::try_from(value).ok()?));
        }
        Some(values)
    }

    /// Whether two distributions may describe the same parameter of one study.
    ///
    /// This is Optuna's compatibility gate, made explicit (see [when a space is
    /// wrong](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/)):
    ///
    /// - the **kind** must match — a parameter never changes from float to
    ///   categorical;
    /// - the **log flag** must match — the meaning of a stored unit coordinate
    ///   would otherwise change;
    /// - **categorical choice sets must be identical**, because
    ///   [`ParamValue::Cat`] stores an index and reordering the labels would
    ///   silently rewrite history;
    /// - **numeric bounds (and steps) may drift**, because a define-by-run
    ///   objective is allowed to widen or narrow a range between trials. Old
    ///   values stay valid; they simply may fall outside the new support.
    ///
    /// ```
    /// use atune_core::space::Distribution;
    ///
    /// let a = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    /// let b = Distribution::try_new_with_float(0.0, 2.0).unwrap();
    /// assert!(a.is_compatible_with(&b));                       // bounds may drift
    /// assert!(!a.is_compatible_with(&Distribution::try_new_with_log_float(1.0, 2.0).unwrap()));
    ///
    /// let x = Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap();
    /// let y = Distribution::try_new_with_categorical_labels(["adam", "sgd", "rmsprop"]).unwrap();
    /// assert!(!x.is_compatible_with(&y));                      // choice sets may not
    /// ```
    #[must_use]
    pub fn is_compatible_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Float { log: a, .. }, Self::Float { log: b, .. })
            | (Self::Int { log: a, .. }, Self::Int { log: b, .. }) => a == b,
            (Self::Cat { choices: a }, Self::Cat { choices: b }) => a == b,
            (Self::Bool, Self::Bool) => true,
            _ => false,
        }
    }

    // ------------------------------------------------------------- transform

    /// Maps a value to its unit coordinate in `[0, 1]`.
    ///
    /// | Kind | Formula |
    /// |---|---|
    /// | linear float / int | `(v - low) / (high - low)` |
    /// | logarithmic float / int | `(ln v - ln low) / (ln high - ln low)` |
    /// | categorical (`n` choices) | `(i + 0.5) / n` — the cell *centre* |
    /// | boolean | as a two-choice categorical: `0.25` / `0.75` |
    ///
    /// A degenerate *numeric* support (`low == high`) maps to `0.0` instead of
    /// dividing by zero. Categoricals have no such special case: a one-choice
    /// categorical (and likewise a one-choice `Cat`-shaped support) maps to its
    /// cell centre, `0.5`. Step grids do not affect this direction: an in-range
    /// value that is off the grid still gets its exact coordinate.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidSpace`] if the distribution is malformed;
    /// - [`Error::OutOfRange`] if the value has the wrong kind or lies outside
    ///   the bounds.
    pub fn to_unit(&self, value: &ParamValue) -> Result<f64> {
        self.validate()?;
        let unit = transform_to_unit(self, value)?;
        Ok(unit.clamp(0.0, 1.0))
    }

    /// Maps a unit coordinate back to a value in the support.
    ///
    /// The inverse of [`to_unit`](Distribution::to_unit), and total by
    /// construction: `u` is clamped to `[0, 1]`, the result is snapped to the
    /// nearest step-grid cell with the cell *index* clamped to the grid, and
    /// integers are rounded to nearest. It never panics, and
    /// `d.contains(&d.from_unit(u).unwrap())` holds for every `u` — the result
    /// is always a point of the support, not merely a value inside the bounds.
    ///
    /// Numeric bounds come back exactly: `u = 0` gives `low` and `u = 1` gives
    /// `high` (or the last grid point below it), on a logarithmic scale too,
    /// where `exp(ln x)` is not the identity in `f64`. Interior round trips,
    /// `from_unit(to_unit(v))`, are exact up to `f64` rounding, which for a
    /// logarithmic integer is about `v · ln v · 2^-52`. Once that passes half
    /// a step, from about `2^46` for unit steps, the round trip can return a
    /// neighbouring integer; the result is still a point of the support.
    ///
    /// Categorical coordinates use `floor(u * n)`, clamped to `n - 1`, which
    /// is the exact inverse of the cell-centre mapping used by `to_unit`.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidSpace`] if the distribution is malformed;
    /// - [`Error::OutOfRange`] if `u` is NaN (there is nothing to clamp it
    ///   to).
    pub fn from_unit(&self, u: f64) -> Result<ParamValue> {
        self.validate()?;
        if u.is_nan() {
            return Err(out_of_range("unit coordinate must be a number, got NaN"));
        }
        let u = u.clamp(0.0, 1.0);
        let value = match self {
            Self::Float {
                low,
                high,
                log,
                step,
            } => float_from_unit(*low, *high, *log, *step, u),
            Self::Int {
                low,
                high,
                log,
                step,
            } => int_from_unit(*low, *high, *log, *step, u),
            Self::Cat { choices } => ParamValue::Cat(cell_index(u, choices.count())),
            Self::Bool => ParamValue::Bool(cell_index(u, 2) == 1),
        };
        Ok(value)
    }
}

fn float_to_unit(low: f64, high: f64, log: bool, value: f64) -> Result<f64> {
    if !value.is_finite() || value < low || value > high {
        return Err(out_of_range(format!(
            "expected a float in [{low}, {high}], got {value}"
        )));
    }
    Ok(if log {
        ratio(value.ln(), low.ln(), high.ln())
    } else {
        ratio(value, low, high)
    })
}

fn transform_to_unit(dist: &Distribution, value: &ParamValue) -> Result<f64> {
    match (dist, value) {
        (Distribution::Float { low, high, log, .. }, ParamValue::F64(value)) => {
            float_to_unit(*low, *high, *log, *value)
        }
        (Distribution::Int { low, high, log, .. }, ParamValue::I64(value)) => {
            int_to_unit(*low, *high, *log, *value)
        }
        (Distribution::Cat { choices }, ParamValue::Cat(index)) => cat_to_unit(choices, *index),
        (Distribution::Bool, ParamValue::Bool(value)) => Ok(cell_centre(u64::from(*value), 2)),
        _ => Err(out_of_range(format!(
            "expected a {:?} value, got {:?}",
            dist.value_kind(),
            value.kind()
        ))),
    }
}

fn int_to_unit(low: i64, high: i64, log: bool, value: i64) -> Result<f64> {
    if value < low || value > high {
        return Err(out_of_range(format!(
            "expected an integer in [{low}, {high}], got {value}"
        )));
    }
    if value == low {
        return Ok(0.0);
    }
    if value == high {
        return Ok(1.0);
    }
    Ok(if log {
        int_log_to_unit(low, high, value)
    } else if int_exactly_f64(low) && int_exactly_f64(high) && int_exactly_f64(value) {
        ratio(int_to_f64(value), int_to_f64(low), int_to_f64(high))
    } else {
        int_relative_ratio(value, low, high)
    })
}

fn int_log_to_unit(low: i64, high: i64, value: i64) -> f64 {
    if int_exactly_f64(low)
        && int_exactly_f64(high)
        && int_to_f64(low).ln().to_bits() != int_to_f64(high).ln().to_bits()
    {
        ratio(
            int_to_f64(value).ln(),
            int_to_f64(low).ln(),
            int_to_f64(high).ln(),
        )
    } else {
        ratio(
            int_relative_log(value, low),
            0.0,
            int_relative_log(high, low),
        )
    }
}

fn cat_to_unit(choices: &CatChoices, index: u32) -> Result<f64> {
    if index >= choices.count() {
        return Err(out_of_range(format!(
            "expected a choice index below {}, got {index}",
            choices.count()
        )));
    }
    Ok(cell_centre(u64::from(index), u64::from(choices.count())))
}

fn float_from_unit(low: f64, high: f64, log: bool, step: Option<f64>, u: f64) -> ParamValue {
    let raw = if log {
        log_lerp(low, high, u)
    } else {
        lerp(low, high, u)
    };
    let snapped = match step {
        Some(step) => snap_float_grid(raw, low, high, step),
        None => raw,
    };
    // `clamp` panics on NaN operands; the bounds are finite and
    // ordered here because `validate` succeeded, and `snapped` is
    // finite because every input to it was.
    ParamValue::F64(snapped.clamp(low, high))
}

fn snap_float_grid(raw: f64, low: f64, high: f64, step: f64) -> f64 {
    // Snap to the nearest cell, clamping the cell *index* to
    // `0..=n` (as the `Int` arm does) so that the result is a
    // grid point and never merely a value-clamped bound.
    match float_grid(low, high, step) {
        Some((max_cells, last)) => {
            // Neither operand can be NaN: `raw`, `low` and
            // `step` are finite and `step > 0` (validated), and
            // `float_grid` only returns finite counts.
            let cells = cells_between(raw, low, step).clamp(0.0, max_cells).round();
            if cells >= max_cells {
                last
            } else {
                cells.mul_add(step, low)
            }
        }
        // A grid too fine for `f64` to index: every value in
        // range is on it for all practical purposes.
        None => raw,
    }
}

fn int_from_unit(low: i64, high: i64, log: bool, step: i64, u: f64) -> ParamValue {
    if u <= 0.0 {
        return ParamValue::I64(low);
    }
    let max_cells = (i128::from(high) - i128::from(low)) / i128::from(step);
    if u >= 1.0 {
        return ParamValue::I64(i128_to_i64_clamped(
            i128::from(low) + max_cells * i128::from(step),
            low,
            high,
        ));
    }
    let cells = int_interior_cells(low, high, log, step, max_cells, u);
    ParamValue::I64(i128_to_i64_clamped(
        i128::from(low) + cells * i128::from(step),
        low,
        high,
    ))
}

fn int_interior_cells(low: i64, high: i64, log: bool, step: i64, max_cells: i128, u: f64) -> i128 {
    let use_relative_log = log
        && (!int_exactly_f64(low)
            || !int_exactly_f64(high)
            || int_to_f64(low).ln().to_bits() == int_to_f64(high).ln().to_bits());
    if use_relative_log {
        relative_log_cells(low, high, step, max_cells, u)
    } else if !log && (!int_exactly_f64(low) || !int_exactly_f64(high)) {
        f64_to_i128_saturating((int_to_f64_i128(max_cells) * u).round()).clamp(0, max_cells)
    } else {
        ordinary_int_cells(low, high, step, max_cells, log, u)
    }
}

fn relative_log_cells(low: i64, high: i64, step: i64, max_cells: i128, u: f64) -> i128 {
    let relative_span = int_relative_log(high, low);
    let offset = int_to_f64(low) * (u * relative_span).exp_m1();
    f64_to_i128_saturating((offset / int_to_f64(step)).round()).clamp(0, max_cells)
}

fn ordinary_int_cells(low: i64, high: i64, step: i64, max_cells: i128, log: bool, u: f64) -> i128 {
    let raw = if log {
        log_lerp(int_to_f64(low), int_to_f64(high), u)
    } else {
        lerp(int_to_f64(low), int_to_f64(high), u)
    };
    let cells = ((raw - int_to_f64(low)) / int_to_f64(step))
        .round()
        .max(0.0);
    f64_to_i128_saturating(cells).clamp(0, max_cells)
}

/// `(v - low) / (high - low)`, degenerating to `0.0` when `high == low`.
///
/// The direct expression overflows for a perfectly valid range such as
/// `[-f64::MAX, f64::MAX]`. Scale all operands together in that case so the
/// result remains finite and the transform still reaches both endpoints.
fn ratio(v: f64, low: f64, high: f64) -> f64 {
    let span = high - low;
    if span <= 0.0 {
        return 0.0;
    }

    let raw = if span.is_finite() {
        (v - low) / span
    } else {
        let scale = low.abs().max(high.abs()).max(v.abs());
        let scaled_low = low / scale;
        let scaled_high = high / scale;
        (v / scale - scaled_low) / (scaled_high - scaled_low)
    };

    if raw.is_finite() {
        raw.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Interpolates between finite ordered endpoints without forming their span.
///
/// Unlike `low + u * (high - low)`, this cannot overflow merely because the
/// endpoints have opposite signs or the span is larger than `f64::MAX`.
fn lerp(low: f64, high: f64, u: f64) -> f64 {
    if u <= 0.0 {
        low
    } else if u >= 1.0 {
        high
    } else {
        low.mul_add(1.0 - u, high * u)
    }
}

/// Interpolates between positive finite ordered bounds in log space.
///
/// [`lerp`] returns `ln low` or `ln high` exactly at the unit endpoints, but
/// `exp(ln x)` is not the identity in `f64` (`exp(ln 7)` is
/// `6.999999999999999`), so the endpoints return the bounds themselves.
fn log_lerp(low: f64, high: f64, u: f64) -> f64 {
    if u <= 0.0 {
        low
    } else if u >= 1.0 {
        high
    } else {
        lerp(low.ln(), high.ln(), u).exp()
    }
}

/// The centre of cell `index` of `count` equal cells: `(index + 0.5) / count`.
fn cell_centre(index: u64, count: u64) -> f64 {
    if count == 0 {
        return 0.0;
    }
    (int_to_f64_u(index) + 0.5) / int_to_f64_u(count)
}

/// The inverse of [`cell_centre`]: `floor(u * count)`, clamped to `count - 1`.
fn cell_index(u: f64, count: u32) -> u32 {
    if count == 0 {
        return 0;
    }
    let raw = (u * f64::from(count)).floor();
    if raw <= 0.0 {
        return 0;
    }
    let index = f64_to_i128_saturating(raw);
    u32::try_from(index.min(i128::from(count - 1))).unwrap_or(count - 1)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "transforms are defined in f64; ranges beyond 2^53 lose resolution by design"
)]
fn int_to_f64(v: i64) -> f64 {
    v as f64
}

/// Whether converting `v` to `f64` preserves every integer bit.
fn int_exactly_f64(v: i64) -> bool {
    v.unsigned_abs() <= (1_u64 << 53)
}

/// Linear unit coordinate from exact integer-relative differences.
fn int_relative_ratio(value: i64, low: i64, high: i64) -> f64 {
    let offset = i128::from(value) - i128::from(low);
    let span = i128::from(high) - i128::from(low);
    (int_to_f64_i128(offset) / int_to_f64_i128(span)).clamp(0.0, 1.0)
}

/// Stable `ln(value / base)` for positive integers, preserving small offsets.
fn int_relative_log(value: i64, base: i64) -> f64 {
    let offset = i128::from(value) - i128::from(base);
    (int_to_f64_i128(offset) / int_to_f64(base)).ln_1p()
}

#[expect(
    clippy::cast_precision_loss,
    reason = "unit coordinates are f64; exact i128 differences preserve endpoints and nearby integer offsets"
)]
fn int_to_f64_i128(v: i128) -> f64 {
    v as f64
}

#[expect(
    clippy::cast_precision_loss,
    reason = "transforms are defined in f64; counts beyond 2^53 lose resolution by design"
)]
fn int_to_f64_u(v: u64) -> f64 {
    v as f64
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "`as` on floats saturates and maps NaN to 0, which is exactly the wanted total behaviour"
)]
fn f64_to_u64_saturating(v: f64) -> u64 {
    v as u64
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "`as` on floats saturates and maps NaN to 0, which is exactly the wanted total behaviour"
)]
fn f64_to_i128_saturating(v: f64) -> i128 {
    v as i128
}

/// Narrows to `i64` while staying inside `[low, high]`.
fn i128_to_i64_clamped(v: i128, low: i64, high: i64) -> i64 {
    let clamped = v.clamp(i128::from(low), i128::from(high));
    i64::try_from(clamped).unwrap_or(low)
}

/// Builds an [`Error::OutOfRange`] for the nameless transform layer.
fn out_of_range(detail: impl Into<String>) -> Error {
    Error::OutOfRange {
        param: "<unnamed>".into(),
        detail: detail.into(),
    }
}

/// Serialization mirror of [`Distribution`].
///
/// Exists so that deserialization runs the same validation *and the same
/// normalization* as the constructors: a hand-edited journal cannot introduce
/// `low > high`, nor a stepped `high` that sits off its own grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum DistributionRepr {
    Float {
        low: f64,
        high: f64,
        log: bool,
        step: Option<f64>,
    },
    Int {
        low: i64,
        high: i64,
        log: bool,
        step: i64,
    },
    Cat {
        choices: CatChoices,
    },
    Bool,
}

impl TryFrom<DistributionRepr> for Distribution {
    type Error = Error;

    fn try_from(repr: DistributionRepr) -> Result<Self> {
        let dist = match repr {
            DistributionRepr::Float {
                low,
                high,
                log,
                step,
            } => Self::Float {
                low,
                high,
                log,
                step,
            },
            DistributionRepr::Int {
                low,
                high,
                log,
                step,
            } => Self::Int {
                low,
                high,
                log,
                step,
            },
            DistributionRepr::Cat { choices } => Self::Cat { choices },
            DistributionRepr::Bool => Self::Bool,
        };
        dist.validate()?;
        Ok(dist.normalized())
    }
}

impl From<Distribution> for DistributionRepr {
    fn from(dist: Distribution) -> Self {
        match dist {
            Distribution::Float {
                low,
                high,
                log,
                step,
            } => Self::Float {
                low,
                high,
                log,
                step,
            },
            Distribution::Int {
                low,
                high,
                log,
                step,
            } => Self::Int {
                low,
                high,
                log,
                step,
            },
            Distribution::Cat { choices } => Self::Cat { choices },
            Distribution::Bool => Self::Bool,
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::float_cmp,
    reason = "grid values are compared exactly on purpose"
)]
mod tests {
    use super::{Distribution, MAX_GRID_POINTS, Scale};
    use crate::error::Error;
    use crate::space::{CatChoices, ParamValue};
    use core::cmp;

    fn f(v: f64) -> ParamValue {
        ParamValue::F64(v)
    }

    fn i(v: i64) -> ParamValue {
        ParamValue::I64(v)
    }

    // ------------------------------------------------------------ validation

    #[test]
    fn constructors_reject_malformed_spaces() {
        assert!(matches!(
            Distribution::try_new_with_float(1.0, 0.0),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            Distribution::try_new_with_float(f64::NAN, 1.0),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            Distribution::try_new_with_float(0.0, f64::INFINITY),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            Distribution::try_new_with_log_float(0.0, 1.0),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            Distribution::try_new_with_log_float(-1.0, 1.0),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            Distribution::try_new_with_stepped_float(0.0, 1.0, 0.0),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            Distribution::try_new_with_float_options(1.0, 10.0, Scale::Log, Some(1.0)),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            Distribution::try_new_with_int(5, 4),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            Distribution::try_new_with_stepped_int(0, 10, 0),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            Distribution::try_new_with_int_options(0, 10, Scale::Log, 1),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            Distribution::try_new_with_int_options(1, 10, Scale::Log, 2),
            Err(Error::InvalidSpace(_))
        ));
    }

    #[test]
    fn constructors_accept_the_well_formed_cases() {
        Distribution::try_new_with_float(0.0, 1.0).unwrap();
        Distribution::try_new_with_float(1.0, 1.0).expect("degenerate is legal");
        Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap();
        Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap();
        Distribution::try_new_with_int(-5, 5).unwrap();
        Distribution::try_new_with_log_int(1, 1024).unwrap();
        Distribution::try_new_with_stepped_int(0, 10, 5).unwrap();
        Distribution::try_new_with_categorical_labels(["a"]).unwrap();
    }

    /// Methods must tolerate a hand-built invalid distribution, not panic.
    #[test]
    fn invalid_distributions_degrade_gracefully() {
        let bad = Distribution::Float {
            low: 10.0,
            high: 0.0,
            log: false,
            step: None,
        };
        assert!(!bad.contains(&f(5.0)));
        assert_eq!(bad.cardinality(), None);
        assert_eq!(bad.grid_values(), None);
        assert!(matches!(bad.to_unit(&f(5.0)), Err(Error::InvalidSpace(_))));
        assert!(matches!(bad.from_unit(0.5), Err(Error::InvalidSpace(_))));
    }

    // ------------------------------------------------------------- transform

    #[test]
    fn linear_float_transform_matches_the_formula() {
        let d = Distribution::try_new_with_float(-2.0, 6.0).unwrap();
        assert_eq!(d.to_unit(&f(-2.0)).unwrap(), 0.0);
        assert_eq!(d.to_unit(&f(6.0)).unwrap(), 1.0);
        assert_eq!(d.to_unit(&f(2.0)).unwrap(), 0.5);
        assert_eq!(d.from_unit(0.5).unwrap(), f(2.0));
        assert_eq!(d.from_unit(0.0).unwrap(), f(-2.0));
        assert_eq!(d.from_unit(1.0).unwrap(), f(6.0));
    }

    #[test]
    fn extreme_float_transforms_remain_finite() {
        let d = Distribution::try_new_with_float(-f64::MAX, f64::MAX).unwrap();
        for (value, expected) in [(-f64::MAX, 0.0), (0.0, 0.5), (f64::MAX, 1.0)] {
            let unit = d.to_unit(&f(value)).unwrap();
            assert!(unit.is_finite());
            assert_eq!(unit, expected);
        }
        for unit in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let value = d.from_unit(unit).unwrap().as_f64().unwrap();
            assert!(value.is_finite(), "unit {unit} produced {value}");
            assert!((-f64::MAX..=f64::MAX).contains(&value));
        }

        let log = Distribution::try_new_with_log_float(1.0, f64::MAX).unwrap();
        for unit in [0.0, 0.5, 1.0] {
            let value = log.from_unit(unit).unwrap().as_f64().unwrap();
            assert!(value.is_finite(), "unit {unit} produced {value}");
        }
    }

    #[test]
    fn log_float_transform_matches_the_formula() {
        let d = Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap();
        // Geometric midpoint of [1e-5, 1e-1] is 1e-3.
        let mid = d.from_unit(0.5).unwrap().as_f64().unwrap();
        assert!((mid - 1e-3).abs() < 1e-12, "got {mid}");
        assert!((d.to_unit(&f(1e-3)).unwrap() - 0.5).abs() < 1e-12);
        assert_eq!(d.to_unit(&f(1e-5)).unwrap(), 0.0);
        assert_eq!(d.to_unit(&f(1e-1)).unwrap(), 1.0);
        // Log scaling puts half the mass below the geometric mean, unlike linear.
        assert!(d.from_unit(0.25).unwrap().as_f64().unwrap() < 1e-3);
    }

    #[test]
    fn categorical_uses_cell_centres_and_floor() {
        let d = Distribution::try_new_with_categorical_labels(["a", "b", "c", "d"]).unwrap();
        for index in 0..4_u32 {
            let u = d.to_unit(&ParamValue::Cat(index)).unwrap();
            assert_eq!(u, (f64::from(index) + 0.5) / 4.0);
            assert_eq!(d.from_unit(u).unwrap(), ParamValue::Cat(index));
        }
        // Boundaries: floor, clamped to n - 1.
        assert_eq!(d.from_unit(0.0).unwrap(), ParamValue::Cat(0));
        assert_eq!(d.from_unit(1.0).unwrap(), ParamValue::Cat(3));
        assert_eq!(d.from_unit(-5.0).unwrap(), ParamValue::Cat(0));
        assert_eq!(d.from_unit(7.0).unwrap(), ParamValue::Cat(3));
    }

    #[test]
    fn bool_behaves_as_a_two_choice_categorical() {
        let d = Distribution::new_with_boolean();
        assert_eq!(d.to_unit(&ParamValue::Bool(false)).unwrap(), 0.25);
        assert_eq!(d.to_unit(&ParamValue::Bool(true)).unwrap(), 0.75);
        assert_eq!(d.from_unit(0.0).unwrap(), ParamValue::Bool(false));
        assert_eq!(d.from_unit(0.49).unwrap(), ParamValue::Bool(false));
        assert_eq!(d.from_unit(0.5).unwrap(), ParamValue::Bool(true));
        assert_eq!(d.from_unit(1.0).unwrap(), ParamValue::Bool(true));
        assert_eq!(d.cardinality(), Some(2));
    }

    #[test]
    fn transform_rejects_the_wrong_value_kind() {
        let d = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        assert!(matches!(d.to_unit(&i(0)), Err(Error::OutOfRange { .. })));
        assert!(matches!(
            Distribution::new_with_boolean().to_unit(&f(0.0)),
            Err(Error::OutOfRange { .. })
        ));
    }

    #[test]
    fn transform_rejects_out_of_range_values_but_clamps_unit_input() {
        let d = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        assert!(matches!(d.to_unit(&f(1.5)), Err(Error::OutOfRange { .. })));
        assert!(matches!(
            d.to_unit(&f(f64::NAN)),
            Err(Error::OutOfRange { .. })
        ));
        assert_eq!(d.from_unit(-3.0).unwrap(), f(0.0));
        assert_eq!(d.from_unit(3.0).unwrap(), f(1.0));
        assert!(matches!(
            d.from_unit(f64::NAN),
            Err(Error::OutOfRange { .. })
        ));
    }

    // ----------------------------------------------------------- round trips

    #[test]
    fn round_trip_continuous_float() {
        let d = Distribution::try_new_with_float(-3.5, 11.25).unwrap();
        for step in 0..=100 {
            let v = f64::from(step).mul_add(0.1475, -3.5);
            let u = d.to_unit(&f(v)).unwrap();
            assert!((0.0..=1.0).contains(&u));
            let back = d.from_unit(u).unwrap().as_f64().unwrap();
            assert!((back - v).abs() < 1e-9, "v = {v}, back = {back}");
        }
    }

    #[test]
    fn round_trip_log_float() {
        let d = Distribution::try_new_with_log_float(1e-6, 1e3).unwrap();
        for exponent in -6..=3 {
            let v = 10_f64.powi(exponent);
            let u = d.to_unit(&f(v)).unwrap();
            let back = d.from_unit(u).unwrap().as_f64().unwrap();
            assert!((back - v).abs() <= 1e-9 * v.abs(), "v = {v}, back = {back}");
        }
    }

    /// A logarithmic float's bounds come back exactly at the unit endpoints,
    /// so `from_unit(to_unit(bound)) == bound`. `exp(ln x)` is not the
    /// identity in `f64`: computed through the logarithms, `float_log(1, 7)`
    /// mapped `1.0` to `6.999999999999999` and `float_log(10, 100)` mapped
    /// `0.0` to `10.000000000000002`.
    #[test]
    fn log_float_from_unit_returns_the_bounds_exactly() {
        for (low, high) in [
            (1.0, 7.0),
            (10.0, 100.0),
            (1e-6, 1e3),
            (0.3, 0.7),
            (1e-300, 1e300),
            (3.0, 3.0),
        ] {
            let d = Distribution::try_new_with_log_float(low, high).unwrap();
            assert_eq!(d.from_unit(0.0).unwrap(), f(low), "{d:?} at u = 0");
            assert_eq!(d.from_unit(1.0).unwrap(), f(high), "{d:?} at u = 1");
            assert_eq!(d.from_unit(-0.5).unwrap(), f(low), "{d:?} below 0");
            assert_eq!(d.from_unit(1.5).unwrap(), f(high), "{d:?} above 1");
            for bound in [low, high] {
                let u = d.to_unit(&f(bound)).unwrap();
                assert_eq!(
                    d.from_unit(u).unwrap(),
                    f(bound),
                    "{d:?}: round trip of {bound} through u = {u}"
                );
            }
        }
    }

    /// A logarithmic integer round trip, `from_unit(to_unit(v)) == v`, is
    /// exact while `exp(ln v)` stays within half a step of `v`. Its error grows
    /// as about `v · ln v · 2^-52`, so the documented limit is `2^46`. On
    /// `int_log(1, 2^53)`, 2,000 random values per binade first miss just
    /// below `2^47` and miss about a third of the time in `[2^47, 2^48)`.
    /// Beyond the limit the result is still a point of the support, near `v`.
    #[test]
    fn log_int_round_trips_are_exact_below_the_documented_limit() {
        let two_to_53 = 1_i64 << 53;
        for d in [
            Distribution::try_new_with_log_int(1, two_to_53).unwrap(),
            Distribution::try_new_with_log_int(3, 1 << 46).unwrap(),
        ] {
            for exponent in 1..=46_u32 {
                let top = 1_i64 << exponent;
                for v in [top - 1, top, top + 1, top + top / 3] {
                    if !d.contains(&i(v)) {
                        continue;
                    }
                    let u = d.to_unit(&i(v)).unwrap();
                    assert_eq!(d.from_unit(u).unwrap(), i(v), "{d:?} at {v}");
                }
            }
        }
        // Past the limit: still on the support and close, not exact.
        let d = Distribution::try_new_with_log_int(1, two_to_53).unwrap();
        for v in [(1_i64 << 50) + 12_345, (1_i64 << 52) + 7] {
            let back = d.from_unit(d.to_unit(&i(v)).unwrap()).unwrap();
            assert!(d.contains(&back), "{back:?}");
            let back = back.as_i64().unwrap();
            assert!((back - v).abs() < 1 << 10, "v = {v}, back = {back}");
        }
    }

    #[test]
    fn round_trip_stepped_float_is_exact_on_the_grid() {
        let d = Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap();
        for grid in d.grid_values().unwrap() {
            let u = d.to_unit(&grid).unwrap();
            assert_eq!(d.from_unit(u).unwrap(), grid, "grid point {grid:?}");
        }
        // Off-grid unit coordinates snap to the nearest cell.
        assert_eq!(d.from_unit(0.13).unwrap(), f(0.25));
        assert_eq!(d.from_unit(0.12).unwrap(), f(0.0));
        assert_eq!(d.from_unit(0.99).unwrap(), f(1.0));
    }

    #[test]
    fn round_trip_int_kinds() {
        let cases = [
            Distribution::try_new_with_int(0, 10).unwrap(),
            Distribution::try_new_with_int(-7, 7).unwrap(),
            Distribution::try_new_with_stepped_int(0, 10, 3).unwrap(),
            Distribution::try_new_with_log_int(1, 1024).unwrap(),
            Distribution::try_new_with_int(4, 4).unwrap(),
        ];
        for d in cases {
            for grid in d.grid_values().unwrap() {
                let u = d.to_unit(&grid).unwrap();
                assert!((0.0..=1.0).contains(&u));
                assert_eq!(d.from_unit(u).unwrap(), grid, "{d:?} at {grid:?}");
            }
        }
    }

    #[test]
    fn round_trip_categoricals_and_bools() {
        for d in [
            Distribution::try_new_with_categorical_labels(["only"]).unwrap(),
            Distribution::try_new_with_categorical_labels(["a", "b", "c"]).unwrap(),
            Distribution::new_with_boolean(),
        ] {
            for grid in d.grid_values().unwrap() {
                let u = d.to_unit(&grid).unwrap();
                assert_eq!(d.from_unit(u).unwrap(), grid);
            }
        }
    }

    /// `to_unit(from_unit(u))` must land within one grid cell of `u`.
    #[test]
    fn unit_round_trip_stays_within_one_grid_step() {
        let cases: [(Distribution, f64); 5] = [
            (Distribution::try_new_with_float(0.0, 1.0).unwrap(), 1e-9),
            (
                Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap(),
                0.25,
            ),
            (Distribution::try_new_with_int(0, 10).unwrap(), 0.1),
            (Distribution::try_new_with_log_int(1, 1000).unwrap(), 0.5),
            (
                Distribution::try_new_with_categorical_labels(["a", "b", "c"]).unwrap(),
                1.0 / 3.0,
            ),
        ];
        for (d, cell) in cases {
            for k in 0..=20 {
                let u = f64::from(k) / 20.0;
                let back = d.to_unit(&d.from_unit(u).unwrap()).unwrap();
                assert!(
                    (back - u).abs() <= cell + 1e-9,
                    "{d:?}: u = {u}, back = {back}"
                );
            }
        }
    }

    /// The degenerate single-valued support must not divide by zero.
    #[test]
    fn degenerate_supports_are_single_valued() {
        let float = Distribution::try_new_with_float(2.5, 2.5).unwrap();
        assert_eq!(float.to_unit(&f(2.5)).unwrap(), 0.0);
        assert_eq!(float.from_unit(0.0).unwrap(), f(2.5));
        assert_eq!(float.from_unit(1.0).unwrap(), f(2.5));
        assert_eq!(float.cardinality(), None, "still continuous: no step given");

        let stepped = Distribution::try_new_with_stepped_float(2.5, 2.5, 0.1).unwrap();
        assert_eq!(stepped.cardinality(), Some(1));
        assert!(stepped.is_single_valued());
        assert_eq!(stepped.from_unit(0.7).unwrap(), f(2.5));

        let int = Distribution::try_new_with_int(4, 4).unwrap();
        assert_eq!(int.to_unit(&i(4)).unwrap(), 0.0);
        assert_eq!(int.from_unit(0.9).unwrap(), i(4));
        assert!(int.is_single_valued());

        let one = Distribution::try_new_with_categorical_labels(["only"]).unwrap();
        assert_eq!(one.to_unit(&ParamValue::Cat(0)).unwrap(), 0.5);
        assert_eq!(one.from_unit(1.0).unwrap(), ParamValue::Cat(0));
        assert!(one.is_single_valued());
    }

    /// Integer boundaries must round to the endpoints, not one short of them.
    #[test]
    fn int_boundaries_round_correctly() {
        let d = Distribution::try_new_with_int(0, 3).unwrap();
        assert_eq!(d.from_unit(0.0).unwrap(), i(0));
        assert_eq!(d.from_unit(0.16).unwrap(), i(0));
        assert_eq!(d.from_unit(0.17).unwrap(), i(1));
        assert_eq!(d.from_unit(0.83).unwrap(), i(2));
        assert_eq!(d.from_unit(0.84).unwrap(), i(3));
        assert_eq!(d.from_unit(1.0).unwrap(), i(3));

        // A step grid that does not divide the span exactly: the top cell is
        // 9, never 10, and never a value off the grid.
        let stepped = Distribution::try_new_with_stepped_int(0, 10, 3).unwrap();
        assert_eq!(stepped.cardinality(), Some(4));
        assert_eq!(stepped.from_unit(1.0).unwrap(), i(9));
        assert_eq!(stepped.grid_values().unwrap().last().copied(), Some(i(9)));
    }

    /// Extreme bounds must saturate rather than overflow or panic.
    #[test]
    fn extreme_int_bounds_do_not_panic() {
        let d = Distribution::try_new_with_int(i64::MIN, i64::MAX).unwrap();
        assert_eq!(d.cardinality(), Some(u64::MAX));
        for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let v = d.from_unit(u).unwrap().as_i64().unwrap();
            assert!((i64::MIN..=i64::MAX).contains(&v));
        }
        assert_eq!(d.from_unit(0.0).unwrap(), i(i64::MIN));
        assert_eq!(d.from_unit(1.0).unwrap(), i(i64::MAX));

        // enumerating an astronomically large grid must return
        // `None`, not abort the process on a capacity overflow.
        assert!(
            Distribution::try_new_with_int(0, i64::MAX)
                .unwrap()
                .grid_values()
                .is_none()
        );
        assert!(
            Distribution::try_new_with_stepped_float(0.0, 1.0, 1e-9)
                .unwrap()
                .grid_values()
                .is_none(),
            "the float analogue must decline too"
        );
    }

    /// Integer transforms must preserve adjacent support values beyond the
    /// exact-integer range of `f64`, as well as both endpoints of the full
    /// `i64` range. Log transforms need the same endpoint guarantee when the
    /// bounds are too close for their logarithms to differ in `f64`.
    #[test]
    fn integer_transforms_preserve_exact_support_above_two_to_the_53() {
        let two_to_53 = 9_007_199_254_740_992_i64;
        for d in [
            Distribution::try_new_with_int(two_to_53, two_to_53 + 1).unwrap(),
            Distribution::try_new_with_int(-two_to_53 - 1, -two_to_53).unwrap(),
        ] {
            let Distribution::Int { low, high, .. } = &d else {
                panic!("expected an integer distribution, got {d:?}");
            };
            assert_eq!(d.from_unit(0.0).unwrap(), i(*low));
            assert_eq!(d.from_unit(1.0).unwrap(), i(*high));
            assert_eq!(d.to_unit(&i(*low)).unwrap(), 0.0);
            assert_eq!(d.to_unit(&i(*high)).unwrap(), 1.0);
        }

        // Integer step normalization is exact even when neighboring values
        // collapse to the same `f64`.
        let stepped = Distribution::try_new_with_stepped_int(two_to_53, two_to_53 + 5, 2).unwrap();
        assert!(matches!(
            stepped,
            Distribution::Int { low, high, step: 2, .. }
                if low == two_to_53 && high == two_to_53 + 4
        ));
        assert_eq!(stepped.from_unit(0.0).unwrap(), i(two_to_53));
        assert_eq!(stepped.from_unit(1.0).unwrap(), i(two_to_53 + 4));
        assert_eq!(stepped.to_unit(&i(two_to_53 + 4)).unwrap(), 1.0);

        let full = Distribution::try_new_with_int(i64::MIN, i64::MAX).unwrap();
        assert_eq!(full.to_unit(&i(i64::MIN)).unwrap(), 0.0);
        assert_eq!(full.to_unit(&i(i64::MAX)).unwrap(), 1.0);
        assert_eq!(full.from_unit(0.0).unwrap(), i(i64::MIN));
        assert_eq!(full.from_unit(1.0).unwrap(), i(i64::MAX));

        let log = Distribution::try_new_with_log_int(two_to_53, two_to_53 + 1).unwrap();
        assert_eq!(log.to_unit(&i(two_to_53)).unwrap(), 0.0);
        assert_eq!(log.to_unit(&i(two_to_53 + 1)).unwrap(), 1.0);
        assert_eq!(log.from_unit(0.0).unwrap(), i(two_to_53));
        assert_eq!(log.from_unit(1.0).unwrap(), i(two_to_53 + 1));

        // Positive log interiors stay distinguishable when absolute integer
        // logs collapse or lose precision. The narrow case's endpoints are
        // adjacent at a magnitude where both convert to the same `f64`.
        let narrow_log = Distribution::try_new_with_log_int(two_to_53, two_to_53 + 8).unwrap();
        let narrow_mid = two_to_53 + 4;
        assert!((narrow_log.to_unit(&i(narrow_mid)).unwrap() - 0.5).abs() < 1e-12);
        assert_eq!(narrow_log.from_unit(0.5).unwrap(), i(narrow_mid));

        let broad_log = Distribution::try_new_with_log_int(1, i64::MAX).unwrap();
        let broad_interior = 1_000_000_000;
        let broad_unit = broad_log.to_unit(&i(broad_interior)).unwrap();
        assert!(broad_unit.is_finite() && (0.0..1.0).contains(&broad_unit));
        let broad_round_trip = broad_log.from_unit(broad_unit).unwrap();
        assert!(broad_log.contains(&broad_round_trip));
        assert!((broad_log.to_unit(&broad_round_trip).unwrap() - broad_unit).abs() < 1e-8);

        // Ordinary ranges retain their familiar transform values.
        let ordinary = Distribution::try_new_with_int(-10, 10).unwrap();
        assert_eq!(ordinary.from_unit(0.0).unwrap(), i(-10));
        assert_eq!(ordinary.from_unit(0.5).unwrap(), i(0));
        assert_eq!(ordinary.from_unit(1.0).unwrap(), i(10));
        assert_eq!(ordinary.to_unit(&i(0)).unwrap(), 0.5);
    }

    /// `from_unit(1)` must return the last reachable cell, even when a
    /// hand-built stepped integer distribution retains an off-grid `high`.
    #[test]
    fn stepped_integer_from_unit_endpoint_stays_on_support() {
        let two_to_53 = 9_007_199_254_740_992_i64;
        let cases = [
            Distribution::Int {
                low: 0,
                high: 11,
                log: false,
                step: 3,
            },
            Distribution::Int {
                low: two_to_53,
                high: two_to_53 + 11,
                log: false,
                step: 3,
            },
            Distribution::Int {
                low: -10,
                high: 1,
                log: false,
                step: 4,
            },
        ];

        for (distribution, expected) in cases.into_iter().zip([9, two_to_53 + 9, -2]) {
            distribution.validate().unwrap_or_else(|error| {
                panic!("{distribution:?}: {error:?}");
            });
            let Distribution::Int { high, .. } = &distribution else {
                panic!("expected an integer distribution, got {distribution:?}");
            };
            assert!(!distribution.contains(&i(*high)));
            for u in [1.0, 2.0, f64::INFINITY] {
                let value = distribution.from_unit(u).unwrap();
                assert_eq!(value, i(expected), "u={u}, {distribution:?}");
                assert!(distribution.contains(&value), "{distribution:?}: {value:?}");
            }
            for u in [-1.0, f64::NEG_INFINITY] {
                let Distribution::Int { low, .. } = &distribution else {
                    panic!("expected an integer distribution, got {distribution:?}");
                };
                assert_eq!(distribution.from_unit(u).unwrap(), i(*low));
            }
        }
    }

    /// The [`MAX_GRID_POINTS`] ceiling is exact, and does not touch counting.
    #[test]
    fn grid_values_declines_beyond_the_ceiling_but_cardinality_does_not() {
        #[expect(
            clippy::cast_precision_loss,
            reason = "MAX_GRID_POINTS is a power of two well below 2^53"
        )]
        let last = (MAX_GRID_POINTS - 1) as f64;

        let at_limit = Distribution::try_new_with_stepped_float(0.0, last, 1.0).unwrap();
        assert_eq!(at_limit.cardinality(), Some(MAX_GRID_POINTS));
        assert_eq!(
            at_limit.grid_values().map(|v| v.len() as u64),
            Some(MAX_GRID_POINTS),
            "exactly at the ceiling is still enumerable"
        );

        let over_limit = Distribution::try_new_with_stepped_float(0.0, last + 1.0, 1.0).unwrap();
        assert_eq!(over_limit.cardinality(), Some(MAX_GRID_POINTS + 1));
        assert_eq!(over_limit.grid_values(), None, "one point over declines");
    }

    /// A cell count that overflows `f64` means the *largest* grid, so the
    /// count must saturate — collapsing to 1 would pin the parameter to `low`.
    #[test]
    fn cardinality_saturates_instead_of_collapsing() {
        let d = Distribution::try_new_with_stepped_float(0.0, 1.0, 1e-320).unwrap();
        assert_eq!(d.cardinality(), Some(u64::MAX));
        assert!(
            !d.is_single_valued(),
            "an unrepresentably fine grid is not a single value"
        );
        assert_eq!(d.grid_values(), None);
        // And it stays total: no panic, result inside the bounds.
        for u in [0.0, 0.5, 1.0] {
            let v = d.from_unit(u).unwrap().as_f64().unwrap();
            assert!((0.0..=1.0).contains(&v), "u = {u} gave {v}");
        }
    }

    /// A grid too fine to index still answers membership by its bounds: every
    /// in-range value is contained and values just outside are not.
    #[test]
    fn an_unindexable_grid_contains_exactly_its_range() {
        let d = Distribution::try_new_with_stepped_float(0.0, 1.0, 1e-320).unwrap();
        for value in [0.0, 0.5, 1.0] {
            assert!(
                d.contains(&f(value)),
                "an unindexable grid contains every in-range value; got {value}"
            );
        }
        assert!(!d.contains(&f(-f64::EPSILON)));
        assert!(!d.contains(&f(1.0 + f64::EPSILON)));
    }

    // ------------------------------------------------------- cardinality etc.

    #[test]
    fn cardinality_counts_grid_points() {
        assert_eq!(
            Distribution::try_new_with_float(0.0, 1.0)
                .unwrap()
                .cardinality(),
            None
        );
        assert_eq!(
            Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25)
                .unwrap()
                .cardinality(),
            Some(5)
        );
        assert_eq!(
            Distribution::try_new_with_int(0, 9).unwrap().cardinality(),
            Some(10)
        );
        assert_eq!(
            Distribution::try_new_with_stepped_int(0, 9, 2)
                .unwrap()
                .cardinality(),
            Some(5)
        );
        assert_eq!(
            Distribution::try_new_with_categorical_labels(["a", "b", "c"])
                .unwrap()
                .cardinality(),
            Some(3)
        );
        assert_eq!(Distribution::new_with_boolean().cardinality(), Some(2));
    }

    #[test]
    fn grid_values_are_ascending_in_support_and_complete() {
        let cases = [
            Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap(),
            Distribution::try_new_with_stepped_int(-4, 5, 3).unwrap(),
            Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap(),
            Distribution::new_with_boolean(),
        ];
        for d in cases {
            let values = d.grid_values().unwrap();
            assert_eq!(values.len() as u64, d.cardinality().unwrap());
            for window in values.windows(2) {
                assert_eq!(
                    window[0].total_cmp(&window[1]),
                    cmp::Ordering::Less,
                    "{d:?} grid is not ascending"
                );
            }
            for value in &values {
                assert!(
                    d.contains(value),
                    "{d:?} does not contain its own {value:?}"
                );
            }
        }
        assert_eq!(
            Distribution::try_new_with_float(0.0, 1.0)
                .unwrap()
                .grid_values(),
            None
        );
    }

    /// The constructors move `high` onto the grid — or keep it, when it is
    /// already there within the bounded float-rounding allowance.
    #[test]
    fn stepped_constructors_snap_high_onto_the_grid() {
        // Span is not a whole number of steps: `high` moves down.
        let d = Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0).unwrap();
        assert!(
            matches!(d, Distribution::Float { low, high, .. } if low == 0.0 && high == 9.0),
            "{d:?}"
        );
        assert_eq!(d.cardinality(), Some(4));

        // Span *is* a whole number of steps, but reconstruction differs by
        // one float ULP
        // (0.7 / 0.1 == 6.999999999999999 in binary): `high` is kept verbatim.
        let e = Distribution::try_new_with_stepped_float(0.0, 0.7, 0.1).unwrap();
        assert!(
            matches!(e, Distribution::Float { high, .. } if high == 0.7),
            "{e:?}"
        );
        assert_eq!(e.cardinality(), Some(8));
        assert!(e.contains(&f(0.7)));

        // Integers get the same treatment; the arithmetic is exact.
        let ints = Distribution::try_new_with_stepped_int(0, 10, 3).unwrap();
        assert!(matches!(ints, Distribution::Int { high: 9, .. }));
        // Unit-step and continuous ranges are untouched.
        assert!(matches!(
            Distribution::try_new_with_int(0, 10).unwrap(),
            Distribution::Int { high: 10, .. }
        ));
        assert!(matches!(
            Distribution::try_new_with_float(0.0, 11.0).unwrap(),
            Distribution::Float { high, .. } if high == 11.0
        ));

        // Deserialization must normalize identically, or a round trip through
        // a journal would change the support.
        let raw = r#"{"Float":{"low":0.0,"high":11.0,"log":false,"step":3.0}}"#;
        let parsed: Distribution = serde_json::from_str(raw).unwrap();
        assert_eq!(
            parsed,
            Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0).unwrap()
        );
        let raw_int = r#"{"Int":{"low":0,"high":10,"log":false,"step":3}}"#;
        let parsed_int: Distribution = serde_json::from_str(raw_int).unwrap();
        assert_eq!(
            parsed_int,
            Distribution::try_new_with_stepped_int(0, 10, 3).unwrap()
        );
    }

    /// Float grid tolerance must not grow with the cell index until it accepts
    /// a genuine half-cell or preserves an off-grid effective upper bound.
    /// The small decimal grid is a compatibility control: its reconstructed
    /// point differs by one float ULP and remains within the bounded allowance.
    #[test]
    fn large_float_grid_indices_reject_half_cells_and_normalize_high() {
        let grid = Distribution::try_new_with_stepped_float(0.0, 1_000_000_000.0, 1.0).unwrap();
        assert!(!grid.contains(&f(999_999_999.5)));
        assert_eq!(grid.cardinality(), Some(1_000_000_001));
        for u in [0.0, 0.5, 0.999_999_999_5, 1.0] {
            let value = grid.from_unit(u).unwrap();
            assert!(grid.contains(&value), "u={u} produced {value:?}");
        }

        let normalized =
            Distribution::try_new_with_stepped_float(0.0, 1_000_000_000.5, 1.0).unwrap();
        assert!(matches!(
            normalized,
            Distribution::Float { high, .. } if high == 1_000_000_000.0
        ));
        assert_eq!(normalized.cardinality(), Some(1_000_000_001));
        assert_eq!(normalized.from_unit(1.0).unwrap(), f(1_000_000_000.0));

        let decimal = Distribution::try_new_with_stepped_float(0.0, 0.7, 0.1).unwrap();
        assert!(matches!(
            decimal,
            Distribution::Float { high, .. } if high == 0.7
        ));
        assert_eq!(decimal.cardinality(), Some(8));
        assert!(decimal.contains(&f(0.7)));

        // Preserve ordinary linear grid values and their unit mapping.
        let ordinary = Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap();
        assert_eq!(ordinary.from_unit(0.0).unwrap(), f(0.0));
        assert_eq!(ordinary.from_unit(0.5).unwrap(), f(0.5));
        assert_eq!(ordinary.from_unit(1.0).unwrap(), f(1.0));
        assert_eq!(ordinary.to_unit(&f(0.5)).unwrap(), 0.5);

        // At this origin, one float ULP is half a step. The midpoint is
        // representable and must remain off-grid rather than being admitted
        // by an allowance that grows with the cell index or value magnitude.
        let origin = 9_007_199_254_740_992.0; // 2^53
        let large_origin =
            Distribution::try_new_with_stepped_float(origin, origin + 40.0, 4.0).unwrap();
        assert!(!large_origin.contains(&f(origin + 2.0)));
        for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let value = large_origin.from_unit(u).unwrap();
            assert!(large_origin.contains(&value), "u={u} produced {value:?}");
        }
    }

    /// The load-bearing property of a stepped range: `contains`, `cardinality`,
    /// `grid_values` and `from_unit` describe **one** grid, even when the
    /// declared span is not a whole multiple of the step.
    #[test]
    fn stepped_grids_are_closed_under_from_unit() {
        let cases = [
            Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0).unwrap(),
            Distribution::try_new_with_stepped_float(0.0, 5.5, 2.0).unwrap(),
            Distribution::try_new_with_stepped_float(0.0, 0.7, 0.1).unwrap(),
            Distribution::try_new_with_stepped_float(0.0, 0.9, 0.3).unwrap(),
            Distribution::try_new_with_stepped_float(-3.25, 4.0, 0.75).unwrap(),
            Distribution::try_new_with_stepped_float(1.0, 1.0, 0.1).unwrap(),
            Distribution::try_new_with_stepped_int(0, 10, 3).unwrap(),
            Distribution::try_new_with_stepped_int(-7, 8, 4).unwrap(),
        ];
        for d in cases {
            let values = d.grid_values().unwrap();
            let cardinality = d.cardinality().unwrap();

            // 1. The three views agree on the count.
            assert_eq!(values.len() as u64, cardinality, "{d:?}");

            // 2. The last grid point is exactly the reported bound.
            let reported_high = match &d {
                Distribution::Float { high, .. } => f(*high),
                Distribution::Int { high, .. } => i(*high),
                other => panic!("unexpected {other:?}"),
            };
            assert_eq!(
                values.last().copied(),
                Some(reported_high),
                "{d:?}: the grid must end at the reported high"
            );

            // 3. Every grid point is in the support...
            for value in &values {
                assert!(d.contains(value), "{d:?} misses its own {value:?}");
            }
            // ...and nothing strictly between two adjacent points is.
            for window in values.windows(2) {
                let between = match (window[0], window[1]) {
                    (ParamValue::F64(a), ParamValue::F64(b)) => f(f64::midpoint(a, b)),
                    (ParamValue::I64(a), ParamValue::I64(b)) => i(a + (b - a) / 2),
                    (a, b) => panic!("unexpected {a:?}, {b:?}"),
                };
                assert!(
                    !d.contains(&between),
                    "{d:?} wrongly contains the off-grid {between:?}"
                );
            }

            // 4. `from_unit` is closed over the support for every `u`.
            for k in 0..=1000_u32 {
                let u = f64::from(k) / 1000.0;
                let v = d.from_unit(u).unwrap();
                assert!(
                    d.contains(&v),
                    "{d:?}: from_unit({u}) produced the off-grid {v:?}"
                );
                assert!(values.contains(&v), "{d:?}: from_unit({u}) left the grid");
            }
        }

        // The one grid that cannot be enumerated at all: a subnormal step
        // overflows `(v - low) / step` to infinity. `contains` used to compute
        // `inf - inf = NaN` there and return `false` for *every* value —
        // including the ones `from_unit` had just produced — which made
        // `MemStorage::write_params` reject every trial of such a study. It
        // must agree with `cardinality` (which saturates) and `from_unit`
        // (which skips the snap): the whole range is on the grid.
        let unindexable = Distribution::try_new_with_stepped_float(0.0, 1.0, 1e-320).unwrap();
        assert_eq!(unindexable.cardinality(), Some(u64::MAX));
        assert_eq!(unindexable.grid_values(), None, "too fine to enumerate");
        for k in 0..=1000_u32 {
            let u = f64::from(k) / 1000.0;
            let v = unindexable.from_unit(u).unwrap();
            assert!(
                unindexable.contains(&v),
                "{unindexable:?}: from_unit({u}) = {v:?} is not contained by its own distribution"
            );
        }
        for v in [0.0, 1e-300, 0.5, f64::MIN_POSITIVE, 1.0] {
            assert!(
                unindexable.contains(&f(v)),
                "every in-range value is on an unindexably fine grid, {v} is not"
            );
        }
        assert!(!unindexable.contains(&f(1.5)), "the bounds still apply");
        assert!(!unindexable.contains(&f(f64::NAN)));
    }

    /// A stepped range whose *span* overflows `f64` still has an ordinary grid.
    ///
    /// The two ways `(high - low) / step` goes non-finite want opposite
    /// answers, and conflating them is what this pins. A subnormal `step`
    /// means the grid is finer than `f64` can index, so every in-range value
    /// counts as on it (the case above). A span wider than `f64::MAX` — legal
    /// for any two finite bounds, `[-f64::MAX, f64::MAX]` being the extreme —
    /// means nothing of the sort: the grid is perfectly indexable, and each
    /// individual `(v - low) / step` stays finite.
    ///
    /// Computing the count from the raw span made the second case look like
    /// the first. `float_grid` returned `None`, so the constructor left `high`
    /// off its own grid, `cardinality` saturated at `u64::MAX`, and — the part
    /// that reached a user — `from_unit` skipped the snap while `contains`,
    /// whose own subtraction does not overflow, still applied it. The two
    /// disagreed, so [`crate::sampler::Random`]'s draw failed the study loop's
    /// `contains` guard and **every trial of such a study died** with
    /// `Error::Sampler`. See [`cells_between`].
    #[test]
    fn a_span_too_wide_for_f64_still_has_an_indexable_grid() {
        for (low, high, step) in [
            (f64::MIN, 1e300, 1e300),
            (-1e300, f64::MAX, 1e300),
            (f64::MIN, f64::MAX, 1e300),
            (f64::MIN, 1e300, f64::MAX),
        ] {
            let d = Distribution::try_new_with_stepped_float(low, high, step).unwrap();
            let count = d
                .cardinality()
                .expect("a stepped float always reports a count");
            assert!(
                count < u64::MAX,
                "{d:?} saturated its count: the span is wide, not the grid fine"
            );

            // The normalized bound is itself a grid point, which is the whole
            // promise of *stepped ranges are normalized*.
            let Distribution::Float { high: last, .. } = d else {
                panic!("float_step built a non-float");
            };
            assert!(d.contains(&f(last)), "{d:?} excludes its own high bound");

            // And the closure property the type documents: every `from_unit`
            // output is a point of the support, not merely inside the bounds.
            for k in 0..=200_u32 {
                let u = f64::from(k) / 200.0;
                let v = d.from_unit(u).unwrap();
                assert!(
                    d.contains(&v),
                    "{d:?}: from_unit({u}) produced the off-grid {v:?}"
                );
                let back = d.to_unit(&v).unwrap();
                assert!(
                    back.is_finite() && (0.0..=1.0).contains(&back),
                    "{d:?}: to_unit round trip left the unit interval at {back}"
                );
            }
        }
    }

    #[test]
    fn contains_checks_bounds_and_the_grid() {
        let d = Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap();
        assert!(d.contains(&f(0.5)));
        assert!(!d.contains(&f(0.3)), "off-grid value");
        assert!(!d.contains(&f(1.5)), "out of range");
        assert!(!d.contains(&i(0)), "wrong kind");

        let ints = Distribution::try_new_with_stepped_int(0, 10, 3).unwrap();
        assert!(ints.contains(&i(9)));
        assert!(!ints.contains(&i(10)));
        assert!(!ints.contains(&i(-3)));

        let cat = Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap();
        assert!(cat.contains(&ParamValue::Cat(1)));
        assert!(!cat.contains(&ParamValue::Cat(2)));
        assert!(!cat.contains(&ParamValue::Bool(true)));
    }

    // ----------------------------------------------------------- compat gate

    /// The Optuna gate, asserted in both directions.
    #[test]
    fn compatibility_allows_numeric_drift_and_rejects_choice_changes() {
        let base = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        assert!(base.is_compatible_with(&Distribution::try_new_with_float(-10.0, 10.0).unwrap()));
        assert!(
            base.is_compatible_with(
                &Distribution::try_new_with_stepped_float(0.0, 1.0, 0.1).unwrap()
            )
        );
        assert!(!base.is_compatible_with(&Distribution::try_new_with_log_float(0.1, 1.0).unwrap()));
        assert!(!base.is_compatible_with(&Distribution::try_new_with_int(0, 1).unwrap()));
        assert!(!base.is_compatible_with(&Distribution::new_with_boolean()));

        let ints = Distribution::try_new_with_int(0, 10).unwrap();
        assert!(ints.is_compatible_with(&Distribution::try_new_with_int(0, 100).unwrap()));
        assert!(
            ints.is_compatible_with(&Distribution::try_new_with_stepped_int(0, 10, 2).unwrap())
        );
        assert!(!ints.is_compatible_with(&Distribution::try_new_with_log_int(1, 10).unwrap()));

        let cat = Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap();
        assert!(cat.is_compatible_with(
            &Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap()
        ));
        assert!(
            !cat.is_compatible_with(
                &Distribution::try_new_with_categorical_labels(["adam", "sgd", "rmsprop"]).unwrap()
            ),
            "adding a choice must be rejected"
        );
        assert!(
            !cat.is_compatible_with(
                &Distribution::try_new_with_categorical_labels(["sgd", "adam"]).unwrap()
            ),
            "reordering changes what every stored index means"
        );
        assert!(!cat.is_compatible_with(&Distribution::new_with_boolean()));
        assert!(
            Distribution::new_with_boolean().is_compatible_with(&Distribution::new_with_boolean())
        );
    }

    /// Expansion checks accept ordinary exact grids and refuse a genuinely
    /// half-cell anchor.
    #[test]
    fn stepped_expansion_uses_strict_lattice_alignment() {
        let seed = Distribution::try_new_with_stepped_float(0.0, 0.75, 0.25).unwrap();
        let expanded = Distribution::try_new_with_stepped_float(-0.5, 1.0, 0.25).unwrap();
        assert!(expanded.is_expansion_of(&seed));

        let misaligned = Distribution::try_new_with_stepped_float(-0.125, 1.0, 0.25).unwrap();
        assert!(!misaligned.is_expansion_of(&seed));

        // At 2^51 a magnitude-growing tolerance of `2 * EPSILON * cells`
        // already spans a half-cell. The original strict fractional-cell rule
        // must still reject this genuine misalignment.
        let seed_low = 2_251_799_813_685_248.5; // 2^51 + 0.5, exactly representable
        let seed = Distribution::Float {
            low: seed_low,
            high: seed_low + 1.0,
            log: false,
            step: Some(1.0),
        };
        let expanded = Distribution::Float {
            low: 0.0,
            high: seed_low + 2.0,
            log: false,
            step: Some(1.0),
        };
        assert!(!expanded.is_expansion_of(&seed));

        // A shift far below one coarse step has a cell fraction under
        // `f64::EPSILON`, yet the live grid no longer holds the seed's anchor.
        let seed = Distribution::try_new_with_stepped_float(0.0, 1e20, 1e20).unwrap();
        let shifted = Distribution::try_new_with_stepped_float(-1000.0, 1e20, 1e20).unwrap();
        assert!(!shifted.contains(&ParamValue::F64(0.0)));
        assert!(!shifted.is_expansion_of(&seed));
    }

    /// The anchor difference may overflow even though the number of cells is
    /// ordinary. The scaled subtraction path handles an aligned endpoint and
    /// still rejects a half-cell offset.
    #[test]
    fn stepped_expansion_handles_finite_wide_anchors() {
        let seed_low = 1.0e308;
        let seed_high = 1.01e308;
        let step = 1.0e300;
        let seed = Distribution::Float {
            low: seed_low,
            high: seed_high,
            log: false,
            step: Some(step),
        };
        let aligned = Distribution::Float {
            low: -1.0e308,
            high: seed_high,
            log: false,
            step: Some(step),
        };
        seed.validate().unwrap();
        aligned.validate().unwrap();
        assert_eq!(seed_low - (-1.0e308), f64::INFINITY);
        assert!(aligned.is_expansion_of(&seed));

        let misaligned = Distribution::Float {
            low: -1.0e308 + 0.5e300,
            high: seed_high,
            log: false,
            step: Some(step),
        };
        misaligned.validate().unwrap();
        assert!(!misaligned.is_expansion_of(&seed));
    }

    /// A ratio too fine or too large to carry an exact cell coordinate is not
    /// evidence of alignment. Public hand-built malformed variants also stay a
    /// clean false rather than exploiting NaN comparison behavior.
    #[test]
    fn stepped_expansion_rejects_unrepresentable_and_invalid_inputs() {
        let seed = Distribution::Float {
            low: 0.0,
            high: 1.0e-320,
            log: false,
            step: Some(1.0e-320),
        };
        let too_fine = Distribution::Float {
            low: -1.0,
            high: 1.0e-320,
            log: false,
            step: Some(1.0e-320),
        };
        assert!(!too_fine.is_expansion_of(&seed));

        let valid = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        let reversed = Distribution::Float {
            low: 1.0,
            high: 0.0,
            log: false,
            step: None,
        };
        let nonfinite = Distribution::Float {
            low: 0.0,
            high: f64::INFINITY,
            log: false,
            step: None,
        };
        assert!(!valid.is_expansion_of(&reversed));
        assert!(!valid.is_expansion_of(&nonfinite));
        assert!(!nonfinite.is_expansion_of(&valid));
    }

    #[test]
    fn expansion_requires_matching_float_and_integer_supports() {
        let float_seed = Distribution::try_new_with_stepped_float(0.0, 10.0, 2.0).unwrap();
        let float_expansion = Distribution::try_new_with_stepped_float(-2.0, 12.0, 2.0).unwrap();
        assert!(float_expansion.is_expansion_of(&float_seed));

        let int_seed = Distribution::try_new_with_stepped_int(0, 10, 2).unwrap();
        let int_expansion = Distribution::try_new_with_stepped_int(-2, 12, 2).unwrap();
        assert!(int_expansion.is_expansion_of(&int_seed));

        let int_seed = Distribution::try_new_with_stepped_int(1, 10, 3).unwrap();
        let shifted_off_grid = Distribution::try_new_with_stepped_int(-1, 11, 3).unwrap();
        assert!(!shifted_off_grid.is_expansion_of(&int_seed));

        let linear_scale = Distribution::try_new_with_int_options(1, 10, Scale::Linear, 1).unwrap();
        let log_scale = Distribution::try_new_with_int_options(1, 10, Scale::Log, 1).unwrap();
        assert!(!log_scale.is_expansion_of(&linear_scale));

        let float_seed = Distribution::try_new_with_float(0.0, 10.0).unwrap();
        let mismatched_step = Distribution::try_new_with_stepped_float(0.0, 10.0, 2.0).unwrap();
        assert!(!float_seed.is_expansion_of(&mismatched_step));

        let stepped_seed = Distribution::try_new_with_stepped_float(0.0, 10.0, 2.0).unwrap();
        for narrower in [
            Distribution::try_new_with_stepped_float(1.0, 10.0, 2.0).unwrap(),
            Distribution::try_new_with_stepped_float(0.0, 9.0, 2.0).unwrap(),
        ] {
            assert!(!narrower.is_expansion_of(&stepped_seed), "{narrower:?}");
        }

        let int_cases = [
            Distribution::try_new_with_stepped_int(0, 10, 3).unwrap(),
            Distribution::try_new_with_stepped_int(2, 10, 2).unwrap(),
            Distribution::try_new_with_stepped_int(0, 8, 2).unwrap(),
            Distribution::try_new_with_stepped_int(-1, 11, 2).unwrap(),
        ];
        for candidate in int_cases {
            assert!(!candidate.is_expansion_of(&int_seed), "{candidate:?}");
        }
    }

    #[test]
    fn transforms_enforce_integer_and_choice_bounds() {
        let ints = Distribution::try_new_with_int(0, 10).unwrap();
        assert!(matches!(
            ints.to_unit(&i(-1)),
            Err(Error::OutOfRange { .. })
        ));
        assert!(matches!(
            ints.to_unit(&i(11)),
            Err(Error::OutOfRange { .. })
        ));

        let choices = Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap();
        assert!(matches!(
            choices.to_unit(&ParamValue::Cat(2)),
            Err(Error::OutOfRange { .. })
        ));

        let stepped = Distribution::try_new_with_stepped_int(0, 10, 3).unwrap();
        assert_eq!(stepped.from_unit(0.0).unwrap(), i(0));
        assert_eq!(stepped.from_unit(1.0).unwrap(), i(9));
    }

    #[test]
    fn integer_transforms_keep_large_integer_precision() {
        let low = (1_i64 << 53) + 1;
        let high = low + 101;
        let linear = Distribution::try_new_with_int(low, high).unwrap();
        for value in [low + 1, low + 50, high - 1] {
            let unit = linear.to_unit(&i(value)).unwrap();
            let back = linear.from_unit(unit).unwrap();
            assert_eq!(back, i(value), "{linear:?} at {value} via {unit}");
        }

        let exact_low = 1_i64 << 53;
        let inexact_low = exact_low + 1;
        let exact_high = exact_low + 4;
        let exact_value = exact_low + 2;
        let mixed_low = Distribution::try_new_with_int(inexact_low, exact_high).unwrap();
        let unit = mixed_low.to_unit(&i(exact_value)).unwrap();
        assert!((unit - 1.0 / 3.0).abs() < 1e-12, "{mixed_low:?}: {unit}");

        let boundary_mixed = Distribution::try_new_with_int(exact_low - 2, exact_low + 3).unwrap();
        let unit = boundary_mixed.to_unit(&i(exact_low)).unwrap();
        assert!((unit - 0.4).abs() < 1e-12, "{boundary_mixed:?}: {unit}");

        let inexact_high = exact_low + 3;
        let mixed = Distribution::try_new_with_int(exact_low, inexact_high).unwrap();
        let value = exact_low + 2;
        let unit = mixed.to_unit(&i(value)).unwrap();
        assert!((unit - 2.0 / 3.0).abs() < 1e-12, "{mixed:?}: {unit}");

        let exact_bounds = Distribution::try_new_with_int(exact_low, exact_high).unwrap();
        let inexact_value = exact_low + 3;
        assert_eq!(exact_bounds.to_unit(&i(inexact_value)).unwrap(), 0.75);

        let linear_high_inexact =
            Distribution::try_new_with_int(9_007_199_254_740_894, 9_007_199_254_740_993).unwrap();
        assert_eq!(
            linear_high_inexact.from_unit(0.07).unwrap(),
            i(9_007_199_254_740_901)
        );

        let linear_low_inexact =
            Distribution::try_new_with_int(9_007_199_254_740_993, 9_007_199_254_740_994).unwrap();
        assert_eq!(
            linear_low_inexact.from_unit(0.41).unwrap(),
            i(9_007_199_254_740_993)
        );

        let linear_exact =
            Distribution::try_new_with_int(9_007_199_254_640_992, 9_007_199_254_640_994).unwrap();
        assert_eq!(
            linear_exact.from_unit(0.18).unwrap(),
            i(9_007_199_254_640_993)
        );

        let linear_large = Distribution::try_new_with_int(low, low + 101).unwrap();
        assert_eq!(linear_large.from_unit(0.001).unwrap(), i(low));
        assert_eq!(linear_large.from_unit(0.5).unwrap(), i(low + 51));
    }

    #[test]
    fn log_integer_transforms_preserve_rounding_edges() {
        let low = (1_i64 << 53) + 1;
        let exact_low = 1_i64 << 53;
        let rounded_logs = Distribution::try_new_with_log_int(exact_low, exact_low + 2).unwrap();
        let unit = rounded_logs.to_unit(&i(exact_low + 1)).unwrap();
        assert!(unit.is_finite() && (0.0..=1.0).contains(&unit), "{unit}");

        let large_log = Distribution::try_new_with_log_int(low, low + 100).unwrap();
        for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let value = large_log.from_unit(u).unwrap();
            assert!(
                large_log.contains(&value),
                "{large_log:?} at {u}: {value:?}"
            );
        }

        let scale_sensitive =
            Distribution::try_new_with_log_int(9_007_199_254_740_892, 9_007_199_254_740_993)
                .unwrap();
        assert_eq!(
            scale_sensitive.from_unit(0.01).unwrap(),
            i(9_007_199_254_740_893)
        );
        assert!(
            (scale_sensitive.to_unit(&i(9_007_199_254_740_893)).unwrap() - 1.0 / 101.0).abs()
                < 1e-12
        );

        let equal_rounded_logs =
            Distribution::try_new_with_log_int(9_007_199_254_739_994, 9_007_199_254_739_996)
                .unwrap();
        assert_eq!(
            equal_rounded_logs.from_unit(0.75).unwrap(),
            i(9_007_199_254_739_995)
        );
        let unit = equal_rounded_logs
            .to_unit(&i(9_007_199_254_739_995))
            .unwrap();
        assert!((unit - 0.5).abs() < 1e-12, "{unit}");

        let exact_log_bounds = Distribution::try_new_with_log_int(10, 20).unwrap();
        let unit = exact_log_bounds.to_unit(&i(15)).unwrap();
        // ln(15/10) / ln(20/10) = ln(1.5) / ln(2).
        assert!((unit - 0.584_962_500_721_156_2).abs() < 1e-12, "{unit}");
        assert_eq!(exact_log_bounds.from_unit(0.5).unwrap(), i(14));

        let large_log_step =
            Distribution::try_new_with_int_options(low, low + 1_000, Scale::Log, 1).unwrap();
        assert_eq!(large_log_step.from_unit(1e-6).unwrap(), i(low));
        assert_eq!(large_log_step.from_unit(0.5).unwrap(), i(low + 500));
        assert_eq!(
            Distribution::try_new_with_log_int(1, i64::MAX)
                .unwrap()
                .from_unit(1.0)
                .unwrap(),
            i(i64::MAX)
        );
    }

    #[test]
    fn log_integer_transform_preserves_an_inexact_lower_bound() {
        let low = (1_i64 << 53) + 1;
        let high = low + 127;
        let distribution = Distribution::try_new_with_log_int(low, high).unwrap();

        // `low` rounds down to 2^53 as an f64, while `high` is exactly 2^53+128.
        // Their logarithms differ, so the relative-log path must preserve the
        // odd lower bound: 12.7 cells round to 13.
        assert_eq!(distribution.from_unit(0.1).unwrap(), i(low + 13));

        let low = 1_i64 << 53;
        let high = low + 129;
        let distribution = Distribution::try_new_with_log_int(low, high).unwrap();

        // Here the upper bound is inexact and rounds down to 2^53+128 as an
        // f64. The relative-log transform still uses the full 129-cell span.
        assert_eq!(distribution.from_unit(0.1).unwrap(), i(low + 13));

        let low = (1_i64 << 53) - 100;
        let high = 1_i64 << 53;
        let distribution = Distribution::try_new_with_log_int(low, high).unwrap();

        // Exact bounds with distinct f64 logarithms use the ordinary log path;
        // its rounded result is part of the transform's caller-visible output.
        assert_eq!(distribution.from_unit(0.1).unwrap(), i(low + 30));
    }

    // ----------------------------------------------------------------- serde

    #[test]
    fn serde_round_trips_and_validates() {
        let cases = [
            Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap(),
            Distribution::try_new_with_stepped_float(0.0, 1.0, 0.1).unwrap(),
            Distribution::try_new_with_stepped_int(-2, 8, 2).unwrap(),
            Distribution::new_with_categorical_choices(CatChoices::try_new(["a", "b"]).unwrap()),
            Distribution::new_with_boolean(),
        ];
        for d in cases {
            let json = serde_json::to_string(&d).unwrap();
            let back: Distribution = serde_json::from_str(&json).unwrap();
            assert_eq!(back, d, "{json}");
        }
        let bad = r#"{"Float":{"low":10.0,"high":0.0,"log":false,"step":null}}"#;
        serde_json::from_str::<Distribution>(bad).unwrap_err();
    }

    #[test]
    fn scale_maps_to_the_log_flag() {
        assert!(Scale::Log.is_log());
        assert!(!Scale::Linear.is_log());
        assert_eq!(Scale::from_log(true), Scale::Log);
        assert_eq!(Scale::default(), Scale::Linear);
    }
}
