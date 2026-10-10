//! Growth measurement and policy vocabulary for [open search
//! spaces](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/):
//! declaration, validation and the growth rule.
//!
//! This module provides the complete open-range vocabulary and engine. It
//! measures evidence (`top_set`, `band`, `pressure`), validates declarations,
//! and replays/applies growth (`GrowthReplay`, [`widen`]) deterministically.
//! The helpers themselves do not sample or persist study state; study
//! orchestration owns policy storage and inserts the resulting live range into
//! the ask path.
//!
//! | Item | Answers |
//! |---|---|
//! | [`top_set`] | which completed trials get a vote on where the optimum is |
//! | [`band`] | what counts as "at the bound" for one distribution |
//! | [`pressure`] | what fraction of the top set sits in that band |
//! | [`Open`] | one parameter's declared growth policy, and its builder |
//! | [`Open::validate`] | whether that declaration is well-formed |
//! | [`SpacePolicy`] | a whole study's growth policy, by parameter name |
//!
//! # Continuous vs. discrete bands
//!
//! A parameter's unit coordinate ([`Distribution::to_unit`]) already folds in
//! log scaling, so [`pressure`] measures a continuous band through it and
//! needs no separate case for `loguniform`. A discrete support (an
//! [`Int`](Distribution::Int), or a stepped [`Float`](Distribution::Float))
//! instead counts grid points exactly, in the parameter's own value domain —
//! see [`band`] for why a fixed unit-coordinate epsilon cannot serve a coarse
//! grid.
//!
//! # The active half
//!
//! [`widen`] and [`widen_with`] are what actually move a bound:
//! [`GrowthReplay`] replays the growth rule — the expansion formulas, the
//! cooldown, the failure veto and the sign barrier — deterministically over
//! a study view, and the ask path interposes the result between space
//! inference and sampling. Persisting a policy, the write-once seed check,
//! the DSL and derive spellings and the `suggest_open_*` methods live with
//! the study handle and its callers; what is *here* is everything that
//! computes, and nothing that stores.
// Design provenance: open spaces — `docs/concepts/search-spaces.md`.

use crate::error::{Error, Result};
use crate::pareto::{
    Point, constraint_front_indices, crowding_distance, pareto_front_indices, quality_cmp,
};
use crate::space::{Distribution, ParamSpec, ParamValue, SpaceSchema};
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialState};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::{RangeFrom, RangeInclusive, RangeToInclusive};

// ------------------------------------------------------------- vocabulary

/// Which end of a numeric range a measurement is about.
///
/// The growth-policy side vocabulary shared by measurements, replay, and
/// diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Side {
    /// The lower bound, `low`.
    Low,
    /// The upper bound, `high`.
    High,
}

/// The crowding band at one side of a distribution — see [`band`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Band {
    /// A continuous float (`step: None`): unit coordinates within `width` of
    /// the edge are in the band.
    Continuous {
        /// The unit-coordinate width of the band, measured from the edge
        /// inward. `0.02` today, but callers should read this field rather
        /// than assume the constant.
        width: f64,
    },
    /// A discrete support (an [`Int`](Distribution::Int), or a stepped
    /// [`Float`](Distribution::Float)): the outermost `count` grid points are
    /// in the band.
    Discrete {
        /// How many outermost grid points count as "at the bound". At least
        /// one.
        count: u64,
    },
}

/// The fraction of a distribution's unit range that counts as "at the bound"
/// for a continuous float.
const BAND_FRACTION: f64 = 0.02;

/// The top set's size floor in the single-objective branch of [`top_set`],
/// when enough candidates exist to reach it.
const MIN_TOP_SET: usize = 4;

/// The top set's size ceiling in both branches of [`top_set`]: at most 64
/// trials, or at most 64 Pareto-front members.
const MAX_TOP_SET: usize = 64;

// -------------------------------------------------------------- top set

/// The completed trials that vote on where a study's optimum is — the
/// growth rule's candidate and top-set construction. Reused across every parameter: the
/// same top set is what [`pressure`] measures crowding against for each open
/// parameter in turn, so a caller builds it once per decision point rather
/// than once per parameter.
///
/// # Candidates
///
/// Starts from [`StudyView::completed`] — `Complete` only. A `Pruned` trial's
/// objective is a partial-curve proxy, never a number the configuration
/// actually achieved, so it does not get a vote; under ASHA/Hyperband, where
/// most trials are pruned, this is a real cost that makes such a study grow
/// more slowly. An objective vector of the wrong arity, or one carrying a
/// `NaN`, cannot be ranked and is dropped — the same comparability gate
/// [`crate::pareto::dominates`] applies.
///
/// Constraints use the same declared-first, feasibility-first relation as
/// [`StudyView::best`]. If no declared candidate is feasible, the candidates
/// with the least total violation vote instead of producing an empty set. A
/// trial that declared nothing competes normally only while every candidate is
/// undeclared; once any checked result exists, unchecked results cannot outrank
/// it.
///
/// A multi-seed fan trial already carries its aggregate in
/// [`FrozenTrial::values`] (the one number every sampler ranks), so it needs
/// no special case here; the per-seed [`FrozenTrial::replicates`] are never
/// read.
///
/// # The top set itself
///
/// - **Single objective**: the best 25% of the constraint-preferred
///   candidates, clamped to at least 4 and at most 64 — or fewer, when there
///   are not that many candidates to begin with. Ties break toward the lower
///   trial number, so the answer does not depend on completion order (matching
///   [`StudyView::best`]'s own tie-break).
/// - **Multi-objective**: the constrained Pareto front
///   ([`crate::pareto::pareto_front_indices`]), capped at 64 by crowding
///   distance when the front is larger than that. This branch is reachable
///   only from a reader such as `atune doctor`: a policy-bound study can never
///   carry more than one objective (`Nsga2` — the only built-in sampler that
///   ranks a front — is refused under a policy), so `widen()` never
///   sees it.
#[must_use]
pub fn top_set(view: &StudyView) -> Vec<&FrozenTrial> {
    let directions = view.directions();
    let candidates: Vec<&FrozenTrial> = view
        .completed()
        .filter(|trial| {
            trial
                .objective_value()
                .is_some_and(|values| is_comparable(values, directions))
        })
        .collect();

    if candidates.is_empty() {
        return Vec::new();
    }

    match directions {
        [direction] => {
            let constraints: Vec<&[f64]> = candidates
                .iter()
                .map(|trial| trial.constraints.as_slice())
                .collect();
            let preferred = constraint_front_indices(&constraints)
                .into_iter()
                .filter_map(|index| candidates.get(index).copied())
                .collect();
            best_quartile(preferred, *direction)
        }
        _ => pareto_capped(&candidates, directions),
    }
}

/// Whether an objective vector can be ranked at all: the right arity and no
/// `NaN`. The same gate [`crate::pareto::dominates`] applies, checked here
/// before a trial is even allowed to compete for a place in the top set.
fn is_comparable(values: &[f64], directions: &[Direction]) -> bool {
    values.len() == directions.len() && values.iter().all(|value| !value.is_nan())
}

/// Single-objective top set: the best 25% of `candidates`, clamped by
/// [`top_set_size`]. Ties break toward the lower trial number.
fn best_quartile(mut candidates: Vec<&FrozenTrial>, direction: Direction) -> Vec<&FrozenTrial> {
    candidates.sort_by(|a, b| {
        let a_values = a.objective_value().unwrap_or(&[]);
        let b_values = b.objective_value().unwrap_or(&[]);
        quality_cmp(
            Point::new(a_values, a.declared_constraints().unwrap_or(&[])),
            a.number.get(),
            Point::new(b_values, b.declared_constraints().unwrap_or(&[])),
            b.number.get(),
            core::slice::from_ref(&direction),
        )
    });
    candidates.truncate(top_set_size(candidates.len()));
    candidates
}

/// `clamp(ceil(0.25 * n), 4, 64)`, capped at `n` itself — the top-set size
/// for the single-objective branch.
///
/// The floor of 4 is a target, not a guarantee: with fewer than 4 candidates
/// in total there is nothing else to add, so every candidate is kept. This
/// mirrors `sampler::tpe::split_point`'s own handling of a fractional split
/// that a small `n` cannot fully satisfy.
fn top_set_size(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "trial counts are far below 2^53, as in `sampler::tpe::split_point`, and \
                  `MIN_TOP_SET`/`MAX_TOP_SET` are tiny literals (4, 64)"
    )]
    let (raw, floor, cap) = (
        (0.25 * n as f64).ceil(),
        MIN_TOP_SET as f64,
        MAX_TOP_SET as f64,
    );
    let clamped = raw.clamp(floor, cap);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "`clamped` lies in [4.0, 64.0]"
    )]
    let count = clamped as usize;
    count.min(n)
}

/// Multi-objective top set: the constrained Pareto front, capped at
/// [`MAX_TOP_SET`] by crowding distance — the top-set rule, reached only
/// from the advisory half (see [`top_set`]'s own documentation).
///
/// Truncation mirrors `Nsga2::survive`'s environmental selection: descending
/// crowding distance, ties broken toward the lower trial number, then the
/// surviving subset is restored to trial-number order so the result matches
/// [`StudyView::pareto_front`]'s own promise.
fn pareto_capped<'a>(
    candidates: &[&'a FrozenTrial],
    directions: &[Direction],
) -> Vec<&'a FrozenTrial> {
    let points: Vec<Point<'_>> = candidates
        .iter()
        .map(|trial| Point::new(trial.objective_value().unwrap_or(&[]), &trial.constraints))
        .collect();
    let front = pareto_front_indices(&points, directions);
    if front.len() <= MAX_TOP_SET {
        return front
            .into_iter()
            .filter_map(|index| candidates.get(index).copied())
            .collect();
    }

    let distance = crowding_distance(&points, &front, directions.len());
    let mut order: Vec<usize> = (0..front.len()).collect();
    order.sort_by(|&a, &b| {
        let left = distance.get(a).copied().unwrap_or(0.0);
        let right = distance.get(b).copied().unwrap_or(0.0);
        right
            .total_cmp(&left)
            .then_with(|| front.get(a).cmp(&front.get(b)))
    });
    order.truncate(MAX_TOP_SET);
    order.sort_unstable();
    order
        .into_iter()
        .filter_map(|position| front.get(position).copied())
        .filter_map(|index| candidates.get(index).copied())
        .collect()
}

// ------------------------------------------------------------------ band

/// The crowding band at `side` of `dist`.
///
/// - **Continuous float** (`step: None`): the outer 2% of the unit range,
///   i.e. [`Band::Continuous`] with `width = 0.02`. [`pressure`] tests
///   membership through [`Distribution::to_unit`], so a logarithmic float's
///   band is 2% in the *transformed* coordinate, not 2% of the raw value:
///   `loguniform(1e-5, 1e-2)` crowds near `1e-2` long before a value gets
///   within 2% of it in absolute terms.
/// - **Discrete support** (an [`Int`](Distribution::Int), or a stepped
///   [`Float`](Distribution::Float)): the outermost
///   `max(1, ceil(0.02 * cardinality))` grid points, i.e. [`Band::Discrete`].
///   `int(1, 4)` has cardinality 4, so its band is exactly one point — the
///   value `4` on the high side, `1` on the low side. A fixed unit-coordinate
///   epsilon would be meaningless here (`int(1, 4)`'s grid spacing is 1/3 in
///   unit terms), which is why the discrete case counts grid points instead
///   of dividing through a transform.
///
/// A categorical or boolean parameter has no order and therefore no bound to
/// crowd — see [`Error::Unsupported`] below.
///
/// # `side` is part of the signature even though the answer is symmetric
///
/// Both branches above compute the same magnitude regardless of which side
/// is asked about, so this function ignores `side` today and returns the
/// same [`Band`] for [`Side::Low`] and [`Side::High`] alike. It is still a
/// parameter because the growth rule is stated per side, `band(dist, side)`,
/// and the growth engine already treats the sides independently: the sign
/// barrier clamps only the low side of a linear range at zero, and a `limit`
/// can itself be one-sided. Keeping `side` in this measurement signature
/// preserves that distinction for callers.
///
/// # Errors
///
/// - [`Error::InvalidSpace`] if `dist` fails its own
///   [`validate`](Distribution::validate).
/// - [`Error::Unsupported`] for [`Distribution::Cat`] or
///   [`Distribution::Bool`].
///
/// ```
/// use atune_core::space::{Band, Distribution, Side, band};
///
/// let lr = Distribution::float_log(1e-5, 1e-2).unwrap();
/// assert_eq!(band(&lr, Side::Low).unwrap(), Band::Continuous { width: 0.02 });
/// assert_eq!(
///     band(&lr, Side::Low).unwrap(),
///     band(&lr, Side::High).unwrap(),
///     "symmetric today -- see the note above"
/// );
///
/// let batch = Distribution::int(1, 4).unwrap();
/// assert_eq!(band(&batch, Side::High).unwrap(), Band::Discrete { count: 1 });
///
/// assert!(band(&Distribution::boolean(), Side::Low).is_err());
/// ```
#[allow(
    unused_variables,
    reason = "the band's magnitude is symmetric today; `side` is accepted because the growth \
              rule is stated per side and the growth engine's asymmetric rules \
              (the zero clamp, a one-sided `limit`) should change this function's body, not every \
              caller's signature -- see \
              the doc comment above"
)]
pub fn band(dist: &Distribution, side: Side) -> Result<Band> {
    dist.validate()?;
    match dist {
        Distribution::Float { step: None, .. } => Ok(Band::Continuous {
            width: BAND_FRACTION,
        }),
        Distribution::Float { step: Some(_), .. } | Distribution::Int { .. } => {
            // `cardinality` only returns `None` for a continuous float, which
            // the arm above already excludes; the fallback keeps this total
            // even if that invariant ever changes.
            let cardinality = dist.cardinality().unwrap_or(u64::MAX);
            Ok(Band::Discrete {
                count: discrete_band_count(cardinality),
            })
        }
        Distribution::Cat { .. } | Distribution::Bool => Err(Error::Unsupported(
            "categorical and boolean parameters have no ordered bound, so growth's crowding \
             band does not apply to them"
                .into(),
        )),
    }
}

/// `max(1, ceil(0.02 * cardinality))` — the "outermost grid points" rule.
fn discrete_band_count(cardinality: u64) -> u64 {
    #[allow(
        clippy::cast_precision_loss,
        reason = "cardinality is a grid size; 2% of even `u64::MAX` stays far inside f64's \
                  exact-integer range, and this is a crowding heuristic, not an exact count"
    )]
    let scaled = (cardinality as f64) * BAND_FRACTION;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "`scaled` is finite and non-negative, and `as` saturates rather than panicking \
                  even if it were not"
    )]
    let count = scaled.ceil() as u64;
    count.max(1)
}

// -------------------------------------------------------------- pressure

/// The crowding fraction on `side`: the share of the top set that [`band`]
/// counts as "at the bound" there —
/// `pressure(side S) = |{ t in top set : t is in band(dist, S) }| / |top set|`.
///
/// # `values` and `top_set_len` count two different things, on purpose
///
/// `values` is **one parameter's** recorded value from each *top-set trial
/// that recorded it* — never the trials themselves, and never padded for the
/// ones that did not record it (a trial that never took a conditional branch
/// simply contributes no entry). `top_set_len` is `|top set|`: the size of
/// the whole top set [`top_set`] produced, regardless of how many of its
/// trials happen to carry this particular parameter. The formula divides by
/// the *second* number, never the first; the two coincide only when every
/// top-set trial recorded the parameter, which is not true for one reached
/// through a conditional branch.
///
/// This is a real, deliberate consequence for a conditional (define-by-run)
/// parameter, not an edge case filed off: one that only 3 of a 16-member top
/// set ever reached can score at most `3 / 16 = 0.1875` — never `3 / 3 =
/// 1.0` — however tightly those 3 sit against the bound. A rarely-taken
/// branch therefore cannot clear the `pressure >= 0.5` firing threshold
/// on the strength of the few trials that ever reached it, because
/// [`top_set`]'s warmup gate (`completed >= max(16, 4 * dim_k)`) is
/// global, not per-parameter: there is no separate, smaller warmup for a
/// branch most trials never take. atune documents conditional parameters as
/// a supported pattern, so a reader of this function will meet this case —
/// it is what the formula itself says, not a gap in it.
///
/// # Out-of-range values are the strongest evidence, not an error
///
/// A value can legitimately sit outside `dist`'s current range: a
/// warm-started study's seed trials may be drawn from a wider range than the
/// study's own declared bounds, and a veto rollback can narrow a
/// bound under trials already recorded. Such a value counts as maximally in
/// the band on the side it overshoots. It is never filtered out and never
/// raises [`Error::OutOfRange`] — filtering would silently hide exactly the
/// crowding evidence this rule exists to detect.
///
/// Returns `0.0`, never `NaN`, when `values` is empty but `top_set_len` is
/// not: the case above, where no top-set trial recorded the parameter. An
/// empty top set itself (`top_set_len == 0`) is refused instead — see Errors.
///
/// # Errors
///
/// - Everything [`band`] returns for `dist`.
/// - [`Error::InvalidSpace`] if `top_set_len` is `0` — there is no top set to
///   measure crowding against — or if `values.len() > top_set_len`, since
///   `values` must be a subset of the top set it was drawn from.
/// - [`Error::OutOfRange`] if a member of `values` is not the kind of value
///   `dist` produces.
///
/// ```
/// use atune_core::space::{Distribution, ParamValue, Side, pressure};
///
/// let lr = Distribution::float(0.0, 1.0).unwrap();
/// let top = [ParamValue::F64(0.99), ParamValue::F64(0.5)];
/// assert_eq!(pressure(&lr, Side::High, &top, top.len()).unwrap(), 0.5);
/// assert_eq!(pressure(&lr, Side::Low, &top, top.len()).unwrap(), 0.0);
///
/// // A value beyond the range still counts, on the side it overshoots.
/// let drifted = [ParamValue::F64(5.0)];
/// assert_eq!(pressure(&lr, Side::High, &drifted, 1).unwrap(), 1.0);
///
/// // A parameter only 1 of a 4-trial top set ever recorded scores at most
/// // 0.25, even sitting exactly on the bound -- see the note above.
/// assert_eq!(
///     pressure(&lr, Side::High, &[ParamValue::F64(1.0)], 4).unwrap(),
///     0.25
/// );
/// ```
pub fn pressure(
    dist: &Distribution,
    side: Side,
    values: &[ParamValue],
    top_set_len: usize,
) -> Result<f64> {
    dist.validate()?;
    let crowding_band = band(dist, side)?;

    if top_set_len == 0 {
        return Err(Error::InvalidSpace(
            "pressure's top_set_len must be at least 1: an empty top set has no evidence to \
             measure crowding against"
                .into(),
        ));
    }
    if values.len() > top_set_len {
        return Err(Error::InvalidSpace(format!(
            "pressure received {} recorded values for a top set of only {top_set_len}: values \
             must be a subset of the top set they were drawn from",
            values.len()
        )));
    }

    let expected_kind = dist.value_kind();
    let mut hits: usize = 0;
    for value in values {
        if value.kind() != expected_kind {
            return Err(Error::OutOfRange {
                param: "<unnamed>".into(),
                detail: format!(
                    "expected a {expected_kind:?} value in the top set, got {:?}",
                    value.kind()
                ),
            });
        }
        if value_in_band(dist, crowding_band, side, value) {
            hits += 1;
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "top-set sizes are capped at 64 by `top_set`, far inside f64's exact range"
    )]
    let fraction = hits as f64 / top_set_len as f64;
    Ok(fraction)
}

/// Dispatches band membership by distribution kind. `dist` and `value` are
/// assumed kind-matched by the caller ([`pressure`] checks this first); any
/// other combination degrades to "not in band" rather than panicking.
fn value_in_band(dist: &Distribution, crowding_band: Band, side: Side, value: &ParamValue) -> bool {
    match (dist, crowding_band, value) {
        (
            Distribution::Float {
                low,
                high,
                step: None,
                ..
            },
            Band::Continuous { width },
            ParamValue::F64(v),
        ) => continuous_membership(*v, *low, *high, side, width, dist),
        (
            Distribution::Float {
                low,
                step: Some(step),
                ..
            },
            Band::Discrete { count },
            ParamValue::F64(v),
        ) => {
            let cardinality = dist.cardinality().unwrap_or(u64::MAX);
            stepped_float_membership(*v, *low, *step, count, cardinality, side)
        }
        (Distribution::Int { low, step, .. }, Band::Discrete { count }, ParamValue::I64(v)) => {
            let cardinality = dist.cardinality().unwrap_or(u64::MAX);
            int_membership(*v, *low, *step, count, cardinality, side)
        }
        _ => false,
    }
}

/// Continuous-float band membership for one side, via
/// [`Distribution::to_unit`].
///
/// A value at or beyond a bound is in that bound's band without ever calling
/// `to_unit` — [`pressure`] requires this, and `to_unit` itself errors on an
/// out-of-range value rather than clamping it. Only a value strictly inside
/// `(low, high)` needs the transform, and at that point `to_unit` cannot fail
/// (the distribution was already validated, and the value is in range and
/// finite).
fn continuous_membership(
    v: f64,
    low: f64,
    high: f64,
    side: Side,
    width: f64,
    dist: &Distribution,
) -> bool {
    if !v.is_finite() {
        return false;
    }
    match side {
        Side::Low => {
            if v <= low {
                true
            } else if v >= high {
                false
            } else {
                dist.to_unit(&ParamValue::F64(v)).is_ok_and(|u| u <= width)
            }
        }
        Side::High => {
            if v >= high {
                true
            } else if v <= low {
                false
            } else {
                dist.to_unit(&ParamValue::F64(v))
                    .is_ok_and(|u| u >= 1.0 - width)
            }
        }
    }
}

/// Stepped-float band membership: exact arithmetic on the grid, anchored at
/// `low` and counted via `cardinality` — never derived from the declared
/// `high`, which may sit off the grid for a hand-built distribution (see the
/// type-level docs on [`Distribution::Float`], *Stepped ranges are
/// normalized*).
fn stepped_float_membership(
    v: f64,
    low: f64,
    step: f64,
    count: u64,
    cardinality: u64,
    side: Side,
) -> bool {
    if !v.is_finite() {
        return false;
    }
    let points_from_low = match side {
        Side::Low => count.saturating_sub(1),
        Side::High => cardinality.saturating_sub(count),
    };
    #[allow(
        clippy::cast_precision_loss,
        reason = "grid point counts are far below 2^53"
    )]
    let threshold = (points_from_low as f64).mul_add(step, low);
    match side {
        Side::Low => v <= threshold,
        Side::High => v >= threshold,
    }
}

/// Integer band membership: the same grid arithmetic as
/// [`stepped_float_membership`], widened to `i128` so a candidate near
/// `i64`'s edges cannot overflow the comparison — mirrors
/// `Distribution::contains`'s own widening (`space/distribution.rs:568`).
fn int_membership(v: i64, low: i64, step: i64, count: u64, cardinality: u64, side: Side) -> bool {
    let points_from_low = match side {
        Side::Low => count.saturating_sub(1),
        Side::High => cardinality.saturating_sub(count),
    };
    let threshold = i128::from(low) + i128::from(points_from_low) * i128::from(step);
    match side {
        Side::Low => i128::from(v) <= threshold,
        Side::High => i128::from(v) >= threshold,
    }
}

// ------------------------------------------------------- policy vocabulary

/// Which side(s) of a distribution a growth policy permits to move.
///
/// A deliberately different vocabulary from [`Side`]: [`Side`] names which
/// *bound* a measurement is about (`Low`/`High`); `Sides` names which
/// *direction(s)* a policy lets grow, matching how a user writes the
/// declaration (`open=up` / `open=down` / bare `open` for both).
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

/// How [`Open::around`]'s seed is derived from a center value -- the DSL's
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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
/// Also the ergonomic builder: [`Open::log`], [`Open::linear`],
/// [`Open::around`], then [`Open::up`] / [`Open::down`] / [`Open::limit`] /
/// [`Open::factor`] / [`Open::max_expansions`]. Every setter is infallible
/// and merely records what it is told -- nothing is validated eagerly, and no
/// growth decision is made by the builder. Call [`Open::validate`] to check the
/// result before passing it to the replay or widening engine.
///
/// ```
/// use atune_core::space::{Open, Spread};
///
/// let lr = Open::log(1e-5..=1e-2).up().limit(..=1.0);
/// assert!(lr.validate().is_ok());
///
/// let width = Open::around(256.0, Spread::Times(2.0)).down();
/// assert!(width.validate().is_ok());
///
/// // A degenerate seed cannot grow -- caught by `validate`, not by
/// // the builder itself.
/// let degenerate = Open::linear(0.5..=0.5);
/// assert!(degenerate.validate().is_err());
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

/// A study's growth policy: which parameters are open, and how -- one
/// [`Open`] per name, in [`BTreeMap`] name order for the same determinism
/// reason [`crate::space::Assignment`] documents. Serializes transparently
/// as that name-to-policy map, with no extra wrapper layer.
///
/// ```
/// use atune_core::space::{Open, SpacePolicy};
///
/// let policy = SpacePolicy::new()
///     .insert("lr", Open::log(1e-5..=1e-2).up().limit(..=1.0))?
///     .insert("width", Open::linear(64.0..=512.0).down())?;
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
        self.0.iter().map(|(name, open)| (name.as_str(), open))
    }

    /// `true` when no parameter is declared open.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Open {
    /// The general constructor: an open policy around an already-built
    /// seed, with [`Sides::Both`], no `limit` on either side, `factor =
    /// 2.0` and `max_expansions = 8`.
    ///
    /// This is what a caller that already has a [`Distribution`] -- an
    /// integer range, a stepped float, a log integer -- reaches for;
    /// [`Open::log`], [`Open::linear`] and [`Open::around`] are sugar over
    /// this for the common continuous-float cases. Nothing is validated
    /// eagerly -- see [`Open::validate`].
    ///
    /// A stepped `seed` is routed back through its own validated
    /// constructor first, so a hand-built, off-grid `high` (legal per
    /// [`Distribution::validate`], but never reachable through
    /// [`Distribution::float_step`]/[`Distribution::int_step`]) is snapped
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
    /// [`Distribution::Float`]. Mirrors [`Distribution::float_log`]'s
    /// bounds without its up-front validation; call [`Open::validate`] to
    /// check the result.
    #[must_use]
    pub fn log(range: RangeInclusive<f64>) -> Self {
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
    pub fn linear(range: RangeInclusive<f64>) -> Self {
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
    pub fn around(center: f64, spread: Spread) -> Self {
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

    /// [`Open::around`]'s integer twin: an open **integer** seed centered at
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
    pub fn around_int(center: i64, spread: Spread) -> Self {
        /// `2^53`, the edge of `f64`'s exact-integer window.
        const EXACT: i64 = 1 << 53;
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "guarded: finite and inside the exact window before the cast"
        )]
        fn away(value: f64, toward_low: bool) -> Option<i64> {
            let rounded = if toward_low {
                value.floor()
            } else {
                value.ceil()
            };
            #[allow(clippy::cast_precision_loss, reason = "2^53 is exactly representable")]
            let window = EXACT as f64;
            (rounded.is_finite() && rounded.abs() <= window).then_some(rounded as i64)
        }
        #[allow(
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
    ///   [`Spread`] is caught: [`Open::around`] bakes `Spread`'s value into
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
    /// let no_op_factor = Open::linear(0.0..=1.0).factor(1.0);
    /// assert!(matches!(no_op_factor.validate(), Err(Error::InvalidSpace(_))));
    ///
    /// // A ceiling below the seed's own high excludes the seed.
    /// let bad_limit = Open::log(1e-5..=1e-2).limit(..=1e-3);
    /// assert!(matches!(bad_limit.validate(), Err(Error::InvalidSpace(_))));
    /// ```
    pub fn validate(&self) -> Result<()> {
        self.seed.validate()?;
        let (low, high) = growable_bounds(&self.seed)?;

        if !self.factor.is_finite() || self.factor <= 1.0 {
            return Err(Error::InvalidSpace(format!(
                "a policy's `factor` must be finite and strictly greater than 1.0, got {}: \
                 factor == 1.0 would move no bound while still consuming an expansion, and \
                 factor < 1.0 would shrink the range on a growth step",
                self.factor
            )));
        }

        if self.max_expansions > MAX_MAX_EXPANSIONS {
            return Err(Error::InvalidSpace(format!(
                "a policy's `max_expansions` must be at most {MAX_MAX_EXPANSIONS}, got {}",
                self.max_expansions
            )));
        }

        for bound in [self.limit.low, self.limit.high] {
            if bound.is_some_and(|v| !v.is_finite()) {
                return Err(Error::InvalidSpace(
                    "a policy's `limit` bounds must be finite; an unbounded side is spelled by \
                     omitting the limit, never by an infinite value"
                        .into(),
                ));
            }
        }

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
    // reads `seed` back out of `Open::around` rather than re-deriving its
    // center/spread arithmetic). The growth replay reads `factor` and
    // `max_expansions` through their dedicated accessors below.

    /// The seed this policy grows from: what was first declared (or, for
    /// [`Open::around`], what it computed), before any growth. Immutable once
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
/// alignment, but never reachable through [`Distribution::float_step`]/
/// [`Distribution::int_step`] -- and that value would then fail to equal
/// itself across a serde round trip: serialize keeps the off-grid `high`
/// verbatim, deserialize snaps it onto the grid via `Distribution`'s own
/// repr. The write-once resume comparison would then report a policy
/// changed when the user never touched it.
///
/// An already-invalid seed (non-finite, `low > high`, …) is returned
/// unchanged: [`Distribution::new_float`]/[`Distribution::new_int`] refuse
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
        } => Distribution::new_float(low, high, log, step).unwrap_or(Distribution::Float {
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
        } => Distribution::new_int(low, high, log, step).unwrap_or(Distribution::Int {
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
            #[allow(
                clippy::float_cmp,
                reason = "a degenerate seed is identified by exact bound equality, not a \
                          tolerance -- see `dsl::is_fixed_point`"
            )]
            let zero_span = low == high;
            (*low, *high, zero_span)
        }
        Distribution::Int { low, high, .. } => {
            let zero_span = low == high;
            #[allow(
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
#[allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "tests may panic, and exact fractions are compared exactly on purpose"
)]
mod tests {
    use super::{
        Band, GrowthReason, Limit, Open, Side, Sides, SpacePolicy, Spread, band, pressure, top_set,
        top_set_size,
    };
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::space::{Distribution, ParamValue};
    use crate::study::{Direction, StudyView};
    use crate::trial::{FrozenTrial, TrialState};

    const STUDY: StudyId = StudyId::new(1);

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

    fn view(directions: Vec<Direction>) -> StudyView {
        StudyView::new(STUDY, directions, None)
    }

    fn complete(number: u64, values: Vec<f64>) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(1000 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = TrialState::Complete;
        trial.values = Some(values);
        trial
    }

    // ------------------------------------------------------------- band()

    #[test]
    fn band_splits_continuous_from_discrete() {
        assert_eq!(
            band(&Distribution::float(0.0, 1.0).unwrap(), Side::Low).unwrap(),
            Band::Continuous { width: 0.02 }
        );
        assert_eq!(
            band(&Distribution::float_log(1e-5, 1e-2).unwrap(), Side::Low).unwrap(),
            Band::Continuous { width: 0.02 },
            "log scaling does not change the band shape, only what pressure does with it"
        );
        // int(1, 4): cardinality 4, ceil(0.02 * 4) = 1 -- the example in `band`'s own doc.
        assert_eq!(
            band(&Distribution::int(1, 4).unwrap(), Side::High).unwrap(),
            Band::Discrete { count: 1 }
        );
        // cardinality 51: ceil(0.02 * 51) = 2.
        assert_eq!(
            band(&Distribution::int(0, 50).unwrap(), Side::High).unwrap(),
            Band::Discrete { count: 2 }
        );
        assert_eq!(
            band(
                &Distribution::float_step(0.0, 10.0, 3.0).unwrap(),
                Side::Low
            )
            .unwrap(),
            Band::Discrete { count: 1 },
            "stepped floats are discrete too"
        );
    }

    /// `side` remains in the signature because the policy engine treats the two
    /// growth directions independently, even though today's band magnitude is
    /// symmetric.
    #[test]
    fn band_is_symmetric_across_sides_today() {
        for dist in [
            Distribution::float(0.0, 1.0).unwrap(),
            Distribution::float_log(1e-5, 1e-2).unwrap(),
            Distribution::int(0, 50).unwrap(),
            Distribution::float_step(0.0, 10.0, 3.0).unwrap(),
        ] {
            assert_eq!(
                band(&dist, Side::Low).unwrap(),
                band(&dist, Side::High).unwrap()
            );
        }
    }

    #[test]
    fn band_refuses_categorical_and_boolean() {
        assert!(matches!(
            band(&Distribution::boolean(), Side::Low),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            band(&Distribution::cat_labels(["a", "b"]).unwrap(), Side::Low),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn band_rejects_a_malformed_distribution() {
        let bad = Distribution::Float {
            low: 10.0,
            high: 0.0,
            log: false,
            step: None,
        };
        assert!(matches!(band(&bad, Side::Low), Err(Error::InvalidSpace(_))));
    }

    // ---------------------------------------------------------- pressure()

    #[test]
    fn pressure_flags_values_pressed_against_each_bound() {
        let d = Distribution::float(0.0, 100.0).unwrap();
        let top = [
            ParamValue::F64(1.0),  // unit 0.01: low band
            ParamValue::F64(99.0), // unit 0.99: high band
            ParamValue::F64(50.0), // interior
        ];
        assert_eq!(pressure(&d, Side::Low, &top, top.len()).unwrap(), 1.0 / 3.0);
        assert_eq!(
            pressure(&d, Side::High, &top, top.len()).unwrap(),
            1.0 / 3.0
        );
    }

    #[test]
    fn pressure_is_zero_in_the_interior() {
        let d = Distribution::float(0.0, 100.0).unwrap();
        let top = [ParamValue::F64(50.0)];
        assert_eq!(pressure(&d, Side::Low, &top, top.len()).unwrap(), 0.0);
        assert_eq!(pressure(&d, Side::High, &top, top.len()).unwrap(), 0.0);
    }

    /// A value linearly close to `low` can sit nowhere near it in log space,
    /// and `pressure` must follow the transformed coordinate: the band is a
    /// band in the transformed coordinate, not in the value.
    #[test]
    fn pressure_on_a_log_parameter_uses_the_transformed_coordinate() {
        let linear = Distribution::float(1.0, 1000.0).unwrap();
        let log = Distribution::float_log(1.0, 1000.0).unwrap();
        let top = [ParamValue::F64(15.0)];

        // Linearly, 15 is 1.4% of the way from 1 to 1000: inside the 2% band.
        assert_eq!(pressure(&linear, Side::Low, &top, top.len()).unwrap(), 1.0);
        // Logarithmically, ln(15)/ln(1000) ~= 0.39: nowhere near the edge.
        assert_eq!(pressure(&log, Side::Low, &top, top.len()).unwrap(), 0.0);
    }

    /// The pressure formula divides by `|top set|`, not by how many of its trials
    /// happened to record this parameter -- a conditional (define-by-run)
    /// branch that only 3 of a 16-member top set ever took cannot reach the
    /// `pressure >= 0.5` firing threshold on its own, even when every one of
    /// those 3 sits fully in the band. An implementation that instead
    /// divided by `values.len()` would read this as `3 / 3 = 1.0`.
    #[test]
    fn pressure_denominator_is_the_top_set_not_the_recorded_count() {
        let d = Distribution::float(0.0, 1.0).unwrap();
        let recorded_by_the_conditional_branch = [
            ParamValue::F64(0.999),
            ParamValue::F64(0.995),
            ParamValue::F64(1.0),
        ];
        assert_eq!(
            pressure(&d, Side::High, &recorded_by_the_conditional_branch, 16).unwrap(),
            0.1875
        );
    }

    /// A parameter absent from every top-set trial (e.g. a conditional branch
    /// none of them took) contributes zero hits over a real, non-empty
    /// denominator -- distinct from an empty *top set*, which `pressure`
    /// refuses outright (`pressure_rejects_an_empty_top_set`).
    #[test]
    fn pressure_is_zero_when_no_top_set_trial_recorded_the_parameter() {
        let d = Distribution::float(0.0, 1.0).unwrap();
        assert_eq!(pressure(&d, Side::Low, &[], 4).unwrap(), 0.0);
        assert_eq!(pressure(&d, Side::High, &[], 4).unwrap(), 0.0);
    }

    /// The pressure formula has `|top set|` in the denominator: an empty top set has
    /// no evidence to measure crowding against, so this is refused rather
    /// than answering `0.0` for a `0 / 0`.
    #[test]
    fn pressure_rejects_an_empty_top_set() {
        let d = Distribution::float(0.0, 1.0).unwrap();
        assert!(matches!(
            pressure(&d, Side::Low, &[], 0),
            Err(Error::InvalidSpace(_))
        ));
    }

    /// `values` must be a subset of the top set it was drawn from -- more
    /// recorded values than the top set holds is a caller contract
    /// violation, never silently saturated or truncated.
    #[test]
    fn pressure_rejects_more_values_than_the_top_set_holds() {
        let d = Distribution::float(0.0, 1.0).unwrap();
        let too_many = [
            ParamValue::F64(0.1),
            ParamValue::F64(0.2),
            ParamValue::F64(0.3),
        ];
        assert!(matches!(
            pressure(&d, Side::Low, &too_many, 2),
            Err(Error::InvalidSpace(_))
        ));
    }

    #[test]
    fn pressure_on_a_stepped_or_discrete_support_counts_grid_points() {
        // int(1, 4): band is exactly the single point 4 (high) or 1 (low).
        let d = Distribution::int(1, 4).unwrap();
        assert_eq!(
            pressure(&d, Side::High, &[ParamValue::I64(4)], 1).unwrap(),
            1.0
        );
        assert_eq!(
            pressure(&d, Side::High, &[ParamValue::I64(3)], 1).unwrap(),
            0.0
        );
        assert_eq!(
            pressure(&d, Side::Low, &[ParamValue::I64(1)], 1).unwrap(),
            1.0
        );

        // int(0, 50): cardinality 51, band count 2 -> points 49 and 50.
        let wide = Distribution::int(0, 50).unwrap();
        assert_eq!(
            pressure(&wide, Side::High, &[ParamValue::I64(49)], 1).unwrap(),
            1.0
        );
        assert_eq!(
            pressure(&wide, Side::High, &[ParamValue::I64(48)], 1).unwrap(),
            0.0
        );

        // A hand-built, off-grid `high`: the true top grid point is 9, not
        // the declared 11. Membership must be derived from `low` + `step` +
        // cardinality, never from the unreachable `high`.
        let off_grid = Distribution::Float {
            low: 0.0,
            high: 11.0,
            log: false,
            step: Some(3.0),
        };
        assert_eq!(off_grid.cardinality(), Some(4), "0, 3, 6, 9");
        assert_eq!(
            pressure(&off_grid, Side::High, &[ParamValue::F64(9.0)], 1).unwrap(),
            1.0,
            "9.0 is the true top grid point"
        );
        assert_eq!(
            pressure(&off_grid, Side::High, &[ParamValue::F64(6.0)], 1).unwrap(),
            0.0,
            "6.0 is one grid step short of the top"
        );
    }

    /// A value outside the current range is the strongest evidence of
    /// crowding, not an error and not dropped.
    #[test]
    fn pressure_clamps_out_of_range_values_instead_of_erroring() {
        let d = Distribution::float(0.0, 1.0).unwrap();
        let over = [ParamValue::F64(5.0)];
        assert_eq!(pressure(&d, Side::High, &over, 1).unwrap(), 1.0);
        assert_eq!(pressure(&d, Side::Low, &over, 1).unwrap(), 0.0);

        let under = [ParamValue::F64(-5.0)];
        assert_eq!(pressure(&d, Side::Low, &under, 1).unwrap(), 1.0);
        assert_eq!(pressure(&d, Side::High, &under, 1).unwrap(), 0.0);

        // The same clamp applies to a discrete support.
        let int_d = Distribution::int(1, 4).unwrap();
        assert_eq!(
            pressure(&int_d, Side::High, &[ParamValue::I64(100)], 1).unwrap(),
            1.0
        );
        assert_eq!(
            pressure(&int_d, Side::Low, &[ParamValue::I64(-100)], 1).unwrap(),
            1.0
        );
    }

    #[test]
    fn pressure_refuses_categorical_and_a_kind_mismatch() {
        assert!(matches!(
            pressure(
                &Distribution::boolean(),
                Side::Low,
                &[ParamValue::Bool(true)],
                1
            ),
            Err(Error::Unsupported(_))
        ));
        let d = Distribution::float(0.0, 1.0).unwrap();
        assert!(matches!(
            pressure(&d, Side::Low, &[ParamValue::I64(0)], 1),
            Err(Error::OutOfRange { .. })
        ));
    }

    // ----------------------------------------------------------- top_set()

    #[test]
    fn top_set_is_empty_with_zero_completed_trials() {
        let mut v = view(vec![Direction::Minimize]);
        assert!(top_set(&v).is_empty(), "no trials at all");

        let mut running = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), STUDY, 0);
        running.state = TrialState::Running;
        v.upsert(running);
        assert!(top_set(&v).is_empty(), "a running trial has not voted yet");
    }

    #[test]
    fn top_set_uses_the_least_violating_trials_when_none_is_feasible() {
        let mut v = view(vec![Direction::Minimize]);
        for n in 0..5_u32 {
            let mut trial = complete(u64::from(n), vec![f64::from(n)]);
            trial.constraints = vec![f64::from(5 - n)]; // all > 0: violated
            v.upsert(trial);
        }
        let numbers: Vec<u64> = top_set(&v).into_iter().map(|t| t.number.get()).collect();
        assert_eq!(
            numbers,
            [4],
            "the least total violation is the constrained front when feasibility is absent"
        );
    }

    #[test]
    fn top_set_prefers_any_declaration_to_an_unchecked_trial() {
        let mut v = view(vec![Direction::Minimize]);
        v.upsert(complete(0, vec![0.0]));
        let mut checked = complete(1, vec![10.0]);
        checked.constraints = vec![2.0];
        v.upsert(checked);

        let numbers: Vec<u64> = top_set(&v).into_iter().map(|t| t.number.get()).collect();
        assert_eq!(
            numbers,
            [1],
            "a checked result outranks an undeclared result under canonical dominance"
        );
    }

    /// The constraint front drops infeasible candidates when a comparable
    /// feasible declaration exists -- checked here in the mixed case, where
    /// the objective-best trial is the infeasible one.
    #[test]
    fn top_set_drops_only_the_infeasible_candidates_when_some_are_feasible() {
        let mut v = view(vec![Direction::Minimize]);
        let mut best_but_infeasible = complete(0, vec![0.0]);
        best_but_infeasible.constraints = vec![1.0]; // > 0: violated
        v.upsert(best_but_infeasible);
        for n in 1..=4_u32 {
            let mut feasible = complete(u64::from(n), vec![f64::from(n)]);
            feasible.constraints = vec![-1.0];
            v.upsert(feasible);
        }
        let numbers: Vec<u64> = top_set(&v).into_iter().map(|t| t.number.get()).collect();
        assert_eq!(
            numbers,
            [1, 2, 3, 4],
            "trial 0 has the best objective value but is infeasible, and feasible candidates \
             exist, so it must be excluded even though it would win a feasibility-blind ranking"
        );
    }

    #[test]
    fn top_set_single_objective_takes_the_best_quartile_with_floor_and_cap() {
        let mut v = view(vec![Direction::Minimize]);
        for n in 0..16_u32 {
            v.upsert(complete(u64::from(n), vec![f64::from(n)]));
        }
        // n = 16 candidates: ceil(0.25 * 16) = 4, at the floor exactly.
        let numbers: Vec<u64> = top_set(&v).into_iter().map(|t| t.number.get()).collect();
        assert_eq!(
            numbers,
            [0, 1, 2, 3],
            "the 4 best (lowest) values, in order"
        );
    }

    #[test]
    fn top_set_single_objective_keeps_every_candidate_below_the_floor() {
        let mut v = view(vec![Direction::Minimize]);
        v.upsert(complete(0, vec![2.0]));
        v.upsert(complete(1, vec![1.0]));
        let numbers: Vec<u64> = top_set(&v).into_iter().map(|t| t.number.get()).collect();
        assert_eq!(numbers, [1, 0], "both candidates, best first");
    }

    /// `rank`'s `Maximize` arm, exercised nowhere else in this module:
    /// best-first for a maximized objective is *highest* value first.
    #[test]
    fn top_set_single_objective_respects_maximize_direction() {
        let mut v = view(vec![Direction::Maximize]);
        for n in 0..16_u32 {
            v.upsert(complete(u64::from(n), vec![f64::from(n)]));
        }
        let numbers: Vec<u64> = top_set(&v).into_iter().map(|t| t.number.get()).collect();
        assert_eq!(
            numbers,
            [15, 14, 13, 12],
            "the 4 best (highest) values, in order -- transposing `rank`'s two arms would \
             instead return the worst quartile, [0, 1, 2, 3]"
        );
    }

    /// Equal infeasible violations tie on the canonical trial-number
    /// fallback. Objective values are deliberately reversed so an objective-
    /// first sort cannot pass this contract.
    #[test]
    fn top_set_equal_infeasible_violations_break_ties_by_trial_number() {
        let mut v = view(vec![Direction::Minimize]);
        for number in 0..16_u64 {
            let mut trial = complete(number, vec![f64::from(u32::try_from(15 - number).unwrap())]);
            trial.constraints = vec![1.0];
            v.upsert(trial);
        }

        let numbers: Vec<u64> = top_set(&v)
            .into_iter()
            .map(|trial| trial.number.get())
            .collect();
        assert_eq!(numbers, [0, 1, 2, 3]);
    }

    /// The multi-objective branch returns a *set* that differs from any
    /// single-objective "best" — trials 0 and 1 trade off, neither dominates
    /// the other, and 2 is dominated by both.
    #[test]
    fn top_set_multi_objective_returns_the_pareto_front() {
        let mut v = view(vec![Direction::Minimize, Direction::Minimize]);
        v.upsert(complete(0, vec![1.0, 10.0]));
        v.upsert(complete(1, vec![2.0, 9.0]));
        v.upsert(complete(2, vec![5.0, 20.0]));
        let numbers: Vec<u64> = top_set(&v).into_iter().map(|t| t.number.get()).collect();
        assert_eq!(numbers, [0, 1], "the front, not a single best trial");
    }

    /// The front must be computed over the study's own per-objective
    /// `Direction`s, not an assumed all-`Minimize` front (`:241`'s
    /// `directions` pass-through into `pareto_front_indices`).
    #[test]
    fn top_set_multi_objective_uses_each_objectives_own_direction() {
        let mut v = view(vec![Direction::Minimize, Direction::Maximize]);
        v.upsert(complete(0, vec![1.0, 10.0]));
        // Dominated by trial 0 only once objective 1 is correctly maximized
        // (tied on objective 0, strictly worse on objective 1).
        v.upsert(complete(1, vec![1.0, 1.0]));
        v.upsert(complete(2, vec![5.0, 20.0]));
        let numbers: Vec<u64> = top_set(&v).into_iter().map(|t| t.number.get()).collect();
        assert_eq!(
            numbers,
            [0, 2],
            "trial 1 is dominated by trial 0 only when objective 1 is maximized; assuming \
             Minimize for it would instead let trial 1 dominate both other trials"
        );
    }

    /// Every interior member of this anti-diagonal front ties on crowding
    /// distance, so asserting only the length and the sort order would also
    /// pass an implementation that dropped `crowding_distance` entirely and
    /// did `front.truncate(64)` -- which would silently discard trial 99, one
    /// of the two extreme-objective members a boundary-pressure measurement
    /// most needs to see. The exact kept set is therefore pinned outright.
    #[test]
    fn top_set_multi_objective_caps_a_large_front_by_crowding() {
        let mut v = view(vec![Direction::Minimize, Direction::Minimize]);
        // An anti-diagonal front: (i, 99 - i) for i in 0..100. Every point
        // trades off against every other, so all 100 are non-dominated, and
        // the uniform spacing gives every interior point an identical,
        // finite crowding distance -- only trials 0 and 99 (the shared
        // boundary of both objectives) get NSGA-II's infinite extreme
        // distance.
        for i in 0..100_u32 {
            v.upsert(complete(
                u64::from(i),
                vec![f64::from(i), f64::from(99 - i)],
            ));
        }
        let numbers: Vec<u64> = top_set(&v).into_iter().map(|t| t.number.get()).collect();
        // The two infinite-distance boundary members (0 and 99) survive
        // first; the 98 tied interior members break the cap's tie by
        // ascending trial number, so the lowest-numbered 62 of them (1..=62)
        // fill the remaining slots; the kept set is then restored to
        // trial-number order.
        let mut expected: Vec<u64> = (0..=62).collect();
        expected.push(99);
        assert_eq!(
            numbers, expected,
            "capped by crowding, not by a plain truncation"
        );
    }

    #[test]
    fn top_set_drops_incomparable_objectives() {
        let mut v = view(vec![Direction::Minimize]);
        v.upsert(complete(0, vec![f64::NAN]));
        v.upsert(complete(1, vec![1.0, 2.0])); // wrong arity for a 1-objective study
        v.upsert(complete(2, vec![3.0]));
        let numbers: Vec<u64> = top_set(&v).into_iter().map(|t| t.number.get()).collect();
        assert_eq!(numbers, [2], "only the well-formed trial competes");
    }

    // ----------------------------------------------------- top_set_size()

    #[test]
    fn top_set_size_matches_the_spec_formula_exactly() {
        assert_eq!(top_set_size(0), 0);
        assert_eq!(top_set_size(1), 1);
        assert_eq!(top_set_size(2), 2);
        assert_eq!(top_set_size(4), 4);
        assert_eq!(top_set_size(15), 4, "ceil(0.25 * 15) = 4, at the floor");
        assert_eq!(top_set_size(16), 4);
        assert_eq!(top_set_size(17), 5, "ceil(0.25 * 17) = 5");
        assert_eq!(top_set_size(256), 64, "ceil(0.25 * 256) = 64, at the cap");
        assert_eq!(top_set_size(257), 64, "clamped, not 65");
        assert_eq!(top_set_size(1_000_000), 64);
    }

    // ------------------------------------------------- policy vocabulary

    #[test]
    fn open_validate_rejects_categorical_and_boolean_seeds() {
        assert!(matches!(
            Open::new(Distribution::boolean()).validate(),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            Open::new(Distribution::cat_labels(["a", "b"]).unwrap()).validate(),
            Err(Error::Unsupported(_))
        ));
    }

    /// `self.seed.validate()?` (bullet 0) is what catches a malformed
    /// seed -- a non-finite bound, an inverted range, a non-positive `log`
    /// low -- and it is also where a non-finite [`Spread`] surfaces, since
    /// [`Open::around`] bakes `Spread`'s value into the seed's bounds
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
            Open::linear(f64::NAN..=1.0).validate(),
            Err(Error::InvalidSpace(_))
        ));
        // A non-finite bound reached through `Spread`, not written directly
        // -- every float in a policy must be finite, `limit` **and**
        // `Spread` included.
        assert!(matches!(
            Open::around(1.0, Spread::Times(f64::INFINITY)).validate(),
            Err(Error::InvalidSpace(_))
        ));
        // A logarithmic seed whose low bound is not strictly positive.
        assert!(matches!(
            Open::log(-1.0..=1.0).validate(),
            Err(Error::InvalidSpace(_))
        ));
        // An inverted range (`low > high`).
        assert!(matches!(
            Open::linear(5.0..=1.0).validate(),
            Err(Error::InvalidSpace(_))
        ));
    }

    /// A degenerate seed cannot grow. All three zero-span shapes
    /// -- a zero-span linear float, a zero-span stepped float, and a
    /// zero-span int -- must be refused alike.
    #[test]
    fn open_validate_rejects_zero_span_seeds() {
        assert!(matches!(
            Open::linear(0.95..=0.95).validate(),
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
        assert!(Open::linear(0.0..=1.0).validate().is_ok());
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
                    Open::linear(0.0..=1.0).factor(bad).validate(),
                    Err(Error::InvalidSpace(_))
                ),
                "factor {bad} should have been refused"
            );
        }
        assert!(Open::linear(0.0..=1.0).factor(2.0).validate().is_ok());
    }

    /// `max_expansions` is capped at 64 -- 64 itself is fine, 65 is
    /// refused.
    #[test]
    fn open_validate_rejects_max_expansions_above_64() {
        assert!(
            Open::linear(0.0..=1.0)
                .max_expansions(64)
                .validate()
                .is_ok()
        );
        assert!(matches!(
            Open::linear(0.0..=1.0).max_expansions(65).validate(),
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
            Open::linear(0.0..=1.0).limit(f64::NAN..),
            Open::linear(0.0..=1.0).limit(..=f64::NAN),
            Open::linear(0.0..=1.0).limit(f64::INFINITY..),
            Open::linear(0.0..=1.0).limit(..=f64::NEG_INFINITY),
            Open::linear(0.0..=1.0).limit(f64::NEG_INFINITY..),
            Open::linear(0.0..=1.0).limit(..=f64::INFINITY),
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
            Open::log(1e-5..=1e-2).limit(..=1e-3).validate(),
            Err(Error::InvalidSpace(_))
        ));
        // Symmetric on the low side: a floor above the seed's own low.
        assert!(matches!(
            Open::linear(1.0..=10.0).limit(2.0..).validate(),
            Err(Error::InvalidSpace(_))
        ));
        // A limit that sits exactly on the seed's own bound is attainable,
        // not excluding -- `..=` means the limit is reachable.
        assert!(Open::log(1e-5..=1e-2).limit(..=1e-2).validate().is_ok());
        assert!(Open::linear(1.0..=10.0).limit(1.0..).validate().is_ok());
    }

    /// A limit whose side contradicts the declared `Sides` is
    /// refused -- a limit on a side that can never move.
    #[test]
    fn open_validate_rejects_a_limit_that_contradicts_sides() {
        assert!(
            matches!(
                Open::linear(0.0..=1.0).up().limit(-1.0..).validate(),
                Err(Error::InvalidSpace(_))
            ),
            "sides only permits the high side to grow, but a low limit was set"
        );
        assert!(
            matches!(
                Open::linear(0.0..=1.0).down().limit(..=2.0).validate(),
                Err(Error::InvalidSpace(_))
            ),
            "sides only permits the low side to grow, but a high limit was set"
        );
        // The matching side is never a contradiction.
        assert!(
            Open::linear(0.0..=1.0)
                .up()
                .limit(..=2.0)
                .validate()
                .is_ok()
        );
        assert!(
            Open::linear(0.0..=1.0)
                .down()
                .limit(-1.0..)
                .validate()
                .is_ok()
        );
        // `Sides::Both` never contradicts either limit.
        assert!(
            Open::linear(0.0..=1.0)
                .limit(-1.0..)
                .limit(..=2.0)
                .validate()
                .is_ok()
        );
    }

    /// The documented defaults: `Sides::Both`, no limit on either
    /// side, `factor = 2.0`, `max_expansions = 8`.
    #[test]
    fn open_defaults_match_the_spec() {
        let open = Open::linear(0.0..=1.0);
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
        let built = Open::log(1e-5..=1e-2).up().limit(..=1.0);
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
        let both_limits = Open::linear(0.0..=1.0).limit(-1.0..).limit(..=2.0);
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
        let times = Open::around(3e-4, Spread::Times(10.0));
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
        assert!(times.validate().is_ok());

        let plus = Open::around(0.99, Spread::Plus(0.009));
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
        assert!(plus.validate().is_ok());
    }

    /// A valid policy of each declared shape round-trips through serde
    /// unchanged -- continuous log, continuous linear, an integer seed via
    /// the general [`Open::new`] constructor, and each `around` flavor.
    #[test]
    fn open_round_trips_through_serde_for_every_shape() {
        let shapes = [
            Open::log(1e-5..=1e-2).up().limit(..=1.0),
            Open::linear(0.0..=1.0).down().limit(-1.0..),
            Open::around(3e-4, Spread::Times(10.0)),
            Open::around(0.99, Spread::Plus(0.009)),
            Open::new(Distribution::int_log(1, 1000).unwrap())
                .up()
                .limit(..=1_000_000.0),
            Open::new(Distribution::int_step(0, 512, 8).unwrap()).factor(1.5),
        ];
        for open in shapes {
            assert!(open.validate().is_ok(), "fixture must itself be valid");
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
        assert!(open.validate().is_ok());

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
        let open = Open::log(1e-5..=1e-2).up().limit(..=1.0);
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
        let bad = Open::linear(0.5..=0.5); // zero span
        assert!(matches!(
            SpacePolicy::new().insert("lr", bad),
            Err(Error::InvalidSpace(_))
        ));
    }

    #[test]
    fn space_policy_get_finds_what_was_inserted() {
        let lr = Open::log(1e-5..=1e-2).up().limit(..=1.0);
        let policy = SpacePolicy::new().insert("lr", lr.clone()).unwrap();
        assert_eq!(policy.get("lr"), Some(&lr));
        assert_eq!(policy.get("width"), None);
    }

    /// A whole [`SpacePolicy`] of several parameters round-trips through
    /// serde unchanged, keyed by name.
    #[test]
    fn space_policy_round_trips_through_serde() {
        let policy = SpacePolicy::new()
            .insert("lr", Open::log(1e-5..=1e-2).up().limit(..=1.0))
            .unwrap()
            .insert("width", Open::around(256.0, Spread::Times(2.0)))
            .unwrap()
            .insert("momentum", Open::linear(0.9..=0.99).down().limit(0.5..))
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
        assert!(serde_json::from_str::<Open>(valid).is_ok());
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

    // ---------------------------------------------------------- the replay

    use super::{GrowthReplay, widen};

    /// A completed trial recording one open parameter's value.
    fn done(number: u64, objective: f64, name: &str, value: ParamValue) -> FrozenTrial {
        let mut trial = complete(number, vec![objective]);
        trial.params.insert(name, value);
        trial
    }

    /// A failed trial recording one open parameter's value.
    fn failed(number: u64, name: &str, value: ParamValue) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(1000 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = TrialState::Failed;
        trial.params.insert(name, value);
        trial
    }

    /// Sixteen minimizing trials whose four best crowd `x`'s upper bound —
    /// the firing shape, one parameter, `uniform(0, 100, open=up)`.
    fn pressed_view() -> (SpacePolicy, StudyView) {
        let policy = SpacePolicy::new()
            .insert("x", Open::linear(0.0..=100.0).up())
            .unwrap();
        let mut view = view(vec![Direction::Minimize]);
        for number in 0..16 {
            let value = if number < 4 { 99.5 } else { 50.0 };
            #[allow(clippy::cast_precision_loss, reason = "tiny test numbers")]
            view.upsert(done(number, number as f64, "x", ParamValue::F64(value)));
        }
        (policy, view)
    }

    #[test]
    fn a_pressed_bound_grows_by_the_factor_and_widen_reports_it() {
        let (policy, view) = pressed_view();
        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);
        assert_eq!(
            replay.live("x"),
            Some(&Distribution::Float {
                low: 0.0,
                high: 200.0,
                log: false,
                step: None
            }),
            "span 100 doubles on the pressed side"
        );
        assert_eq!(replay.decisions().len(), 1);
        assert_eq!(replay.decisions()[0].reason, GrowthReason::Crowding);
        assert_eq!(replay.decisions()[0].side, Side::High);

        // widen() carries the live range into a declared schema, in
        // declaration order, and injects nothing that is already there.
        let schema = crate::space::SpaceSchema::new([crate::space::ParamSpec::new(
            "x",
            Distribution::float(0.0, 100.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let widened = widen(&policy, &view, schema).unwrap();
        assert_eq!(
            widened.distribution("x"),
            replay.live("x"),
            "the ask-time space is the replayed live range"
        );
    }

    #[test]
    fn least_violating_prefix_can_drive_growth_before_feasibility() {
        let (policy, mut view) = pressed_view();
        let trials: Vec<FrozenTrial> = view.all().cloned().collect();
        for mut trial in trials {
            trial.constraints = if trial.number.get() < 4 {
                vec![1.0]
            } else {
                vec![2.0]
            };
            view.upsert(trial);
        }

        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);
        assert_eq!(
            replay.live("x"),
            Some(&Distribution::Float {
                low: 0.0,
                high: 200.0,
                log: false,
                step: None
            }),
            "the least-violating constrained front supplies usable boundary evidence"
        );
    }

    /// Growth uses the same trial-number tie break as [`top_set`]. Equal
    /// violations and reversed objectives must still select the first four
    /// pressed configurations.
    #[test]
    fn replay_equal_infeasible_violations_break_ties_by_trial_number() {
        let policy = SpacePolicy::new()
            .insert("x", Open::linear(0.0..=100.0).up())
            .unwrap();
        let mut view = view(vec![Direction::Minimize]);
        for number in 0..16_u64 {
            let value = if number < 4 { 99.5 } else { 50.0 };
            let mut trial = done(
                number,
                f64::from(u32::try_from(15 - number).unwrap()),
                "x",
                ParamValue::F64(value),
            );
            trial.constraints = vec![1.0];
            view.upsert(trial);
        }

        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);
        assert_eq!(
            replay.live("x"),
            Some(&Distribution::Float {
                low: 0.0,
                high: 200.0,
                log: false,
                step: None
            })
        );
    }

    #[test]
    fn purity_and_stability_hold_and_warm_equals_cold_across_a_gap_fill() {
        let (policy, view) = pressed_view();

        // Purity: same view, same replay.
        let mut a = GrowthReplay::new(&policy, view.directions());
        a.advance(&view);
        let mut b = GrowthReplay::new(&policy, view.directions());
        b.advance(&view);
        assert_eq!(a, b, "same view => same state");

        // Stability + warm==cold: feed the same trials incrementally with a
        // GAP (trial 7 withheld past the watermark, then filled) — the warm
        // replay must reset and land exactly where the cold one does, and
        // the earlier decisions must be a prefix-stable record.
        let mut warm = GrowthReplay::new(&policy, view.directions());
        // Rebuild a view missing trial 7, advance, then fill the gap.
        let mut missing = StudyView::new(STUDY, vec![Direction::Minimize], None);
        for trial in view.all() {
            if trial.number.get() != 7 {
                missing.upsert(trial.clone());
            }
        }
        warm.advance(&missing);
        warm.advance(&view); // the full view: trial 7 arrives below the watermark
        let mut cold = GrowthReplay::new(&policy, view.directions());
        cold.advance(&view);
        assert_eq!(warm, cold, "gap-fill resets and re-lands exactly");
    }

    /// The replay watermark is inclusive, so the largest possible trial number
    /// cannot overflow. A late gap still rebuilds the prefix, while a duplicate
    /// terminal update is consumed once because the view is keyed by number.
    #[test]
    fn replay_handles_max_number_gaps_duplicates_and_rebuilds() {
        fn terminal(number: u64, objective: f64, value: f64) -> FrozenTrial {
            let mut trial =
                FrozenTrial::new(TrialId::new(number), TrialNumber::new(number), STUDY, 0);
            trial.state = TrialState::Complete;
            trial.values = Some(vec![objective]);
            trial.params.insert("x", ParamValue::F64(value));
            trial
        }

        let policy = SpacePolicy::new()
            .insert("x", Open::linear(0.0..=100.0).up())
            .unwrap();
        let mut view = view(vec![Direction::Minimize]);
        view.upsert(terminal(u64::MAX, 1.0, 50.0));
        view.upsert(terminal(2, 2.0, 50.0));

        let mut warm = GrowthReplay::new(&policy, view.directions());
        warm.advance(&view);
        assert_eq!(warm.watermark, Some(u64::MAX));
        assert_eq!(warm.completed, 2);

        // Trial 1 arrives below the inclusive watermark after 2 and MAX were
        // already consumed: this is a genuine sparse-prefix rebuild.
        view.upsert(terminal(1, 3.0, 50.0));
        warm.advance(&view);
        assert_eq!(warm.watermark, Some(u64::MAX));
        assert_eq!(warm.completed, 3);

        // Replacing an already-consumed terminal record must not count it twice.
        view.upsert(terminal(2, 2.0, 50.0));
        warm.advance(&view);
        assert_eq!(warm.completed, 3);

        let mut cold = GrowthReplay::new(&policy, view.directions());
        cold.advance(&view);
        assert_eq!(warm, cold, "a rebuilt warm replay equals a cold replay");
    }

    #[test]
    fn the_no_growth_case_returns_the_input_schema_untouched() {
        // Interior optimum: nothing fires, and widen answers with the very
        // same schema value.
        let policy = SpacePolicy::new()
            .insert("x", Open::linear(0.0..=100.0).up())
            .unwrap();
        let mut view = view(vec![Direction::Minimize]);
        for number in 0..20 {
            #[allow(clippy::cast_precision_loss, reason = "tiny test numbers")]
            view.upsert(done(number, number as f64, "x", ParamValue::F64(50.0)));
        }
        let schema = crate::space::SpaceSchema::new([crate::space::ParamSpec::new(
            "x",
            Distribution::float(0.0, 100.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let widened = widen(&policy, &view, schema.clone()).unwrap();
        assert_eq!(widened, schema, "no decision, no rebuild");
    }

    #[test]
    fn a_define_by_run_policy_is_injected_into_an_empty_space() {
        let (policy, view) = pressed_view();
        let widened = widen(&policy, &view, crate::space::SpaceSchema::empty()).unwrap();
        assert_eq!(
            widened.distribution("x"),
            Some(&Distribution::Float {
                low: 0.0,
                high: 200.0,
                log: false,
                step: None
            }),
            "the policy is a partial declared space, injected live"
        );
    }

    #[test]
    fn an_all_failed_band_rolls_back_and_freezes() {
        let (policy, view) = pressed_view();
        let mut grown = view.clone();
        // Three distinct configurations in the added band (100, 200], every
        // one failed; enough completions after them to pass the cooldown.
        for (offset, value) in [(16, 150.0), (17, 160.0), (18, 170.0)] {
            grown.upsert(failed(offset, "x", ParamValue::F64(value)));
        }
        for number in 19..29 {
            #[allow(clippy::cast_precision_loss, reason = "tiny test numbers")]
            grown.upsert(done(
                number,
                40.0 + number as f64,
                "x",
                ParamValue::F64(60.0),
            ));
        }
        let mut replay = GrowthReplay::new(&policy, grown.directions());
        replay.advance(&grown);
        assert_eq!(
            replay.braked("x", Side::High),
            Some(GrowthReason::VetoRolledBack),
            "three all-failed configurations give the range back"
        );
        assert_eq!(
            replay.live("x"),
            Some(&Distribution::Float {
                low: 0.0,
                high: 100.0,
                log: false,
                step: None
            }),
            "the bound returned to the band's inner edge"
        );
    }

    #[test]
    fn stepped_growth_keeps_every_recorded_grid_point_supported() {
        // Grid closure: int_step(0, 10, 3) supports {0, 3, 6, 9};
        // growth by whole steps keeps each supported after the move.
        let seed = Distribution::int_step(0, 10, 3).unwrap();
        let policy = SpacePolicy::new()
            .insert("k", Open::new(seed.clone()))
            .unwrap();
        let mut view = view(vec![Direction::Minimize]);
        for number in 0..16 {
            let value = if number < 4 { 9 } else { 3 };
            #[allow(clippy::cast_precision_loss, reason = "tiny test numbers")]
            view.upsert(done(number, number as f64, "k", ParamValue::I64(value)));
        }
        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);
        let live = replay.live("k").expect("k is open").clone();
        assert_ne!(live, seed, "the pressed grid grew");
        for point in [0_i64, 3, 6, 9] {
            assert!(
                live.contains(&ParamValue::I64(point)),
                "{point} fell out of support after growth: {live:?}"
            );
        }
    }

    #[test]
    fn a_limit_is_attainable_and_freezes_at_the_ceiling() {
        let policy = SpacePolicy::new()
            .insert("x", Open::linear(0.0..=100.0).up().limit(..=150.0))
            .unwrap();
        let (_, view) = pressed_view();
        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);
        assert_eq!(
            replay.live("x").and_then(|live| match live {
                Distribution::Float { high, .. } => Some(*high),
                _ => None,
            }),
            Some(150.0),
            "the overshooting proposal lands exactly on the limit"
        );
        assert_eq!(
            replay.braked("x", Side::High),
            Some(GrowthReason::LimitReached)
        );
    }
}

// ===================================================================== replay
//
// The active half: the growth rule replayed over a study's finished
// trials in number order, from the seed, deriving the live bounds — never
// storing them. `widen` is the only consumer the ask path has; `atune
// doctor`'s `GrowthStopped` reads the same replay after the fact.

/// One growth decision the replay took, in the order it took them — the
/// record the study loop turns into a `StudyEvent` and an `atune run`
/// line, and the doctor turns into a finding. Carries the parameter *name*
/// (this is an in-process record, not the `Copy` event; the event's name-sorted
/// index is derived by the emitter).
#[derive(Debug, Clone, PartialEq)]
pub struct GrowthDecision {
    /// How many trials had completed when the decision was taken.
    pub completed: u64,
    /// The parameter it concerns.
    pub name: String,
    /// The side it concerns.
    pub side: Side,
    /// What was decided (any of the seven `GrowthReason`s).
    pub reason: GrowthReason,
    /// The live distribution *after* the decision — what a terminal line
    /// renders. Bounds stay out of the `StudyEvent`; a decision
    /// record is exactly where they do belong.
    pub live: Distribution,
}

/// One side's replay state.
#[derive(Debug, Clone, PartialEq, Default)]
struct SideState {
    /// Expansions taken (the expansion cap counts per side).
    expansions: u32,
    /// The brake that froze this side, if any. A frozen side never moves
    /// again — including by rollback, which freezes as it moves.
    frozen: Option<GrowthReason>,
    /// Completed-trial count when this side last moved; cooldown baseline.
    /// `None` means never moved, which counts from trial 0 so a first
    /// expansion can never be cooldown-blocked.
    last_moved_at: Option<u64>,
    /// The band the most recent expansion added — `(inner, outer]` in raw
    /// coordinates, `inner` being the pre-expansion bound. `None` before
    /// the first expansion (the first step is unprotected).
    band: Option<(f64, f64)>,
    /// Veto bookkeeping for [`band`](SideState::band): per configuration,
    /// whether **every** terminal trial of it failed (the veto counts configurations, not trials).
    configs: BTreeMap<ConfigKey, bool>,
}

/// A whole-`params` dedup key with a total order: name-sorted pairs,
/// compared field-wise with [`ParamValue::total_cmp`] — `Assignment` is
/// deliberately not `Ord`, and this wrapper is the sanctioned spelling.
#[derive(Debug, Clone, PartialEq)]
struct ConfigKey(Vec<(String, ParamValue)>);

impl Eq for ConfigKey {}

impl Ord for ConfigKey {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        let mut a = self.0.iter();
        let mut b = other.0.iter();
        loop {
            match (a.next(), b.next()) {
                (None, None) => return core::cmp::Ordering::Equal,
                (None, Some(_)) => return core::cmp::Ordering::Less,
                (Some(_), None) => return core::cmp::Ordering::Greater,
                (Some((an, av)), Some((bn, bv))) => {
                    let by_name = an.cmp(bn);
                    if by_name != core::cmp::Ordering::Equal {
                        return by_name;
                    }
                    let by_value = av.total_cmp(bv);
                    if by_value != core::cmp::Ordering::Equal {
                        return by_value;
                    }
                }
            }
        }
    }
}

impl PartialOrd for ConfigKey {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl ConfigKey {
    fn of(trial: &FrozenTrial) -> Self {
        let mut pairs: Vec<(String, ParamValue)> = trial
            .params
            .iter()
            .map(|(name, value)| (name.to_owned(), *value))
            .collect();
        pairs.sort_by(|(an, _), (bn, _)| an.cmp(bn));
        Self(pairs)
    }
}

/// One parameter's replay state: the live distribution derived from its
/// seed, plus both sides' counters and bands.
#[derive(Debug, Clone, PartialEq)]
struct ParamState {
    open: Open,
    live: Distribution,
    low: SideState,
    high: SideState,
}

impl ParamState {
    fn side(&self, side: Side) -> &SideState {
        match side {
            Side::Low => &self.low,
            Side::High => &self.high,
        }
    }

    fn side_mut(&mut self, side: Side) -> &mut SideState {
        match side {
            Side::Low => &mut self.low,
            Side::High => &mut self.high,
        }
    }
}

/// One candidate trial's contribution to the top set: its objective value
/// and each open parameter's recorded value, kept so band membership needs
/// no second pass over the view.
#[derive(Debug, Clone, PartialEq)]
struct Candidate {
    number: u64,
    value: f64,
    constraints: Vec<f64>,
    open_values: BTreeMap<String, ParamValue>,
}

/// The growth rule replayed from the seed — derived by replay, never stored,
/// and advanced incrementally per two cache rules (evaluate every
/// decision point in an interval; roll back and re-advance when a gap fills
/// below the watermark). Pure over the finished prefix it has consumed:
/// advancing twice over the same view is a no-op, and a cold replay of the
/// same trials produces the identical state (`warm == cold`,
/// unconditionally).
#[derive(Debug, Clone, PartialEq)]
pub struct GrowthReplay {
    /// Single-objective direction; a multi-objective study never carries a
    /// policy, so the replay refuses to guess and stays inert.
    direction: Option<Direction>,
    params: BTreeMap<String, ParamState>,
    /// Candidate values in consumed-trial order. Each decision derives the
    /// canonical constraint front, then sorts that front through
    /// [`quality_cmp`].
    candidates: Vec<Candidate>,
    /// Distinct parameter names seen in finished trials so far — the
    /// prefix-local `dim_k`.
    seen_names: BTreeSet<String>,
    /// Completed (Complete-state) trials consumed so far.
    completed: u64,
    /// The highest finished trial number consumed — the inclusive
    /// watermark. `None` before the first; keeping the maximum itself avoids
    /// an otherwise unavoidable overflow for trial `u64::MAX`.
    watermark: Option<u64>,
    /// Exactly which finished numbers were consumed — what makes a gap
    /// *detectable*: a finished number below the watermark that is absent
    /// here arrived late and triggers a replay reset.
    consumed: BTreeSet<u64>,
    /// Every decision taken, in order; consumers drain from an offset.
    decisions: Vec<GrowthDecision>,
}

impl GrowthReplay {
    /// A replay at the seed: nothing consumed, nothing grown.
    #[must_use]
    pub fn new(policy: &SpacePolicy, directions: &[Direction]) -> Self {
        let direction = match directions {
            [one] => Some(*one),
            _ => None,
        };
        let params = policy
            .iter()
            .map(|(name, open)| {
                (
                    name.to_owned(),
                    ParamState {
                        open: open.clone(),
                        live: open.seed().clone(),
                        low: SideState::default(),
                        high: SideState::default(),
                    },
                )
            })
            .collect();
        Self {
            direction,
            params,
            candidates: Vec::new(),
            seen_names: BTreeSet::new(),
            completed: 0,
            watermark: None,
            consumed: BTreeSet::new(),
            decisions: Vec::new(),
        }
    }

    /// The live distribution for `name`, if the policy declares it.
    #[must_use]
    pub fn live(&self, name: &str) -> Option<&Distribution> {
        self.params.get(name).map(|param| &param.live)
    }

    /// The brake that froze `side` of `name`, if any — `atune doctor`'s
    /// `GrowthStopped` source, and `BoundaryPressure`'s suppression test.
    #[must_use]
    pub fn braked(&self, name: &str, side: Side) -> Option<GrowthReason> {
        self.params.get(name)?.side(side).frozen
    }

    /// Every decision taken so far, oldest first.
    #[must_use]
    pub fn decisions(&self) -> &[GrowthDecision] {
        &self.decisions
    }

    /// `true` when this replay was built over exactly `policy`'s parameter
    /// set — the staleness test for a cached replay whose policy has since
    /// gained a define-by-run registration.
    #[must_use]
    pub fn covers(&self, policy: &SpacePolicy) -> bool {
        self.params.len() == policy.iter().count()
            && policy
                .iter()
                .all(|(name, _)| self.params.contains_key(name))
    }

    /// `true` if any bound currently differs from its seed.
    #[must_use]
    pub fn grew(&self) -> bool {
        self.params
            .values()
            .any(|param| param.live != *param.open.seed())
    }

    /// Advances over every finished trial the view holds that this replay
    /// has not consumed, evaluating the rule at each decision point in
    /// order, reusing prior decisions. A finished trial arriving **below** the
    /// watermark — a filled gap, a resumed `Paused` trial — resets the
    /// replay to the seed and re-consumes everything: rare
    /// by construction, and what makes `warm == cold` unconditional.
    pub fn advance(&mut self, view: &StudyView) {
        if self.direction.is_none() || self.params.is_empty() {
            return;
        }
        let mut finished: Vec<&FrozenTrial> = view
            .all()
            .filter(|trial| trial.state.is_finished())
            .collect();
        finished.sort_by_key(|trial| trial.number);

        if let Some(watermark) = self.watermark {
            let gap_filled = finished.iter().any(|trial| {
                trial.number.get() <= watermark && !self.consumed.contains(&trial.number.get())
            });
            if gap_filled {
                let fresh = Self::new_from(self);
                *self = fresh;
            }
        }

        for trial in finished {
            let number = trial.number.get();
            if self.consumed.contains(&number) {
                continue;
            }
            self.consume(trial, view);
        }
    }

    /// A same-policy, same-direction replay at the seed (the gap-fill
    /// reset).
    fn new_from(other: &Self) -> Self {
        let mut fresh = Self {
            direction: other.direction,
            params: other
                .params
                .iter()
                .map(|(name, param)| {
                    (
                        name.clone(),
                        ParamState {
                            open: param.open.clone(),
                            live: param.open.seed().clone(),
                            low: SideState::default(),
                            high: SideState::default(),
                        },
                    )
                })
                .collect(),
            candidates: Vec::new(),
            seen_names: BTreeSet::new(),
            completed: 0,
            watermark: None,
            consumed: BTreeSet::new(),
            decisions: Vec::new(),
        };
        fresh.decisions.reserve(other.decisions.len());
        fresh
    }

    /// Folds one finished trial in and evaluates the decision point.
    fn consume(&mut self, trial: &FrozenTrial, view: &StudyView) {
        let number = trial.number.get();
        self.watermark = Some(
            self.watermark
                .map_or(number, |watermark| watermark.max(number)),
        );
        self.consumed.insert(number);
        for name in trial.params.iter().map(|(name, _)| name) {
            self.seen_names.insert(name.to_owned());
        }

        // Veto bookkeeping: every terminal trial with a value inside an
        // active band contributes to that band's configuration ledger.
        let key = ConfigKey::of(trial);
        let failed = matches!(trial.state, TrialState::Failed);
        for (name, param) in &mut self.params {
            if let Some(value) = trial.params.get(name) {
                for side in [Side::Low, Side::High] {
                    let state = param.side_mut(side);
                    if let Some(band) = state.band
                        && value_in_raw_band(*value, band, side)
                    {
                        state
                            .configs
                            .entry(key.clone())
                            .and_modify(|all_failed| *all_failed &= failed)
                            .or_insert(failed);
                    }
                }
            }
        }

        // Candidates and the completed count: Complete trials only (a
        // pruned value is a partial-curve proxy and does not vote).
        if matches!(trial.state, TrialState::Complete) {
            self.completed += 1;
            let Some(direction) = self.direction else {
                return;
            };
            let comparable = trial
                .objective_value()
                .is_some_and(|values| is_comparable(values, core::slice::from_ref(&direction)));
            if comparable {
                let value = trial
                    .single_objective_value()
                    .unwrap_or_else(|| direction.worst_value());
                let open_values = self
                    .params
                    .keys()
                    .filter_map(|name| trial.params.get(name).map(|value| (name.clone(), *value)))
                    .collect();
                self.candidates.push(Candidate {
                    number,
                    value,
                    constraints: trial.constraints.clone(),
                    open_values,
                });
            }
            self.evaluate(view);
        }
    }

    /// One decision point (the firing rule), after a completed trial.
    fn evaluate(&mut self, view: &StudyView) {
        let Some(direction) = self.direction else {
            return;
        };
        let dim_k = u64::try_from(self.seen_names.len().max(self.params.len())).unwrap_or(u64::MAX);
        if self.completed < 16.max(4 * dim_k) {
            return; // warmup
        }

        // The top set: best quartile of candidates, floor 4, cap 64.
        let constraints: Vec<&[f64]> = self
            .candidates
            .iter()
            .map(|candidate| candidate.constraints.as_slice())
            .collect();
        let mut order = constraint_front_indices(&constraints);
        order.sort_by(|&a, &b| {
            quality_cmp(
                Point::new(
                    core::slice::from_ref(&self.candidates[a].value),
                    &self.candidates[a].constraints,
                ),
                self.candidates[a].number,
                Point::new(
                    core::slice::from_ref(&self.candidates[b].value),
                    &self.candidates[b].constraints,
                ),
                self.candidates[b].number,
                core::slice::from_ref(&direction),
            )
        });
        order.truncate(top_set_size(order.len()));
        if order.is_empty() {
            return;
        }
        let best = order[0];

        let names: Vec<String> = self.params.keys().cloned().collect();
        for name in names {
            for side in [Side::Low, Side::High] {
                self.evaluate_side(&name, side, &order, best, view);
            }
        }
    }

    /// The per-side guards, then the brakes, then the move.
    fn evaluate_side(
        &mut self,
        name: &str,
        side: Side,
        top: &[usize],
        best: usize,
        view: &StudyView,
    ) {
        let Some(param) = self.params.get(name) else {
            return;
        };
        let permitted = matches!(
            (param.open.sides(), side),
            (Sides::Both, _) | (Sides::Up, Side::High) | (Sides::Down, Side::Low)
        );
        if !permitted || param.side(side).frozen.is_some() {
            return;
        }
        // Cooldown: 8 completed since this side last moved; a side that
        // never moved counts from trial 0.
        if let Some(moved_at) = param.side(side).last_moved_at
            && self.completed.saturating_sub(moved_at) < 8
        {
            return;
        }

        // The failure veto is consulted first: it can freeze or roll
        // back without any crowding.
        if self.apply_veto(name, side, view) {
            return;
        }

        let Some(param) = self.params.get(name) else {
            return;
        };
        // Pressure over the top set, counting only members that recorded
        // the parameter, against the whole top-set size (out-of-range values clamp).
        let values: Vec<ParamValue> = top
            .iter()
            .filter_map(|&index| self.candidates[index].open_values.get(name).copied())
            .collect();
        if values.is_empty() {
            return;
        }
        let Ok(crowding) = pressure(&param.live, side, &values, top.len()) else {
            return;
        };
        if crowding < 0.5 {
            return;
        }
        // Single-objective: the best trial itself sits in the band (the
        // at-most-one-side resolution).
        let best_in_band = self.candidates[best]
            .open_values
            .get(name)
            .is_some_and(|value| {
                // A one-member top set is either fully in the band or not —
                // the same trick `atune`'s doctor uses, so the membership
                // rule has exactly one implementation.
                pressure(&param.live, side, core::slice::from_ref(value), 1)
                    .is_ok_and(|fraction| fraction >= 1.0)
            });
        if !best_in_band {
            return;
        }

        self.fire(name, side);
    }

    /// The two-tier failure veto over the side's active band. Returns
    /// `true` if it decided anything (the side is then frozen either way).
    fn apply_veto(&mut self, name: &str, side: Side, view: &StudyView) -> bool {
        let Some(param) = self.params.get(name) else {
            return false;
        };
        let state = param.side(side);
        let Some(band_range) = state.band else {
            return false; // The first expansion is unprotected.
        };
        let total = state.configs.len();
        if total < 3 {
            return false;
        }
        let failed = state
            .configs
            .values()
            .filter(|&&all_failed| all_failed)
            .count();
        if failed * 2 <= total {
            return false; // no majority failed.
        }
        let all_failed = failed == total;
        // The rollback guard: a running (or paused) trial with a value in the
        // band blocks the rollback tier, never the freeze tier.
        let running_in_band = view.running().any(|trial| {
            trial
                .params
                .get(name)
                .is_some_and(|value| value_in_raw_band(*value, band_range, side))
        });

        let completed = self.completed;
        let Some(param) = self.params.get_mut(name) else {
            return false;
        };
        if all_failed && !running_in_band {
            // Roll back: the bound returns to the band's inner edge.
            let rolled = shrink_to(&param.live, side, band_range.0);
            if let Ok(live) = rolled {
                param.live = live;
                let state = param.side_mut(side);
                state.frozen = Some(GrowthReason::VetoRolledBack);
                state.band = None;
                state.configs.clear();
                let live = param.live.clone();
                self.decisions.push(GrowthDecision {
                    completed,
                    name: name.to_owned(),
                    side,
                    reason: GrowthReason::VetoRolledBack,
                    live,
                });
                return true;
            }
            return false;
        }
        // Majority (or all-failed with a live trial in the band): freeze
        // only.
        let state = param.side_mut(side);
        state.frozen = Some(GrowthReason::VetoFrozen);
        let live = param.live.clone();
        self.decisions.push(GrowthDecision {
            completed,
            name: name.to_owned(),
            side,
            reason: GrowthReason::VetoFrozen,
            live,
        });
        true
    }

    /// The move itself: propose (the growth formulas), brake (brakes 1–4), or grow.
    fn fire(&mut self, name: &str, side: Side) {
        let completed = self.completed;
        let Some(param) = self.params.get_mut(name) else {
            return;
        };
        if param.side(side).expansions >= param.open.max_expansions_value() {
            Self::freeze(
                &mut self.decisions,
                param,
                name,
                side,
                completed,
                GrowthReason::CapReached,
            );
            return;
        }
        match propose(&param.live, side, param.open.factor_value()) {
            Proposal::Grow(live, inner_edge) => {
                // Brake 1: a proposal past the limit lands exactly ON the
                // limit (a limit is attainable) and freezes.
                let limit = match side {
                    Side::Low => param.open.limit_low(),
                    Side::High => param.open.limit_high(),
                };
                let (live, capped) = match clamp_to_limit(&live, side, limit) {
                    Some(clamped) => (clamped, true),
                    None => (live, false),
                };
                let outer_edge = raw_bound(&live, side);
                param.live = live.clone();
                let state = param.side_mut(side);
                state.expansions += 1;
                state.last_moved_at = Some(completed);
                state.band = Some((inner_edge, outer_edge));
                state.configs.clear();
                if capped {
                    state.frozen = Some(GrowthReason::LimitReached);
                }
                self.decisions.push(GrowthDecision {
                    completed,
                    name: name.to_owned(),
                    side,
                    reason: if capped {
                        GrowthReason::LimitReached
                    } else {
                        GrowthReason::Crowding
                    },
                    live,
                });
            }
            Proposal::AtSignBarrier(live) => {
                let outer_edge = raw_bound(&live, side);
                let inner_edge = raw_bound(&param.live, side);
                param.live = live.clone();
                let state = param.side_mut(side);
                state.expansions += 1;
                state.last_moved_at = Some(completed);
                state.band = Some((inner_edge, outer_edge));
                state.configs.clear();
                state.frozen = Some(GrowthReason::SignBarrier);
                self.decisions.push(GrowthDecision {
                    completed,
                    name: name.to_owned(),
                    side,
                    reason: GrowthReason::SignBarrier,
                    live,
                });
            }
            Proposal::Brake(reason) => {
                Self::freeze(&mut self.decisions, param, name, side, completed, reason);
            }
        }
    }

    fn freeze(
        decisions: &mut Vec<GrowthDecision>,
        param: &mut ParamState,
        name: &str,
        side: Side,
        completed: u64,
        reason: GrowthReason,
    ) {
        param.side_mut(side).frozen = Some(reason);
        let live = param.live.clone();
        decisions.push(GrowthDecision {
            completed,
            name: name.to_owned(),
            side,
            reason,
            live,
        });
    }
}

// --------------------------------------------------------- proposal arithmetic

/// The outcome of computing one side's next bound.
#[derive(Debug, Clone, PartialEq)]
enum Proposal {
    /// Grow to this distribution; the second field is the pre-move bound in
    /// raw coordinates (the new band's inner edge).
    Grow(Distribution, f64),
    /// The sign barrier: a linear side reached zero without crossing it — the move
    /// lands exactly at zero and the side freezes.
    AtSignBarrier(Distribution),
    /// Brakes 3–4: the proposal left its own type.
    Brake(GrowthReason),
}

/// The growth formulas with their four `NotRepresentable` clauses as a
/// **pre-check**: no constructor is ever handed a bound to reject, because
/// `validate`, `StateBlob` and the remote wire all trust the invariant that
/// a built distribution's bounds are finite.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per support shape, each carrying its `NotRepresentable` clauses inline"
)]
fn propose(live: &Distribution, side: Side, factor: f64) -> Proposal {
    match *live {
        Distribution::Float {
            low,
            high,
            log: false,
            step,
        } => {
            let span = high - low;
            // Clause 1: a non-finite span (`float(-1e308, 1e308)` is legal).
            if !span.is_finite() || span <= 0.0 {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            let mut delta = span * (factor - 1.0);
            if let Some(grid) = step {
                // A whole number of steps, rounded away, at least one.
                delta = (delta / grid).ceil().max(1.0) * grid;
            }
            // Clause 2: the proposed bound must stay finite.
            let proposed = match side {
                Side::Low => low - delta,
                Side::High => high + delta,
            };
            if !delta.is_finite() || !proposed.is_finite() {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            // Sign barrier: a seed on one side of zero clamps at zero. Stepped
            // supports keep their grid, so the clamp snaps to the last
            // whole step above zero instead of exactly zero.
            let crosses_zero = match side {
                Side::Low => low > 0.0 && proposed < 0.0,
                Side::High => high < 0.0 && proposed > 0.0,
            };
            if crosses_zero {
                let clamped = match (side, step) {
                    (Side::Low, None) => Distribution::Float {
                        low: 0.0,
                        high,
                        log: false,
                        step,
                    },
                    (Side::High, None) => Distribution::Float {
                        low,
                        high: 0.0,
                        log: false,
                        step,
                    },
                    (Side::Low, Some(grid)) => {
                        // The nearest grid point at or above zero, measured
                        // from the (unmoving) high anchor-to-be: keep the
                        // grid by stepping down from `low` a whole number
                        // of times without crossing zero.
                        let steps = (low / grid).floor();
                        let new_low = low - steps * grid;
                        Distribution::Float {
                            low: new_low,
                            high,
                            log: false,
                            step,
                        }
                    }
                    (Side::High, Some(grid)) => {
                        let steps = (-high / grid).floor();
                        let new_high = high + steps * grid;
                        Distribution::Float {
                            low,
                            high: new_high,
                            log: false,
                            step,
                        }
                    }
                };
                return Proposal::AtSignBarrier(clamped);
            }
            let grown = match side {
                Side::Low => Distribution::Float {
                    low: proposed,
                    high,
                    log: false,
                    step,
                },
                Side::High => Distribution::Float {
                    low,
                    high: proposed,
                    log: false,
                    step,
                },
            };
            let inner = match side {
                Side::Low => low,
                Side::High => high,
            };
            Proposal::Grow(grown, inner)
        }
        Distribution::Float {
            low,
            high,
            log: true,
            ..
        } => {
            let ratio = high / low;
            if !ratio.is_finite() || ratio <= 1.0 {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            let multiplier = ratio_power(ratio, factor - 1.0);
            let proposed = match side {
                Side::Low => low / multiplier,
                Side::High => high * multiplier,
            };
            // Clause 2 (finite) and clause 4 (a log `low` must stay
            // strictly positive and normal — division underflows to +0.0
            // within the permitted cap).
            if !proposed.is_finite() {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            if matches!(side, Side::Low) && !(proposed > 0.0 && proposed.is_normal()) {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            let (new_low, new_high, inner) = match side {
                Side::Low => (proposed, high, low),
                Side::High => (low, proposed, high),
            };
            Proposal::Grow(
                Distribution::Float {
                    low: new_low,
                    high: new_high,
                    log: true,
                    step: None,
                },
                inner,
            )
        }
        Distribution::Int {
            low,
            high,
            log: false,
            step,
        } => {
            // Span, delta and bound in `i128`, narrowed checked —
            // `contains` and `normalized` already widen the same way.
            let span = i128::from(high) - i128::from(low);
            let grid = i128::from(step.max(1));
            let delta = if factor.fract() == 0.0 && (2.0..=8.0).contains(&factor) {
                // Exact integer arithmetic for the integral factors, which
                // keeps them platform-exact.
                #[allow(clippy::cast_possible_truncation, reason = "guarded integral in 2..=8")]
                let factor = factor as i128;
                span.saturating_mul(factor - 1)
            } else {
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "a span outside f64's window makes the checked narrowing below brake"
                )]
                let raw = (span as f64) * (factor - 1.0);
                if !raw.is_finite() {
                    return Proposal::Brake(GrowthReason::NotRepresentable);
                }
                let Some(delta) = exact_window_i128(raw.ceil()) else {
                    return Proposal::Brake(GrowthReason::NotRepresentable);
                };
                delta
            };
            // Whole steps, rounded away, at least one.
            let steps = (delta + grid - 1).div_euclid(grid).max(1);
            let Some(delta) = steps.checked_mul(grid) else {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            };
            let proposed = match side {
                Side::Low => i128::from(low).checked_sub(delta),
                Side::High => i128::from(high).checked_add(delta),
            };
            // Clause 3: outside `i64` is the brake, not a panic or a wrap.
            let Some(proposed) = proposed.and_then(|wide| i64::try_from(wide).ok()) else {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            };
            let (new_low, new_high, inner) = match side {
                Side::Low => (proposed, high, int_edge(low)),
                Side::High => (low, proposed, int_edge(high)),
            };
            Proposal::Grow(
                Distribution::Int {
                    low: new_low,
                    high: new_high,
                    log: false,
                    step,
                },
                inner,
            )
        }
        Distribution::Int {
            low,
            high,
            log: true,
            ..
        } => {
            // A log int narrows from `f64` by a checked conversion
            // (the last `NotRepresentable` clause; `suggest_cat` spells the idiom).
            let (Some(low_f), Some(high_f)) = (exact_window_f64(low), exact_window_f64(high))
            else {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            };
            let ratio = high_f / low_f;
            if !ratio.is_finite() || ratio <= 1.0 {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            let multiplier = ratio_power(ratio, factor - 1.0);
            let proposed = match side {
                Side::Low => (low_f / multiplier).floor(),
                Side::High => (high_f * multiplier).ceil(),
            };
            if matches!(side, Side::Low) && proposed < 1.0 {
                // A log int's low cannot leave the positive integers.
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
            let Some(mut proposed) = exact_window_int(proposed) else {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            };
            // At least one whole step away from the range.
            proposed = match side {
                Side::Low => proposed.min(low.saturating_sub(1)),
                Side::High => proposed.max(high.saturating_add(1)),
            };
            let (new_low, new_high, inner) = match side {
                Side::Low => (proposed, high, int_edge(low)),
                Side::High => (low, proposed, int_edge(high)),
            };
            Proposal::Grow(
                Distribution::Int {
                    low: new_low,
                    high: new_high,
                    log: true,
                    step: 1,
                },
                inner,
            )
        }
        // Unreachable by policy validation (categoricals cannot grow);
        // braked defensively rather than panicking.
        Distribution::Cat { .. } | Distribution::Bool => {
            Proposal::Brake(GrowthReason::NotRepresentable)
        }
    }
}

/// `ratio^exponent`, as repeated multiplication for the integral exponents
/// `1..=7` (`powf` carries no correctly-rounded guarantee, so the
/// default `factor = 2.0` — exponent 1 — never crosses libm at all).
fn ratio_power(ratio: f64, exponent: f64) -> f64 {
    if exponent.fract() == 0.0 && (1.0..=7.0).contains(&exponent) {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "guarded integral in 1..=7"
        )]
        let times = exponent as u32;
        let mut result = 1.0;
        for _ in 0..times {
            result *= ratio;
        }
        result
    } else {
        ratio.powf(exponent)
    }
}

/// `2^53`, the edge of `f64`'s exact-integer window.
const EXACT_I64_WINDOW: i64 = 1 << 53;

/// `i64 -> f64`, only when exactly representable.
#[allow(clippy::cast_precision_loss, reason = "guarded: |v| <= 2^53")]
fn exact_window_f64(value: i64) -> Option<f64> {
    (value.abs() <= EXACT_I64_WINDOW).then_some(value as f64)
}

/// A finite integral `f64` inside the exact window, as `i64`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "guarded: finite, integral, in window"
)]
fn exact_window_int(value: f64) -> Option<i64> {
    #[allow(clippy::cast_precision_loss, reason = "2^53 is exactly representable")]
    let window = EXACT_I64_WINDOW as f64;
    (value.is_finite() && value.fract() == 0.0 && value.abs() <= window).then_some(value as i64)
}

/// A finite integral `f64` inside the exact window, as `i128`.
fn exact_window_i128(value: f64) -> Option<i128> {
    exact_window_int(value).map(i128::from)
}

/// An `i64` bound as the `f64` the band bookkeeping runs in. Values outside
/// the exact window saturate toward the window edge — band membership near
/// such bounds is already approximate in the trials' own `f64` projections,
/// and the veto only ever *narrows* on top of it.
#[allow(
    clippy::cast_precision_loss,
    reason = "documented saturation at the window edge"
)]
fn int_edge(value: i64) -> f64 {
    value.clamp(-EXACT_I64_WINDOW, EXACT_I64_WINDOW) as f64
}

/// A bound of `dist` on `side`, in raw coordinates.
fn raw_bound(dist: &Distribution, side: Side) -> f64 {
    match (dist, side) {
        (Distribution::Float { low, .. }, Side::Low) => *low,
        (Distribution::Float { high, .. }, Side::High) => *high,
        (Distribution::Int { low, .. }, Side::Low) => int_edge(*low),
        (Distribution::Int { high, .. }, Side::High) => int_edge(*high),
        (Distribution::Cat { .. } | Distribution::Bool, _) => f64::NAN,
    }
}

/// Whether `value` lies in the half-open band `(inner, outer]` (measured
/// away from the range) on `side`.
fn value_in_raw_band(value: ParamValue, band: (f64, f64), side: Side) -> bool {
    let Some(value) = value.as_f64().or_else(|| value.as_i64().map(int_edge)) else {
        return false;
    };
    let (inner, outer) = band;
    match side {
        Side::High => value > inner && value <= outer,
        Side::Low => value >= outer && value < inner,
    }
}

/// Rolls `side` of `live` back to `inner` (the pre-expansion bound, as
/// [`raw_bound`] recorded it).
fn shrink_to(live: &Distribution, side: Side, inner: f64) -> Result<Distribution> {
    let rolled = match (live, side) {
        (
            Distribution::Float {
                high, log, step, ..
            },
            Side::Low,
        ) => Distribution::Float {
            low: inner,
            high: *high,
            log: *log,
            step: *step,
        },
        (Distribution::Float { low, log, step, .. }, Side::High) => Distribution::Float {
            low: *low,
            high: inner,
            log: *log,
            step: *step,
        },
        (
            Distribution::Int {
                high, log, step, ..
            },
            Side::Low,
        ) => Distribution::Int {
            low: exact_window_int(inner).ok_or_else(|| {
                Error::InvalidSpace("a rollback bound left the exact integer window".into())
            })?,
            high: *high,
            log: *log,
            step: *step,
        },
        (Distribution::Int { low, log, step, .. }, Side::High) => Distribution::Int {
            low: *low,
            high: exact_window_int(inner).ok_or_else(|| {
                Error::InvalidSpace("a rollback bound left the exact integer window".into())
            })?,
            log: *log,
            step: *step,
        },
        (Distribution::Cat { .. } | Distribution::Bool, _) => {
            return Err(Error::Unsupported(
                "a categorical or boolean support has no bound to roll back".into(),
            ));
        }
    };
    rolled.validate()?;
    Ok(rolled)
}

/// Clamps a grown distribution's moved bound to `limit`, if it overshot.
/// Returns `Some(clamped)` exactly when clamping happened.
fn clamp_to_limit(grown: &Distribution, side: Side, limit: Option<f64>) -> Option<Distribution> {
    let limit = limit?;
    match (grown, side) {
        (
            Distribution::Float {
                low,
                high,
                log,
                step,
            },
            Side::Low,
        ) if *low < limit => Some(Distribution::Float {
            low: limit,
            high: *high,
            log: *log,
            step: *step,
        }),
        (
            Distribution::Float {
                low,
                high,
                log,
                step,
            },
            Side::High,
        ) if *high > limit => Some(Distribution::Float {
            low: *low,
            high: limit,
            log: *log,
            step: *step,
        }),
        (
            Distribution::Int {
                low,
                high,
                log,
                step,
            },
            Side::Low,
        ) => {
            let floor = exact_window_int(limit.ceil())?;
            (*low < floor).then_some(Distribution::Int {
                low: floor,
                high: *high,
                log: *log,
                step: *step,
            })
        }
        (
            Distribution::Int {
                low,
                high,
                log,
                step,
            },
            Side::High,
        ) => {
            let ceiling = exact_window_int(limit.floor())?;
            (*high > ceiling).then_some(Distribution::Int {
                low: *low,
                high: ceiling,
                log: *log,
                step: *step,
            })
        }
        _ => None,
    }
}

// ====================================================================== widen

/// The ask-path interposition: the ask-time space with every policy-open
/// parameter's live (replayed) range in place of its seed — plus the
/// injection, which adds a policy-declared parameter the inferred space does
/// not carry (the define-by-run bootstrap: the policy is a partial declared
/// space).
///
/// Pure over its inputs, and **returns `space` untouched when there is
/// nothing to change** — the steady state costs exactly what it costs today.
/// Rebuilds by iterating `specs` in declaration order,
/// never the name index (`determinism.md`'s ordering promise; the
/// prefix-local `dim_k` needs it), with injected parameters appended after every declared
/// one, in policy (name) order.
///
/// # Errors
///
/// [`Error::InvalidSpace`] only for the structurally-impossible rebuild
/// failures (a duplicate or empty name from a schema that already refused
/// both) — typed, because library paths return `Result`, rather than
/// unwrapped.
pub fn widen(policy: &SpacePolicy, view: &StudyView, space: SpaceSchema) -> Result<SpaceSchema> {
    if policy.is_empty() {
        return Ok(space);
    }
    let mut replay = GrowthReplay::new(policy, view.directions());
    replay.advance(view);
    widen_with(&replay, policy, space)
}

/// [`widen`] over an already-advanced replay — the cache path: the study
/// handle keeps one [`GrowthReplay`] beside its view and advances it per
/// decision point, so the rule replays over new trials only.
///
/// # Errors
///
/// As [`widen`].
pub fn widen_with(
    replay: &GrowthReplay,
    policy: &SpacePolicy,
    space: SpaceSchema,
) -> Result<SpaceSchema> {
    let live_of = |name: &str| -> Option<&Distribution> {
        let live = replay.live(name)?;
        Some(live)
    };
    let mut changed = false;
    for spec in &space {
        if let Some(live) = live_of(spec.name())
            && live != spec.distribution()
        {
            changed = true;
        }
    }
    let injected: Vec<(&str, &Distribution)> = policy
        .iter()
        .filter(|(name, _)| space.distribution(name).is_none())
        .map(|(name, open)| (name, replay.live(name).unwrap_or_else(|| open.seed())))
        .collect();
    if !changed && injected.is_empty() {
        return Ok(space);
    }

    let rebuild_error = |name: &str| {
        Error::InvalidSpace(format!(
            "rebuilding the widened space failed at `{name}`: a name from a valid schema \
             cannot be empty or duplicated, so this is a bug in `widen`, not in the study"
        ))
    };
    let mut specs = Vec::with_capacity(space.len() + injected.len());
    for spec in &space {
        let dist = live_of(spec.name())
            .cloned()
            .unwrap_or_else(|| spec.distribution().clone());
        specs.push(ParamSpec::new(spec.name(), dist).map_err(|_| rebuild_error(spec.name()))?);
    }
    for (name, dist) in injected {
        specs.push(ParamSpec::new(name, dist.clone()).map_err(|_| rebuild_error(name))?);
    }
    SpaceSchema::new(specs).map_err(|_| rebuild_error("<schema>"))
}
