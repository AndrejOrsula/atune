//! Growth measurement: which completed trials vote on where the optimum is
//! ([`top_set`]), what counts as "at the bound" for one distribution
//! ([`band`]), and what fraction of the top set sits in that band
//! ([`pressure`]). Re-exported through `crate::space`; see the parent
//! module for the continuous-versus-discrete band rationale.

use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::pareto::{self, Point};
use crate::space::{Distribution, ParamValue};
use crate::trial::FrozenTrial;
use crate::view::StudyView;
use core::slice;
use serde::{Deserialize, Serialize};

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
pub(super) const MAX_TOP_SET: usize = 64;

// -------------------------------------------------------------- top set

/// The completed trials that vote on where a study's optimum is — the
/// growth rule's candidate and top-set construction.
///
/// Reused across every parameter: the same top set is what [`pressure`]
/// measures crowding against for each open parameter in turn, so a caller
/// builds it once per decision point rather than once per parameter.
///
/// # Candidates
///
/// Starts from [`StudyView::completed`] — `Complete` only. A `Pruned` trial's
/// objective is a partial-curve proxy, never a number the configuration
/// actually achieved, so it does not get a vote; under ASHA/Hyperband, where
/// most trials are pruned, this is a real cost that makes such a study grow
/// more slowly. An objective vector of the wrong arity, or one carrying a
/// `NaN`, cannot be ranked and is dropped by the same comparability check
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
            let preferred: Vec<&FrozenTrial> = pareto::constraint_front_indices(&constraints)
                .into_iter()
                .filter_map(|index| candidates.get(index).copied())
                .collect();
            best_quartile(preferred, *direction)
        }
        _ => pareto_capped(&candidates, directions),
    }
}

/// Whether an objective vector can be ranked at all: the right arity and no
/// `NaN`. The same rule as [`crate::pareto::dominates`] applies, checked here
/// before a trial is even allowed to compete for a place in the top set.
pub(super) fn is_comparable(values: &[f64], directions: &[Direction]) -> bool {
    values.len() == directions.len() && values.iter().all(|value| !value.is_nan())
}

/// Single-objective top set: the best 25% of `candidates`, clamped by
/// [`top_set_size`]. Ties break toward the lower trial number.
fn best_quartile(mut candidates: Vec<&FrozenTrial>, direction: Direction) -> Vec<&FrozenTrial> {
    candidates.sort_by(|a, b| {
        let a_values = a.objective_value().unwrap_or(&[]);
        let b_values = b.objective_value().unwrap_or(&[]);
        pareto::quality_cmp(
            Point::new(a_values, a.declared_constraints().unwrap_or(&[])),
            a.number.get(),
            Point::new(b_values, b.declared_constraints().unwrap_or(&[])),
            b.number.get(),
            slice::from_ref(&direction),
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
pub(super) fn top_set_size(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    #[expect(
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
    #[expect(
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
    let front = pareto::pareto_front_indices(&points, directions);
    if front.len() <= MAX_TOP_SET {
        return front
            .into_iter()
            .filter_map(|index| candidates.get(index).copied())
            .collect();
    }

    let distance = pareto::crowding_distance(&points, &front, directions.len());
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
/// let lr = Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap();
/// assert_eq!(band(&lr, Side::Low).unwrap(), Band::Continuous { width: 0.02 });
/// assert_eq!(
///     band(&lr, Side::Low).unwrap(),
///     band(&lr, Side::High).unwrap(),
///     "symmetric today -- see the note above"
/// );
///
/// let batch = Distribution::try_new_with_int(1, 4).unwrap();
/// assert_eq!(band(&batch, Side::High).unwrap(), Band::Discrete { count: 1 });
///
/// band(&Distribution::new_with_boolean(), Side::Low).unwrap_err();
/// ```
#[expect(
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
    #[expect(
        clippy::cast_precision_loss,
        reason = "cardinality is a grid size; 2% of even `u64::MAX` stays far inside f64's \
                  exact-integer range, and this is a crowding heuristic, not an exact count"
    )]
    let scaled = (cardinality as f64) * BAND_FRACTION;
    #[expect(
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
/// [`top_set`]'s warmup condition (`completed >= max(16, 4 * dim_k)`) is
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
/// let lr = Distribution::try_new_with_float(0.0, 1.0).unwrap();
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

    #[expect(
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
    #[expect(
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

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "exact fractions are compared exactly on purpose"
)]
mod tests {
    use super::{Band, Side};
    use crate::error::Error;
    use crate::id::{TrialId, TrialNumber};
    use crate::space::growth::replay::tests as fixtures;
    use crate::space::{Distribution, ParamValue};
    use crate::study::Direction;
    use crate::trial::{FrozenTrial, TrialState};

    // ------------------------------------------------------------- band()

    #[test]
    fn band_splits_continuous_from_discrete() {
        assert_eq!(
            super::band(
                &Distribution::try_new_with_float(0.0, 1.0).unwrap(),
                Side::Low
            )
            .unwrap(),
            Band::Continuous { width: 0.02 }
        );
        assert_eq!(
            super::band(
                &Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap(),
                Side::Low
            )
            .unwrap(),
            Band::Continuous { width: 0.02 },
            "log scaling does not change the band shape, only what pressure does with it"
        );
        // int(1, 4): cardinality 4, ceil(0.02 * 4) = 1 -- the example in `band`'s own doc.
        assert_eq!(
            super::band(&Distribution::try_new_with_int(1, 4).unwrap(), Side::High).unwrap(),
            Band::Discrete { count: 1 }
        );
        // cardinality 51: ceil(0.02 * 51) = 2.
        assert_eq!(
            super::band(&Distribution::try_new_with_int(0, 50).unwrap(), Side::High).unwrap(),
            Band::Discrete { count: 2 }
        );
        assert_eq!(
            super::band(
                &Distribution::try_new_with_stepped_float(0.0, 10.0, 3.0).unwrap(),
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
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
            Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap(),
            Distribution::try_new_with_int(0, 50).unwrap(),
            Distribution::try_new_with_stepped_float(0.0, 10.0, 3.0).unwrap(),
        ] {
            assert_eq!(
                super::band(&dist, Side::Low).unwrap(),
                super::band(&dist, Side::High).unwrap()
            );
        }
    }

    #[test]
    fn band_refuses_categorical_and_boolean() {
        assert!(matches!(
            super::band(&Distribution::new_with_boolean(), Side::Low),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            super::band(
                &Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap(),
                Side::Low
            ),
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
        assert!(matches!(
            super::band(&bad, Side::Low),
            Err(Error::InvalidSpace(_))
        ));
    }

    // ---------------------------------------------------------- pressure()

    #[test]
    fn pressure_flags_values_pressed_against_each_bound() {
        let d = Distribution::try_new_with_float(0.0, 100.0).unwrap();
        let top = [
            ParamValue::F64(1.0),  // unit 0.01: low band
            ParamValue::F64(99.0), // unit 0.99: high band
            ParamValue::F64(50.0), // interior
        ];
        assert_eq!(
            super::pressure(&d, Side::Low, &top, top.len()).unwrap(),
            1.0 / 3.0
        );
        assert_eq!(
            super::pressure(&d, Side::High, &top, top.len()).unwrap(),
            1.0 / 3.0
        );
    }

    #[test]
    fn pressure_is_zero_in_the_interior() {
        let d = Distribution::try_new_with_float(0.0, 100.0).unwrap();
        let top = [ParamValue::F64(50.0)];
        assert_eq!(
            super::pressure(&d, Side::Low, &top, top.len()).unwrap(),
            0.0
        );
        assert_eq!(
            super::pressure(&d, Side::High, &top, top.len()).unwrap(),
            0.0
        );
    }

    /// A value linearly close to `low` can sit nowhere near it in log space,
    /// and `pressure` must follow the transformed coordinate: the band is a
    /// band in the transformed coordinate, not in the value.
    #[test]
    fn pressure_on_a_log_parameter_uses_the_transformed_coordinate() {
        let linear = Distribution::try_new_with_float(1.0, 1000.0).unwrap();
        let log = Distribution::try_new_with_log_float(1.0, 1000.0).unwrap();
        let top = [ParamValue::F64(15.0)];

        // Linearly, 15 is 1.4% of the way from 1 to 1000: inside the 2% band.
        assert_eq!(
            super::pressure(&linear, Side::Low, &top, top.len()).unwrap(),
            1.0
        );
        // Logarithmically, ln(15)/ln(1000) ~= 0.39: nowhere near the edge.
        assert_eq!(
            super::pressure(&log, Side::Low, &top, top.len()).unwrap(),
            0.0
        );
    }

    /// The pressure formula divides by `|top set|`, not by how many of its trials
    /// happened to record this parameter -- a conditional (define-by-run)
    /// branch that only 3 of a 16-member top set ever took cannot reach the
    /// `pressure >= 0.5` firing threshold on its own, even when every one of
    /// those 3 sits fully in the band. An implementation that instead
    /// divided by `values.len()` would read this as `3 / 3 = 1.0`.
    #[test]
    fn pressure_denominator_is_the_top_set_not_the_recorded_count() {
        let d = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        let recorded_by_the_conditional_branch = [
            ParamValue::F64(0.999),
            ParamValue::F64(0.995),
            ParamValue::F64(1.0),
        ];
        assert_eq!(
            super::pressure(&d, Side::High, &recorded_by_the_conditional_branch, 16).unwrap(),
            0.1875
        );
    }

    /// A parameter absent from every top-set trial (e.g. a conditional branch
    /// none of them took) contributes zero hits over a real, non-empty
    /// denominator -- distinct from an empty *top set*, which `pressure`
    /// refuses outright (`pressure_rejects_an_empty_top_set`).
    #[test]
    fn pressure_is_zero_when_no_top_set_trial_recorded_the_parameter() {
        let d = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        assert_eq!(super::pressure(&d, Side::Low, &[], 4).unwrap(), 0.0);
        assert_eq!(super::pressure(&d, Side::High, &[], 4).unwrap(), 0.0);
    }

    /// The pressure formula has `|top set|` in the denominator: an empty top set has
    /// no evidence to measure crowding against, so this is refused rather
    /// than answering `0.0` for a `0 / 0`.
    #[test]
    fn pressure_rejects_an_empty_top_set() {
        let d = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        assert!(matches!(
            super::pressure(&d, Side::Low, &[], 0),
            Err(Error::InvalidSpace(_))
        ));
    }

    /// `values` must be a subset of the top set it was drawn from -- more
    /// recorded values than the top set holds is a caller contract
    /// violation, never silently saturated or truncated.
    #[test]
    fn pressure_rejects_more_values_than_the_top_set_holds() {
        let d = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        let too_many = [
            ParamValue::F64(0.1),
            ParamValue::F64(0.2),
            ParamValue::F64(0.3),
        ];
        assert!(matches!(
            super::pressure(&d, Side::Low, &too_many, 2),
            Err(Error::InvalidSpace(_))
        ));
    }

    #[test]
    fn pressure_on_a_stepped_or_discrete_support_counts_grid_points() {
        // int(1, 4): band is exactly the single point 4 (high) or 1 (low).
        let d = Distribution::try_new_with_int(1, 4).unwrap();
        assert_eq!(
            super::pressure(&d, Side::High, &[ParamValue::I64(4)], 1).unwrap(),
            1.0
        );
        assert_eq!(
            super::pressure(&d, Side::High, &[ParamValue::I64(3)], 1).unwrap(),
            0.0
        );
        assert_eq!(
            super::pressure(&d, Side::Low, &[ParamValue::I64(1)], 1).unwrap(),
            1.0
        );

        // int(0, 50): cardinality 51, band count 2 -> points 49 and 50.
        let wide = Distribution::try_new_with_int(0, 50).unwrap();
        assert_eq!(
            super::pressure(&wide, Side::High, &[ParamValue::I64(49)], 1).unwrap(),
            1.0
        );
        assert_eq!(
            super::pressure(&wide, Side::High, &[ParamValue::I64(48)], 1).unwrap(),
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
            super::pressure(&off_grid, Side::High, &[ParamValue::F64(9.0)], 1).unwrap(),
            1.0,
            "9.0 is the true top grid point"
        );
        assert_eq!(
            super::pressure(&off_grid, Side::High, &[ParamValue::F64(6.0)], 1).unwrap(),
            0.0,
            "6.0 is one grid step short of the top"
        );
    }

    /// A value outside the current range is the strongest evidence of
    /// crowding, not an error and not dropped.
    #[test]
    fn pressure_clamps_out_of_range_values_instead_of_erroring() {
        let d = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        let over = [ParamValue::F64(5.0)];
        assert_eq!(super::pressure(&d, Side::High, &over, 1).unwrap(), 1.0);
        assert_eq!(super::pressure(&d, Side::Low, &over, 1).unwrap(), 0.0);

        let under = [ParamValue::F64(-5.0)];
        assert_eq!(super::pressure(&d, Side::Low, &under, 1).unwrap(), 1.0);
        assert_eq!(super::pressure(&d, Side::High, &under, 1).unwrap(), 0.0);

        // The same clamp applies to a discrete support.
        let int_d = Distribution::try_new_with_int(1, 4).unwrap();
        assert_eq!(
            super::pressure(&int_d, Side::High, &[ParamValue::I64(100)], 1).unwrap(),
            1.0
        );
        assert_eq!(
            super::pressure(&int_d, Side::Low, &[ParamValue::I64(-100)], 1).unwrap(),
            1.0
        );
    }

    #[test]
    fn pressure_refuses_categorical_and_a_kind_mismatch() {
        assert!(matches!(
            super::pressure(
                &Distribution::new_with_boolean(),
                Side::Low,
                &[ParamValue::Bool(true)],
                1
            ),
            Err(Error::Unsupported(_))
        ));
        let d = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        assert!(matches!(
            super::pressure(&d, Side::Low, &[ParamValue::I64(0)], 1),
            Err(Error::OutOfRange { .. })
        ));
    }

    // ----------------------------------------------------------- top_set()

    #[test]
    fn top_set_is_empty_with_zero_completed_trials() {
        let mut v = fixtures::view(vec![Direction::Minimize]);
        assert!(super::top_set(&v).is_empty(), "no trials at all");

        let mut running =
            FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), fixtures::STUDY, 0);
        running.state = TrialState::Running;
        v.upsert(running);
        assert!(
            super::top_set(&v).is_empty(),
            "a running trial has not voted yet"
        );
    }

    #[test]
    fn top_set_uses_the_least_violating_trials_when_none_is_feasible() {
        let mut v = fixtures::view(vec![Direction::Minimize]);
        for n in 0..5_u32 {
            let mut trial = fixtures::complete(u64::from(n), vec![f64::from(n)]);
            trial.constraints = vec![f64::from(5 - n)]; // all > 0: violated
            v.upsert(trial);
        }
        let numbers: Vec<u64> = super::top_set(&v)
            .into_iter()
            .map(|t| t.number.get())
            .collect();
        assert_eq!(
            numbers,
            [4],
            "the least total violation is the constrained front when feasibility is absent"
        );
    }

    #[test]
    fn top_set_prefers_any_declaration_to_an_unchecked_trial() {
        let mut v = fixtures::view(vec![Direction::Minimize]);
        v.upsert(fixtures::complete(0, vec![0.0]));
        let mut checked = fixtures::complete(1, vec![10.0]);
        checked.constraints = vec![2.0];
        v.upsert(checked);

        let numbers: Vec<u64> = super::top_set(&v)
            .into_iter()
            .map(|t| t.number.get())
            .collect();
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
        let mut v = fixtures::view(vec![Direction::Minimize]);
        let mut best_but_infeasible = fixtures::complete(0, vec![0.0]);
        best_but_infeasible.constraints = vec![1.0]; // > 0: violated
        v.upsert(best_but_infeasible);
        for n in 1..=4_u32 {
            let mut feasible = fixtures::complete(u64::from(n), vec![f64::from(n)]);
            feasible.constraints = vec![-1.0];
            v.upsert(feasible);
        }
        let numbers: Vec<u64> = super::top_set(&v)
            .into_iter()
            .map(|t| t.number.get())
            .collect();
        assert_eq!(
            numbers,
            [1, 2, 3, 4],
            "trial 0 has the best objective value but is infeasible, and feasible candidates \
             exist, so it must be excluded even though it would win a feasibility-blind ranking"
        );
    }

    #[test]
    fn top_set_single_objective_takes_the_best_quartile_with_floor_and_cap() {
        let mut v = fixtures::view(vec![Direction::Minimize]);
        for n in 0..16_u32 {
            v.upsert(fixtures::complete(u64::from(n), vec![f64::from(n)]));
        }
        // n = 16 candidates: ceil(0.25 * 16) = 4, at the floor exactly.
        let numbers: Vec<u64> = super::top_set(&v)
            .into_iter()
            .map(|t| t.number.get())
            .collect();
        assert_eq!(
            numbers,
            [0, 1, 2, 3],
            "the 4 best (lowest) values, in order"
        );
    }

    #[test]
    fn top_set_single_objective_keeps_every_candidate_below_the_floor() {
        let mut v = fixtures::view(vec![Direction::Minimize]);
        v.upsert(fixtures::complete(0, vec![2.0]));
        v.upsert(fixtures::complete(1, vec![1.0]));
        let numbers: Vec<u64> = super::top_set(&v)
            .into_iter()
            .map(|t| t.number.get())
            .collect();
        assert_eq!(numbers, [1, 0], "both candidates, best first");
    }

    /// `rank`'s `Maximize` arm, exercised nowhere else in this module:
    /// best-first for a maximized objective is *highest* value first.
    #[test]
    fn top_set_single_objective_respects_maximize_direction() {
        let mut v = fixtures::view(vec![Direction::Maximize]);
        for n in 0..16_u32 {
            v.upsert(fixtures::complete(u64::from(n), vec![f64::from(n)]));
        }
        let numbers: Vec<u64> = super::top_set(&v)
            .into_iter()
            .map(|t| t.number.get())
            .collect();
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
        let mut v = fixtures::view(vec![Direction::Minimize]);
        for number in 0..16_u64 {
            let mut trial =
                fixtures::complete(number, vec![f64::from(u32::try_from(15 - number).unwrap())]);
            trial.constraints = vec![1.0];
            v.upsert(trial);
        }

        let numbers: Vec<u64> = super::top_set(&v)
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
        let mut v = fixtures::view(vec![Direction::Minimize, Direction::Minimize]);
        v.upsert(fixtures::complete(0, vec![1.0, 10.0]));
        v.upsert(fixtures::complete(1, vec![2.0, 9.0]));
        v.upsert(fixtures::complete(2, vec![5.0, 20.0]));
        let numbers: Vec<u64> = super::top_set(&v)
            .into_iter()
            .map(|t| t.number.get())
            .collect();
        assert_eq!(numbers, [0, 1], "the front, not a single best trial");
    }

    /// The front must be computed over the study's own per-objective
    /// `Direction`s, not an assumed all-`Minimize` front (`:241`'s
    /// `directions` pass-through into `pareto_front_indices`).
    #[test]
    fn top_set_multi_objective_uses_each_objectives_own_direction() {
        let mut v = fixtures::view(vec![Direction::Minimize, Direction::Maximize]);
        v.upsert(fixtures::complete(0, vec![1.0, 10.0]));
        // Dominated by trial 0 only once objective 1 is correctly maximized
        // (tied on objective 0, strictly worse on objective 1).
        v.upsert(fixtures::complete(1, vec![1.0, 1.0]));
        v.upsert(fixtures::complete(2, vec![5.0, 20.0]));
        let numbers: Vec<u64> = super::top_set(&v)
            .into_iter()
            .map(|t| t.number.get())
            .collect();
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
        let mut v = fixtures::view(vec![Direction::Minimize, Direction::Minimize]);
        // An anti-diagonal front: (i, 99 - i) for i in 0..100. Every point
        // trades off against every other, so all 100 are non-dominated, and
        // the uniform spacing gives every interior point an identical,
        // finite crowding distance -- only trials 0 and 99 (the shared
        // boundary of both objectives) get NSGA-II's infinite extreme
        // distance.
        for i in 0..100_u32 {
            v.upsert(fixtures::complete(
                u64::from(i),
                vec![f64::from(i), f64::from(99 - i)],
            ));
        }
        let numbers: Vec<u64> = super::top_set(&v)
            .into_iter()
            .map(|t| t.number.get())
            .collect();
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
        let mut v = fixtures::view(vec![Direction::Minimize]);
        v.upsert(fixtures::complete(0, vec![f64::NAN]));
        v.upsert(fixtures::complete(1, vec![1.0, 2.0])); // wrong arity for a 1-objective study
        v.upsert(fixtures::complete(2, vec![3.0]));
        let numbers: Vec<u64> = super::top_set(&v)
            .into_iter()
            .map(|t| t.number.get())
            .collect();
        assert_eq!(numbers, [2], "only the well-formed trial competes");
    }

    // ----------------------------------------------------- top_set_size()

    #[test]
    fn top_set_size_matches_the_spec_formula_exactly() {
        assert_eq!(super::top_set_size(0), 0);
        assert_eq!(super::top_set_size(1), 1);
        assert_eq!(super::top_set_size(2), 2);
        assert_eq!(super::top_set_size(4), 4);
        assert_eq!(
            super::top_set_size(15),
            4,
            "ceil(0.25 * 15) = 4, at the floor"
        );
        assert_eq!(super::top_set_size(16), 4);
        assert_eq!(super::top_set_size(17), 5, "ceil(0.25 * 17) = 5");
        assert_eq!(
            super::top_set_size(256),
            64,
            "ceil(0.25 * 256) = 64, at the cap"
        );
        assert_eq!(super::top_set_size(257), 64, "clamped, not 65");
        assert_eq!(super::top_set_size(1_000_000), 64);
    }
}
