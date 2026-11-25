use super::Side;
use super::policy::GrowthReason;
use crate::error::{Error, Result};
use crate::space::{Distribution, ParamValue, Scale};

// --------------------------------------------------------- proposal arithmetic

/// The outcome of computing one side's next bound.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Proposal {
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
pub(super) fn propose(live: &Distribution, side: Side, factor: f64) -> Proposal {
    match *live {
        Distribution::Float {
            low,
            high,
            log: false,
            step,
        } => propose_linear_float(low, high, step, side, factor),
        Distribution::Float {
            low,
            high,
            log: true,
            ..
        } => propose_log_float(low, high, side, factor),
        Distribution::Int {
            low,
            high,
            log: false,
            step,
        } => propose_linear_int(low, high, step, side, factor),
        Distribution::Int {
            low,
            high,
            log: true,
            ..
        } => propose_log_int(low, high, side, factor),
        Distribution::Cat { .. } | Distribution::Bool => {
            // Unreachable by policy validation (categoricals cannot grow);
            // braked defensively rather than panicking.
            Proposal::Brake(GrowthReason::NotRepresentable)
        }
    }
}

fn propose_linear_float(
    low: f64,
    high: f64,
    step: Option<f64>,
    side: Side,
    factor: f64,
) -> Proposal {
    let span = high - low;
    let Some(delta) = linear_float_delta(span, factor, step) else {
        return Proposal::Brake(GrowthReason::NotRepresentable);
    };
    // Clause 2: the proposed bound must stay finite.
    let proposed = float_proposed_bound(low, high, delta, side);
    // Sign barrier: a seed on one side of zero clamps at zero, and a
    // move that lands exactly on zero freezes there too.
    // Stepped supports keep their grid, so the clamp snaps to the last
    // whole step above zero instead of exactly zero. It is checked
    // before clause 2, so a move that crosses zero by overflowing to
    // an infinity still stops at the barrier.
    let crosses_zero = float_crosses_zero(low, high, side, proposed);
    if !crosses_zero && (!delta.is_finite() || !proposed.is_finite()) {
        return Proposal::Brake(GrowthReason::NotRepresentable);
    }
    if crosses_zero {
        return float_sign_barrier(low, high, step, side);
    }
    let grown = float_grown_distribution(low, high, proposed, step, side);
    let inner = match side {
        Side::Low => low,
        Side::High => high,
    };
    Proposal::Grow(grown, inner)
}

fn linear_float_delta(span: f64, factor: f64, step: Option<f64>) -> Option<f64> {
    // Clause 1: a non-finite span (`float(-1e308, 1e308)` is legal).
    if !span.is_finite() || span <= 0.0 {
        return None;
    }
    let delta = span * (factor - 1.0);
    // A whole number of steps, rounded away, at least one.
    Some(step.map_or(delta, |grid| (delta / grid).ceil().max(1.0) * grid))
}

fn float_proposed_bound(low: f64, high: f64, delta: f64, side: Side) -> f64 {
    match side {
        Side::Low => low - delta,
        Side::High => high + delta,
    }
}

fn float_grown_distribution(
    low: f64,
    high: f64,
    proposed: f64,
    step: Option<f64>,
    side: Side,
) -> Distribution {
    match side {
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
    }
}

fn float_crosses_zero(low: f64, high: f64, side: Side, proposed: f64) -> bool {
    match side {
        Side::Low => low > 0.0 && proposed <= 0.0,
        Side::High => high < 0.0 && proposed >= 0.0,
    }
}

fn float_sign_barrier(low: f64, high: f64, step: Option<f64>, side: Side) -> Proposal {
    let distribution = match (side, step) {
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
            if steps < 1.0 {
                // `0 < low < step`: no whole step fits above
                // zero, so the bound would not move and the band
                // would be empty. Freeze without counting an
                // expansion.
                return Proposal::Brake(GrowthReason::SignBarrier);
            }
            Distribution::Float {
                low: low - steps * grid,
                high,
                log: false,
                step,
            }
        }
        (Side::High, Some(grid)) => {
            let steps = (-high / grid).floor();
            if steps < 1.0 {
                // `step > -high > 0`: the mirror of the low side.
                return Proposal::Brake(GrowthReason::SignBarrier);
            }
            Distribution::Float {
                low,
                high: high + steps * grid,
                log: false,
                step,
            }
        }
    };
    Proposal::AtSignBarrier(distribution)
}

fn propose_log_float(low: f64, high: f64, side: Side, factor: f64) -> Proposal {
    let ratio = high / low;
    if !ratio.is_finite() || ratio <= 1.0 {
        return Proposal::Brake(GrowthReason::NotRepresentable);
    }
    let proposed = propose_log_float_bound(low, high, side, ratio, factor);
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

fn propose_log_float_bound(low: f64, high: f64, side: Side, ratio: f64, factor: f64) -> f64 {
    let multiplier = ratio_power(ratio, factor - 1.0);
    match side {
        Side::Low => low / multiplier,
        Side::High => high * multiplier,
    }
}

fn propose_linear_int(low: i64, high: i64, step: i64, side: Side, factor: f64) -> Proposal {
    // Span, delta and bound in `i128`, narrowed checked —
    // `contains` and `normalized` already widen the same way.
    let span = i128::from(high) - i128::from(low);
    let grid = i128::from(step.max(1));
    let Some(delta) = integer_growth_delta(span, factor) else {
        return Proposal::Brake(GrowthReason::NotRepresentable);
    };
    // Whole steps, rounded away, at least one.
    let steps = (delta + grid - 1).div_euclid(grid).max(1);
    let Some(delta) = steps.checked_mul(grid) else {
        return Proposal::Brake(GrowthReason::NotRepresentable);
    };
    // An `i128` overflow saturates: it is far outside `i64` either way.
    let wide = match side {
        Side::Low => i128::from(low).checked_sub(delta).unwrap_or(i128::MIN),
        Side::High => i128::from(high).checked_add(delta).unwrap_or(i128::MAX),
    };
    // Sign barrier, as for floats: a move that would reach
    // or cross zero lands on the last grid point at or short of it,
    // judged on the wide bound so a move that also leaves `i64` still
    // stops at the barrier.
    if let Some(barrier) = integer_sign_barrier(low, high, grid, wide, step, side) {
        return barrier;
    }
    // Clause 3: outside `i64` is the brake, not a panic or a wrap.
    let Ok(proposed) = i64::try_from(wide) else {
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

fn integer_growth_delta(span: i128, factor: f64) -> Option<i128> {
    if factor.fract() == 0.0 && (2.0..=8.0).contains(&factor) {
        // Exact integer arithmetic for the integral factors, which
        // keeps them platform-exact.
        #[expect(clippy::cast_possible_truncation, reason = "guarded integral in 2..=8")]
        let factor = factor as i128;
        Some(span.saturating_mul(factor - 1))
    } else {
        #[expect(
            clippy::cast_precision_loss,
            reason = "a span outside f64's window makes the checked narrowing below brake"
        )]
        let raw = (span as f64) * (factor - 1.0);
        raw.is_finite()
            .then(|| exact_window_i128(raw.ceil()))
            .flatten()
    }
}

fn integer_sign_barrier(
    low: i64,
    high: i64,
    grid: i128,
    wide: i128,
    step: i64,
    side: Side,
) -> Option<Proposal> {
    if !integer_reaches_zero(low, high, wide, side) {
        return None;
    }
    Some(integer_barrier_distribution(low, high, grid, step, side))
}

fn integer_reaches_zero(low: i64, high: i64, wide: i128, side: Side) -> bool {
    match side {
        Side::Low => low > 0 && wide <= 0,
        Side::High => high < 0 && wide >= 0,
    }
}

fn integer_barrier_distribution(
    low: i64,
    high: i64,
    grid: i128,
    step: i64,
    side: Side,
) -> Proposal {
    // The bound and the whole steps between it and zero, in
    // `i128` so `-high` cannot overflow.
    let (bound, toward_zero) = match side {
        Side::Low => (i128::from(low), -grid),
        Side::High => (i128::from(high), grid),
    };
    let steps = bound.abs().div_euclid(grid);
    if steps < 1 {
        // No grid point lies between the bound and zero: freeze
        // without counting an expansion.
        return Proposal::Brake(GrowthReason::SignBarrier);
    }
    // Between the bound and zero, so it narrows back to `i64`.
    let Ok(clamped) = i64::try_from(bound + steps * toward_zero) else {
        return Proposal::Brake(GrowthReason::NotRepresentable);
    };
    let (new_low, new_high) = match side {
        Side::Low => (clamped, high),
        Side::High => (low, clamped),
    };
    Proposal::AtSignBarrier(Distribution::Int {
        low: new_low,
        high: new_high,
        log: false,
        step,
    })
}

fn propose_log_int(low: i64, high: i64, side: Side, factor: f64) -> Proposal {
    // A log int narrows from `f64` by a checked conversion
    // (the last `NotRepresentable` clause; `suggest_cat` spells the idiom).
    let Some((low_f, high_f, ratio)) = log_int_scale(low, high) else {
        return Proposal::Brake(GrowthReason::NotRepresentable);
    };
    let proposed = log_int_proposed(low_f, high_f, ratio, side, factor);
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

fn log_int_scale(low: i64, high: i64) -> Option<(f64, f64, f64)> {
    let (low, high) = (exact_window_f64(low)?, exact_window_f64(high)?);
    let ratio = high / low;
    (ratio.is_finite() && ratio > 1.0).then_some((low, high, ratio))
}

fn log_int_proposed(low: f64, high: f64, ratio: f64, side: Side, factor: f64) -> f64 {
    let multiplier = ratio_power(ratio, factor - 1.0);
    match side {
        Side::Low => (low / multiplier).floor(),
        Side::High => (high * multiplier).ceil(),
    }
}
/// `ratio^exponent`, as repeated multiplication for the integral exponents
/// `1..=7` (`powf` carries no correctly-rounded guarantee, so the
/// default `factor = 2.0` — exponent 1 — never crosses libm at all).
fn ratio_power(ratio: f64, exponent: f64) -> f64 {
    if exponent.fract() == 0.0 && (1.0..=7.0).contains(&exponent) {
        #[expect(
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
#[expect(clippy::cast_precision_loss, reason = "guarded: |v| <= 2^53")]
fn exact_window_f64(value: i64) -> Option<f64> {
    (value.abs() <= EXACT_I64_WINDOW).then_some(value as f64)
}

/// A finite integral `f64` inside the exact window, as `i64`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "guarded: finite, integral, in window"
)]
fn exact_window_int(value: f64) -> Option<i64> {
    #[expect(clippy::cast_precision_loss, reason = "2^53 is exactly representable")]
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
#[expect(
    clippy::cast_precision_loss,
    reason = "documented saturation at the window edge"
)]
fn int_edge(value: i64) -> f64 {
    value.clamp(-EXACT_I64_WINDOW, EXACT_I64_WINDOW) as f64
}

/// A bound of `dist` on `side`, in raw coordinates.
pub(super) fn raw_bound(dist: &Distribution, side: Side) -> f64 {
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
pub(super) fn value_in_raw_band(value: ParamValue, band: (f64, f64), side: Side) -> bool {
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
pub(super) fn shrink_to(live: &Distribution, side: Side, inner: f64) -> Result<Distribution> {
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
pub(super) fn clamp_to_limit(
    grown: &Distribution,
    side: Side,
    limit: Option<f64>,
) -> Option<Distribution> {
    let limit = limit?;
    match grown {
        Distribution::Float {
            low,
            high,
            log,
            step,
        } => match side {
            Side::Low => clamp_float_low(*low, *high, *log, *step, limit),
            Side::High => clamp_float_high(*low, *high, *log, *step, limit),
        },
        Distribution::Int {
            low,
            high,
            log,
            step,
        } => match side {
            Side::Low => clamp_int_low(*low, *high, *log, *step, limit),
            Side::High => clamp_int_high(*low, *high, *log, *step, limit),
        },
        Distribution::Cat { .. } | Distribution::Bool => None,
    }
}

fn clamp_float_low(
    low: f64,
    high: f64,
    log: bool,
    step: Option<f64>,
    limit: f64,
) -> Option<Distribution> {
    if low < limit {
        // A stepped side snaps to the first grid point at or above the
        // limit, so the grid stays anchored on the seed's points.
        let low = match step {
            Some(grid) => {
                let mut cells = ((limit - low) / grid).ceil();
                if low + (cells - 1.0) * grid >= limit {
                    cells -= 1.0;
                }
                low + cells * grid
            }
            None => limit,
        };
        float_through_constructor(low, high, log, step)
    } else {
        None
    }
}

fn clamp_float_high(
    low: f64,
    high: f64,
    log: bool,
    step: Option<f64>,
    limit: f64,
) -> Option<Distribution> {
    if high > limit {
        // A stepped side snaps to the last grid point at or below the limit,
        // so every grid point the seed supported stays supported.
        let high = match step {
            Some(grid) => {
                let mut cells = ((limit - low) / grid).floor();
                if low + (cells + 1.0) * grid <= limit {
                    cells += 1.0;
                }
                low + cells * grid
            }
            None => limit,
        };
        float_through_constructor(low, high, log, step)
    } else {
        None
    }
}

fn clamp_int_low(low: i64, high: i64, log: bool, step: i64, limit: f64) -> Option<Distribution> {
    // A stepped side snaps to the grid point at or inside the limit,
    // so every grid point the seed supported stays supported.
    let floor = exact_window_int(limit.ceil())?;
    if low >= floor {
        return None;
    }
    let grid = i128::from(step.max(1));
    let wide_low = i128::from(low);
    let snapped = wide_low + (i128::from(floor) - wide_low + grid - 1).div_euclid(grid) * grid;
    int_through_constructor(i64::try_from(snapped).ok()?, high, log, step)
}

fn clamp_int_high(low: i64, high: i64, log: bool, step: i64, limit: f64) -> Option<Distribution> {
    let ceiling = exact_window_int(limit.floor())?;
    if high <= ceiling {
        return None;
    }
    let grid = i128::from(step.max(1));
    let wide_low = i128::from(low);
    let snapped = wide_low + (i128::from(ceiling) - wide_low).div_euclid(grid) * grid;
    int_through_constructor(low, i64::try_from(snapped).ok()?, log, step)
}

/// A clamped float support, built (and normalized) through the public
/// constructor rather than by hand, so a stepped `high` is a grid point.
fn float_through_constructor(
    low: f64,
    high: f64,
    log: bool,
    step: Option<f64>,
) -> Option<Distribution> {
    let scale = if log { Scale::Log } else { Scale::Linear };
    Distribution::try_new_with_float_options(low, high, scale, step).ok()
}

/// A clamped integer support, built (and normalized) through the public
/// constructor rather than by hand.
fn int_through_constructor(low: i64, high: i64, log: bool, step: i64) -> Option<Distribution> {
    let scale = if log { Scale::Log } else { Scale::Linear };
    Distribution::try_new_with_int_options(low, high, scale, step).ok()
}

#[cfg(test)]
mod tests {
    use super::{
        Distribution, GrowthReason, Proposal, clamp_float_high, clamp_float_low, clamp_int_high,
        clamp_int_low, float_crosses_zero, float_sign_barrier, integer_growth_delta,
        integer_reaches_zero, linear_float_delta, log_int_scale, propose_linear_int,
        propose_log_float,
    };
    use crate::direction::Direction;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::space::ParamValue;
    use crate::space::growth::{GrowthReplay, Open, Side, SpacePolicy};
    use crate::trial::{FrozenTrial, TrialState};
    use crate::view::StudyView;

    fn replay_with_boundary_trials(
        open: Open,
        pressed: ParamValue,
        unpressed: ParamValue,
    ) -> GrowthReplay {
        let study = StudyId::new(1);
        let policy = SpacePolicy::new().insert("x", open).unwrap();
        let mut view = StudyView::new(study, vec![Direction::Minimize], None);
        for number in 0..16_u64 {
            let mut trial = FrozenTrial::new(
                TrialId::new(1000 + number),
                TrialNumber::new(number),
                study,
                0,
            );
            trial.state = TrialState::Complete;
            trial.values = Some(vec![f64::from(u32::try_from(number).unwrap())]);
            trial
                .params
                .insert("x", if number < 4 { pressed } else { unpressed });
            view.upsert(trial);
        }

        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);
        replay
    }

    #[test]
    fn linear_delta_rejects_non_positive_spans_and_accepts_valid_span() {
        assert_eq!(linear_float_delta(0.0, 2.0, None), None);
        assert_eq!(linear_float_delta(-1.0, 2.0, None), None);
        assert_eq!(linear_float_delta(4.0, 2.0, None), Some(4.0));
    }

    #[test]
    fn zero_is_not_a_float_sign_crossing() {
        assert!(!float_crosses_zero(0.0, 4.0, Side::Low, -1.0));
        assert!(!float_crosses_zero(-4.0, 0.0, Side::High, 1.0));
        assert!(float_crosses_zero(1.0, 4.0, Side::Low, 0.0));
        assert!(float_crosses_zero(-4.0, -1.0, Side::High, 0.0));
    }

    #[test]
    fn stepped_float_barrier_allows_exactly_one_step_to_zero() {
        assert_eq!(
            float_sign_barrier(3.0, 8.0, Some(3.0), Side::Low),
            Proposal::AtSignBarrier(Distribution::Float {
                low: 0.0,
                high: 8.0,
                log: false,
                step: Some(3.0),
            })
        );
        assert_eq!(
            float_sign_barrier(-8.0, -3.0, Some(3.0), Side::High),
            Proposal::AtSignBarrier(Distribution::Float {
                low: -8.0,
                high: 0.0,
                log: false,
                step: Some(3.0),
            })
        );
    }

    #[test]
    fn high_float_barrier_counts_negative_grid_steps() {
        assert_eq!(
            float_sign_barrier(-12.0, -7.0, Some(3.0), Side::High),
            Proposal::AtSignBarrier(Distribution::Float {
                low: -12.0,
                high: -1.0,
                log: false,
                step: Some(3.0),
            })
        );
    }

    #[test]
    fn log_float_ratio_must_strictly_exceed_one() {
        assert_eq!(
            propose_log_float(2.0, 2.0, Side::Low, 2.0),
            Proposal::Brake(GrowthReason::NotRepresentable)
        );
        assert!(matches!(
            propose_log_float(2.0, 4.0, Side::Low, 2.0),
            Proposal::Grow(Distribution::Float { low: 1.0, .. }, 2.0)
        ));
    }

    #[test]
    fn log_float_low_must_remain_normal_and_positive() {
        assert_eq!(
            propose_log_float(f64::MIN_POSITIVE, 2.0 * f64::MIN_POSITIVE, Side::Low, 2.0),
            Proposal::Brake(GrowthReason::NotRepresentable)
        );
        assert!(matches!(
            propose_log_float(2.0, 4.0, Side::High, 2.0),
            Proposal::Grow(Distribution::Float { high: 8.0, .. }, 4.0)
        ));
    }

    #[test]
    fn integer_proposal_normalizes_a_zero_grid_to_unit_steps() {
        assert_eq!(
            propose_linear_int(-10, -4, 0, Side::Low, 2.0),
            Proposal::Grow(
                Distribution::Int {
                    low: -16,
                    high: -4,
                    log: false,
                    step: 0,
                },
                -10.0,
            )
        );
    }

    #[test]
    fn integer_growth_rounds_delta_up_to_a_whole_grid() {
        assert_eq!(
            propose_linear_int(-20, -13, 3, Side::Low, 2.0),
            Proposal::Grow(
                Distribution::Int {
                    low: -29,
                    high: -13,
                    log: false,
                    step: 3,
                },
                -20.0,
            )
        );
        assert_eq!(integer_growth_delta(7, 2.5), Some(11));
        assert_eq!(integer_growth_delta(10, 2.0), Some(10));
    }

    #[test]
    fn replay_rounds_an_exact_integer_grid_delta_without_an_extra_step() {
        let seed = Distribution::try_new_with_stepped_int(-10, -4, 3).unwrap();
        let replay = replay_with_boundary_trials(
            Open::new(seed).down(),
            ParamValue::I64(-10),
            ParamValue::I64(-4),
        );

        assert_eq!(
            replay.live("x"),
            Some(&Distribution::try_new_with_stepped_int(-16, -4, 3).unwrap())
        );
    }

    #[test]
    fn replay_does_not_stop_a_positive_integer_bound_before_zero() {
        let seed = Distribution::try_new_with_int(3, 5).unwrap();
        let replay = replay_with_boundary_trials(
            Open::new(seed).down(),
            ParamValue::I64(3),
            ParamValue::I64(5),
        );

        assert_eq!(
            replay.live("x"),
            Some(&Distribution::try_new_with_int(1, 5).unwrap())
        );
        assert_eq!(
            replay.decisions().last().map(|decision| decision.reason),
            Some(GrowthReason::Crowding)
        );
    }

    #[test]
    fn replay_uses_the_strictly_positive_integer_sign_barrier() {
        let seed = Distribution::try_new_with_int(1, 3).unwrap();
        let replay = replay_with_boundary_trials(
            Open::new(seed).down(),
            ParamValue::I64(1),
            ParamValue::I64(3),
        );

        assert_eq!(
            replay.live("x"),
            Some(&Distribution::try_new_with_int(0, 3).unwrap())
        );
        assert_eq!(
            replay.decisions().last().map(|decision| decision.reason),
            Some(GrowthReason::SignBarrier)
        );
    }

    #[test]
    fn replay_freezes_an_integer_side_when_growth_lands_exactly_on_zero() {
        let seed = Distribution::try_new_with_int(1, 2).unwrap();
        let replay = replay_with_boundary_trials(
            Open::new(seed).down(),
            ParamValue::I64(1),
            ParamValue::I64(2),
        );

        assert_eq!(
            replay.live("x"),
            Some(&Distribution::try_new_with_int(0, 2).unwrap())
        );
        assert_eq!(
            replay.decisions().last().map(|decision| decision.reason),
            Some(GrowthReason::SignBarrier)
        );
    }

    #[test]
    fn replay_clamps_a_stepped_float_low_to_its_limit_grid_point() {
        let seed = Distribution::try_new_with_stepped_float(0.0, 0.2, 0.1).unwrap();
        let replay = replay_with_boundary_trials(
            Open::new(seed)
                .down()
                .factor(3.0)
                .limit(-0.099_999_999_999_999_98..),
            ParamValue::F64(0.0),
            ParamValue::F64(0.2),
        );

        assert_eq!(
            replay.live("x"),
            Some(
                &Distribution::try_new_with_stepped_float(-0.099_999_999_999_999_98, 0.2, 0.1)
                    .unwrap()
            )
        );
        assert_eq!(
            clamp_float_low(-1.0, 0.0, false, Some(0.1), -0.85),
            Some(Distribution::try_new_with_stepped_float(-0.8, 0.0, 0.1).unwrap())
        );
        assert_eq!(
            replay.decisions().last().map(|decision| decision.reason),
            Some(GrowthReason::LimitReached)
        );
    }

    #[test]
    fn replay_clamps_a_stepped_float_high_to_the_last_grid_point_under_its_limit() {
        let seed = Distribution::try_new_with_stepped_float(1.0, 1.1, 0.1).unwrap();
        let replay = replay_with_boundary_trials(
            Open::new(seed).up().limit(..=1.2),
            ParamValue::F64(1.1),
            ParamValue::F64(1.0),
        );

        assert_eq!(
            replay.live("x"),
            Some(&Distribution::try_new_with_stepped_float(1.0, 1.2, 0.1).unwrap())
        );
        assert_eq!(
            replay.decisions().last().map(|decision| decision.reason),
            Some(GrowthReason::LimitReached)
        );
    }

    #[test]
    fn replay_reports_crowding_when_a_downward_integer_move_lands_on_its_limit() {
        let seed = Distribution::try_new_with_stepped_int(0, 4, 1).unwrap();
        let replay = replay_with_boundary_trials(
            Open::new(seed).down().limit(-4.0..),
            ParamValue::I64(0),
            ParamValue::I64(4),
        );

        assert_eq!(
            replay.live("x"),
            Some(&Distribution::try_new_with_stepped_int(-4, 4, 1).unwrap())
        );
        assert_eq!(
            replay.decisions().last().map(|decision| decision.reason),
            Some(GrowthReason::Crowding)
        );
    }

    #[test]
    fn replay_reports_crowding_when_an_upward_integer_move_lands_on_its_limit() {
        let seed = Distribution::try_new_with_stepped_int(0, 4, 1).unwrap();
        let replay = replay_with_boundary_trials(
            Open::new(seed).up().limit(..=8.0),
            ParamValue::I64(4),
            ParamValue::I64(0),
        );

        assert_eq!(
            replay.live("x"),
            Some(&Distribution::try_new_with_stepped_int(0, 8, 1).unwrap())
        );
        assert_eq!(
            replay.decisions().last().map(|decision| decision.reason),
            Some(GrowthReason::Crowding)
        );
    }

    #[test]
    fn integer_zero_reach_uses_strict_inner_sign_and_inclusive_outer_sign() {
        assert!(integer_reaches_zero(1, 4, 0, Side::Low));
        assert!(!integer_reaches_zero(0, 4, -1, Side::Low));
        assert!(integer_reaches_zero(-4, -1, 0, Side::High));
        assert!(!integer_reaches_zero(-4, 0, 1, Side::High));
        assert!(!integer_reaches_zero(-4, 1, 1, Side::High));
    }

    #[test]
    fn log_integer_scale_requires_a_strictly_greater_ratio() {
        assert_eq!(log_int_scale(5, 5), None);
        assert_eq!(log_int_scale(5, 10), Some((5.0, 10.0, 2.0)));
    }

    #[test]
    fn float_clamps_only_when_the_limit_is_outside_the_bound() {
        assert_eq!(clamp_float_low(0.0, 8.0, false, None, 0.0), None);
        assert_eq!(
            clamp_float_low(-4.0, 8.0, false, None, 0.0),
            Some(Distribution::Float {
                low: 0.0,
                high: 8.0,
                log: false,
                step: None,
            })
        );
        assert_eq!(clamp_float_high(-4.0, 8.0, false, None, 8.0), None);
        assert_eq!(
            clamp_float_high(-4.0, 12.0, false, None, 8.0),
            Some(Distribution::Float {
                low: -4.0,
                high: 8.0,
                log: false,
                step: None,
            })
        );
    }

    #[test]
    fn stepped_float_clamps_snap_to_supported_grid_points() {
        assert_eq!(
            clamp_float_low(-10.0, 20.0, false, Some(4.0), -3.0),
            Some(Distribution::Float {
                low: -2.0,
                high: 18.0,
                log: false,
                step: Some(4.0),
            })
        );
        assert_eq!(
            clamp_float_high(0.0, 20.0, false, Some(4.0), 10.0),
            Some(Distribution::Float {
                low: 0.0,
                high: 8.0,
                log: false,
                step: Some(4.0),
            })
        );
    }

    #[test]
    fn integer_clamps_skip_equal_bounds_and_use_unit_grid_for_zero_step() {
        assert_eq!(clamp_int_low(3, 12, false, 0, 3.0), None);
        assert_eq!(clamp_int_high(3, 12, false, 0, 12.0), None);
        assert_eq!(clamp_int_low(1, 12, false, 0, 3.0), None);
        assert_eq!(clamp_int_high(1, 12, false, 0, 9.0), None);
    }
}
