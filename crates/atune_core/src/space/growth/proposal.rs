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
#[expect(
    clippy::too_many_lines,
    reason = "one arm per support shape, each carrying its `NotRepresentable` clauses inline"
)]
pub(super) fn propose(live: &Distribution, side: Side, factor: f64) -> Proposal {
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
            // Sign barrier: a seed on one side of zero clamps at zero, and a
            // move that lands exactly on zero freezes there too.
            // Stepped supports keep their grid, so the clamp snaps to the last
            // whole step above zero instead of exactly zero. It is checked
            // before clause 2, so a move that crosses zero by overflowing to
            // an infinity still stops at the barrier.
            let crosses_zero = match side {
                Side::Low => low > 0.0 && proposed <= 0.0,
                Side::High => high < 0.0 && proposed >= 0.0,
            };
            if !crosses_zero && (!delta.is_finite() || !proposed.is_finite()) {
                return Proposal::Brake(GrowthReason::NotRepresentable);
            }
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
                        if steps < 1.0 {
                            // `0 < low < step`: no whole step fits above
                            // zero, so the bound would not move and the band
                            // would be empty. Freeze without counting an
                            // expansion.
                            return Proposal::Brake(GrowthReason::SignBarrier);
                        }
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
                        if steps < 1.0 {
                            // `step > -high > 0`: the mirror of the low side.
                            return Proposal::Brake(GrowthReason::SignBarrier);
                        }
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
                #[expect(clippy::cast_possible_truncation, reason = "guarded integral in 2..=8")]
                let factor = factor as i128;
                span.saturating_mul(factor - 1)
            } else {
                #[expect(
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
            // An `i128` overflow saturates: it is far outside `i64` either way.
            let wide = match side {
                Side::Low => i128::from(low).checked_sub(delta).unwrap_or(i128::MIN),
                Side::High => i128::from(high).checked_add(delta).unwrap_or(i128::MAX),
            };
            // Sign barrier, as for floats: a move that would reach
            // or cross zero lands on the last grid point at or short of it,
            // judged on the wide bound so a move that also leaves `i64` still
            // stops at the barrier.
            let reaches_zero = match side {
                Side::Low => low > 0 && wide <= 0,
                Side::High => high < 0 && wide >= 0,
            };
            if reaches_zero {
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
                return Proposal::AtSignBarrier(Distribution::Int {
                    low: new_low,
                    high: new_high,
                    log: false,
                    step,
                });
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
    match (grown, side) {
        (
            Distribution::Float {
                low,
                high,
                log,
                step,
            },
            Side::Low,
        ) if *low < limit => {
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
            float_through_constructor(low, *high, *log, *step)
        }
        (
            Distribution::Float {
                low,
                high,
                log,
                step,
            },
            Side::High,
        ) if *high > limit => {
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
            float_through_constructor(*low, high, *log, *step)
        }
        (
            Distribution::Int {
                low,
                high,
                log,
                step,
            },
            Side::Low,
        ) => {
            // A stepped side snaps to the grid point at or inside the limit,
            // so every grid point the seed supported stays supported.
            let floor = exact_window_int(limit.ceil())?;
            if *low >= floor {
                return None;
            }
            let grid = i128::from((*step).max(1));
            let wide_low = i128::from(*low);
            let snapped =
                wide_low + (i128::from(floor) - wide_low + grid - 1).div_euclid(grid) * grid;
            int_through_constructor(i64::try_from(snapped).ok()?, *high, *log, *step)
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
            if *high <= ceiling {
                return None;
            }
            let grid = i128::from((*step).max(1));
            let wide_low = i128::from(*low);
            let snapped = wide_low + (i128::from(ceiling) - wide_low).div_euclid(grid) * grid;
            int_through_constructor(*low, i64::try_from(snapped).ok()?, *log, *step)
        }
        _ => None,
    }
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
