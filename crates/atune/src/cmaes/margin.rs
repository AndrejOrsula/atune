//! CMA-ES with Margin: the opt-in treatment of integer and stepped axes.
//!
//! Hamano, Saito, Nomura and Shirakawa, *CMA-ES with Margin: Lower-Bounding
//! Marginal Probability for Mixed-Integer Black-Box Optimization*, GECCO 2022
//! — the algorithm behind Optuna's `CmaEsSampler(with_margin=True)`
//! (`optuna/samplers/_cmaes.py`, which builds the `cmaes` package's `CMAwM`).
//!
//! # The problem it fixes
//!
//! A discrete axis maps the continuous search coordinate to its support through
//! a step function ([`Distribution::from_unit`] rounds). Once the step size has
//! shrunk below one cell, every offspring lands in the cell holding the mean,
//! the ranking carries no information along that axis, and the integer is
//! **fixed** for the rest of the search — whether or not it is the right one.
//!
//! # What the margin does
//!
//! After every generation update, for each discrete axis `j` with marginal
//! standard deviation `s = σ·A_j·√C_jj` around the mean `m_j`, the probability
//! of sampling outside the mean's cell is lower-bounded by the margin `α`
//! (default `1/(d·λ)`, the reference's default):
//!
//! - **edge cell** (the lowest or highest support point, one threshold `ℓ`):
//!   if `Pr(beyond ℓ) < α`, the mean is moved to `ℓ ± s·Φ⁻¹(1 − α)` so that the
//!   probability is exactly `α`;
//! - **interior cell** (thresholds `ℓ_low < m_j < ℓ_up`): only the two tail
//!   probabilities are floored at `α/2`; the original middle probability is
//!   retained in the reference's probability correction, then the axis scale
//!   `A_j` and mean `m_j` are solved from the corrected tails (`σ` and `C`
//!   held fixed).
//!
//! `A` is a diagonal scaling that sits outside the covariance: an offspring is
//! `m + σ·A·B·D·z`, and the generation update reads `y = A⁻¹(x − m)/σ` (Hamano
//! et al., Algorithm 1). On a continuous axis `A_j` stays `1`.
//!
//! # Thresholds without a closed form
//!
//! The cell boundaries are found by bisection on the very
//! [`from_unit`](Distribution::from_unit) the sampler uses to turn a coordinate
//! into a value, so they are the exact rounding points of every supported
//! kind — linear, stepped and log integers, stepped floats, and hand-built
//! off-grid variants — rather than a formula that could drift from the
//! transform layer.

use atune_core::space::{Distribution, ParamValue};
// `Φ` is the workspace's shared FDLIBM-based one: relative
// accuracy in the tails, which is what the margin's tail probabilities need.
use atune_core::special;
pub(super) use atune_core::special::norm_cdf;

/// Bisection steps per threshold. 64 halvings of `[0, 1]` reach `2⁻⁶⁴`, far
/// below any cell width a validated distribution can have; the loop also stops
/// as soon as the bracket cannot be split further in `f64`.
const BISECTION_STEPS: usize = 64;

/// The tail probabilities are kept inside `[CLIP, 0.5 − CLIP]` before the
/// inverse CDF, as the reference does, so the quantiles stay finite and
/// positive.
const CLIP: f64 = 1e-10;

/// Whether `dist` is an axis CMA-ES with margin drives as discrete: a linear
/// integer or a stepped float whose support has at least two points.
///
/// Categoricals and booleans are excluded, as in Optuna (its CMA-ES never puts
/// a categorical into the relative search space): their unit coordinate is a
/// label index, not an ordered quantity a Gaussian can move along.
pub(super) fn is_discrete_axis(dist: &Distribution) -> bool {
    let shaped = match dist {
        Distribution::Int { log, .. } => !log,
        Distribution::Float { log, step, .. } => !log && step.is_some(),
        Distribution::Cat { .. } | Distribution::Bool => false,
    };
    if !shaped {
        return false;
    }
    match (dist.from_unit(0.0), dist.from_unit(1.0)) {
        (Ok(low), Ok(high)) => low != high,
        _ => false,
    }
}

/// Whether Optuna's margin wiring treats a logarithmic numeric axis as a
/// continuous CMA-ES coordinate with zero margin step.
pub(super) fn is_log_axis(dist: &Distribution) -> bool {
    let logarithmic = matches!(
        dist,
        Distribution::Int { log: true, .. } | Distribution::Float { log: true, .. }
    );
    logarithmic
        && matches!(
            (dist.from_unit(0.0), dist.from_unit(1.0)),
            (Ok(low), Ok(high)) if low != high
        )
}

/// The boundary between the cell holding `inside` and the next cell toward
/// `outside`, by bisection on [`Distribution::from_unit`].
///
/// Requires `from_unit(inside) == here` and `from_unit(outside) != here`; the
/// result lies strictly between the two.
fn boundary(dist: &Distribution, inside: f64, outside: f64, here: &ParamValue) -> Option<f64> {
    let (mut same, mut other) = (inside, outside);
    for _ in 0..BISECTION_STEPS {
        let mid = f64::midpoint(same, other);
        // Bit equality: the bracket cannot be split any further in `f64`.
        if mid.to_bits() == same.to_bits() || mid.to_bits() == other.to_bits() {
            break;
        }
        if dist.from_unit(mid).ok()? == *here {
            same = mid;
        } else {
            other = mid;
        }
    }
    Some(f64::midpoint(same, other))
}

/// The thresholds `(ℓ_low, ℓ_up)` of the cell holding the unit coordinate `u`,
/// in the reference's convention: an **edge** cell has one threshold, returned
/// twice.
///
/// `None` when `u` is not finite, the distribution cannot map it, or the
/// support has a single point (not a discrete axis).
pub(super) fn cell_limits(dist: &Distribution, u: f64) -> Option<(f64, f64)> {
    if !u.is_finite() {
        return None;
    }
    let u = u.clamp(0.0, 1.0);
    let here = dist.from_unit(u).ok()?;
    let lower = cell_edge(dist, u, &here, 0.0)?.coordinate();
    let upper = cell_edge(dist, u, &here, 1.0)?.coordinate();
    match (lower, upper) {
        (Some(low), Some(up)) => Some((low, up)),
        (None, Some(edge)) | (Some(edge), None) => Some((edge, edge)),
        (None, None) => None,
    }
}

enum CellEdge {
    Endpoint,
    Boundary(f64),
}

impl CellEdge {
    fn coordinate(self) -> Option<f64> {
        match self {
            Self::Endpoint => None,
            Self::Boundary(value) => Some(value),
        }
    }
}

fn cell_edge(dist: &Distribution, u: f64, here: &ParamValue, endpoint: f64) -> Option<CellEdge> {
    if dist.from_unit(endpoint).ok()? == *here {
        Some(CellEdge::Endpoint)
    } else {
        Some(CellEdge::Boundary(boundary(dist, u, endpoint, here)?))
    }
}

/// The corrected mean coordinate and axis scale of one discrete axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Corrected {
    /// The new mean coordinate `m_j`.
    pub mean: f64,
    /// The new axis scale `A_j`.
    pub scale: f64,
}

/// One discrete axis's margin correction (see the [module docs](self)).
///
/// `base_sd` is `σ·√C_jj` (the marginal standard deviation without `A`),
/// `scale` is the current `A_j`, `alpha` the margin and `limits` the
/// [`cell_limits`] of the mean. Returns the inputs unchanged when nothing needs
/// correcting, or when an input is degenerate (a non-positive spread or an
/// empty interior cell) — the correction is total and never produces a
/// non-finite number.
pub(super) fn correct(
    mean: f64,
    base_sd: f64,
    scale: f64,
    alpha: f64,
    limits: (f64, f64),
) -> Corrected {
    let unchanged = Corrected { mean, scale };
    let (low_limit, up_limit) = limits;
    let sd = base_sd * scale;
    if !(sd.is_finite() && sd > 0.0 && alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
        return unchanged;
    }
    let low = norm_cdf((low_limit - mean) / sd);
    let up = norm_cdf((mean - up_limit) / sd);
    if low.max(up) > 0.5 {
        return correct_edge(
            EdgeCorrection {
                mean,
                sd,
                scale,
                alpha,
                low,
                up,
                up_limit,
            },
            unchanged,
        );
    }
    correct_interior(base_sd, alpha, low_limit, up_limit, low, up, unchanged)
}

#[derive(Clone, Copy)]
struct EdgeCorrection {
    mean: f64,
    sd: f64,
    scale: f64,
    alpha: f64,
    low: f64,
    up: f64,
    up_limit: f64,
}

fn correct_edge(input: EdgeCorrection, unchanged: Corrected) -> Corrected {
    // Edge cell: one threshold, the mean on the far side of it from the
    // rest of the support. Move the mean so the probability of crossing is
    // exactly alpha, if it is below that now.
    if input.low.min(input.up) < input.alpha {
        let sign = if input.mean < input.up_limit {
            -1.0
        } else {
            1.0
        };
        let moved = (sign * input.sd).mul_add(norm_upper_quantile(input.alpha), input.up_limit);
        if moved.is_finite() {
            return Corrected {
                mean: moved,
                scale: input.scale,
            };
        }
    }
    unchanged
}

fn correct_interior(
    base_sd: f64,
    alpha: f64,
    low_limit: f64,
    up_limit: f64,
    low: f64,
    up: f64,
    unchanged: Corrected,
) -> Corrected {
    // Interior cell.
    let width = up_limit - low_limit;
    if !(width > 0.0 && base_sd > 0.0) {
        return unchanged;
    }
    let mid = 1.0 - low - up;
    let floor = alpha / 2.0;
    if low >= floor && up >= floor {
        // Both tails already meet the floor, so the excess below is zero and
        // the solve would reproduce the current `(m_j, A_j)` in exact
        // arithmetic, whatever `mid` is: CMAwM floors only the tails. It is
        // skipped rather than run through the approximate `Φ`/`Φ⁻¹` round trip.
        return unchanged;
    }
    let Some((low_c, up_c)) = corrected_tails(low, up, mid, floor) else {
        return unchanged;
    };
    corrected_from_tails(width, low_limit, up_limit, base_sd, low_c, up_c, unchanged)
}

fn corrected_from_tails(
    width: f64,
    low_limit: f64,
    up_limit: f64,
    base_sd: f64,
    low_c: f64,
    up_c: f64,
    unchanged: Corrected,
) -> Corrected {
    let chi_low = norm_upper_quantile(low_c);
    let chi_up = norm_upper_quantile(up_c);
    let total = chi_low + chi_up;
    if !(total.is_finite() && total > 0.0) {
        return unchanged;
    }
    let new_scale = width / (total * base_sd);
    let new_mean = low_limit.mul_add(chi_up, up_limit * chi_low) / total;
    if new_scale.is_finite() && new_scale > 0.0 && new_mean.is_finite() {
        Corrected {
            mean: new_mean,
            scale: new_scale,
        }
    } else {
        unchanged
    }
}

fn corrected_tails(low: f64, up: f64, mid: f64, floor: f64) -> Option<(f64, f64)> {
    // CMAwM floors only the two tails. Its correction uses the original
    // middle probability, even when one or both tails needed flooring.
    let (low_f, up_f) = (low.max(floor), up.max(floor));
    let excess = 1.0 - low_f - up_f - mid;
    let denominator = low_f + mid + up_f - 3.0 * floor;
    if !(denominator.is_finite() && denominator > 0.0) {
        return None;
    }
    let low_c = low_f + excess * (low_f - floor) / denominator;
    let up_c = up_f + excess * (up_f - floor) / denominator;
    Some((low_c.clamp(CLIP, 0.5 - CLIP), up_c.clamp(CLIP, 0.5 - CLIP)))
}

/// The upper-tail standard-normal quantile `Φ⁻¹(1 − p) = −Φ⁻¹(p)`, through the
/// shared Acklam `Φ⁻¹` (relative error about `1.15e-9`).
///
/// `p` is clamped into `[1e-15, 1 − 1e-15]`, so the function is total and
/// finite. `√(χ²₁ quantile at 1 − 2p)`, the reference's spelling, is the same
/// number.
pub(super) fn norm_upper_quantile(p: f64) -> f64 {
    -special::norm_ppf(p)
}

#[cfg(test)]
mod tests {
    use super::{CLIP, correct, corrected_tails};

    #[test]
    fn edge_correction_moves_inward_on_either_side() {
        let lower = correct(-3.0, 1.0, 1.0, 0.1, (0.0, 0.0));
        let upper = correct(3.0, 1.0, 1.0, 0.1, (0.0, 0.0));
        let quantile = 1.281_551_565_544_600_4;

        assert!((lower.mean + quantile).abs() < 1e-8, "{lower:?}");
        assert!((upper.mean - quantile).abs() < 1e-8, "{upper:?}");
        assert!((lower.scale - 1.0).abs() < 1e-15);
        assert!((upper.scale - 1.0).abs() < 1e-15);
    }

    #[test]
    fn corrected_tails_redistribute_excess_for_each_floored_side() {
        let expected_low = 0.05;
        let expected_high = 0.288_764_044_943_820_2;

        let low_floored = corrected_tails(0.01, 0.30, 0.69, 0.05).unwrap();
        assert!((low_floored.0 - expected_low).abs() < 1e-15);
        assert!((low_floored.1 - expected_high).abs() < 1e-15);

        let high_floored = corrected_tails(0.30, 0.01, 0.69, 0.05).unwrap();
        assert!((high_floored.0 - expected_high).abs() < 1e-15);
        assert!((high_floored.1 - expected_low).abs() < 1e-15);
    }

    #[test]
    fn corrected_tails_reject_non_positive_denominator() {
        assert_eq!(corrected_tails(0.25, 0.25, 0.25, 0.25), None);
        assert_eq!(corrected_tails(0.1, 0.1, 0.1, 0.2), None);
    }

    #[test]
    fn corrected_tails_cap_each_upper_probability() {
        // Inconsistent input probabilities stress the helper's final cap;
        // production inputs come from Φ and have nonnegative middle mass.
        let (low, high) = corrected_tails(0.499, 0.499, -0.2, 0.001).unwrap();
        let cap = 0.5 - CLIP;
        assert!((low - cap).abs() < 1e-15);
        assert!((high - cap).abs() < 1e-15);
    }

    #[test]
    fn unchanged_edge_correction_preserves_both_inputs() {
        let original = super::Corrected {
            mean: -1.0,
            scale: 1.0,
        };
        assert_eq!(correct(-1.0, 1.0, 1.0, 0.1, (0.0, 0.0)), original);
    }

    #[test]
    fn edge_correction_uses_upper_side_when_mean_equals_threshold() {
        let unchanged = super::Corrected {
            mean: 0.0,
            scale: 1.0,
        };
        let corrected = super::correct_edge(
            super::EdgeCorrection {
                mean: 0.0,
                sd: 1.0,
                scale: 1.0,
                alpha: 0.1,
                low: 0.01,
                up: 0.5,
                up_limit: 0.0,
            },
            unchanged,
        );

        assert!((corrected.mean - 1.281_551_565_544_600_4).abs() < 1e-8);
        assert_eq!(corrected.scale.to_bits(), 1.0_f64.to_bits());
    }
}
