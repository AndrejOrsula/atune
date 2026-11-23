//! The small numerical toolkit TPE's Parzen estimators need.
//!
//! The standard-normal special functions themselves live in
//! [`crate::special`], the workspace's one copy; this module
//! re-exports the ones TPE calls and adds the interval and log-space helpers
//! only TPE uses. Everything is pure, total and finite on its documented
//! domain, so no input a TPE decision can produce makes it return NaN, which
//! keeps the sampler off the panic paths library code must not take.
//!
//! | Function | What it is | Accuracy |
//! |---|---|---|
//! | [`norm_cdf`] | standard-normal CDF `Φ` | sub-ULP FDLIBM `erfc` ([`crate::special`]) |
//! | [`ln_norm_pdf`] | log standard-normal density `ln φ` | exact up to rounding |
//! | [`norm_ppf`] | inverse CDF `Φ⁻¹` | Acklam's rational approximation, rel. error ≈ 1e-9 |
//! | [`log_gauss_mass`] | `ln(Φ(b) − Φ(a))`, no cancellation or underflow | as `ln Φ` ([`crate::special::ln_norm_cdf`]), Gauss–Legendre on narrow cells |
//! | [`log_sum_exp`] | `ln Σ exp(tᵢ)` without overflow or underflow | exact up to rounding |
//!
//! The last two serve only the multivariate mixtures, discrete kernels and
//! log-space scoring (default settings); a sampler with all three off never
//! calls them.
//!
//! TPE's acquisition is a **ratio** `l(x) / g(x)` of densities built from the
//! same functions, and the quality oracle (`tpe::tests`) measures the end
//! result empirically rather than trusting the constants.
// The implementation stays in core so these functions remain available to
// the lightweight samplers without adding a dependency.

use crate::special;
pub(crate) use crate::special::{ln_norm_pdf, norm_cdf, norm_ppf};

/// `ln(Φ(b) − Φ(a))`: the log standard-normal mass of `[a, b]`.
///
/// The counterpart of `SciPy`'s `_log_gauss_mass`, which Optuna's TPE uses for
/// its truncation normalizers and discrete kernels
/// (`optuna/samplers/_tpe/_truncnorm.py`), built on [`ln_norm_cdf`]:
///
/// - a **narrow** interval (`(b − a)·max(|a|, |b|, 1) ≤ 1/2`, so the density
///   changes by at most a factor of about two across it) is integrated by
///   5-point Gauss–Legendre in log space, which stays exact where the CDF
///   difference would cancel to zero — a cell of a fine integer grid;
/// - an interval wholly in one tail is `ln Φ(b) + ln(1 − Φ(a)/Φ(b))`, mirrored
///   for the upper tail, so it never underflows;
/// - an interval straddling `0` is `ln(1 − Φ(a) − Φ(−b))`.
///
/// Returns `−∞` for an empty or reversed interval, and never NaN for ordered
/// inputs.
#[must_use]
pub(crate) fn log_gauss_mass(a: f64, b: f64) -> f64 {
    /// Gauss–Legendre nodes and weights on `[−1, 1]`, 5 points.
    const NODES: [(f64, f64); 5] = [
        (0.0, 0.568_888_888_888_888_9),
        (-0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
        (0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
        (-0.906_179_845_938_664, 0.236_926_885_056_189_1),
        (0.906_179_845_938_664, 0.236_926_885_056_189_1),
    ];
    if b.is_nan() || a.is_nan() || b <= a {
        return f64::NEG_INFINITY;
    }
    let width = b - a;
    let reach = a.abs().max(b.abs()).max(1.0);
    if width.is_finite() && width * reach <= 0.5 {
        let half = 0.5 * width;
        let mid = 0.5f64.mul_add(width, a);
        let terms = NODES
            .iter()
            .map(|&(node, weight)| weight.ln() + ln_norm_pdf(node.mul_add(half, mid)));
        return half.ln() + log_sum_exp(terms);
    }
    if b <= 0.0 {
        log_diff(special::ln_norm_cdf(b), special::ln_norm_cdf(a))
    } else if a >= 0.0 {
        log_diff(special::ln_norm_cdf(-a), special::ln_norm_cdf(-b))
    } else {
        (-special::ln_norm_cdf(a).exp() - special::ln_norm_cdf(-b).exp()).ln_1p()
    }
}

/// `ln(exp(hi) − exp(lo))` for `lo ≤ hi`, without leaving log space.
fn log_diff(hi: f64, lo: f64) -> f64 {
    if hi == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    hi + (-(lo - hi).exp_m1()).ln()
}

/// `ln Σ exp(tᵢ)`, shifted by the largest term so nothing overflows and the
/// dominant term never underflows.
///
/// An empty sequence, or one whose terms are all `−∞`, returns `−∞`; any
/// `+∞` term returns `+∞`.
#[must_use]
pub(crate) fn log_sum_exp(terms: impl Iterator<Item = f64> + Clone) -> f64 {
    let max = terms.clone().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return max;
    }
    let sum: f64 = terms.map(|term| (term - max).exp()).sum();
    max + sum.ln()
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "tests compare exact limits such as 0 and -inf"
)]
mod tests {
    use crate::special;
    use core::iter;

    /// The interval mass agrees with the CDF difference where that is well
    /// conditioned, with a fine-cell midpoint estimate where it cancels, and
    /// stays finite far in both tails.
    #[test]
    fn log_gauss_mass_is_accurate_in_every_branch() {
        // Wide, straddling zero, and one-tailed: the CDF difference is fine.
        for (a, b) in [(-1.0, 2.0), (-3.0, -1.0), (0.5, 4.0), (-0.6, 0.0)] {
            let direct = (super::norm_cdf(b) - super::norm_cdf(a)).ln();
            let got = super::log_gauss_mass(a, b);
            assert!((got - direct).abs() < 1e-5, "[{a}, {b}]: {got} vs {direct}");
        }
        // A cell far narrower than the CDF's resolution: the mass is the
        // density at the midpoint times the width, to second order.
        let (a, b) = (0.3_f64, 0.3 + 1e-9);
        let width = b - a;
        let midpoint = super::ln_norm_pdf(0.5f64.mul_add(width, a)) + width.ln();
        assert!((super::log_gauss_mass(a, b) - midpoint).abs() < 1e-9);
        // Near `Φ ≈ 1` the same cell's CDF difference is a few ULPs of `1`.
        let (a, b) = (5.0_f64, 5.0 + 1e-11);
        let width = b - a;
        let midpoint = super::ln_norm_pdf(0.5f64.mul_add(width, a)) + width.ln();
        assert!((super::log_gauss_mass(a, b) - midpoint).abs() < 1e-9);
        let direct = (super::norm_cdf(b) - super::norm_cdf(a)).ln();
        assert!(
            (direct - midpoint).abs() > 0.1,
            "the CDF difference is lost"
        );
        // Far tails, both sides, by symmetry.
        let low = super::log_gauss_mass(-50.0, -45.0);
        let high = super::log_gauss_mass(45.0, 50.0);
        assert!(low.is_finite() && (low - high).abs() < 1e-9 * low.abs());
        assert!((low - special::ln_norm_cdf(-45.0)).abs() < 1e-6 * low.abs());
        // Degenerate intervals are empty.
        assert_eq!(super::log_gauss_mass(1.0, 1.0), f64::NEG_INFINITY);
        assert_eq!(super::log_gauss_mass(2.0, 1.0), f64::NEG_INFINITY);
    }

    /// `log_sum_exp` equals the direct sum where that is representable, and
    /// survives terms whose exponentials under- or overflow.
    #[test]
    fn log_sum_exp_is_stable() {
        let terms = [-1.0_f64, 0.5, 2.0];
        let direct = terms.iter().map(|t| t.exp()).sum::<f64>().ln();
        assert!((super::log_sum_exp(terms.iter().copied()) - direct).abs() < 1e-14);
        let tiny = [-2000.0_f64, -2001.0];
        let got = super::log_sum_exp(tiny.iter().copied());
        assert!((got - (-2000.0 + (1.0 + (-1.0_f64).exp()).ln())).abs() < 1e-12);
        assert_eq!(super::log_sum_exp(iter::empty()), f64::NEG_INFINITY);
        assert_eq!(
            super::log_sum_exp([f64::NEG_INFINITY, 0.0].into_iter()),
            0.0,
            "a −∞ term contributes nothing"
        );
    }
}
