//! The small numerical toolkit TPE's Parzen estimators need.
//!
//! [`erf`] is also the crate's one error function: the Wilcoxon pruner's
//! normal approximation calls it rather than carrying its own copy.
//!
//! Everything here is **in-house**: the standard library's `f64::erf`
//! is still unstable, and pulling a numerics crate for three special
//! functions would violate the "core stays light" rule
//! for the core. All three functions are pure, total and
//! finite on their documented domains — no input a TPE decision can produce
//! makes them return NaN — which is what keeps the sampler off the panic
//! paths library code must not take.
//!
//! | Function | What it is | Accuracy |
//! |---|---|---|
//! | [`erf`] | the Gauss error function | Abramowitz–Stegun 7.1.26, abs. error ≤ 1.5e-7 |
//! | [`norm_cdf`] | standard-normal CDF `Φ` | as [`erf`] |
//! | [`ln_norm_pdf`] | log standard-normal density `ln φ` | exact |
//! | [`norm_ppf`] | inverse CDF `Φ⁻¹` | Acklam's rational approximation, rel. error ≈ 1e-9 |
//! | [`ln_norm_cdf`] | `ln Φ`, no underflow in the lower tail | Numerical Recipes `erfcc`, rel. error ≤ 1.2e-7 |
//! | [`log_gauss_mass`] | `ln(Φ(b) − Φ(a))`, no cancellation or underflow | as [`ln_norm_cdf`], Gauss–Legendre on narrow cells |
//! | [`log_sum_exp`] | `ln Σ exp(tᵢ)` without overflow or underflow | exact up to rounding |
//!
//! The last three serve only the multivariate mixtures, discrete kernels and
//! log-space scoring (default settings); a sampler with all three off never
//! calls them, so they cannot move its seeded output.
//!
//! The systematic error in [`erf`] is irrelevant to TPE, whose acquisition is
//! a **ratio** `l(x) / g(x)` of densities built from the same approximation:
//! the bias cancels to first order, and the quality oracle
//! (`tpe::tests`) measures the end result empirically rather than trusting the
//! constants.
use core::f64::consts::{LN_2, PI, SQRT_2};

/// The Gauss error function, via Abramowitz–Stegun 7.1.26.
///
/// Odd for every nonzero input, `erf(-x) == -erf(x)`, with `erf(±∞) == ±1`.
/// The rounded A&S coefficients sum to `0.999_999_999`, so `erf(0)` is about
/// `1e-9` rather than `0`. The maximum absolute error of the
/// rational-times-exponential form below is `1.5e-7`, which is far finer than
/// any density ratio TPE acts on.
#[must_use]
pub(crate) fn erf(x: f64) -> f64 {
    // Constants of A&S 7.1.26.
    const A1: f64 = 0.254_829_592;
    const A2: f64 = -0.284_496_736;
    const A3: f64 = 1.421_413_741;
    const A4: f64 = -1.453_152_027;
    const A5: f64 = 1.061_405_429;
    const P: f64 = 0.327_591_1;

    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    // `t` is finite and in `(0, 1]` for every finite `x >= 0`.
    let t = 1.0 / P.mul_add(x, 1.0);
    let poly = A5
        .mul_add(t, A4)
        .mul_add(t, A3)
        .mul_add(t, A2)
        .mul_add(t, A1)
        * t;
    let y = poly.mul_add(-(-x * x).exp(), 1.0);
    sign * y
}

/// The standard-normal cumulative distribution `Φ(x)`.
///
/// Expressed through [`erf`] as `0.5·(1 + erf(x/√2))`. Monotone, with
/// `Φ(-∞) = 0`, `Φ(∞) = 1` and `Φ(0)` within `1e-9` of `0.5`.
#[must_use]
pub(crate) fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf(x / SQRT_2))
}

/// The inverse standard-normal CDF `Φ⁻¹(p)`, via Acklam's algorithm.
///
/// Defined for `p ∈ (0, 1)`; the argument is clamped into
/// `[1e-15, 1 − 1e-15]` first, so the function is **total** and never returns
/// `±∞` or NaN. Relative error is about `1.1e-9` across the open interval,
/// which is more than enough to draw truncated-normal samples by inversion.
#[must_use]
#[expect(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    reason = "these are the published Acklam coefficients, verbatim; regrouping or truncating their digits would obscure that"
)]
pub(crate) fn norm_ppf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    /// The break point between the tail and central rational approximations.
    const P_LOW: f64 = 0.02425;

    let p = p.clamp(1e-15, 1.0 - 1e-15);
    if p < P_LOW {
        // Lower tail.
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - P_LOW {
        // Central region.
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        // Upper tail, by symmetry with the lower one.
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// `ln φ(x)` — the log standard-normal density, computed without the round trip
/// through [`exp`](f64::exp) so it stays accurate deep in the tails.
#[must_use]
pub(crate) fn ln_norm_pdf(x: f64) -> f64 {
    -0.5 * x.mul_add(x, (2.0 * PI).ln())
}

/// `ln erfc(x)` for `x ≥ 0`, via the Numerical Recipes Chebyshev fit `erfcc`
///
/// The fit is `erfc(x) = t·exp(−x² + P(t))` with `t = 1/(1 + x/2)`, and its
/// *fractional* error is below `1.2e-7` for every `x`, tails included. That
/// relative accuracy is what A&S 7.1.26's absolute bound cannot give deep in a
/// tail, and taking the logarithm of the product term by term never forms the
/// underflowing `exp(−x²)`. Returns `−∞` at `x = +∞`.
#[expect(
    clippy::unreadable_literal,
    reason = "these are the published Numerical Recipes coefficients, verbatim"
)]
fn ln_erfc_nonneg(x: f64) -> f64 {
    let t = 1.0 / 0.5f64.mul_add(x, 1.0);
    let poly = 0.17087277f64
        .mul_add(t, -0.82215223)
        .mul_add(t, 1.48851587)
        .mul_add(t, -1.13520398)
        .mul_add(t, 0.27886807)
        .mul_add(t, -0.18628806)
        .mul_add(t, 0.09678418)
        .mul_add(t, 0.37409196)
        .mul_add(t, 1.00002368)
        .mul_add(t, -1.26551223);
    t.ln() + (-x).mul_add(x, poly)
}

/// `ln Φ(z)`, accurate to the fit's relative error across the whole line.
///
/// The lower tail (`z ≤ 0`) is `ln(erfc(−z/√2)/2)`, evaluated in log space by
/// [`ln_erfc_nonneg`], so `ln Φ(−40)` is about `−804.6` rather than the
/// `ln 0 = −∞` that `norm_cdf(z).ln()` returns. The upper half is
/// `ln(1 − erfc(z/√2)/2)` through `ln_1p`. `ln Φ(−∞) = −∞`, `ln Φ(+∞) = 0`.
#[must_use]
pub(crate) fn ln_norm_cdf(z: f64) -> f64 {
    let x = -z / SQRT_2;
    if x >= 0.0 {
        ln_erfc_nonneg(x) - LN_2
    } else {
        (-0.5 * ln_erfc_nonneg(-x).exp()).ln_1p()
    }
}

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
        log_diff(ln_norm_cdf(b), ln_norm_cdf(a))
    } else if a >= 0.0 {
        log_diff(ln_norm_cdf(-a), ln_norm_cdf(-b))
    } else {
        (-ln_norm_cdf(a).exp() - ln_norm_cdf(-b).exp()).ln_1p()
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
    use super::{erf, ln_norm_cdf, ln_norm_pdf, log_gauss_mass, log_sum_exp, norm_cdf, norm_ppf};

    /// The standard-normal density, recovered from its logarithm.
    fn norm_pdf(x: f64) -> f64 {
        ln_norm_pdf(x).exp()
    }

    #[test]
    fn erf_matches_known_values() {
        // Reference values of erf, to well within the A&S error bound.
        let cases = [
            (0.0, 0.0),
            (0.5, 0.520_499_877),
            (1.0, 0.842_700_792),
            (2.0, 0.995_322_265),
            (-1.0, -0.842_700_792),
        ];
        for (x, want) in cases {
            assert!((erf(x) - want).abs() < 1.5e-7, "erf({x}) = {}", erf(x));
        }
        assert!((erf(6.0) - 1.0).abs() < 1e-7);
        assert!((erf(-6.0) + 1.0).abs() < 1e-7);
    }

    #[test]
    fn norm_cdf_is_a_distribution() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-9);
        assert!((norm_cdf(-1.96) - 0.025).abs() < 1e-3);
        assert!((norm_cdf(1.96) - 0.975).abs() < 1e-3);
        // Monotone and bounded.
        let mut previous = 0.0;
        for k in -50..=50 {
            let c = norm_cdf(f64::from(k) / 10.0);
            assert!((0.0..=1.0).contains(&c));
            assert!(c >= previous - 1e-12, "cdf must not decrease");
            previous = c;
        }
    }

    #[test]
    fn norm_pdf_integrates_and_peaks_at_zero() {
        assert!((norm_pdf(0.0) - 0.398_942_28).abs() < 1e-7);
        // A coarse trapezoidal integral over [-6, 6] is ~1.
        let mut area = 0.0;
        let step = 0.001;
        let mut x = -6.0;
        while x < 6.0 {
            area += 0.5 * (norm_pdf(x) + norm_pdf(x + step)) * step;
            x += step;
        }
        assert!((area - 1.0).abs() < 1e-4, "area = {area}");
        // `ln_norm_pdf(0) = ln(1/√(2π))`.
        assert!((ln_norm_pdf(0.0) - (-0.5 * (2.0 * core::f64::consts::PI).ln())).abs() < 1e-12);
    }

    /// `norm_ppf` must invert `norm_cdf`, and stay finite at the extremes.
    #[test]
    fn ppf_inverts_cdf() {
        for k in 1..100 {
            let p = f64::from(k) / 100.0;
            let x = norm_ppf(p);
            assert!(x.is_finite());
            assert!(
                (norm_cdf(x) - p).abs() < 1e-3,
                "ppf/cdf mismatch at p = {p}"
            );
        }
        // Clamped, never infinite.
        assert!(norm_ppf(0.0).is_finite());
        assert!(norm_ppf(1.0).is_finite());
        assert!(norm_ppf(0.5).abs() < 1e-6, "median is 0");
    }

    /// `ln Φ` matches reference values (`SciPy`'s `log_ndtr`) to the fit's
    /// relative error, and stays finite where `Φ` itself underflows.
    #[test]
    fn ln_norm_cdf_matches_reference_values_and_never_underflows() {
        let cases = [
            (0.0, -core::f64::consts::LN_2),
            (-1.0, -1.841_021_645_009_264_4),
            (-5.0, -15.064_998_393_988_725),
            (-40.0, -804.608_442_013_754_5),
            (2.0, -0.023_012_909_328_963_493),
        ];
        for (z, want) in cases {
            let got = ln_norm_cdf(z);
            assert!(
                ((got - want) / want).abs() < 2e-7,
                "ln Φ({z}) = {got}, want {want}"
            );
        }
        assert_eq!(norm_cdf(-40.0), 0.0, "the linear CDF underflows here");
        assert!(ln_norm_cdf(-1e3).is_finite());
        assert_eq!(ln_norm_cdf(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(ln_norm_cdf(f64::INFINITY), 0.0);
    }

    /// The interval mass agrees with the CDF difference where that is well
    /// conditioned, with a fine-cell midpoint estimate where it cancels, and
    /// stays finite far in both tails.
    #[test]
    fn log_gauss_mass_is_accurate_in_every_branch() {
        // Wide, straddling zero, and one-tailed: the CDF difference is fine.
        for (a, b) in [(-1.0, 2.0), (-3.0, -1.0), (0.5, 4.0), (-0.6, 0.0)] {
            let direct = (norm_cdf(b) - norm_cdf(a)).ln();
            let got = log_gauss_mass(a, b);
            assert!((got - direct).abs() < 1e-5, "[{a}, {b}]: {got} vs {direct}");
        }
        // A cell far narrower than the CDF's resolution: the mass is the
        // density at the midpoint times the width, to second order.
        let (a, b) = (0.3_f64, 0.3 + 1e-9);
        let width = b - a;
        let midpoint = ln_norm_pdf(0.5f64.mul_add(width, a)) + width.ln();
        assert!((log_gauss_mass(a, b) - midpoint).abs() < 1e-9);
        // Near `Φ ≈ 1` the same cell's CDF difference is a few ULPs of `1`.
        let (a, b) = (5.0_f64, 5.0 + 1e-11);
        let width = b - a;
        let midpoint = ln_norm_pdf(0.5f64.mul_add(width, a)) + width.ln();
        assert!((log_gauss_mass(a, b) - midpoint).abs() < 1e-9);
        let direct = (norm_cdf(b) - norm_cdf(a)).ln();
        assert!(
            (direct - midpoint).abs() > 0.1,
            "the CDF difference is lost"
        );
        // Far tails, both sides, by symmetry.
        let low = log_gauss_mass(-50.0, -45.0);
        let high = log_gauss_mass(45.0, 50.0);
        assert!(low.is_finite() && (low - high).abs() < 1e-9 * low.abs());
        assert!((low - ln_norm_cdf(-45.0)).abs() < 1e-6 * low.abs());
        // Degenerate intervals are empty.
        assert_eq!(log_gauss_mass(1.0, 1.0), f64::NEG_INFINITY);
        assert_eq!(log_gauss_mass(2.0, 1.0), f64::NEG_INFINITY);
    }

    /// `log_sum_exp` equals the direct sum where that is representable, and
    /// survives terms whose exponentials under- or overflow.
    #[test]
    fn log_sum_exp_is_stable() {
        let terms = [-1.0_f64, 0.5, 2.0];
        let direct = terms.iter().map(|t| t.exp()).sum::<f64>().ln();
        assert!((log_sum_exp(terms.iter().copied()) - direct).abs() < 1e-14);
        let tiny = [-2000.0_f64, -2001.0];
        let got = log_sum_exp(tiny.iter().copied());
        assert!((got - (-2000.0 + (1.0 + (-1.0_f64).exp()).ln())).abs() < 1e-12);
        assert_eq!(log_sum_exp(core::iter::empty()), f64::NEG_INFINITY);
        assert_eq!(
            log_sum_exp([f64::NEG_INFINITY, 0.0].into_iter()),
            0.0,
            "a −∞ term contributes nothing"
        );
    }
}
