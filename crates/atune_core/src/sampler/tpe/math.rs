//! The small numerical toolkit TPE's Parzen estimators need.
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
//!
//! The systematic error in [`erf`] is irrelevant to TPE, whose acquisition is
//! a **ratio** `l(x) / g(x)` of densities built from the same approximation:
//! the bias cancels to first order, and the quality oracle
//! (`tpe::tests`) measures the end result empirically rather than trusting the
//! constants.

use core::f64::consts::{PI, SQRT_2};

/// The Gauss error function, via Abramowitz–Stegun 7.1.26.
///
/// A [`f64`]-total odd function: `erf(-x) == -erf(x)`, `erf(0) == 0`,
/// `erf(±∞) == ±1`. The maximum absolute error of the rational-times-exponential
/// form below is `1.5e-7`, which is far finer than any density ratio TPE acts
/// on.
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
/// `Φ(-∞) = 0`, `Φ(0) = 0.5`, `Φ(∞) = 1`.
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
#[allow(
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

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests may panic"
)]
mod tests {
    use super::{erf, ln_norm_pdf, norm_cdf, norm_ppf};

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
}
