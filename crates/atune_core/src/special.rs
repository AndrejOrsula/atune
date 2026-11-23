//! The standard-normal special functions, one copy for the whole workspace.
//!
//! TPE's Parzen estimators, the Wilcoxon pruner, and the facade's GP, CMA-ES
//! margin and PED-ANOVA importance all evaluate `Φ`, `ln Φ`, `ln φ` and `Φ⁻¹`
//! through these functions. They used to carry five copies of
//! three different approximations; the merge kept the most accurate one.
//! This module is a hidden cross-crate seam rather than supported API: the
//! facade's `atune::gp` re-exposes the documented subset.
//!
//! | Function | What it is | Accuracy |
//! |---|---|---|
//! | [`norm_cdf`] | `Φ(z) = ½·erfc(−z/√2)` | sub-ULP FDLIBM `erfc`; relative, so the lower tail keeps its digits |
//! | [`ln_norm_cdf`] | `ln Φ(z)`, finite where `Φ` underflows | as [`norm_cdf`], [`erfcx`] below `z = −1` |
//! | [`ln_norm_pdf`] | `ln φ(z) = −z²/2 − ½·ln(2π)` | exact up to rounding |
//! | [`norm_ppf`] | `Φ⁻¹(p)` | Acklam's rational approximation, relative error about `1.15e-9` |
//! | [`erfcx`] | `exp(x²)·erfc(x)` | about `1e-12` relative or better on `x ≥ 0` |
//!
//! `erf` and `erfc` are [`libm`]'s, a pure-Rust port of the FreeBSD/SunPro
//! FDLIBM routines (`s_erf.c`) that C's `erf`/`erfc` and so `SciPy` and Optuna
//! reduce to. They call no platform C library and compile for
//! `wasm32-unknown-unknown`; the surrounding `exp`, `ln` and `ln_1p` are
//! `std`'s, as everywhere else in the samplers, which is why the seeded digests
//! built on these functions are pinned per platform. Every function is pure,
//! total and NaN-free on non-NaN input, so no sampler decision reaches a panic
//! path.
use core::f64::consts::SQRT_2;

/// `½·ln(2π)`, the additive constant of [`ln_norm_pdf`].
pub const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// The argument above which [`erfcx`] sums its asymptotic series instead of
/// forming `exp(x²)·erfc(x)`.
///
/// `exp(x²)` overflows `f64` once `x² > 709.78` (`x > 26.64`); `26.0` keeps the
/// direct product's `exp(x²)` comfortably finite (`x² = 676`) while being large
/// enough that the asymptotic series is already at full `f64` precision above
/// it. The two regimes agree to about one ULP at the boundary, so it is a
/// precision-neutral switch, not a seam a value can fall through.
pub const ERFCX_ASYMPTOTIC_THRESHOLD: f64 = 26.0;

/// The largest number of asymptotic-series terms [`erfcx`] sums.
///
/// A guard, not a tuning knob: above [`ERFCX_ASYMPTOTIC_THRESHOLD`] the series
/// reaches full precision, and the convergence test stops it, in well under ten
/// terms, so this bound only makes the loop provably finite.
const ERFCX_MAX_TERMS: u32 = 64;

/// `1/√π`, the leading coefficient of the asymptotic series.
const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;

/// The standard-normal cumulative distribution `Φ(z) = ½·erfc(−z/√2)`.
///
/// The `erfc` spelling (rather than `½·(1 + erf(z/√2))`) keeps full relative
/// precision in the lower tail down to the subnormal range. Monotone, with
/// `Φ(−∞) = 0`, `Φ(0) = ½` and `Φ(+∞) = 1` exactly; NaN maps to NaN.
#[must_use]
pub fn norm_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z / SQRT_2)
}

/// `ln Φ(z)`, the log standard-normal CDF, finite deep into the lower tail.
///
/// Three branches keep full relative precision: `ln(1 − ½·erfc(z/√2))`
/// through `ln_1p` for `z > 0`, `ln(½·erfc(−z/√2))` on `(−1, 0]`, and for
/// `z ≤ −1` the scaled form `ln(½·erfcx(−z/√2)) − z²/2`, which stays finite
/// where `Φ(z)` itself underflows to `0` (below `z ≈ −38`). The counterpart of
/// `torch.special.log_ndtr` and `SciPy`'s `log_ndtr`. `ln Φ(−∞) = −∞`,
/// `ln Φ(+∞) = 0`; NaN maps to NaN.
#[must_use]
pub fn ln_norm_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if z > 0.0 {
        (-0.5 * libm::erfc(z / SQRT_2)).ln_1p()
    } else if z > -1.0 {
        (0.5 * libm::erfc(-z / SQRT_2)).ln()
    } else {
        (0.5 * erfcx(-z / SQRT_2)).ln() - 0.5 * z * z
    }
}

/// `ln φ(z) = −z²/2 − ½·ln(2π)`, the log standard-normal density, computed
/// without the round trip through `exp` so it stays exact deep in the tails.
#[must_use]
pub fn ln_norm_pdf(z: f64) -> f64 {
    (-0.5 * z).mul_add(z, -HALF_LN_2PI)
}

/// The inverse standard-normal CDF `Φ⁻¹(p)`, via Acklam's algorithm.
///
/// Defined for `p ∈ (0, 1)`; the argument is clamped into
/// `[1e-15, 1 − 1e-15]` first, so the function is **total** and never returns
/// `±∞` or NaN for a non-NaN `p`. Relative error is about `1.15e-9` across the
/// open interval, ample for drawing truncated-normal samples by inversion and
/// for the CMA-ES margin's quantiles (`Φ⁻¹(1 − p) = −Φ⁻¹(p)`).
#[must_use]
#[expect(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    reason = "these are the published Acklam coefficients, verbatim; regrouping or truncating their digits would obscure that"
)]
pub fn norm_ppf(p: f64) -> f64 {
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

/// The scaled complementary error function `erfcx(x) = exp(x²)·erfc(x)`.
///
/// What keeps [`ln_norm_cdf`] and the GP's `log_h` finite: at a large `x` the
/// naive product is `∞·0` (`exp(x²)` overflows above `x ≈ 26.6` while
/// `erfc(x)` underflows), yet `erfcx(x)` is an ordinary number of order
/// `1/(x√π)`.
///
/// - **`0 ≤ x <` [`ERFCX_ASYMPTOTIC_THRESHOLD`]**: the product
///   `exp(x²)·erfc(x)` directly, with the sub-ULP FDLIBM `erfc`; `x² < 676`,
///   so `exp(x²)` is finite.
/// - **`x ≥` [`ERFCX_ASYMPTOTIC_THRESHOLD`]**: the asymptotic series
///   `1/(x√π)·Σ_{k≥0} (−1)^k (2k−1)!! / (2x²)^k`, stopped as soon as a term
///   stops shrinking (it eventually diverges). The terms decay by about
///   `(2k+1)/(2x²) ≤ (2k+1)/1352`, so a handful reach full `f64` precision;
///   verified against a 50-digit `mpmath` reference to `< 4e-16` relative for
///   `x ∈ {26, 30, 50, 100, 1000}`.
/// - **`x < 0`**: the reflection `erfcx(x) = 2·exp(x²) − erfcx(−x)`, exact
///   where representable and overflowing (as the true value does) for
///   `x ≲ −26.6`. The `ln Φ` and `log_h` paths only pass `x ≥ 1/√2`.
///
/// Accurate to about `1e-12` relative or better for every finite `x` whose
/// true value is finite.
#[must_use]
pub fn erfcx(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 * (x * x).exp() - erfcx(-x);
    }
    if x < ERFCX_ASYMPTOTIC_THRESHOLD {
        return (x * x).exp() * libm::erfc(x);
    }
    // Asymptotic series: (1/(x√π))·Σ (−1)^k (2k−1)!! / (2x²)^k.
    let two_x2 = 2.0 * x * x;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    // Above the threshold the terms shrink until k ≈ x² ≥ 676, past
    // `ERFCX_MAX_TERMS`, so the series never reaches its divergent tail and
    // needs no turning-point stop.
    for k in 1..=ERFCX_MAX_TERMS {
        // t_k = t_{k-1} · −(2k−1)/(2x²).
        term *= -f64::from(2 * k - 1) / two_x2;
        sum += term;
        if term.abs() < 1e-18 * sum.abs() {
            break;
        }
    }
    INV_SQRT_PI / x * sum
}

#[cfg(test)]
#[expect(
    clippy::excessive_precision,
    reason = "the erfcx goldens pin full-precision mpmath constants"
)]
mod tests {
    use super::ERFCX_ASYMPTOTIC_THRESHOLD;
    use core::f64::consts;

    /// The rounding allowance for a function of `z` whose argument passes
    /// through one rounded `z/√2`: that error grows the result's relative error
    /// by about `z²·ε`, so the bound is `4ε·(1 + z²)`.
    fn bound(z: f64) -> f64 {
        4.0 * f64::EPSILON * z.mul_add(z, 1.0)
    }

    /// Bitwise equality, which also tells `0.0` from `-0.0`.
    fn same(got: f64, want: f64) -> bool {
        got.to_bits() == want.to_bits()
    }

    /// Assert `got` is within `tol` (absolute, plus a relative allowance for
    /// large magnitudes) of `want`.
    fn close(got: f64, want: f64, tol: f64, what: &str) {
        let bound = tol + tol * want.abs();
        assert!(
            (got - want).abs() <= bound,
            "{what}: got {got:.18e}, want {want:.18e}, |diff| {:.3e} > {bound:.3e}",
            (got - want).abs()
        );
    }

    /// `Φ` matches 60-digit `mpmath` `ncdf` in **relative** terms across the
    /// line, so the lower tail keeps its significant digits down to
    /// `Φ(−37) ≈ 5.7e-300`. An absolute-error approximation (A&S 7.1.26,
    /// `1.5e-7`) or a fractional-error fit (Numerical Recipes `erfcc`,
    /// `1.2e-7`) fails this by orders of magnitude.
    #[test]
    fn norm_cdf_matches_the_reference_in_relative_terms() {
        let cases = [
            (-37.0, 5.725_571_222_524_577e-300),
            (-30.0, 4.906_713_927_148_187e-198),
            (-20.0, 2.753_624_118_606_233_7e-89),
            (-10.0, 7.619_853_024_160_525e-24),
            (-5.0, 2.866_515_718_791_939e-7),
            (-3.0, 0.001_349_898_031_630_094_6),
            (-1.5, 0.066_807_201_268_858_07),
            (-1.0, 0.158_655_253_931_457_05),
            (-0.5, 0.308_537_538_725_986_9),
            (0.0, 0.5),
            (0.5, 0.691_462_461_274_013_1),
            (1.0, 0.841_344_746_068_542_9),
            (2.0, 0.977_249_868_051_820_8),
            (5.0, 0.999_999_713_348_428_1),
            (8.0, 0.999_999_999_999_999_3),
        ];
        for (z, want) in cases {
            let got = super::norm_cdf(z);
            let relative = ((got - want) / want).abs();
            assert!(
                relative <= bound(z),
                "Φ({z}) = {got:e}, want {want:e}, relative {relative:e}"
            );
        }
    }

    /// `Φ` is total: exact limits at `±∞`, NaN in, NaN out, monotone.
    #[test]
    fn norm_cdf_has_exact_limits_and_is_monotone() {
        assert!(same(super::norm_cdf(f64::NEG_INFINITY), 0.0));
        assert!(same(super::norm_cdf(f64::INFINITY), 1.0));
        assert!(same(super::norm_cdf(0.0), 0.5));
        assert!(super::norm_cdf(f64::NAN).is_nan());
        let mut previous = 0.0;
        for k in -400..=400 {
            let c = super::norm_cdf(f64::from(k) / 40.0);
            assert!(c >= previous, "Φ must not decrease at {k}/40");
            previous = c;
        }
    }

    /// `ln Φ` matches `mpmath`'s `ln ncdf` (`log1p(−ncdf(−z))` in the upper
    /// tail) in relative terms through all three branches, and stays finite
    /// far below the `z ≈ −38` where `Φ` itself underflows.
    #[test]
    fn ln_norm_cdf_matches_the_reference_in_every_branch() {
        let cases = [
            (-1000.0, -500_007.826_694_812_16),
            (-100.0, -5_005.524_208_694_205),
            (-40.0, -804.608_442_013_753_8),
            (-37.0, -689.030_585_576_890_6),
            (-10.0, -53.231_285_150_512_47),
            (-5.0, -15.064_998_393_988_725),
            (-1.0, -1.841_021_645_009_263_6),
            (-0.999, -1.839_496_910_164_778),
            (-0.5, -1.175_911_761_593_618_5),
            (-1e-3, -0.693_945_383_466_965_2),
            (0.0, -consts::LN_2),
            (1e-3, -0.692_349_614_272_688_3),
            (1.0, -0.172_753_779_023_449_88),
            (3.0, -0.001_350_809_964_748_193_8),
            (8.0, -6.220_960_574_271_786e-16),
            (20.0, -2.753_624_118_606_233_7e-89),
        ];
        for (z, want) in cases {
            let got = super::ln_norm_cdf(z);
            let relative = ((got - want) / want).abs();
            assert!(
                relative <= bound(z),
                "ln Φ({z}) = {got:e}, want {want:e}, relative {relative:e}"
            );
        }
        assert!(
            same(super::norm_cdf(-40.0), 0.0),
            "the linear CDF underflows here"
        );
        assert!(same(
            super::ln_norm_cdf(f64::NEG_INFINITY),
            f64::NEG_INFINITY
        ));
        assert!(super::ln_norm_cdf(f64::INFINITY).abs() < f64::MIN_POSITIVE);
        assert!(super::ln_norm_cdf(f64::NAN).is_nan());
    }

    /// Each `ln Φ` branch is exactly its documented formula on its documented
    /// interval, `−1` and `0` included: the branches are equally accurate, so
    /// only the bits show which one ran, and seeded TPE and GP traces depend on
    /// them.
    #[test]
    fn ln_norm_cdf_takes_the_documented_branch_on_each_interval() {
        use core::f64::consts::SQRT_2;
        let upper = |z: f64| (-0.5 * libm::erfc(z / SQRT_2)).ln_1p();
        let middle = |z: f64| (0.5 * libm::erfc(-z / SQRT_2)).ln();
        let lower = |z: f64| (0.5 * super::erfcx(-z / SQRT_2)).ln() - 0.5 * z * z;
        for k in 1..=64 {
            let step = f64::from(k) / 64.0;
            let z = 0.987_654_321 * step;
            assert!(same(super::ln_norm_cdf(z), upper(z)), "upper branch at {z}");
            assert!(
                same(super::ln_norm_cdf(-z), middle(-z)),
                "middle branch at {}",
                -z
            );
            let z = -1.0 - 3.210_987_654 * step;
            assert!(same(super::ln_norm_cdf(z), lower(z)), "lower branch at {z}");
        }
        assert!(same(super::ln_norm_cdf(0.0), middle(0.0)));
        assert!(same(super::ln_norm_cdf(-1.0), lower(-1.0)));
    }

    /// `ln φ` is the exact closed form up to rounding.
    #[test]
    fn ln_norm_pdf_matches_the_reference() {
        let cases = [
            (-40.0, -800.918_938_533_204_7),
            (-3.0, -5.418_938_533_204_673),
            (0.0, -0.918_938_533_204_672_8),
            (0.7, -1.163_938_533_204_672_8),
            (1e3, -500_000.918_938_533_2),
        ];
        for (z, want) in cases {
            let got = super::ln_norm_pdf(z);
            assert!(
                ((got - want) / want).abs() <= 2.0 * f64::EPSILON,
                "ln φ({z}) = {got}, want {want}"
            );
        }
    }

    /// `Φ⁻¹` matches `mpmath` (`√2·erfinv(2p − 1)`) to Acklam's relative error
    /// on every branch, is odd about `½`, and is finite at `0` and `1`.
    #[test]
    fn norm_ppf_matches_the_reference_on_every_branch() {
        let cases = [
            (1e-15, -7.941_345_326_170_997),
            (1e-10, -6.361_340_902_404_057),
            (1e-5, -4.264_890_793_922_825),
            (0.01, -2.326_347_874_040_841),
            (0.024_25, -1.972_961_051_311_885),
            (0.1, -1.281_551_565_544_600_4),
            (0.3, -0.524_400_512_708_040_8),
            (0.5, 0.0),
            (0.75, 0.674_489_750_196_081_7),
            (0.975_75, 1.972_961_051_311_885),
            (0.99, 2.326_347_874_040_840_8),
            (1.0 - 1e-10, 6.361_340_889_697_422),
        ];
        for (p, want) in cases {
            let got = super::norm_ppf(p);
            assert!(
                (got - want).abs() <= 1.2e-9 * want.abs(),
                "Φ⁻¹({p}) = {got}, want {want}"
            );
        }
        // Both break points belong to the central branch. The tail formula is
        // just as accurate there (`−1.972_961_053_530_962` against `mpmath`'s
        // `−1.972_961_051_311_885`), so only the bits tell them apart.
        assert!(same(super::norm_ppf(0.024_25), -1.972_961_049_084_871_2));
        assert!(same(
            super::norm_ppf(1.0 - 0.024_25),
            1.972_961_049_084_871_2
        ));
        assert!(same(super::norm_ppf(0.0), super::norm_ppf(1e-15)));
        assert!(same(super::norm_ppf(1.0), super::norm_ppf(1.0 - 1e-15)));
        assert!(super::norm_ppf(1.0).is_finite() && super::norm_ppf(0.0).is_finite());
        // Dyadic `p`, so `1 − p` and `1 − (1 − p)` are exact.
        for p in [0.5_f64.powi(40), 0.015_625, 0.125, 0.375] {
            assert!(
                same(super::norm_ppf(1.0 - p), -super::norm_ppf(p)),
                "Φ⁻¹ is odd about ½ at {p}"
            );
        }
    }

    /// THE erfcx GOLDEN (moved from `atune::gp` with the implementation).
    ///
    /// Reference values are `erfcx(x) = exp(x²)·erfc(x)` evaluated at 50 decimal
    /// digits with `mpmath` (equivalently `scipy.special.erfcx`), transcribed
    /// here as constants. `erfcx(0) = 1` is exact by definition; `erfcx(1)` is
    /// `e·erfc(1)` with `erfc(1) = 0.157299207050285…`. The x = 20 case exercises
    /// the direct `exp(x²)·erfc(x)` branch; x = 30 and x = 100 exercise the
    /// asymptotic-series branch. Moving [`ERFCX_ASYMPTOTIC_THRESHOLD`] the wrong
    /// way — so the direct product overflows, or the series is used where it has
    /// not converged — reddens this test.
    #[test]
    fn erfcx_matches_the_reference_to_1e_10() {
        // (x, erfcx(x) from mpmath at 50 dps)
        let cases: &[(f64, f64)] = &[
            (0.0, 1.0),
            (0.5, 0.615_690_344_192_925_87),
            (1.0, 0.427_583_576_155_807_00),
            (2.0, 0.255_395_676_310_505_74),
            (5.0, 0.110_704_637_733_068_63),
            (20.0, 0.028_174_348_741_051_319),  // direct branch
            (30.0, 0.018_795_888_861_416_751),  // asymptotic branch
            (100.0, 0.005_641_613_782_989_433), // asymptotic branch
        ];
        for &(x, want) in cases {
            close(super::erfcx(x), want, 1e-10, &format!("erfcx({x})"));
        }
    }

    /// The two regimes agree across the branch boundary: a value must not fall
    /// through the seam at [`ERFCX_ASYMPTOTIC_THRESHOLD`].
    #[test]
    fn the_two_erfcx_branches_agree_at_the_threshold() {
        let t = ERFCX_ASYMPTOTIC_THRESHOLD;
        let below = super::erfcx(t - 1e-6);
        let above = super::erfcx(t + 1e-6);
        // The two evaluations straddle the switch; erfcx is smooth there, so
        // they differ only by the derivative times 2e-6 (~1.6e-9), never by a
        // branch discontinuity.
        assert!(
            (below - above).abs() < 1e-7,
            "discontinuity at the branch boundary: {below} vs {above}"
        );
    }

    /// The direct product overflows where `erfcx` must not: the whole reason the
    /// asymptotic branch exists.
    #[test]
    fn erfcx_is_finite_where_the_naive_product_overflows() {
        // exp(30²) = exp(900) is +∞ in f64, yet erfcx(30) ≈ 0.0188.
        assert!((30.0_f64 * 30.0).exp().is_infinite());
        assert!(super::erfcx(30.0).is_finite());
        assert!(super::erfcx(1e3).is_finite() && super::erfcx(1e3) > 0.0);
        // The large-x asymptote erfcx(x) ~ 1/(x√π): erfcx(1000) ≈ 5.6419e-4.
        close(
            super::erfcx(1e3),
            0.000_564_189_301_453_388,
            1e-12,
            "erfcx(1000)",
        );
    }

    /// The reflection answers negative arguments where the value is
    /// representable.
    #[test]
    fn negative_erfcx_arguments_use_the_reflection() {
        // erfcx(−1) = 2·e − erfcx(1).
        let want = 2.0 * 1.0_f64.exp() - super::erfcx(1.0);
        close(super::erfcx(-1.0), want, 1e-12, "erfcx(-1)");
        // 40-digit mpmath `exp(x²)·erfc(x)`, off `x = −1` (where `x²` is also
        // `x / x`) and into the region where `2·exp(x²)` dominates.
        for (x, want) in [
            (-0.5, 1.952_360_489_182_557_1),
            (-3.0, 16_205.988_853_999_587),
            (-10.0, 5.376_234_283_632_270_9e43),
        ] {
            close(super::erfcx(x), want, 1e-14, "erfcx(x < 0)");
        }
        assert!(
            super::erfcx(-0.5) > super::erfcx(0.0),
            "erfcx grows as x decreases from 0"
        );
    }
}
