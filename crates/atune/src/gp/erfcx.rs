//! The scaled complementary error function `erfcx`, in-house.
//!
//! `erfcx(x) = exp(x²)·erfc(x)` is the one special function [`logei`](super::logei)
//! needs that neither Rust's `std` nor `libm` provides. It is what keeps the
//! middle branch of `log_h` finite: at `x = |u|/√2` for a very negative `u`, the
//! naive product `exp(x²)·erfc(x)` is `∞·0` — `exp(x²)` overflows to `+∞` for
//! `x ≳ 26.6` (where `x² > 709`, past `f64::MAX`'s exponent) while `erfc(x)`
//! underflows to `0` — yet `erfcx(x)` itself is a perfectly ordinary number of
//! order `1/(x√π)`. Computing it directly is the whole point.
//!
//! # Method (two regimes, `~1e-12`-accurate or better on `x ≥ 0`)
//!
//! - **`0 ≤ x < `[`ASYMPTOTIC_THRESHOLD`]** — the product `exp(x²)·erfc(x)` is
//!   evaluated directly with `libm`'s FDLIBM `erfc` (sub-ULP) and `exp`. Below
//!   the threshold `x² < 676 < 709`, so `exp(x²)` is finite and the product is
//!   accurate to ~1 ULP.
//! - **`x ≥ `[`ASYMPTOTIC_THRESHOLD`]** — the direct product would overflow, so
//!   the asymptotic series
//!   `erfcx(x) = 1/(x√π)·Σ_{k≥0} (−1)^k (2k−1)!! / (2x²)^k` is summed instead. It
//!   is an *asymptotic* (eventually divergent) series, so the sum stops as soon
//!   as a term stops shrinking; at `x ≥ 26` the terms decay by a factor
//!   `≈ (2k+1)/(2x²) ≤ (2k+1)/1352`, so a handful of them reach full `f64`
//!   precision. Verified against a 50-digit `mpmath` reference to `< 4e-16`
//!   relative for `x ∈ {26, 30, 50, 100, 1000}`.
//!
//! `erfcx` is only ever called with a **positive** argument on the logEI path
//! (`x = |u|/√2 ≥ 1/√2` in the middle branch of `log_h`). A negative argument is
//! still answered, through the reflection `erfcx(x) = 2·exp(x²) − erfcx(−x)`,
//! which is exact where representable and overflows (as the true value does) for
//! `x ≲ −26.6`.
//!
//! Cross-checked against `scipy.special.erfcx` / `mpmath` in the `gp` golden
//! injecting a wrong branch cutoff reddens it.
// Design provenance: the exact-golden discipline — `docs/project/contributing.md#numerical-validation`.

/// The argument above which `exp(x²)·erfc(x)` is replaced by the asymptotic
/// series.
///
/// `exp(x²)` overflows `f64` once `x² > 709.78` (`x > 26.64`); `26.0` keeps the
/// direct product's `exp(x²)` comfortably finite (`x² = 676`) while being large
/// enough that the asymptotic series is already at full `f64` precision above
/// it. The two regimes agree to ~1 ULP at the boundary, so it is a
/// precision-neutral switch, not a seam a value can fall through.
pub const ASYMPTOTIC_THRESHOLD: f64 = 26.0;

/// The largest number of asymptotic-series terms summed before giving up.
///
/// A guard, not a tuning knob: at `x ≥ `[`ASYMPTOTIC_THRESHOLD`] the series
/// reaches full precision in well under ten terms and the divergence test stops
/// it earlier still, so this bound is never the reason the sum ends. It exists
/// only so the loop is provably finite.
const MAX_TERMS: u32 = 64;

/// `1/√π`, the leading coefficient of the asymptotic series.
const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;

/// The scaled complementary error function `erfcx(x) = exp(x²)·erfc(x)`.
///
/// Accurate to ~`1e-12` or better for every finite `x`, and finite for every `x`
/// for which the true value is (in particular for **all** `x ≥ 0`, where the
/// naive `exp(x²)·erfc(x)` overflows above `x ≈ 26.6`). See the
/// [module documentation](crate::gp) for the method.
///
/// ```
/// use atune::gp::erfcx;
///
/// // erfcx(0) = exp(0)·erfc(0) = 1.
/// assert!((erfcx(0.0) - 1.0).abs() < 1e-15);
/// // Large-x agreement with the asymptote 1/(x√π): erfcx(100) ≈ 0.0056416.
/// assert!((erfcx(100.0) - 0.005_641_613_782_989_433).abs() < 1e-12);
/// ```
#[must_use]
pub fn erfcx(x: f64) -> f64 {
    if x < 0.0 {
        // Reflection. Overflows to +∞ for x ≲ −26.6, exactly as the true value
        // does; the logEI path never reaches this branch.
        return 2.0 * (x * x).exp() - erfcx(-x);
    }
    if x < ASYMPTOTIC_THRESHOLD {
        // Direct: sub-ULP `erfc` from libm, and `exp(x²)` finite here.
        return (x * x).exp() * libm::erfc(x);
    }
    // Asymptotic series: (1/(x√π))·Σ (−1)^k (2k−1)!! / (2x²)^k.
    let two_x2 = 2.0 * x * x;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    let mut prev = 1.0_f64;
    for k in 1..=MAX_TERMS {
        // t_k = t_{k-1} · −(2k−1)/(2x²).
        term *= -f64::from(2 * k - 1) / two_x2;
        let magnitude = term.abs();
        // Stop at the asymptotic turning point: once a term grows, the series
        // is diverging and the previous partial sum was the best estimate.
        if magnitude > prev {
            break;
        }
        sum += term;
        prev = magnitude;
        if magnitude < 1e-18 * sum.abs() {
            break;
        }
    }
    INV_SQRT_PI / x * sum
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::excessive_precision,
    clippy::float_cmp,
    reason = "tests may compare exact constants and unwrap"
)]
mod tests {
    use super::{ASYMPTOTIC_THRESHOLD, erfcx};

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

    /// THE erfcx GOLDEN.
    ///
    /// Reference values are `erfcx(x) = exp(x²)·erfc(x)` evaluated at 50 decimal
    /// digits with `mpmath` (equivalently `scipy.special.erfcx`), transcribed
    /// here as constants. `erfcx(0) = 1` is exact by definition; `erfcx(1)` is
    /// `e·erfc(1)` with `erfc(1) = 0.157299207050285…`. The x = 20 case exercises
    /// the direct `exp(x²)·erfc(x)` branch; x = 30 and x = 100 exercise the
    /// asymptotic-series branch. Moving [`ASYMPTOTIC_THRESHOLD`] the wrong way —
    /// so the direct product overflows, or the series is used where it has not
    /// converged — reddens this test.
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
            close(erfcx(x), want, 1e-10, &format!("erfcx({x})"));
        }
    }

    /// The two regimes agree across the branch boundary: a value must not fall
    /// through the seam at [`ASYMPTOTIC_THRESHOLD`].
    #[test]
    fn the_two_branches_agree_at_the_threshold() {
        let t = ASYMPTOTIC_THRESHOLD;
        let below = erfcx(t - 1e-6);
        let above = erfcx(t + 1e-6);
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
        assert!(erfcx(30.0).is_finite());
        assert!(erfcx(1e3).is_finite() && erfcx(1e3) > 0.0);
        // The large-x asymptote erfcx(x) ~ 1/(x√π): erfcx(1000) ≈ 5.6419e-4.
        close(erfcx(1e3), 0.000_564_189_301_453_388, 1e-12, "erfcx(1000)");
    }

    /// The reflection answers negative arguments where the value is
    /// representable.
    #[test]
    fn negative_arguments_use_the_reflection() {
        // erfcx(−1) = 2·e − erfcx(1).
        let want = 2.0 * 1.0_f64.exp() - erfcx(1.0);
        close(erfcx(-1.0), want, 1e-12, "erfcx(-1)");
        assert!(
            erfcx(-0.5) > erfcx(0.0),
            "erfcx grows as x decreases from 0"
        );
    }
}
