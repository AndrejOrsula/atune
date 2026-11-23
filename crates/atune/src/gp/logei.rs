//! Log Expected Improvement — the numerically-stable acquisition (the mandate).
//!
//! Expected Improvement is the standard Bayesian-optimization acquisition:
//! `EI(x) = σ·h(u)`, where `h(u) = φ(u) + u·Φ(u)`, `φ`/`Φ` are the standard
//! normal pdf/cdf, and `u` is the standardized improvement of the GP posterior
//! `N(μ, σ²)` over the incumbent `f*`. Maximizing `EI` is maximizing
//! `log EI = ln σ + log h(u)`, and it is `log h` — not `EI` — that must be
//! computed, because **`h(u)` underflows to exactly `0` for `u ≲ −10`** (a
//! configuration much worse than the incumbent), so a naive `ln(EI)` is `ln(0) =
//! −∞` and the acquisition optimizer gets **zero gradient in exactly the
//! low-improvement regions that dominate a real search at scale**. The stable
//! analytic form (Ament et al. 2023, *Unexpected Improvements to Expected
//! Improvement for Bayesian Optimization*, `BoTorch`'s default) keeps `log h`
//! finite there.
//!
//! # `log_h`, in three branches
//!
//! ```text
//! if u > -1:                  h = φ(u) + u·Φ(u);  ln(h)                      (safe)
//! else if u > NEG_INV_SQRT_EPS: log_phi(u) + log1mexp(ln(erfcx(-u/√2)·|u|) + ½ln(π/2))   (middle)
//! else:                        log_phi(u) + (-2·ln|u|)                        (asymptote)
//! ```
//!
//! - **safe** (`u > -1`) — `h(u)` is `Θ(1)`, so `ln(φ(u) + u·Φ(u))` is evaluated
//!   directly.
//! - **middle** (`-1e6 < u ≤ -1`) — `h(u)` is tiny but positive. Writing
//!   `h(u) = φ(u)·(1 − |u|·√(π/2)·erfcx(|u|/√2))` (an exact identity via
//!   `Φ(u)/φ(u) = √(π/2)·erfcx(-u/√2)` for `u < 0`) turns the catastrophic
//!   cancellation in `φ(u) + u·Φ(u)` into a `log1mexp` of a well-conditioned
//!   quantity. This is the branch that needs the in-house
//!   [`erfcx`], and the branch that keeps `log_h(-1000) ≈ -500014`
//!   finite where `EI` itself underflows to `0`.
//! - **asymptote** (`u ≤ -1e6`, [`NEG_INV_SQRT_EPS`]) — `h(u) ~ φ(u)/u²`, so
//!   `log_h ≈ log φ(u) − 2·ln|u|`; the `erfcx` term has by then rounded to a
//!   quantity `log1mexp` cannot resolve, and the closed-form asymptote is exact
//!   to `f64`.
//!
//! `log1mexp(x) = ln(1 − eˣ)` for `x < 0` uses Mächler's (2012) two-branch form,
//! and `log_phi(u) = ln φ(u) = -u²/2 - ½ln(2π)`.
//!
//! # Direction
//!
//! `u = (μ − f*)/σ` when **maximizing** (improvement is `μ` above the best) and
//! `u = (f* − μ)/σ` when **minimizing** (improvement is `μ` below the best),
//! with `f*` the best observed objective. Everything here operates in whatever
//! space the caller standardized into — GP-EI works in the GP's zero-mean
//! unit-variance target space, where an overall objective-scale factor drops out
//! of every `argmax` (it adds the same `ln(scale)` to every candidate's
//! `log EI`).
//!
//! Cross-checked against a 60-digit `mpmath` evaluation of `ln(φ(u) + u·Φ(u))` in
//! the `gp` golden: injecting the classic
//! errors — the wrong sign of `u`, a dropped `ln σ`, or `ln(naive EI)` — reddens
//! it, and the golden confirms `EI` underflows to exactly `0` at `u ≈ -1000`
//! while `log_h` stays finite.
// Design provenance: the exact-golden discipline — `docs/project/contributing.md#numerical-validation`.

use atune_core::special;
use atune_core::study::Direction;
use std::f64::consts;

/// `½·ln(2π)`, the additive constant of `ln φ`.
pub const HALF_LN_2PI: f64 = special::HALF_LN_2PI;

/// The argument above which [`erfcx`] replaces `exp(x²)·erfc(x)` by its
/// asymptotic series.
///
/// `exp(x²)` overflows `f64` once `x² > 709.78` (`x > 26.64`); `26.0` keeps the
/// direct product's `exp(x²)` comfortably finite (`x² = 676`) while being large
/// enough that the asymptotic series is already at full `f64` precision above
/// it. The two regimes agree to ~1 ULP at the boundary, so it is a
/// precision-neutral switch, not a seam a value can fall through.
pub const ASYMPTOTIC_THRESHOLD: f64 = special::ERFCX_ASYMPTOTIC_THRESHOLD;
/// `½·ln(π/2)`, the additive constant of the middle branch's `erfcx` term.
pub const HALF_LN_PI_2: f64 = 0.225_791_352_644_727_4;
/// `√2`.
const SQRT2: f64 = consts::SQRT_2;
/// `ln 2`, the split point of [`log1mexp`].
const LN2: f64 = consts::LN_2;

/// The lower edge of the middle branch: below it, the `erfcx` term has rounded
/// away and `log_h` uses the closed-form asymptote `log φ(u) − 2·ln|u|`.
///
/// `-1e6` follows the reference (Ament et al. 2023 / BoTorch): by `u = -1e6` the
/// `log1mexp` argument is within a rounding of `0`, so the middle branch loses
/// all precision, while the asymptote `h(u) ~ φ(u)/u²` is already exact to `f64`.
pub const NEG_INV_SQRT_EPS: f64 = -1e6;

/// The scaled complementary error function `erfcx(x) = exp(x²)·erfc(x)`.
///
/// The one special function [`log_h`] needs that neither Rust's `std` nor
/// `libm` provides: at `x = |u|/√2` for a very negative `u` the naive product
/// is `∞·0` (`exp(x²)` overflows above `x ≈ 26.6` while `erfc(x)` underflows),
/// yet `erfcx(x)` is an ordinary number of order `1/(x√π)`. Below
/// [`ASYMPTOTIC_THRESHOLD`] it is the direct product with `libm`'s sub-ULP
/// FDLIBM `erfc`; above, the asymptotic series
/// `1/(x√π)·Σ (−1)^k (2k−1)!! / (2x²)^k`, stopped once a term stops shrinking;
/// a negative `x` uses the reflection `2·exp(x²) − erfcx(−x)`. Accurate to
/// ~`1e-12` or better for every finite `x` whose true value is finite. The
/// implementation is `atune_core`'s shared one.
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
    special::erfcx(x)
}

/// `ln φ(u)`, the log standard-normal density: `-u²/2 - ½·ln(2π)`.
#[must_use]
pub fn log_std_normal_pdf(u: f64) -> f64 {
    special::ln_norm_pdf(u)
}

/// `Φ(u)`, the standard-normal cdf, via `libm`'s `erfc`: `½·erfc(-u/√2)`.
#[must_use]
pub fn std_normal_cdf(u: f64) -> f64 {
    special::norm_cdf(u)
}

/// `ln Φ(z)`, the log standard-normal cdf, finite deep into the lower tail.
///
/// The constrained acquisition's log probability of feasibility (Optuna's
/// `LogPI`, `torch.special.log_ndtr`, in `optuna/_gp/acqf.py`). Three branches
/// keep full relative precision: `ln(1 − Φ(−z))` through `ln_1p` for `z > 0`,
/// `ln(½·erfc(−z/√2))` on `(−1, 0]`, and for `z ≤ −1` the scaled form
/// `ln(½·erfcx(−z/√2)) − z²/2`, which stays finite where `Φ(z)` itself
/// underflows to `0` (below `z ≈ −38`).
///
/// ```
/// use atune::gp::{log_std_normal_cdf, std_normal_cdf};
///
/// assert!((log_std_normal_cdf(0.0) - 0.5_f64.ln()).abs() < 1e-15);
/// assert!((log_std_normal_cdf(1.5) - std_normal_cdf(1.5).ln()).abs() < 1e-14);
/// // Φ(−40) underflows, its logarithm does not: ≈ −804.608.
/// assert_eq!(std_normal_cdf(-40.0), 0.0);
/// assert!((log_std_normal_cdf(-40.0) + 804.608_442_013_753_8).abs() < 1e-9);
/// ```
#[must_use]
pub fn log_std_normal_cdf(z: f64) -> f64 {
    special::ln_norm_cdf(z)
}

/// `ln(1 − eˣ)` for `x < 0` (Mächler 2012).
///
/// Splits at `-ln 2` so that each side keeps full precision: nearer `0` the
/// `-expm1` form dominates, further out the `ln1p(-exp)` form does. Returns
/// `f64::NEG_INFINITY` at `x = 0` (`ln(1 − 1) = ln 0`) and is only defined for
/// `x ≤ 0`; a positive `x` (where `1 − eˣ < 0`) yields `NaN`, which the callers
/// never produce because the middle branch's argument is `ln(h/φ) < 0` by
/// construction.
#[must_use]
pub fn log1mexp(x: f64) -> f64 {
    if x > -LN2 {
        (-x.exp_m1()).ln()
    } else {
        (-x.exp()).ln_1p()
    }
}

/// `log h(u) = ln(φ(u) + u·Φ(u))`, evaluated stably in three branches.
///
/// Monotonically increasing in `u` — `h'(u) = Φ(u) > 0` — which is the property
/// the acquisition `argmax` rests on, and finite across the whole regime a GP
/// posterior can produce, including the very-negative one where
/// `φ(u) + u·Φ(u)` underflows to `0`.
///
/// It is **not** finite for every finite `u`: `log h(u) ≈ -u²/2` for very
/// negative `u`, so past `|u| ≈ 1.34e154` the *true* value is smaller than
/// `f64::MIN` and the result saturates to `-∞`. That is a limit of the type, not
/// of this evaluation — no `f64` can hold `log h(-1e300) ≈ -5e599` — and the
/// saturation is order-preserving rather than wrong. The acquisition never
/// reaches it: `u = improvement/σ` with `σ = √(k(x*,x*) − vᵀv)`, and that
/// difference is either exactly `0` (which [`log_ei`] answers with the `-∞`
/// sentinel before dividing) or at least an ULP of the signal variance, which
/// bounds `|u|` far below the saturation point.
///
/// See the [module documentation](crate::gp) for the branches and the
/// identities.
///
/// ```
/// use atune::gp::log_h;
///
/// // Safe branch: log_h(1) = ln(φ(1) + Φ(1)) ≈ 0.0800262.
/// assert!((log_h(1.0) - 0.080_026_218_849_306_94).abs() < 1e-12);
/// // Very-negative: h(-1000) underflows to 0, but log_h stays finite.
/// assert!(log_h(-1000.0).is_finite());
/// ```
#[must_use]
pub fn log_h(u: f64) -> f64 {
    if u > -1.0 {
        // Safe: h(u) is Θ(1). φ(u) = exp(log φ(u)).
        let h = log_std_normal_pdf(u).exp() + u * std_normal_cdf(u);
        h.ln()
    } else if u > NEG_INV_SQRT_EPS {
        // Middle: h(u) = φ(u)·(1 − |u|·√(π/2)·erfcx(|u|/√2)); for u ≤ -1 the
        // parenthesized quantity is in (0, 1), so its log is a valid log1mexp.
        // `-u = |u|` here, so erfcx sees a positive argument ≥ 1/√2.
        let inner = (special::erfcx(-u / SQRT2) * u.abs()).ln() + HALF_LN_PI_2;
        log_std_normal_pdf(u) + log1mexp(inner)
    } else {
        // Asymptote: h(u) ~ φ(u)/u², so log_h ~ log φ(u) − 2·ln|u|.
        (-2.0_f64).mul_add(u.abs().ln(), log_std_normal_pdf(u))
    }
}

/// `log EI = ln σ + log_h(u)` for a posterior `N(mean, σ²)` against incumbent
/// `best`, directed by `direction`.
///
/// Returns [`f64::NEG_INFINITY`] when `sigma ≤ 0` (a point the GP already knows
/// exactly offers no improvement in expectation, and its `log EI` is `-∞`),
/// which is a legal, finite-comparable sentinel for the acquisition `argmax`.
/// See the [module documentation](crate::gp) for the direction convention.
///
/// ```
/// use atune::gp::log_ei;
/// use atune::study::Direction;
///
/// // Maximizing, posterior mean 1 above the best, unit sigma: u = 1.
/// let lei = log_ei(1.0, 1.0, 0.0, Direction::Maximize);
/// assert!((lei - 0.080_026_218_849_306_94).abs() < 1e-12);
/// ```
#[must_use]
pub fn log_ei(mean: f64, sigma: f64, best: f64, direction: Direction) -> f64 {
    if !sigma.is_finite() || sigma <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let improvement = match direction {
        Direction::Maximize => mean - best,
        Direction::Minimize => best - mean,
    };
    let u = improvement / sigma;
    sigma.ln() + log_h(u)
}

#[cfg(test)]
#[expect(
    clippy::excessive_precision,
    reason = "tests pin full-precision reference constants"
)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::{HALF_LN_2PI, NEG_INV_SQRT_EPS};
    use atune_core::study::Direction;
    use std::f64::consts;

    fn close(got: f64, want: f64, tol: f64, what: &str) {
        let bound = tol + tol * want.abs();
        assert!(
            (got - want).abs() <= bound,
            "{what}: got {got:.18e}, want {want:.18e}, |diff| {:.3e} > {bound:.3e}",
            (got - want).abs()
        );
    }

    /// THE logEI GOLDEN.
    ///
    /// Reference `log_h(u) = ln(φ(u) + u·Φ(u))` at 60 decimal digits with
    /// `mpmath`, transcribed as constants. The cases span all three branches:
    /// safe (`u > -1`), middle (`-1e6 < u ≤ -1`, which uses `erfcx`), and the
    /// asymptote (`u ≤ -1e6`). `u = -1` sits on the boundary and exercises the
    /// middle branch. The very-negative `u = -1000` case is the whole point of
    /// the mandate — see [`naive_ei_underflows_where_logei_stays_finite`].
    #[test]
    fn log_h_matches_the_reference_across_all_three_branches() {
        // (u, log_h(u) from mpmath at 60 dps)
        let cases: &[(f64, f64)] = &[
            (3.0, 1.098_739_665_327_71),        // safe
            (1.0, 0.080_026_218_849_306_94),    // safe
            (0.5, -0.359_827_683_745_063_82),   // safe
            (-0.5, -1.620_516_264_387_319_9),   // safe (u > -1)
            (-1.0, -2.485_121_025_712_641_3),   // middle (u = -1, not > -1)
            (-2.0, -4.768_783_523_917_114_2),   // middle
            (-5.0, -16.744_301_162_660_990),    // middle (erfcx)
            (-8.0, -37.122_364_261_692_633),    // middle (erfcx)
            (-1000.0, -500_014.734_452_091_16), // middle, deep in the tail
        ];
        for &(u, want) in cases {
            close(super::log_h(u), want, 1e-9, &format!("log_h({u})"));
        }

        // Third branch (u ≤ -1e6): the value is ~-5e11, so assert relatively.
        // mpmath: log_h(-2e6) = -2.000000000029940e12.
        close(
            super::log_h(-2e6),
            -2.000_000_000_029_940e12,
            1e-12,
            "log_h(-2e6)",
        );
        // Continuity across the -1e6 cutoff (middle vs asymptote): the two forms
        // agree to a rounding, which is why -1e6 is a sound switch point.
        let middle = super::log_h(NEG_INV_SQRT_EPS + 0.1);
        let asymptote = super::log_h(NEG_INV_SQRT_EPS - 0.1);
        assert!(
            (middle - asymptote).abs() / asymptote.abs() < 1e-6,
            "branch discontinuity at -1e6: {middle} vs {asymptote}"
        );
    }

    /// The mandate, demonstrated: at `u ≈ -1000` the naive `EI = σ·(φ + uΦ)`
    /// underflows to **exactly 0** in `f64` (so `ln(EI) = -∞`), while `log_h`
    /// (and hence `log_ei`) stays finite. This is why the acquisition optimizer
    /// needs logEI rather than `ln(EI)`.
    #[test]
    fn naive_ei_underflows_where_logei_stays_finite() {
        let u = -1000.0_f64;
        // Naive EI kernel in f64: φ(u) + u·Φ(u).
        let phi = super::log_std_normal_pdf(u).exp();
        let cdf = super::std_normal_cdf(u);
        let naive_h = phi + u * cdf;
        assert_eq!(naive_h, 0.0, "naive h(u) must underflow to exactly 0");
        assert_eq!(naive_h.ln(), f64::NEG_INFINITY, "so ln(EI) is -∞");

        // logEI stays finite and matches the reference (minimize: u = (f*-μ)/σ,
        // μ=1000, f*=0, σ=1 → u=-1000). log_ei = ln(1) + log_h(-1000).
        let lei = super::log_ei(1000.0, 1.0, 0.0, Direction::Minimize);
        assert!(lei.is_finite(), "logEI must be finite where ln(EI) is not");
        close(lei, -500_014.734_452_091_16, 1e-9, "log_ei(-1000)");
    }

    /// The classic errors each redden the golden — the exact-golden discipline.
    #[test]
    fn injected_errors_break_the_golden() {
        // Correct: maximizing, μ=1, best=0, σ=1 → u=+1 → log_ei = ln(1)+log_h(1).
        let correct = super::log_ei(1.0, 1.0, 0.0, Direction::Maximize);
        close(correct, 0.080_026_218_849_306_94, 1e-12, "correct");

        // 1) Wrong sign of u (treating a maximize as a minimize): u=-1, a very
        //    different value.
        let wrong_sign = super::log_ei(1.0, 1.0, 0.0, Direction::Minimize);
        assert!(
            (wrong_sign - correct).abs() > 1.0,
            "flipping the direction must change logEI"
        );

        // 2) Dropped `ln σ`: at σ=2 the term ln(2)=0.693 is not optional.
        let with_sigma = super::log_ei(2.0, 2.0, 0.0, Direction::Maximize); // u=1, +ln2
        let dropped_lnsigma = super::log_h(1.0); // the bug: forgot + ln σ
        assert!(
            (with_sigma - dropped_lnsigma - consts::LN_2).abs() < 1e-12,
            "logEI must carry + ln σ"
        );

        // 3) `ln(naive EI)` instead of logEI is -∞ deep in the tail (case 2),
        //    where logEI is finite — asserted above.
    }

    /// `log_h` is monotone across every branch, and saturates rather than
    /// inverting where `-u²/2` leaves `f64`.
    ///
    /// Monotonicity is the property the acquisition `argmax` rests on, and it is
    /// the one a branch seam breaks first: a cutoff moved the wrong way, or a
    /// sign slip in the asymptote, shows up here as an inversion long before it
    /// moves any of the golden's transcribed digits. The sweep deliberately
    /// straddles both seams (`-1` and [`NEG_INV_SQRT_EPS`]) and continues past
    /// `|u| ≈ 1.34e154`, where `log h(u) ≈ -u²/2` is no longer representable:
    /// the documented behaviour there is `-∞` for every deeper `u`, which keeps
    /// the ordering weak rather than reversing it.
    #[test]
    fn log_h_is_monotone_and_saturates_where_f64_runs_out() {
        let mut grid: Vec<f64> = vec![f64::MIN, -1e300, -1e155, -1e154, -1e100, -1e10];
        let mut u = -2e6;
        while u < 6.0 {
            grid.push(u);
            u += if u < -1e6 {
                1e4
            } else if u < -100.0 {
                7.0
            } else {
                0.01
            };
        }
        // Dense sweeps at both branch seams.
        for k in -2000i32..2000 {
            let step = f64::from(k);
            grid.push(step.mul_add(1e-3, NEG_INV_SQRT_EPS));
            grid.push(step.mul_add(1e-9, -1.0));
        }
        grid.sort_by(f64::total_cmp);
        grid.dedup();

        for pair in grid.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            assert!(
                super::log_h(b) >= super::log_h(a),
                "log_h inverted between {a:e} and {b:e}: {:e} then {:e}",
                super::log_h(a),
                super::log_h(b)
            );
        }

        // Finite everywhere `-u²/2` fits, saturating (never `NaN`) past it.
        for &u in &[-1e154_f64, -1e100, -1e10, -1e6, -1.0, 0.0, 1e300] {
            assert!(super::log_h(u).is_finite(), "log_h({u:e}) must be finite");
        }
        for &u in &[-1e155_f64, -1e300, f64::MIN] {
            assert_eq!(
                super::log_h(u),
                f64::NEG_INFINITY,
                "log_h({u:e}) must saturate, not produce a NaN"
            );
        }
    }

    /// `log1mexp` matches `ln(1 − eˣ)` on both sides of its `-ln 2` split.
    ///
    /// The references are a 50-dps `mpmath` `ln(1 − eˣ)`, **not** the naive f64
    /// form: near `x = 0` (`x = -1e-8`) and near `x → -∞` (`x = -20`) the naive
    /// `(1.0 - x.exp()).ln()` loses all precision to cancellation — which is the
    /// exact failure Mächler's two-branch `log1mexp` exists to avoid, so testing
    /// against it would test the bug, not the fix.
    #[test]
    fn log1mexp_is_correct_on_both_branches() {
        // (x, ln(1 − eˣ) from mpmath at 50 dps)
        let cases: &[(f64, f64)] = &[
            (-1e-8, -18.420_680_748_952_365), // near 0: -expm1 branch
            (-0.1, -2.352_168_461_044_090_8),
            (-0.6, -0.795_870_368_346_319_6),   // just above -ln2
            (-0.693, -0.693_294_382_785_196_6), // ≈ -ln2 boundary
            (-0.7, -0.686_341_002_808_385_2),   // just below -ln2: ln1p branch
            (-2.0, -0.145_413_457_868_859_06),
            (-20.0, -2.061_153_624_562_735e-9), // far tail
        ];
        for &(x, want) in cases {
            close(super::log1mexp(x), want, 1e-12, &format!("log1mexp({x})"));
        }
    }

    /// `log φ` and `Φ` match their definitions (a guard on the constants).
    #[test]
    fn density_and_cdf_helpers_are_correct() {
        // log φ(0) = -½ln(2π).
        close(
            super::log_std_normal_pdf(0.0),
            -HALF_LN_2PI,
            1e-15,
            "log φ(0)",
        );
        // Φ(0) = 0.5; Φ(∞)→1, Φ(-∞)→0.
        close(super::std_normal_cdf(0.0), 0.5, 1e-15, "Φ(0)");
        close(super::std_normal_cdf(6.0), 1.0, 1e-8, "Φ(6)");
    }

    /// The public `erfcx` is the shared one on both branches (its full golden
    /// lives in `atune_core::special`); `mpmath` at 50 digits.
    #[test]
    fn public_erfcx_matches_the_reference() {
        close(
            super::erfcx(0.5),
            0.615_690_344_192_925_87,
            1e-15,
            "erfcx(0.5)",
        );
        close(
            super::erfcx(30.0),
            0.018_795_888_861_416_751,
            1e-15,
            "erfcx(30)",
        );
    }

    /// `sigma ≤ 0` yields the finite-comparable `-∞` sentinel, not a `NaN`.
    #[test]
    fn nonpositive_sigma_is_negative_infinity() {
        assert_eq!(
            super::log_ei(1.0, 0.0, 0.0, Direction::Maximize),
            f64::NEG_INFINITY
        );
        assert_eq!(
            super::log_ei(1.0, -1.0, 0.0, Direction::Minimize),
            f64::NEG_INFINITY
        );
        assert_eq!(
            super::log_ei(1.0, f64::NAN, 0.0, Direction::Maximize),
            f64::NEG_INFINITY
        );
    }

    /// `ln Φ` against a 50-dps `mpmath` `log(ncdf(z))` across all three branches,
    /// including the deep tail where `Φ` underflows.
    #[test]
    fn log_std_normal_cdf_matches_the_reference() {
        let cases: &[(f64, f64)] = &[
            (-40.0, -804.608_442_013_753_788_166_6),
            (-5.0, -15.064_998_393_988_725_736),
            (-1.0, -1.841_021_645_009_263_505_8),
            (-0.5, -1.175_911_761_593_618_608_9),
            (3.0, -0.001_350_809_964_748_193_798_8),
            (10.0, -7.619_853_024_160_526_066e-24),
        ];
        for &(z, want) in cases {
            close(
                super::log_std_normal_cdf(z),
                want,
                1e-12,
                &format!("ln Φ({z})"),
            );
        }
        assert_eq!(
            super::log_std_normal_cdf(f64::NEG_INFINITY),
            f64::NEG_INFINITY
        );
        assert_eq!(super::log_std_normal_cdf(f64::INFINITY), 0.0);
        assert!(super::log_std_normal_cdf(f64::NAN).is_nan());
    }
}
