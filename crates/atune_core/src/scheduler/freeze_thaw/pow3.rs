//! The Domhan pow-3 curve fitter: in-house Levenberg–Marquardt least squares
//! and the extrapolation fail-safe that guards what [`FreezeThaw`] acts on.

#[cfg(doc)]
use super::FreezeThaw;
use serde::{Deserialize, Serialize};

/// The largest number of Levenberg–Marquardt iterations a single fit runs.
const MAX_LM_ITERS: usize = 200;

/// The Levenberg–Marquardt damping ceiling: once the damping `λ` reaches it
/// without an accepted step, the fit stops.
const MAX_LM_DAMPING: f64 = 1e12;

/// The smallest decay exponent `α` a pow-3 fit may report and still be trusted
/// as an asymptote — the **shape** half of the extrapolation fail-safe.
///
/// As `α → 0` the model `c − a·t^(−α)` degenerates: `t^(−α) → 1`, so the curve
/// is effectively a straight line with no deceleration, and its fitted `c` is an
/// unbounded straight-line projection (a linear `y = 0.5·t` fits with
/// `α ≈ 0.006`, `c ≈ 241` — eighty times the largest value observed), not a
/// plateau the points approach. A curve that flat is **still rising**, not
/// decelerating toward a limit, so [`fit_pow3`] rejects it: a model you cannot
/// build is not evidence to freeze on. The
/// floor sits in the empirical gap between the mirages of the benchmark's
/// still-rising families (`α ≤ 0.09`) and its genuine decelerating plateaus
/// (`α ≥ 0.16`, including a truly flat curve, which fits with `a ≈ 0` and a
/// well-determined `α ≈ 0.8`).
pub const MIN_ALPHA: f64 = 0.1;

/// The largest extrapolated improvement a pow-3 fit may predict, as a multiple
/// of the improvement already observed — the **magnitude** half of the fail-safe.
///
/// A genuine plateau sits only a little above the last observed value; a mirage
/// on a still-rising curve places its asymptote many times the observed range
/// above it (the benchmark's still-rising windows extrapolate to `10×`–`80×` the
/// range). [`fit_pow3`] rejects a fit whose remaining rise `c − y_max` exceeds
/// `REMAINING_FACTOR ·` the observed rise `y_max − y_min`. `3` is chosen with
/// headroom above every genuine early-window fit measured (the widest was
/// `≈2.5×`) yet far below every mirage, so it never rejects a plateau that the
/// shape guard would have kept.
pub const REMAINING_FACTOR: f64 = 3.0;

/// A fitted Domhan pow-3 power law `y(t) = c − a·t^(−α)`.
///
/// Produced by [`fit_pow3`] in the **rising frame** (see the
/// [`FreezeThaw`] module documentation): `c` is the extrapolated
/// asymptote and [`sigma`](Pow3Fit::sigma) is the fit's residual standard
/// deviation — the uncertainty the resume acquisition adds `κ·σ̂` of.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pow3Fit {
    /// The scale parameter `a` (`> 0`): how far below the asymptote the curve
    /// starts.
    pub a: f64,
    /// The decay exponent `α` (`> 0`): how quickly the gap to the asymptote
    /// closes.
    pub alpha: f64,
    /// The asymptote `c`: the value the curve is extrapolated to reach.
    pub c: f64,
    /// The residual standard deviation `σ̂` — `sqrt(SSE / max(1, n − 3))`, the
    /// least-squares estimate of the noise the acquisition treats as the fit's
    /// uncertainty.
    pub sigma: f64,
}

impl Pow3Fit {
    /// The model's predicted value at resource `t` (`t ≥ 1`).
    #[must_use]
    pub fn value_at(&self, t: f64) -> f64 {
        self.c - self.a * t.powf(-self.alpha)
    }
}

/// Fits the Domhan pow-3 law `y(t) = c − a·t^(−α)` to `points` (each `(t, y)`
/// with `t ≥ 1`) by in-house Levenberg–Marquardt least squares.
///
/// The residual of point `i` is `r_i = y_i − (c − a·t_i^(−α))`, and the fit
/// minimises `Σ r_i²`. Writing `p_i = t_i^(−α)`, the residual Jacobian columns
/// are
///
/// ```text
/// ∂r/∂a = p_i,   ∂r/∂α = −a·p_i·ln(t_i),   ∂r/∂c = −1
/// ```
///
/// so each iteration forms the 3×3 Gauss–Newton normal matrix `H = JᵀJ` and
/// gradient `g = Jᵀr`, solves the damped system `(H + λ·diag H) δ = −g` by
/// Cramer's rule (`solve3`), and accepts the step when it lowers the sum of
/// squares (shrinking `λ`) or rejects it (growing `λ`) — plain Marquardt damping.
/// It is initialised with `α₀ = 1`, `c₀` just above the largest observed value
/// (the asymptote sits above a rising curve), and `a₀` chosen to match the first
/// point exactly.
///
/// Returns `None` for a **degenerate, failed, or unsupported** fit — fewer than
/// three points, a non-finite input, a singular normal matrix, a non-finite
/// result, or an **unsupported extrapolation** (a near-linear curve with decay
/// exponent below [`MIN_ALPHA`], or an asymptote more than [`REMAINING_FACTOR`]×
/// the observed range above the data) — so a caller that cannot model a curve, or
/// that can only mirage one, declines to act on it rather than inventing a number
/// This is the fail-safe that keeps a still
/// rising trial's inflated projection from freezing a genuinely-better plateaued
/// one. `a` and `α` are kept strictly positive throughout.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "the point count is tiny (a partial learning curve), far inside f64's exact-integer range"
)]
pub fn fit_pow3(points: &[(f64, f64)]) -> Option<Pow3Fit> {
    let n = points.len();
    if n < 3 {
        return None;
    }
    if points
        .iter()
        .any(|&(t, y)| !t.is_finite() || !y.is_finite() || t < 1.0)
    {
        return None;
    }

    // Initial guess in the rising frame: the asymptote sits above the data, the
    // decay is unit, and `a` is set so the model passes through the first point.
    let (max_y, min_y) = points
        .iter()
        .fold((f64::MIN, f64::MAX), |(hi, lo), &(_, y)| {
            (hi.max(y), lo.min(y))
        });
    let span = (max_y - min_y).abs();
    let (mut a, mut alpha, mut c) = {
        let c0 = max_y + 0.1 * span + 1e-3;
        let (t0, y0) = points[0];
        let a0 = ((c0 - y0) * t0.powf(1.0)).max(1e-6);
        (a0, 1.0_f64, c0)
    };

    let mut lambda = 1e-3_f64;
    let mut sse = sum_of_squares(points, a, alpha, c);
    let mut best = (a, alpha, c, sse);

    for _ in 0..MAX_LM_ITERS {
        // Accumulate the 3×3 normal matrix H = JᵀJ and gradient g = Jᵀr over the
        // points, with the parameter order θ = [a, α, c].
        let mut hess = [[0.0_f64; 3]; 3];
        let mut grad = [0.0_f64; 3];
        for &(t, y) in points {
            let ln_t = t.ln();
            let p = (-alpha * ln_t).exp();
            let residual = y - (c - a * p);
            let jac = [p, -a * p * ln_t, -1.0];
            for row in 0..3 {
                grad[row] += jac[row] * residual;
                for col in 0..3 {
                    hess[row][col] += jac[row] * jac[col];
                }
            }
        }

        // Levenberg–Marquardt damping on the diagonal.
        let mut damped = hess;
        for i in 0..3 {
            damped[i][i] += lambda * hess[i][i].max(1e-12);
        }
        let Some(delta) = solve3(damped, [-grad[0], -grad[1], -grad[2]]) else {
            lambda = (lambda * 10.0).min(MAX_LM_DAMPING);
            if lambda >= MAX_LM_DAMPING {
                break;
            }
            continue;
        };

        let a_new = (a + delta[0]).max(1e-9);
        let alpha_new = (alpha + delta[1]).max(1e-9);
        let c_new = c + delta[2];
        if !a_new.is_finite() || !alpha_new.is_finite() || !c_new.is_finite() {
            lambda = (lambda * 10.0).min(MAX_LM_DAMPING);
            continue;
        }
        let sse_new = sum_of_squares(points, a_new, alpha_new, c_new);

        if sse_new.is_finite() && sse_new < sse {
            let improved = (sse - sse_new) / sse.max(1e-300);
            a = a_new;
            alpha = alpha_new;
            c = c_new;
            sse = sse_new;
            if sse_new < best.3 {
                best = (a, alpha, c, sse);
            }
            lambda = (lambda * 0.3).max(1e-12);
            if improved < 1e-12 {
                break;
            }
        } else {
            lambda = (lambda * 10.0).min(MAX_LM_DAMPING);
            if lambda >= MAX_LM_DAMPING {
                break;
            }
        }
    }

    let (a, alpha, c, best_sse) = best;
    if !a.is_finite() || !alpha.is_finite() || !c.is_finite() || !best_sse.is_finite() {
        return None;
    }

    // The extrapolation fail-safe: a fit that converged is not automatically
    // evidence. Reject an **unsupported extrapolation** — a mirage asymptote on
    // a still-rising curve — so the scheduler never freezes a genuinely-good
    // decelerating trial because a worse still-rising one projects above it.
    // Both guards work in the fit's rising frame (larger is better; the
    // minimize negation is already applied upstream).
    //
    // (1) Shape: a near-linear fit (`α` below the floor) is still rising, with no
    //     asymptote to extrapolate — see [`MIN_ALPHA`].
    if alpha < MIN_ALPHA {
        return None;
    }
    // (2) Magnitude: an asymptote implausibly far above the observed data is an
    //     extrapolation the points do not support — see [`REMAINING_FACTOR`]. The
    //     `max` keeps a genuinely flat curve (zero observed range, `c ≈ y_max`)
    //     from tripping a zero ceiling on fit round-off.
    if c - max_y > REMAINING_FACTOR * span.max(1e-9) {
        return None;
    }

    let dof = n.saturating_sub(3).max(1) as f64;
    let sigma = (best_sse / dof).max(0.0).sqrt();
    Some(Pow3Fit { a, alpha, c, sigma })
}

/// The sum of squared residuals of the pow-3 model with parameters `(a, α, c)`.
fn sum_of_squares(points: &[(f64, f64)], a: f64, alpha: f64, c: f64) -> f64 {
    points
        .iter()
        .map(|&(t, y)| {
            let residual = y - (c - a * t.powf(-alpha));
            residual * residual
        })
        .sum()
}

/// Solves the 3×3 system `matrix · x = rhs` by Cramer's rule, or `None` if the
/// matrix is (numerically) singular.
///
/// A tiny hand solve keeps the whole fit `faer`-free and wasm-clean.
fn solve3(matrix: [[f64; 3]; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let det = det3(matrix);
    if !det.is_finite() || det.abs() < 1e-18 {
        return None;
    }
    let mut result = [0.0_f64; 3];
    for col in 0..3 {
        let mut m = matrix;
        for row in 0..3 {
            m[row][col] = rhs[row];
        }
        result[col] = det3(m) / det;
    }
    result
        .iter()
        .all(|value| value.is_finite())
        .then_some(result)
}

/// The determinant of a 3×3 matrix by cofactor expansion.
fn det3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}
