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
pub fn fit_pow3(points: &[(f64, f64)]) -> Option<Pow3Fit> {
    let (max_y, span) = validate_fit_points(points)?;
    let best = optimize_fit(points, max_y, span);
    finish_fit(best, points.len(), max_y, span)
}

fn validate_fit_points(points: &[(f64, f64)]) -> Option<(f64, f64)> {
    if points.len() < 3
        || points
            .iter()
            .any(|&(t, y)| !t.is_finite() || !y.is_finite() || t < 1.0)
    {
        return None;
    }
    let (max_y, min_y) = points
        .iter()
        .fold((f64::MIN, f64::MAX), |(hi, lo), &(_, y)| {
            (hi.max(y), lo.min(y))
        });
    Some((max_y, (max_y - min_y).abs()))
}

#[derive(Clone, Copy)]
struct FitState {
    a: f64,
    alpha: f64,
    c: f64,
    sse: f64,
    best: (f64, f64, f64, f64),
    lambda: f64,
}

fn optimize_fit(points: &[(f64, f64)], max_y: f64, span: f64) -> (f64, f64, f64, f64) {
    // Initial guess in the rising frame: the asymptote sits above the data, the
    // decay is unit, and `a` is set so the model passes through the first point.
    let c = max_y + 0.1 * span + 1e-3;
    let (t0, y0) = points[0];
    let a = ((c - y0) * t0).max(1e-6);
    let sse = sum_of_squares(points, a, 1.0, c);
    let mut state = FitState {
        a,
        alpha: 1.0,
        c,
        sse,
        best: (a, 1.0, c, sse),
        lambda: 1e-3,
    };
    for _ in 0..MAX_LM_ITERS {
        if !lm_iteration(points, &mut state) {
            break;
        }
    }
    state.best
}

fn lm_iteration(points: &[(f64, f64)], state: &mut FitState) -> bool {
    let (hess, grad) = normal_equations(points, state.a, state.alpha, state.c);
    // Levenberg–Marquardt damping on the diagonal.
    let mut damped = hess;
    for i in 0..3 {
        damped[i][i] += state.lambda * hess[i][i].max(1e-12);
    }
    let Some(delta) = solve3(damped, [-grad[0], -grad[1], -grad[2]]) else {
        return increase_damping(state);
    };
    let a = (state.a + delta[0]).max(1e-9);
    let alpha = (state.alpha + delta[1]).max(1e-9);
    let c = state.c + delta[2];
    if !a.is_finite() || !alpha.is_finite() || !c.is_finite() {
        state.lambda = (state.lambda * 10.0).min(MAX_LM_DAMPING);
        return true;
    }
    update_fit(points, state, a, alpha, c)
}

fn normal_equations(
    points: &[(f64, f64)],
    a: f64,
    alpha: f64,
    c: f64,
) -> ([[f64; 3]; 3], [f64; 3]) {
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
    (hess, grad)
}

fn update_fit(points: &[(f64, f64)], state: &mut FitState, a: f64, alpha: f64, c: f64) -> bool {
    let sse = sum_of_squares(points, a, alpha, c);
    if sse.is_finite() && sse < state.sse {
        let improved = (state.sse - sse) / state.sse.max(1e-300);
        state.a = a;
        state.alpha = alpha;
        state.c = c;
        state.sse = sse;
        if sse < state.best.3 {
            state.best = (a, alpha, c, sse);
        }
        state.lambda = (state.lambda * 0.3).max(1e-12);
        // Preserve the base loop's comparison: NaN is not evidence of
        // convergence, so continue iterating when the initial SSE overflowed.
        let converged = improved < 1e-12;
        !converged
    } else {
        increase_damping(state)
    }
}

fn increase_damping(state: &mut FitState) -> bool {
    state.lambda = (state.lambda * 10.0).min(MAX_LM_DAMPING);
    state.lambda < MAX_LM_DAMPING
}

#[expect(
    clippy::cast_precision_loss,
    reason = "partial learning curves are tiny, far inside f64's exact-integer range"
)]
fn finish_fit(
    (a, alpha, c, sse): (f64, f64, f64, f64),
    point_count: usize,
    max_y: f64,
    span: f64,
) -> Option<Pow3Fit> {
    if !a.is_finite() || !alpha.is_finite() || !c.is_finite() || !sse.is_finite() {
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
    let dof = point_count.saturating_sub(3).max(1) as f64;
    Some(Pow3Fit {
        a,
        alpha,
        c,
        sigma: (sse / dof).max(0.0).sqrt(),
    })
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

#[cfg(test)]
mod regression_tests {
    use super::{
        FitState, finish_fit, fit_pow3, lm_iteration, optimize_fit, sum_of_squares,
        validate_fit_points,
    };

    /// Builds the optimizer's reachable starting state so a test can exercise
    /// exactly its first LM iteration without running the whole fit loop.
    fn initial_fit_state(points: &[(f64, f64)]) -> FitState {
        let (max_y, span) = validate_fit_points(points).expect("test points are valid");
        let c = max_y + 0.1 * span + 1e-3;
        let (t0, y0) = points[0];
        let a = ((c - y0) * t0).max(1e-6);
        let sse = sum_of_squares(points, a, 1.0, c);
        FitState {
            a,
            alpha: 1.0,
            c,
            sse,
            best: (a, 1.0, c, sse),
            lambda: 1e-3,
        }
    }

    #[test]
    fn point_validation_rejects_each_unsupported_coordinate() {
        assert!(validate_fit_points(&[(f64::NAN, 1.0), (2.0, 2.0), (3.0, 3.0)]).is_none());
        assert!(validate_fit_points(&[(1.0, f64::INFINITY), (2.0, 2.0), (3.0, 3.0)]).is_none());
        assert!(validate_fit_points(&[(0.5, 1.0), (2.0, 2.0), (3.0, 3.0)]).is_none());
    }

    #[test]
    fn validation_returns_observed_range_not_sum() {
        assert_eq!(
            validate_fit_points(&[(1.0, -2.0), (2.0, 1.0), (3.0, 4.0)]),
            Some((4.0, 6.0))
        );
    }

    #[test]
    fn optimizer_fits_a_curve_with_a_nonunit_first_step() {
        let points = [
            (2.0, -1.0 - 2.0 / 2.0_f64.sqrt()),
            (3.0, -1.0 - 2.0 / 3.0_f64.sqrt()),
            (4.0, -2.0),
            (5.0, -1.0 - 2.0 / 5.0_f64.sqrt()),
            (6.0, -1.0 - 2.0 / 6.0_f64.sqrt()),
        ];
        let max_y = -1.0 - 2.0 / 6.0_f64.sqrt();
        let fitted = optimize_fit(&points, max_y, 2.0 / 2.0_f64.sqrt());
        assert!((fitted.0 - 2.0).abs() < 1e-5, "a = {}", fitted.0);
        assert!((fitted.1 - 0.5).abs() < 1e-5, "α = {}", fitted.1);
        assert!((fitted.2 + 1.0).abs() < 1e-5, "c = {}", fitted.2);
    }

    #[test]
    fn finish_fit_requires_each_parameter_and_residual_to_be_finite() {
        for result in [
            (f64::NAN, 1.0, 1.0, 0.0),
            (1.0, f64::INFINITY, 1.0, 0.0),
            (1.0, 1.0, f64::NEG_INFINITY, 0.0),
            (1.0, 1.0, 1.0, f64::INFINITY),
        ] {
            assert!(finish_fit(result, 4, 0.5, 0.5).is_none());
        }
    }

    #[test]
    fn finish_fit_uses_one_residual_degree_for_three_points() {
        let fit = finish_fit((0.5, 1.0, 1.0, 4.0), 3, 0.5, 0.5).unwrap();
        assert!((fit.sigma - 2.0).abs() < f64::EPSILON);
    }

    #[test]
    fn finish_fit_divides_residual_by_residual_degrees_of_freedom() {
        let fit = finish_fit((0.5, 1.0, 1.0, 4.0), 5, 0.5, 0.5).unwrap();
        assert!((fit.sigma - 2.0_f64.sqrt()).abs() < 1e-12);
    }

    /// The initial SSE of this curve overflows to infinity, so the first
    /// improving step's relative improvement is NaN. The loop treats NaN as
    /// not converged and keeps iterating to the fit near `c = 1.95e155`; a
    /// loop that stopped on NaN would return the first step's fit instead.
    #[test]
    fn overflowing_initial_sse_keeps_lm_iterations_running_on_nan_improvement() {
        let points = [(1.0, 0.0), (1e300, 2e155), (1e308, 1.9e155)];
        let fit = fit_pow3(&points).expect("the curve fits");
        assert!((fit.c - 1.95e155).abs() < 1e151, "c = {:e}", fit.c);
    }

    #[test]
    fn repeated_time_values_keep_the_initial_asymptote_above_the_curve() {
        let fit = fit_pow3(&[(1.0, 0.0), (1.0, 1.0), (1.0, -1.0)])
            .expect("the repeated-time curve has a supported fit");

        // The zero-gradient initialization leaves c at 1 + 0.2 + 0.001.
        assert!(fit.c > 1.2, "asymptote c = {}", fit.c);
        assert!(fit.c < 1.202, "asymptote c = {}", fit.c);
    }

    #[test]
    fn repeated_maximum_values_do_not_overflow_the_initial_asymptote() {
        let fit = fit_pow3(&[(1.0, 1e308), (2.0, 1e308), (3.0, 1e308)])
            .expect("a constant finite curve at this scale fits");

        assert_eq!(fit.c.to_bits(), 1e308_f64.to_bits());
    }

    #[test]
    fn enormous_equal_times_reject_an_infinite_initial_scale() {
        let time = f64::from_bits(0x7fe0_0000_0000_0000);
        let ordinary_fit = fit_pow3(&[(1.0, -1.0), (4.0, 0.0), (9.0, 1.0 / 3.0), (16.0, 0.5)])
            .expect("a finite supported curve still fits");

        assert!(
            (ordinary_fit.c - 1.0).abs() < 1e-3,
            "c = {}",
            ordinary_fit.c
        );
        assert!(fit_pow3(&[(time, 0.0), (time, 2.0), (time, -2.0)]).is_none());
    }

    #[test]
    fn weakly_identified_large_scale_fit_keeps_its_initial_parameters() {
        let fit = fit_pow3(&[(1.0, 0.0), (7e41, 1e20), (7e41, 1e20)])
            .expect("the initial large-scale estimate remains supported");
        let expected_sigma = 1.414_213_56e19;

        assert!(
            (fit.sigma / expected_sigma - 1.0).abs() < 1e-5,
            "sigma = {}",
            fit.sigma
        );
        let initial_c: f64 = 1e20 + 0.1 * 1e20 + 1e-3;
        assert_eq!(fit.c.to_bits(), initial_c.to_bits());
    }

    #[test]
    fn overflowing_asymptote_proposals_retry_until_a_finite_fit_is_found() {
        let maximum = f64::MAX;
        let decrement = 2.0_f64.powi(971);
        let time = 10.0 / 9.0;
        let fit = fit_pow3(&[(time, maximum), (1.0, maximum - decrement), (time, maximum)])
            .expect("a later damped proposal fits the finite observations");

        assert_eq!(fit.c.to_bits(), maximum.to_bits());
        assert!(fit.a.is_finite() && fit.alpha.is_finite() && fit.sigma.is_finite());
    }

    #[test]
    fn first_damped_iteration_uses_all_parameter_diagonals() {
        let fit = fit_pow3(&[(1.0, 0.0), (1.0, 1.0), (1.0, -1.0 + 2.0_f64.powi(-20))])
            .expect("the repeated-time curve has a supported fit");

        // The hand-derived first damped step moves c by about 1.59e-7.
        assert!(fit.c > 1.201, "asymptote c = {}", fit.c);
    }

    #[test]
    fn first_damped_iteration_stops_after_a_small_improvement() {
        let points = [(1.0, 0.0), (1.0, -1.0), (1.0, 1.0), (1.0, 1e-6)];
        let mut state = initial_fit_state(&points);

        let keep_iterating = lm_iteration(&points, &mut state);

        assert!(!keep_iterating, "the first accepted step meets convergence");
        let fit = fit_pow3(&points).expect("the repeated-time observations fit");
        assert!(fit.c > 1.201_000_1, "asymptote c = {}", fit.c);
    }

    #[test]
    fn exact_fit_tie_increases_damping_and_keeps_the_loop_running() {
        let points = [(1.0, 0.0), (1.0, 0.0), (1.0, 0.0)];
        let mut state = initial_fit_state(&points);

        assert!(lm_iteration(&points, &mut state));
    }

    #[test]
    fn improvement_at_the_convergence_boundary_keeps_iterating() {
        let base = 2.0_f64.powi(40);
        let offsets = [
            0.0, 4.0, 0.0, 0.0, 707_106.0, -707_106.0, 1_051.0, -1_051.0, 12.0, -12.0, 3.0, -3.0,
            1.0, -1.0, 1.0, -1.0,
        ];
        let points: Vec<_> = offsets.iter().map(|offset| (1.0, base + offset)).collect();
        let mut state = initial_fit_state(&points);

        assert!(lm_iteration(&points, &mut state));
    }
}
