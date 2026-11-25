//! The acquisition maximizer: Sobol candidates, roulette local starts and the
//! bounded L-BFGS local search with discrete moves.

use super::extended_path::{Axes, AxisKind, MAX_EXHAUSTIVE};
use crate::gp::{OPTUNA_CANDIDATES, OPTUNA_LOCAL_STARTS, Result, linalg};
use atune_core::id::{TrialId, TrialNumber};
use atune_core::sampler::{Qmc, Sampler};
use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
use atune_core::study::StudyView;
use atune_core::trial::TrialMeta;
use atune_core::{error, seed};
use rand::RngExt;
use std::cmp::Ordering;

/// L-BFGS history size for acquisition maximization.
const OPTUNA_LBFGS_HISTORY: usize = 10;
/// Upper bound on local acquisition iterations.
const OPTUNA_LBFGS_ITERATIONS: usize = 200;
/// Finite-difference spacing in lengthscale-preconditioned coordinates.
const OPTUNA_GRADIENT_STEP: f64 = 1e-5;

/// Returns acquisition loss and its analytic or bounded-difference gradient.
fn acquisition_loss_gradient(
    eval: &impl Fn(&[f64]) -> f64,
    analytic: &impl Fn(&[f64]) -> Option<Vec<f64>>,
    axes: &Axes,
    upper: &[f64],
    x: &[f64],
) -> (f64, Vec<f64>) {
    let loss = -eval(x);
    if let Some(gradient) = analytic(x) {
        return (
            loss,
            gradient
                .into_iter()
                .enumerate()
                .map(|(axis, value)| {
                    if matches!(axes.kinds[axis], AxisKind::Continuous) {
                        -value
                    } else {
                        0.0
                    }
                })
                .collect(),
        );
    }
    let mut gradient = vec![0.0; x.len()];
    for axis in 0..x.len() {
        if !matches!(axes.kinds.get(axis), Some(AxisKind::Continuous)) {
            continue;
        }
        let mut left = x.to_vec();
        let mut right = x.to_vec();
        let center = x[axis];
        left[axis] = (center - OPTUNA_GRADIENT_STEP).max(0.0);
        right[axis] = (center + OPTUNA_GRADIENT_STEP).min(upper[axis]);
        let width = right[axis] - left[axis];
        if width > 0.0 {
            gradient[axis] = (-eval(&right) + eval(&left)) / width;
        }
    }
    (loss, gradient)
}

/// The limited-memory BFGS direction for minimizing a loss.
fn lbfgs_direction(gradient: &[f64], history: &[(Vec<f64>, Vec<f64>, f64)]) -> Vec<f64> {
    let mut q = gradient.to_vec();
    let mut alphas = Vec::with_capacity(history.len());
    for (s, y, rho) in history.iter().rev() {
        let alpha = rho * linalg::dot(s, &q);
        alphas.push(alpha);
        for (qv, yv) in q.iter_mut().zip(y) {
            *qv -= alpha * yv;
        }
    }
    let scale = history.last().map_or(1.0, |(s, y, _)| {
        let yy = linalg::dot(y, y);
        if yy > 0.0 {
            linalg::dot(s, y) / yy
        } else {
            1.0
        }
    });
    let mut r: Vec<f64> = q.into_iter().map(|v| v * scale).collect();
    let history_with_reverse_alphas = history.iter().zip(alphas.into_iter().rev());
    for ((s, y, rho), alpha) in history_with_reverse_alphas {
        let beta = rho * linalg::dot(y, &r);
        for (rv, sv) in r.iter_mut().zip(s) {
            *rv += sv * (alpha - beta);
        }
    }
    r.into_iter().map(|v| -v).collect()
}

/// Limited-memory Hessian products for the piecewise projected Cauchy path.
/// Reconstruct rank-two updates in O(d m²) time and O(d m) storage, without
/// allocating a dimension-squared matrix.
#[derive(Debug)]
struct SearchHessian {
    /// Initial scalar Hessian, yᵀy / sᵀy.
    scale: f64,
    /// (B s, y, 1/(sᵀB s), 1/(sᵀy)) for each retained update.
    updates: Vec<(Vec<f64>, Vec<f64>, f64, f64)>,
}

struct CauchyPath<'a> {
    x: &'a [f64],
    gradient: &'a [f64],
    upper: &'a [f64],
    point: &'a mut [f64],
    path: &'a mut [f64],
    elapsed: f64,
}

impl SearchHessian {
    fn new(history: &[(Vec<f64>, Vec<f64>, f64)]) -> Self {
        let scale = history
            .last()
            .map_or(1.0, |(_, y, rho)| linalg::dot(y, y) * rho);
        let mut hessian = Self {
            scale,
            updates: Vec::new(),
        };
        for (s, y, rho) in history {
            let bs = hessian.product(s);
            let sbs = linalg::dot(s, &bs);
            if sbs > 1e-12 {
                hessian.updates.push((bs, y.clone(), 1.0 / sbs, *rho));
            }
        }
        hessian
    }

    fn product(&self, vector: &[f64]) -> Vec<f64> {
        let mut result: Vec<f64> = vector.iter().map(|v| self.scale * v).collect();
        for (bs, y, inverse_sbs, inverse_sy) in &self.updates {
            let positive = linalg::dot(y, vector) * inverse_sy;
            let negative = linalg::dot(bs, vector) * inverse_sbs;
            let result_with_update_vectors = result.iter_mut().zip(y).zip(bs);
            for ((slot, yi), bsi) in result_with_update_vectors {
                *slot += positive * yi - negative * bsi;
            }
        }
        result
    }

    /// Minimize the local quadratic along x(t) = clip(x - t g).
    fn cauchy_point(&self, x: &[f64], gradient: &[f64], upper: &[f64]) -> Vec<f64> {
        let mut point = x.to_vec();
        let (mut path, breaks) = cauchy_breakpoints(x, gradient, upper);
        let mut state = CauchyPath {
            x,
            gradient,
            upper,
            point: &mut point,
            path: &mut path,
            elapsed: 0.0,
        };
        for (time, axis) in breaks {
            if self.advance_cauchy_segment(&mut state, time, axis) {
                break;
            }
        }
        point
    }

    fn advance_cauchy_segment(&self, state: &mut CauchyPath<'_>, time: f64, axis: usize) -> bool {
        let displacement: Vec<f64> = state
            .point
            .iter()
            .zip(state.x)
            .map(|(a, b)| a - b)
            .collect();
        let correction = self.product(&displacement);
        let derivative =
            linalg::dot(state.gradient, state.path) + linalg::dot(&correction, state.path);
        if derivative >= 0.0 {
            return true;
        }
        let curvature = linalg::dot(state.path, &self.product(state.path));
        let optimum = if curvature > 0.0 {
            -derivative / curvature
        } else {
            f64::INFINITY
        };
        let interval = time - state.elapsed;
        let step = optimum.min(interval);
        if !step.is_finite() {
            return true;
        }
        for ((slot, delta), bound) in state
            .point
            .iter_mut()
            .zip(state.path.iter())
            .zip(state.upper)
        {
            *slot = (*slot + step * delta).clamp(0.0, *bound);
        }
        if optimum <= interval {
            return true;
        }
        state.point[axis] = if state.path[axis] > 0.0 {
            state.upper[axis]
        } else {
            0.0
        };
        state.path[axis] = 0.0;
        state.elapsed = time;
        false
    }
}

fn cauchy_breakpoints(x: &[f64], gradient: &[f64], upper: &[f64]) -> (Vec<f64>, Vec<(f64, usize)>) {
    let mut path: Vec<f64> = gradient.iter().map(|g| -g).collect();
    let mut breaks = Vec::new();
    for (axis, delta) in path.iter_mut().enumerate() {
        let time = if *delta > 0.0 {
            (upper[axis] - x[axis]) / *delta
        } else if *delta < 0.0 {
            -x[axis] / *delta
        } else {
            continue;
        };
        if time <= 0.0 {
            *delta = 0.0;
        } else {
            breaks.push((time, axis));
        }
    }
    breaks.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    breaks.push((f64::INFINITY, x.len()));
    (path, breaks)
}

/// Generalized Cauchy point followed by a limited-memory free-coordinate
/// correction. This keeps an outward gradient from distorting other axes.
fn bounded_lbfgs_direction(
    x: &[f64],
    gradient: &[f64],
    upper: &[f64],
    history: &[(Vec<f64>, Vec<f64>, f64)],
) -> Vec<f64> {
    let hessian = SearchHessian::new(history);
    let cauchy = hessian.cauchy_point(x, gradient, upper);
    let displacement: Vec<f64> = cauchy.iter().zip(x).map(|(a, b)| a - b).collect();
    let correction = hessian.product(&displacement);
    let free_gradient: Vec<f64> = gradient
        .iter()
        .zip(&correction)
        .enumerate()
        .map(|(axis, (g, c))| {
            if cauchy[axis] <= 0.0 || cauchy[axis] >= upper[axis] {
                0.0
            } else {
                g + c
            }
        })
        .collect();
    let mut subspace = lbfgs_direction(&free_gradient, history);
    let mut fraction = 1.0_f64;
    for (axis, delta) in subspace.iter_mut().enumerate() {
        if cauchy[axis] <= 0.0 || cauchy[axis] >= upper[axis] {
            *delta = 0.0;
        }
        if *delta > 0.0 {
            fraction = fraction.min((upper[axis] - cauchy[axis]) / *delta);
        } else if *delta < 0.0 {
            fraction = fraction.min(-cauchy[axis] / *delta);
        }
    }
    displacement
        .iter()
        .zip(&subspace)
        .map(|(p, s)| p + fraction * s)
        .collect()
}

/// Bounded L-BFGS from one candidate. Returns its best point and acquisition.
fn bounded_lbfgs_with_gradient(
    eval: &impl Fn(&[f64]) -> f64,
    analytic: &impl Fn(&[f64]) -> Option<Vec<f64>>,
    axes: &Axes,
    mut x: Vec<f64>,
) -> (Vec<f64>, f64) {
    // Optuna optim_mixed.py: z = x / l, bounds [0, 1/l]. Finite
    // differences are in z, so their spacing in x is relative to l.
    axes.snap_point(&mut x);
    if axes
        .kinds
        .iter()
        .all(|kind| !matches!(kind, AxisKind::Continuous))
    {
        let value = eval(&x);
        return (x, value);
    }
    let scales: Vec<f64> = axes
        .kinds
        .iter()
        .enumerate()
        .map(|(axis, kind)| {
            if matches!(kind, AxisKind::Continuous) {
                axes.lengthscales.get(axis).copied().unwrap_or(1.0)
            } else {
                1.0
            }
        })
        .collect();
    let upper: Vec<f64> = scales.iter().map(|l| 1.0 / l).collect();
    let scaled_eval = |z: &[f64]| {
        let point: Vec<f64> = z.iter().zip(&scales).map(|(v, l)| v * l).collect();
        eval(&point)
    };
    let scaled_gradient = |z: &[f64]| {
        let point: Vec<f64> = z.iter().zip(&scales).map(|(v, l)| v * l).collect();
        analytic(&point).map(|gradient| gradient.iter().zip(&scales).map(|(g, l)| g * l).collect())
    };
    let initial: Vec<f64> = x.iter().zip(&scales).map(|(v, l)| v / l).collect();
    let initial_value = eval(&x);
    let (winner, value) = projected_lbfgs(
        &scaled_eval,
        &scaled_gradient,
        axes,
        &upper,
        initial.clone(),
    );
    // Optuna returns the original coordinates when no iteration improves the
    // start. A scale/unscale round trip must not hide exact repeated proposals.
    if winner == initial || value <= initial_value {
        return (x, initial_value);
    }
    (
        winner.iter().zip(&scales).map(|(v, l)| v * l).collect(),
        value,
    )
}

/// Bounded L-BFGS with a Cauchy path in lengthscale-preconditioned coordinates.
fn projected_lbfgs(
    eval: &impl Fn(&[f64]) -> f64,
    analytic: &impl Fn(&[f64]) -> Option<Vec<f64>>,
    axes: &Axes,
    upper: &[f64],
    mut x: Vec<f64>,
) -> (Vec<f64>, f64) {
    for (value, bound) in x.iter_mut().zip(upper) {
        *value = value.clamp(0.0, *bound);
    }
    let best_value = eval(&x);
    let (loss, gradient) = acquisition_loss_gradient(eval, analytic, axes, upper, &x);
    let mut state = LbfgsState {
        x: x.clone(),
        best_x: x,
        best_value,
        loss,
        gradient,
        history: Vec::new(),
    };
    for iteration in 0..OPTUNA_LBFGS_ITERATIONS {
        if projected_converged(&state, upper) {
            break;
        }
        let Some(direction) = lbfgs_search_direction(&mut state, upper) else {
            break;
        };
        let Some((candidate, candidate_loss, candidate_gradient)) = acquisition_line_search(
            eval,
            analytic,
            axes,
            upper,
            &state.x,
            (state.loss, &state.gradient, iteration == 0),
            &direction,
        ) else {
            break;
        };
        if !accept_lbfgs_step(&mut state, candidate, candidate_loss, candidate_gradient) {
            break;
        }
    }
    (state.best_x, state.best_value)
}

struct LbfgsState {
    x: Vec<f64>,
    best_x: Vec<f64>,
    best_value: f64,
    loss: f64,
    gradient: Vec<f64>,
    history: Vec<(Vec<f64>, Vec<f64>, f64)>,
}

fn projected_converged(state: &LbfgsState, upper: &[f64]) -> bool {
    let projected_norm = state
        .x
        .iter()
        .zip(&state.gradient)
        .zip(upper)
        .map(|((value, grad), bound)| (value - (value - grad).clamp(0.0, *bound)).abs())
        .fold(0.0, f64::max);
    projected_norm < 1e-2
}

fn lbfgs_search_direction(state: &mut LbfgsState, upper: &[f64]) -> Option<Vec<f64>> {
    let projected = projected_gradient(&state.x, &state.gradient, upper);
    let mut direction = bounded_lbfgs_direction(&state.x, &state.gradient, upper, &state.history);
    zero_outward_direction(&mut direction, &state.x, upper);
    if linalg::dot(&state.gradient, &direction) >= 0.0 {
        state.history.clear();
        direction = projected.iter().map(|g| -g).collect();
    }
    let directional = linalg::dot(&state.gradient, &direction);
    (directional.is_finite() && directional < -1e-12).then_some(direction)
}

fn projected_gradient(x: &[f64], gradient: &[f64], upper: &[f64]) -> Vec<f64> {
    x.iter()
        .zip(gradient)
        .zip(upper)
        .map(|((value, grad), bound)| {
            if (*value <= 0.0 && *grad > 0.0) || (*value >= *bound && *grad < 0.0) {
                0.0
            } else {
                *grad
            }
        })
        .collect()
}

fn zero_outward_direction(direction: &mut [f64], x: &[f64], upper: &[f64]) {
    for (axis, delta) in direction.iter_mut().enumerate() {
        if (x[axis] <= 0.0 && *delta < 0.0) || (x[axis] >= upper[axis] && *delta > 0.0) {
            *delta = 0.0;
        }
    }
}

fn accept_lbfgs_step(
    state: &mut LbfgsState,
    candidate: Vec<f64>,
    candidate_loss: f64,
    candidate_gradient: Vec<f64>,
) -> bool {
    let reduction = state.loss - candidate_loss;
    let tolerance = 1e7 * f64::EPSILON * state.loss.abs().max(candidate_loss.abs()).max(1.0);
    let s: Vec<f64> = candidate.iter().zip(&state.x).map(|(a, b)| a - b).collect();
    let y: Vec<f64> = candidate_gradient
        .iter()
        .zip(&state.gradient)
        .map(|(a, b)| a - b)
        .collect();
    let sy = linalg::dot(&s, &y);
    if sy > 1e-12 {
        if state.history.len() == OPTUNA_LBFGS_HISTORY {
            state.history.remove(0);
        }
        state.history.push((s, y, 1.0 / sy));
    }
    state.x = candidate;
    state.loss = candidate_loss;
    state.gradient = candidate_gradient;
    let value = -state.loss;
    if value > state.best_value {
        state.best_value = value;
        state.best_x.clone_from(&state.x);
    }
    // The original `reduction <= tolerance` stop test is false for NaN, so a
    // NaN reduction continues the search.
    reduction
        .partial_cmp(&tolerance)
        .is_none_or(Ordering::is_gt)
}

/// Bounded strong-Wolfe line search, with Optuna/SciPy's twenty evaluations
/// and L-BFGS-B's sufficient-decrease and curvature constants.
fn acquisition_line_search(
    eval: &impl Fn(&[f64]) -> f64,
    analytic: &impl Fn(&[f64]) -> Option<Vec<f64>>,
    axes: &Axes,
    upper: &[f64],
    x: &[f64],
    value_gradient: (f64, &[f64], bool),
    direction: &[f64],
) -> Option<(Vec<f64>, f64, Vec<f64>)> {
    let (loss, gradient, first_iteration) = value_gradient;
    let slope = linalg::dot(gradient, direction);
    let maximum = maximum_line_step(x, direction, upper, first_iteration);
    if maximum <= 0.0 {
        return None;
    }
    let mut search = LineSearchState {
        left: 0.0,
        right: f64::INFINITY,
        best: None,
    };
    let context = LineSearchContext {
        eval,
        analytic,
        axes,
        upper,
        x,
        direction,
        loss,
        slope,
        maximum,
    };
    let mut step = 1.0_f64.min(maximum);
    for _ in 0..20 {
        if line_search_step(&context, step, &mut search) {
            return search.best;
        }
        step = next_line_step(step, search.left, search.right, maximum);
    }
    search.best
}

struct LineSearchState {
    left: f64,
    right: f64,
    best: Option<(Vec<f64>, f64, Vec<f64>)>,
}

struct LineSearchContext<'a, Eval, Analytic> {
    eval: &'a Eval,
    analytic: &'a Analytic,
    axes: &'a Axes,
    upper: &'a [f64],
    x: &'a [f64],
    direction: &'a [f64],
    loss: f64,
    slope: f64,
    maximum: f64,
}

fn maximum_line_step(x: &[f64], direction: &[f64], upper: &[f64], first: bool) -> f64 {
    let maximum = x
        .iter()
        .zip(direction)
        .zip(upper)
        .filter_map(|((value, delta), bound)| {
            if *delta > 0.0 {
                Some((bound - value) / delta)
            } else if *delta < 0.0 {
                Some(-value / delta)
            } else {
                None
            }
        })
        .fold(f64::INFINITY, f64::min);
    // SciPy lnsrlb caps the first bounded iteration at one. Later
    // iterations may expand up to the closest coordinate bound.
    if first { maximum.min(1.0) } else { maximum }
}

fn line_search_step<E, A>(
    context: &LineSearchContext<'_, E, A>,
    step: f64,
    search: &mut LineSearchState,
) -> bool
where
    E: Fn(&[f64]) -> f64,
    A: Fn(&[f64]) -> Option<Vec<f64>>,
{
    let candidate: Vec<f64> = context
        .x
        .iter()
        .zip(context.direction)
        .zip(context.upper)
        .map(|((value, delta), bound)| (value + step * delta).clamp(0.0, *bound))
        .collect();
    let candidate_loss = -(context.eval)(&candidate);
    if !candidate_loss.is_finite() || candidate_loss > context.loss + 1e-3 * step * context.slope {
        search.right = step;
        return false;
    }
    let (_, candidate_gradient) = acquisition_loss_gradient(
        context.eval,
        context.analytic,
        context.axes,
        context.upper,
        &candidate,
    );
    let next_slope = linalg::dot(&candidate_gradient, context.direction);
    let converged =
        next_slope.abs() <= -0.9 * context.slope || (step >= context.maximum && next_slope < 0.0);
    search.best = Some((candidate, candidate_loss, candidate_gradient));
    if next_slope >= 0.0 {
        search.right = step;
    } else {
        search.left = step;
    }
    converged
}

fn next_line_step(step: f64, left: f64, right: f64, maximum: f64) -> f64 {
    if right.is_finite() {
        0.5 * (left + right)
    } else {
        (2.0 * step).min(maximum)
    }
}

/// Alternates continuous quasi-Newton refinement and legal discrete moves.
/// No additional random candidates or local starts are introduced.
pub(super) fn bounded_local_search_with_gradient(
    eval: &impl Fn(&[f64]) -> f64,
    analytic: &impl Fn(&[f64]) -> Option<Vec<f64>>,
    axes: &Axes,
    mut point: Vec<f64>,
) -> (Vec<f64>, f64) {
    let mut value = eval(&point);
    for _ in 0..100 {
        (point, value) = bounded_lbfgs_with_gradient(eval, analytic, axes, point);
        if !refine_discrete_axes(eval, axes, &mut point, &mut value) {
            break;
        }
    }
    (point, value)
}

fn refine_discrete_axes(
    eval: &impl Fn(&[f64]) -> f64,
    axes: &Axes,
    point: &mut Vec<f64>,
    value: &mut f64,
) -> bool {
    let mut improved = false;
    for (axis, kind) in axes.kinds.iter().enumerate() {
        let Some(choices) = discrete_choices(kind, axes, axis, point) else {
            continue;
        };
        for choice in choices {
            let mut candidate = point.clone();
            candidate[axis] = choice;
            let candidate_value = eval(&candidate);
            if candidate_value > *value {
                *point = candidate;
                *value = candidate_value;
                improved = true;
            }
        }
    }
    improved
}

fn discrete_choices(
    kind: &AxisKind,
    axes: &Axes,
    axis_index: usize,
    point: &[f64],
) -> Option<Vec<f64>> {
    match kind {
        AxisKind::Discrete {
            choices,
            categorical,
        } if *categorical || choices.len() <= MAX_EXHAUSTIVE => Some(choices.clone()),
        AxisKind::Discrete { choices, .. } => Some(discrete_neighbors(choices, point[axis_index])),
        AxisKind::Snapped => Some(
            [0.25, -0.25, 0.125, -0.125]
                .iter()
                .map(|delta| axes.snap(axis_index, (point[axis_index] + delta).clamp(0.0, 1.0)))
                .collect(),
        ),
        AxisKind::Continuous => None,
    }
}

fn discrete_neighbors(choices: &[f64], point: f64) -> Vec<f64> {
    let index = choices.partition_point(|choice| *choice < point);
    let mut neighbors = Vec::new();
    let mut stride = (choices.len() / 4).max(1);
    while stride > 0 {
        for neighbor in [index.saturating_sub(stride), index.saturating_add(stride)] {
            if let Some(&choice) = choices.get(neighbor) {
                neighbors.push(choice);
            }
        }
        stride /= 2;
    }
    neighbors
}

/// Optuna's modified roulette: best first, then exp(log acquisition - max)
/// without replacement, leaving room for the supplied warm starts.
pub(crate) fn optuna_start_indices(
    scores: &[f64],
    warm_starts: usize,
    rng: &mut impl RngExt,
) -> Vec<usize> {
    let Some(best) = best_score_index(scores) else {
        return Vec::new();
    };
    let weights: Vec<f64> = roulette_weights(scores, best);
    let count = OPTUNA_LOCAL_STARTS
        .saturating_sub(warm_starts + 1)
        .min(weights.iter().filter(|w| **w > 0.0).count());
    roulette_indices(weights, best, count, rng)
}

fn best_score_index(scores: &[f64]) -> Option<usize> {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| {
            a.1.partial_cmp(b.1)
                .unwrap_or_else(|| a.1.total_cmp(b.1))
                .then_with(|| b.0.cmp(&a.0))
        })
        .map(|(index, _)| index)
}

fn roulette_weights(scores: &[f64], best: usize) -> Vec<f64> {
    let mut weights: Vec<f64> = scores
        .iter()
        .enumerate()
        .map(|(index, value)| {
            if index == best || !value.is_finite() {
                0.0
            } else {
                (value - scores[best]).exp()
            }
        })
        .collect();
    let mass: f64 = weights.iter().sum();
    if mass > 0.0 && mass.is_finite() {
        for weight in &mut weights {
            *weight /= mass;
        }
    }
    weights
}

fn roulette_indices(
    mut weights: Vec<f64>,
    best: usize,
    count: usize,
    rng: &mut impl RngExt,
) -> Vec<usize> {
    let mut selected = vec![best];
    // NumPy RandomState.choice draws a batch from a fixed CDF, retains
    // each index's first occurrence, then zeros those weights before the
    // next batch. Reweighting after each draw consumes a different stream.
    while selected.len() < count + 1 {
        let total: f64 = weights.iter().sum();
        if total <= 0.0 || !total.is_finite() {
            break;
        }
        let cdf = cumulative_weights(&weights, total);
        let batch = roulette_batch(&cdf, &weights, count + 1 - selected.len(), rng);
        for index in batch {
            selected.push(index);
            weights[index] = 0.0;
        }
    }
    selected
}

fn cumulative_weights(weights: &[f64], total: f64) -> Vec<f64> {
    let mut cumulative = 0.0;
    weights
        .iter()
        .map(|weight| {
            cumulative += weight;
            cumulative / total
        })
        .collect()
}

fn roulette_batch(cdf: &[f64], weights: &[f64], draws: usize, rng: &mut impl RngExt) -> Vec<usize> {
    let mut batch = Vec::new();
    for _ in 0..draws {
        let draw = rng.random::<f64>();
        let index = cdf.partition_point(|probability| *probability <= draw);
        if weights[index] > 0.0 && !batch.contains(&index) {
            batch.push(index);
        }
    }
    batch
}

/// Builds the seeded Sobol candidate set for an Optuna-style search.
pub(crate) fn optuna_candidates(
    study: &StudyView,
    space: &SpaceSchema,
    axes: &Axes,
    dim: usize,
    seed: u64,
) -> Result<Vec<Vec<f64>>> {
    // Generate in the unit box: mapping through the original distribution and
    // back would quantize stepped axes even when mixed-space search is off,
    // and introduce avoidable roundoff on log and wide continuous ranges.
    let unit = Distribution::try_new_with_float(0.0, 1.0)?;
    let specs: Result<Vec<_>> = space
        .iter()
        .map(|spec| ParamSpec::try_new(spec.name(), unit.clone()))
        .collect();
    let unit_space = SpaceSchema::try_new(specs?)?;
    let qmc = Qmc::new()
        .with_schema_order(true)
        .with_scramble(seed::seed_for_name(seed, "gp-ei-optuna-sobol"));
    (0..OPTUNA_CANDIDATES)
        .map(|index| {
            let number = u64::try_from(index).unwrap_or(u64::MAX);
            // Per-point derived seeds keep QMC's fallback axes varied beyond the
            // embedded Sobol table; the scramble itself stays fixed for the design.
            let meta = TrialMeta::new_with_study_seed(
                TrialId::new(number + 1),
                TrialNumber::new(number),
                seed,
            );
            let sampled = qmc.sample_relative(study, &meta, &unit_space)?;
            let mut point = Vec::with_capacity(dim);
            for spec in &unit_space {
                let value = sampled.get(spec.name()).ok_or_else(|| {
                    error::Error::Sampler("gp Sobol candidate is missing a parameter".into())
                })?;
                point.push(spec.distribution().to_unit(value)?);
            }
            axes.snap_point(&mut point);
            Ok(point)
        })
        .collect()
}

/// Test seam for bounded finite differences on synthetic acquisitions.
#[cfg(test)]
fn bounded_lbfgs(eval: &impl Fn(&[f64]) -> f64, axes: &Axes, point: Vec<f64>) -> (Vec<f64>, f64) {
    bounded_lbfgs_with_gradient(eval, &|_| None, axes, point)
}

/// Test seam for mixed finite-difference local search.
#[cfg(test)]
fn bounded_local_search(
    eval: &impl Fn(&[f64]) -> f64,
    axes: &Axes,
    point: Vec<f64>,
) -> (Vec<f64>, f64) {
    bounded_local_search_with_gradient(eval, &|_| None, axes, point)
}

#[cfg(test)]
mod tests {
    use super::Axes;
    use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
    use rand::rngs::Xoshiro256PlusPlus;
    use rand::{RngExt, SeedableRng};
    use std::cell::Cell;

    /// Builds a unit-interval space with the requested continuous axes.
    fn continuous_space(names: &[&str]) -> SpaceSchema {
        SpaceSchema::try_new(names.iter().map(|name| {
            ParamSpec::try_new(*name, Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap()
        }))
        .unwrap()
    }

    #[test]
    fn local_search_refines_free_axis_when_another_axis_is_at_its_bound() {
        let space = continuous_space(&["x", "y"]);
        let axes = Axes::new(&space, /* mixed */ false);
        // SciPy 1.15.3: minimize(lambda x: 1e8*x[0]+(x[1]-.371)**2,
        // [0., .9], jac=lambda x: [1e8, 2*(x[1]-.371)],
        // bounds=[(0,1)]*2, method="L-BFGS-B").x == [0., .371].
        // The exact constrained maximizer is [0, .371]. The large outward
        // gradient on x must not prevent optimization of the free y axis.
        let eval = |x: &[f64]| -100_000_000.0 * x[0] - (x[1] - 0.371).powi(2);
        let gradient = |x: &[f64]| Some(vec![-100_000_000.0, -2.0 * (x[1] - 0.371)]);
        let (point, value) =
            super::bounded_local_search_with_gradient(&eval, &gradient, &axes, vec![0.0, 0.9]);
        assert!(point[0].abs() < 1e-10);
        assert!((point[1] - 0.371).abs() < 1e-5, "{point:?}");
        assert!(value > -1e-10, "{value}");
    }

    #[test]
    fn bounded_search_finds_a_quadratic_maximum_without_an_analytic_gradient() {
        let space = continuous_space(&["x"]);
        let axes = Axes::new(&space, /* mixed */ false);
        let eval = |x: &[f64]| 2.0 - (x[0] - 0.73).powi(2);

        let (point, value) = super::bounded_lbfgs(&eval, &axes, vec![0.5]);

        assert!((point[0] - 0.73).abs() < 1e-5, "{point:?}");
        assert!(value > 2.0 - 1e-10, "{value}");
    }

    #[test]
    fn local_search_refines_a_mixed_integer_and_continuous_space() {
        let space = SpaceSchema::try_new([
            ParamSpec::try_new("x", Distribution::try_new_with_int(0, 1000).unwrap()).unwrap(),
            ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap();
        let axes = Axes::new(&space, /* mixed */ true);
        let eval = |x: &[f64]| -(x[0] - 0.731).powi(2) - (x[1] - 0.371).powi(2);
        let gradient = |x: &[f64]| Some(vec![-2.0 * (x[0] - 0.731), -2.0 * (x[1] - 0.371)]);
        // 731 is a legal integer choice, and 0.371 is the continuous maximum.
        let (point, value) =
            super::bounded_local_search_with_gradient(&eval, &gradient, &axes, vec![0.0, 0.9]);
        assert!((point[0] - 0.731).abs() < 1e-10);
        assert!((point[1] - 0.371).abs() < 1e-5, "{point:?}");
        assert!(value > -1e-10, "{value}");
    }

    #[test]
    fn lengthscale_preconditioning_refines_anisotropic_and_boundary_starts() {
        let space = continuous_space(&["x", "y"]);
        let mut axes = Axes::new_with_optuna(&space);
        axes.lengthscales = vec![0.0001, 10.0];
        let eval = |x: &[f64]| -((x[0] - 0.371) / 0.0001).powi(2) - ((x[1] - 1.2) / 10.0).powi(2);
        let gradient = |x: &[f64]| {
            Some(vec![
                -2.0 * (x[0] - 0.371) / 0.0001_f64.powi(2),
                -2.0 * (x[1] - 1.2) / 10.0_f64.powi(2),
            ])
        };
        let (point, value) =
            super::bounded_local_search_with_gradient(&eval, &gradient, &axes, vec![0.7, 0.2]);
        assert!((point[0] - 0.371).abs() < 1e-8, "{point:?}");
        assert!((point[1] - 1.0).abs() < 1e-8, "{point:?}");
        assert!((value + 0.0004).abs() < 1e-8, "{value}");
    }

    #[test]
    fn stationary_start_keeps_its_coordinate_and_objective() {
        let space = continuous_space(&["x"]);
        let mut axes = Axes::new_with_optuna(&space);
        axes.lengthscales = vec![0.03];
        let start = vec![0.1];
        let eval = |x: &[f64]| 1.3 - (x[0] - 0.1).powi(2);
        let (point, value) = super::bounded_local_search(&eval, &axes, start.clone());
        assert_eq!(point[0].to_bits(), start[0].to_bits());
        assert_eq!(value.to_bits(), eval(&start).to_bits());
    }

    #[test]
    fn roulette_start_selection_returns_distinct_scored_candidates() {
        let scores = [1.0, 0.0, f64::NEG_INFINITY, 0.5, 1.0];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(17);
        let selected = super::optuna_start_indices(&scores, 0, &mut rng);
        assert_eq!(selected.first(), Some(&0));
        assert_eq!(selected.len(), 4);
        assert!(!selected.contains(&2));
        let mut unique = selected.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), selected.len());
    }

    #[test]
    fn bounded_search_finds_the_constrained_winner_after_a_restart() {
        let space = SpaceSchema::try_new([
            ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
            ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap();
        let axes = Axes::new_with_optuna(&space);
        let (a, c, d, b0, b1) = (2.3, -0.8, 1.9, 0.4, -3.6);
        let (frequency_x, frequency_y, amplitude, phase) = (22.0, 10.0, 3.0, 2.0 / 13.0);
        let eval = |point: &[f64]| {
            let phase = frequency_x * point[0] + frequency_y * point[1] + phase;
            b0 * point[0] + b1 * point[1]
                - 0.5
                    * (a * point[0] * point[0]
                        + 2.0 * c * point[0] * point[1]
                        + d * point[1] * point[1])
                + amplitude * phase.sin()
        };
        let gradient = |point: &[f64]| {
            let phase = frequency_x * point[0] + frequency_y * point[1] + phase;
            let oscillation = amplitude * phase.cos();
            Some(vec![
                b0 - a * point[0] - c * point[1] + oscillation * frequency_x,
                b1 - c * point[0] - d * point[1] + oscillation * frequency_y,
            ])
        };
        let (point, value) =
            super::bounded_local_search_with_gradient(&eval, &gradient, &axes, vec![0.46, 0.02]);
        // SciPy 1.15.3 L-BFGS-B gives this constrained local maximum; the
        // callback gradient is the analytic derivative of `eval` above.
        assert!((point[0] - 0.349_727_66).abs() < 1e-7, "{point:?}");
        assert!(point[1].abs() < 1e-12, "{point:?}");
        assert!((value - 2.999_178_903_1).abs() < 1e-9, "{value}");
    }

    #[test]
    fn bounded_line_search_caps_only_the_first_iteration() {
        let space = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let axes = Axes::new_with_optuna(&space);
        let eval = |x: &[f64]| -0.001 * (x[0] - 0.9).powi(2);
        let gradient = |x: &[f64]| Some(vec![-0.002 * (x[0] - 0.9)]);
        let start = [0.2];
        let loss_gradient = [-0.0014];
        let direction = [0.0014];
        let (first, _, _) = super::acquisition_line_search(
            &eval,
            &gradient,
            &axes,
            &[1.0],
            &start,
            (-eval(&start), &loss_gradient, true),
            &direction,
        )
        .unwrap();
        assert!((first[0] - 0.2014).abs() < 1e-14, "{first:?}");
        let (later, _, _) = super::acquisition_line_search(
            &eval,
            &gradient,
            &axes,
            &[1.0],
            &start,
            (-eval(&start), &loss_gradient, false),
            &direction,
        )
        .unwrap();
        assert!(later[0] > 0.27, "later iterations may expand: {later:?}");
    }

    #[test]
    fn bounded_search_expands_only_after_the_first_iteration() {
        let axes = Axes::new(&continuous_space(&["x"]), /* mixed */ false);
        let eval = |point: &[f64]| {
            let distance = point[0] - 0.2;
            let gain = if distance <= 0.0 {
                0.1 * distance
            } else if distance <= 0.1 {
                0.1 * distance - 0.025 * distance * distance
            } else {
                0.1 * 0.1 - 0.025 * 0.01 + 0.095 * (distance - 0.1)
                    - 0.075 * (distance - 0.1) * (distance - 0.1)
            };
            -1e8 + gain
        };
        let gradient = |point: &[f64]| {
            let distance = point[0] - 0.2;
            Some(vec![if distance <= 0.0 {
                0.1
            } else if distance <= 0.1 {
                0.1 - 0.05 * distance
            } else {
                0.095 - 0.15 * (distance - 0.1)
            }])
        };
        let (point, _) = super::bounded_lbfgs_with_gradient(&eval, &gradient, &axes, vec![0.2]);
        assert!((point[0] - 0.3).abs() < 1e-14, "{point:?}");
    }

    #[test]
    fn limited_memory_hessian_and_cauchy_path_match_dense_golden() {
        let history = vec![
            (vec![0.2, -0.1], vec![0.4, 0.05], 1.0 / 0.075),
            (vec![-0.1, 0.3], vec![-0.02, 0.7], 1.0 / 0.212),
        ];
        // Independent 60-digit dense mpmath BFGS updates:
        // B = [[2.520425975815752, .7734753252719173],
        //      [.7734753252719173, 2.591158441757306]].
        let hessian = super::SearchHessian::new(&history);
        let product = hessian.product(&[0.7, -0.4]);
        assert!((product[0] - 1.454_908_052_962_259_4).abs() < 1e-12);
        assert!((product[1] + 0.495_030_649_012_580_2).abs() < 1e-12);
        let point = hessian.cauchy_point(&[0.2, 0.8], &[-1.0, 2.0], &[1.0, 1.0]);
        // The path hits y=0 at t=.4, then minimizes the remaining quadratic.
        let expected = 0.6
            + (1.0 - 0.4 * 2.520_425_975_815_752 + 0.8 * 0.773_475_325_271_917_3)
                / 2.520_425_975_815_752;
        assert!((point[0] - expected).abs() < 1e-12, "{point:?}");
        assert!(point[1].abs() < 1e-12);
    }

    #[test]
    fn lbfgs_keeps_searching_after_nan_initial_loss() {
        let space = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let axes = Axes::new(&space, /* mixed */ false);
        let eval = |x: &[f64]| {
            if x[0].to_bits() == 0.5_f64.to_bits() {
                f64::NAN
            } else {
                -(x[0] - 0.8).powi(2)
            }
        };
        let gradient_calls = Cell::new(0);
        let analytic = |_: &[f64]| {
            gradient_calls.set(gradient_calls.get() + 1);
            Some(vec![0.1])
        };
        super::projected_lbfgs(&eval, &analytic, &axes, &[1.0], vec![0.5]);
        assert!(gradient_calls.get() >= 3, "{}", gradient_calls.get());
    }

    #[test]
    fn local_search_combines_discrete_moves_with_continuous_refinement() {
        let space = SpaceSchema::try_new([
            ParamSpec::try_new("x", Distribution::try_new_with_int(0, 1000).unwrap()).unwrap(),
            ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap();
        let axes = Axes::new(&space, /* mixed */ true);
        let eval = |x: &[f64]| -(x[0] - 0.731).powi(2) - (x[1] - 0.371).powi(2);
        let (point, value) = super::bounded_local_search(&eval, &axes, vec![0.0, 0.9]);
        assert!((point[0] - 0.731).abs() < 1e-10);
        assert!((point[1] - 0.371).abs() < 1e-5, "{point:?}");
        assert!(value > -1e-10, "{value}");
    }

    #[test]
    fn stationary_start_keeps_exact_coordinates_after_preconditioning() {
        let space = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let mut axes = Axes::new_with_optuna(&space);
        axes.lengthscales = vec![0.03];
        let start = vec![0.1];
        let eval = |x: &[f64]| -(x[0] - 0.1).powi(2);
        let (point, value) = super::bounded_lbfgs(&eval, &axes, start.clone());
        assert_eq!(point[0].to_bits(), start[0].to_bits());
        assert!(value.abs() < f64::EPSILON);
    }

    #[test]
    fn cauchy_path_handles_outward_boundary_gradients_and_ordered_breakpoints() {
        let (path, breaks) =
            super::cauchy_breakpoints(&[1.0, 0.5, 0.5], &[-1.0, -1.0, 1.0], &[1.0, 1.0, 1.0]);
        assert_eq!(path, vec![0.0, 1.0, -1.0]);
        assert_eq!(breaks, vec![(0.5, 1), (0.5, 2), (f64::INFINITY, 3)]);
        let (zero_path, zero_breaks) =
            super::cauchy_breakpoints(&[0.5, 0.5], &[0.0, 0.0], &[1.0, 1.0]);
        assert_eq!(zero_path, vec![0.0, 0.0]);
        assert_eq!(zero_breaks, vec![(f64::INFINITY, 2)]);
        let (_, zero_bound_breaks) = super::cauchy_breakpoints(&[1.0], &[0.0], &[1.0]);
        assert_eq!(zero_bound_breaks, vec![(f64::INFINITY, 1)]);

        let point =
            super::SearchHessian::new(&[]).cauchy_point(&[0.5, 1.0], &[-1.0, -1.0], &[1.0, 1.0]);
        assert_eq!(point, vec![1.0, 1.0]);
    }

    #[test]
    fn projected_gradient_and_outward_direction_respect_both_bounds() {
        let x = [0.0, 0.0, 1.0, 1.0, 0.5];
        let upper = [1.0; 5];
        let gradient = [2.0, -2.0, -3.0, 3.0, 4.0];
        assert_eq!(
            super::projected_gradient(&x, &gradient, &upper),
            vec![0.0, -2.0, 0.0, 3.0, 4.0]
        );

        let mut direction = [-1.0, 1.0, 1.0, -1.0, 2.0];
        super::zero_outward_direction(&mut direction, &x, &upper);
        assert!(
            direction
                .iter()
                .zip([0.0, 1.0, 0.0, -1.0, 2.0])
                .all(|(actual, expected)| (actual - expected).abs() < 1e-12)
        );
    }

    #[test]
    fn projected_convergence_uses_maximum_projected_coordinate_norm() {
        let state = super::LbfgsState {
            x: vec![0.5, 1.0],
            best_x: vec![0.5, 1.0],
            best_value: 0.0,
            loss: 0.0,
            gradient: vec![0.009, -2.0],
            history: Vec::new(),
        };
        assert!(super::projected_converged(&state, &[1.0, 1.0]));

        let state = super::LbfgsState {
            gradient: vec![0.01, 0.0],
            ..state
        };
        assert!(!super::projected_converged(&state, &[1.0, 1.0]));
    }

    #[test]
    fn search_direction_falls_back_from_non_descent_and_rejects_zero_motion() {
        let mut state = super::LbfgsState {
            x: vec![0.0],
            best_x: vec![0.0],
            best_value: 0.0,
            loss: 0.0,
            gradient: vec![1.0],
            history: vec![(vec![1.0], vec![1.0], 1.0)],
        };
        assert!(super::lbfgs_search_direction(&mut state, &[1.0]).is_none());
        assert_eq!(
            state.history.len(),
            0,
            "non-descent history must be cleared"
        );

        state.gradient[0] = 0.0;
        assert!(super::lbfgs_search_direction(&mut state, &[1.0]).is_none());
    }

    #[test]
    fn accepted_steps_keep_bounded_history_and_only_replace_a_better_winner() {
        let mut state = super::LbfgsState {
            x: vec![0.0],
            best_x: vec![0.0],
            best_value: 0.0,
            loss: 0.0,
            gradient: vec![-1.0],
            history: (0..super::OPTUNA_LBFGS_HISTORY)
                .map(|_| (vec![1.0], vec![1.0], 1.0))
                .collect(),
        };
        state.history[0] = (vec![0.25], vec![0.5], 2.0);
        let keep_going = super::accept_lbfgs_step(&mut state, vec![1.0], -1.0, vec![0.0]);
        assert!(keep_going);
        assert_eq!(state.history.len(), super::OPTUNA_LBFGS_HISTORY);
        assert_eq!(state.history[0].0, vec![1.0]);
        assert_eq!(state.best_x, vec![1.0]);

        let continue_after_nan =
            super::accept_lbfgs_step(&mut state, vec![0.5], f64::NAN, vec![0.0]);
        assert!(continue_after_nan);
        assert_eq!(state.best_x, vec![1.0]);

        let mut curvature_floor = super::LbfgsState {
            x: vec![0.0],
            best_x: vec![0.0],
            best_value: 0.0,
            loss: 0.0,
            gradient: vec![0.0],
            history: Vec::new(),
        };
        assert!(super::accept_lbfgs_step(
            &mut curvature_floor,
            vec![1.0],
            -1.0,
            vec![1e-12],
        ));
        assert_eq!(
            curvature_floor.history.len(),
            0,
            "curvature-floor step must not add history"
        );

        state.best_x = vec![0.5];
        state.best_value = 1.0;
        state.loss = -1.0;
        assert!(!super::accept_lbfgs_step(
            &mut state,
            vec![0.25],
            -1.0,
            vec![0.0]
        ));
        assert_eq!(state.best_x, vec![0.5]);
    }

    #[test]
    fn line_search_enforces_bounds_armijo_and_strong_wolfe_conditions() {
        let space = continuous_space(&["x"]);
        let axes = Axes::new_with_optuna(&space);
        let increasing = |point: &[f64]| -((point[0] - 0.8).powi(2));
        let gradient = |point: &[f64]| Some(vec![-2.0 * (point[0] - 0.8)]);
        assert!(
            super::acquisition_line_search(
                &increasing,
                &gradient,
                &axes,
                &[1.0],
                &[1.0],
                (-(increasing(&[1.0])), &[-0.4], false),
                &[1.0],
            )
            .is_none()
        );

        let result = super::acquisition_line_search(
            &increasing,
            &gradient,
            &axes,
            &[1.0],
            &[0.2],
            (-(increasing(&[0.2])), &[-1.2], false),
            &[1.0],
        )
        .expect("a bounded ascent step should satisfy the line search");
        assert!(result.0[0] <= 1.0);
        assert!(result.1 <= -increasing(&[0.2]));
        assert!((result.0[0] - 1.0).abs() < 1e-12, "{result:?}");
        assert!((result.2[0] - 0.4).abs() < 1e-12, "{result:?}");
    }

    #[test]
    fn line_search_rejects_nonfinite_trials_and_brackets_the_next_step() {
        let space = continuous_space(&["x"]);
        let axes = Axes::new_with_optuna(&space);
        let eval = |point: &[f64]| {
            if point[0] > 0.3 { f64::NAN } else { point[0] }
        };
        let gradient = |_: &[f64]| Some(vec![1.0]);
        let context = super::LineSearchContext {
            eval: &eval,
            analytic: &gradient,
            axes: &axes,
            upper: &[1.0],
            x: &[0.0],
            direction: &[1.0],
            loss: 0.0,
            slope: -1.0,
            maximum: 1.0,
        };
        let mut state = super::LineSearchState {
            left: 0.0,
            right: f64::INFINITY,
            best: None,
        };
        assert!(!super::line_search_step(&context, 0.5, &mut state));
        assert!((state.right - 0.5).abs() < 1e-12);
        assert_eq!(state.best, None);
        assert!((super::next_line_step(0.5, 0.0, 0.5, 1.0) - 0.25).abs() < 1e-12);
        assert!((super::next_line_step(0.5, 0.5, f64::INFINITY, 2.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn line_search_backtracks_after_an_invalid_first_candidate() {
        let space = continuous_space(&["x"]);
        let axes = Axes::new_with_optuna(&space);
        let eval = |point: &[f64]| {
            if point[0] > 0.3 {
                f64::NAN
            } else {
                -(point[0] - 0.25).powi(2)
            }
        };
        let gradient = |point: &[f64]| Some(vec![-2.0 * (point[0] - 0.25)]);
        let result = super::acquisition_line_search(
            &eval,
            &gradient,
            &axes,
            &[1.0],
            &[0.0],
            (0.0625, &[-0.5], false),
            &[1.0],
        )
        .expect("a smaller line-search step is finite and improving");
        assert!((result.0[0] - 0.25).abs() < 1e-12);
    }

    #[test]
    fn line_search_accepts_exact_armijo_equality_and_brackets_zero_slope() {
        let space = continuous_space(&["x"]);
        let axes = Axes::new_with_optuna(&space);
        let eval = |point: &[f64]| {
            if (point[0] - 0.5).abs() < f64::EPSILON {
                -0.9995
            } else {
                0.0
            }
        };
        let analytic = |_: &[f64]| Some(vec![0.0]);
        let context = super::LineSearchContext {
            eval: &eval,
            analytic: &analytic,
            axes: &axes,
            upper: &[1.0],
            x: &[0.0],
            direction: &[1.0],
            loss: 1.0,
            slope: -1.0,
            maximum: 1.0,
        };
        let mut search = super::LineSearchState {
            left: 0.0,
            right: f64::INFINITY,
            best: None,
        };
        assert!(super::line_search_step(&context, 0.5, &mut search));
        assert!((search.right - 0.5).abs() < 1e-12);
        assert!((search.best.expect("Armijo equality is accepted").0[0] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn discrete_refinement_checks_exhaustive_categorical_snapped_and_large_axes() {
        let small = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_int(0, 4).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let small_axes = Axes::new_with_optuna(&small);
        let choices = super::discrete_choices(&small_axes.kinds[0], &small_axes, 0, &[0.5])
            .expect("small discrete axis choices");
        assert_eq!(choices.len(), 5);
        let categorical_choices = vec![
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            16.0,
        ];
        let categorical = super::AxisKind::Discrete {
            choices: categorical_choices.clone(),
            categorical: true,
        };
        assert_eq!(
            super::discrete_choices(&categorical, &small_axes, 0, &[0.5])
                .expect("categorical axes always enumerate"),
            categorical_choices
        );

        let large = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_int(0, 1000).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let large_axes = Axes::new_with_optuna(&large);
        let neighbors = super::discrete_choices(&large_axes.kinds[0], &large_axes, 0, &[0.5])
            .expect("large discrete neighbors");
        assert_eq!(neighbors.len(), 16);
        assert!(neighbors.iter().all(|choice| (0.0..=1.0).contains(choice)));
        assert_eq!(
            super::discrete_neighbors(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 4.0),
            vec![2.0, 6.0, 3.0, 5.0]
        );
        assert_eq!(super::discrete_neighbors(&[0.0, 1.0], 0.5), vec![0.0]);

        let stepped = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_stepped_float(0.0, 1_048_576.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let stepped_axes = Axes::new_with_optuna(&stepped);
        assert!(matches!(stepped_axes.kinds[0], super::AxisKind::Snapped));
        let snapped = super::discrete_choices(&stepped_axes.kinds[0], &stepped_axes, 0, &[0.5])
            .expect("stepped axis neighbors");
        assert_eq!(snapped.len(), 4);
        assert!(snapped.iter().all(|choice| (0.0..=1.0).contains(choice)));
        let expected = [0.75, 0.25, 0.625, 0.375].map(|choice| stepped_axes.snap(0, choice));
        assert!(
            snapped
                .iter()
                .zip(expected)
                .all(|(actual, expected)| (actual - expected).abs() < 1e-12)
        );

        let mut point = vec![0.0];
        let mut value = 0.0;
        assert!(super::refine_discrete_axes(
            &|point: &[f64]| point[0],
            &large_axes,
            &mut point,
            &mut value,
        ));
        assert!(value > 0.0);
        assert!(!super::refine_discrete_axes(
            &|_: &[f64]| 0.0,
            &large_axes,
            &mut point,
            &mut value,
        ));
    }

    #[test]
    fn roulette_scores_handle_ties_nonfinite_values_warm_starts_and_cdf_edges() {
        assert_eq!(super::best_score_index(&[1.0, 1.0]), Some(0));
        assert_eq!(super::best_score_index(&[]), None);
        assert_eq!(
            super::roulette_weights(&[2.0, 1.0, f64::NAN, f64::NEG_INFINITY], 0),
            vec![0.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(super::cumulative_weights(&[1.0, 1.0], 2.0), vec![0.5, 1.0]);

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(9);
        let selected = super::optuna_start_indices(&[1.0, 0.0, -1.0], 100, &mut rng);
        assert_eq!(selected, vec![0]);
    }

    #[test]
    fn roulette_batch_handles_cdf_equality_without_repeating_an_index() {
        let mut probe = Xoshiro256PlusPlus::seed_from_u64(71);
        let draw = probe.random::<f64>();
        let weights = [draw, 1.0 - draw];
        let cdf = super::cumulative_weights(&weights, weights.iter().sum());
        assert!((cdf[0] - draw).abs() < f64::EPSILON);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(71);
        assert_eq!(super::roulette_batch(&cdf, &weights, 1, &mut rng), vec![1]);

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(13);
        assert_eq!(
            super::roulette_batch(&[1.0, 1.0], &[1.0, 0.0], 2, &mut rng),
            vec![0]
        );
    }

    #[test]
    fn cauchy_segment_preserves_early_stop_and_breakpoint_results() {
        let hessian = super::SearchHessian::new(&[]);

        let x = [0.5];
        let gradient = [1.0];
        let upper = [4.0];
        let mut point = x;
        let mut path = [1.0];
        let mut state = super::CauchyPath {
            x: &x,
            gradient: &gradient,
            upper: &upper,
            point: &mut point,
            path: &mut path,
            elapsed: 0.0,
        };
        assert!(hessian.advance_cauchy_segment(&mut state, 1.0, 0));
        assert_eq!(point.map(f64::to_bits), x.map(f64::to_bits));

        let x = [0.0];
        let gradient = [-1.0];
        let upper = [4.0];
        let mut point = x;
        let mut path = [1.0];
        let mut state = super::CauchyPath {
            x: &x,
            gradient: &gradient,
            upper: &upper,
            point: &mut point,
            path: &mut path,
            elapsed: 0.0,
        };
        assert!(hessian.advance_cauchy_segment(&mut state, 1.0, 0));
        assert_eq!(point.map(f64::to_bits), [1.0_f64.to_bits()]);

        let mut point = x;
        let mut path = [1.0];
        let mut state = super::CauchyPath {
            x: &x,
            gradient: &gradient,
            upper: &upper,
            point: &mut point,
            path: &mut path,
            elapsed: 0.0,
        };
        assert!(hessian.advance_cauchy_segment(&mut state, 2.0, 0));
        assert_eq!(point.map(f64::to_bits), [1.0_f64.to_bits()]);

        let gradient = [-3.0];
        let mut point = x;
        let mut path = [1.0];
        let mut state = super::CauchyPath {
            x: &x,
            gradient: &gradient,
            upper: &upper,
            point: &mut point,
            path: &mut path,
            elapsed: 1.0,
        };
        assert!(!hessian.advance_cauchy_segment(&mut state, 3.0, 0));
        assert_eq!(point.map(f64::to_bits), upper.map(f64::to_bits));

        let flat_hessian = super::SearchHessian::new(&[(vec![1.0], vec![0.0], 1.0)]);
        let gradient = [-1.0];
        let mut point = x;
        let mut path = [1.0];
        let mut state = super::CauchyPath {
            x: &x,
            gradient: &gradient,
            upper: &upper,
            point: &mut point,
            path: &mut path,
            elapsed: 0.0,
        };
        assert!(flat_hessian.advance_cauchy_segment(&mut state, f64::INFINITY, 0));
        assert_eq!(point.map(f64::to_bits), x.map(f64::to_bits));
    }

    #[test]
    fn projected_stops_and_search_direction_use_strict_thresholds() {
        let state = super::LbfgsState {
            x: vec![0.01],
            best_x: vec![0.01],
            best_value: 0.0,
            loss: 0.0,
            gradient: vec![0.01],
            history: Vec::new(),
        };
        assert!(!super::projected_converged(&state, &[1.0]));

        let mut state = super::LbfgsState {
            x: vec![0.5],
            best_x: vec![0.5],
            best_value: 0.0,
            loss: 0.0,
            gradient: vec![1e-6],
            history: Vec::new(),
        };
        assert!(super::lbfgs_search_direction(&mut state, &[1.0]).is_none());
    }

    #[test]
    fn accepted_step_tolerance_scales_with_large_losses_and_small_reductions() {
        let mut state = super::LbfgsState {
            x: vec![0.0],
            best_x: vec![0.0],
            best_value: -1.0,
            loss: 1.0,
            gradient: vec![0.0],
            history: Vec::new(),
        };
        assert!(super::accept_lbfgs_step(
            &mut state,
            vec![0.0],
            1.0 - 1e-8,
            vec![0.0],
        ));

        state.loss = 1e8;
        state.x = vec![0.0];
        state.gradient = vec![0.0];
        assert!(!super::accept_lbfgs_step(
            &mut state,
            vec![0.0],
            1e8 - 0.1,
            vec![0.0],
        ));
    }

    #[test]
    fn line_search_rejects_loss_between_armijo_sign_thresholds() {
        let axes = Axes::new_with_optuna(&continuous_space(&["x"]));
        let eval = |point: &[f64]| {
            if point[0].to_bits() == 0.5_f64.to_bits() {
                -0.0002
            } else {
                0.0
            }
        };
        let analytic = |_: &[f64]| Some(vec![-0.5]);
        let context = super::LineSearchContext {
            eval: &eval,
            analytic: &analytic,
            axes: &axes,
            upper: &[1.0],
            x: &[0.0],
            direction: &[1.0],
            loss: 0.0,
            slope: -1.0,
            maximum: 1.0,
        };
        let mut search = super::LineSearchState {
            left: 0.0,
            right: f64::INFINITY,
            best: None,
        };
        assert!(!super::line_search_step(&context, 0.5, &mut search));
        assert_eq!(search.right.to_bits(), 0.5_f64.to_bits());
        assert!(search.best.is_none());
    }

    #[test]
    fn line_search_uses_armijo_step_scaling_and_wolfe_conjunction() {
        let axes = Axes::new_with_optuna(&continuous_space(&["x"]));
        let eval = |point: &[f64]| {
            if point[0].to_bits() == 2.0_f64.to_bits() || point[0].to_bits() == 0.5_f64.to_bits() {
                0.001
            } else {
                0.0
            }
        };
        let analytic = |_: &[f64]| Some(vec![1.0]);
        let context = super::LineSearchContext {
            eval: &eval,
            analytic: &analytic,
            axes: &axes,
            upper: &[4.0],
            x: &[0.0],
            direction: &[1.0],
            loss: 0.0,
            slope: -1.0,
            maximum: 4.0,
        };
        let mut search = super::LineSearchState {
            left: 0.0,
            right: f64::INFINITY,
            best: None,
        };
        assert!(!super::line_search_step(&context, 2.0, &mut search));
        assert_eq!(search.right.to_bits(), 2.0_f64.to_bits());
        assert!(search.best.is_none());

        let context = super::LineSearchContext {
            slope: -0.1,
            maximum: 2.0,
            ..context
        };
        let mut search = super::LineSearchState {
            left: 0.0,
            right: f64::INFINITY,
            best: None,
        };
        assert!(!super::line_search_step(&context, 0.5, &mut search));
        assert!(search.best.is_some());
    }

    #[test]
    fn line_search_accepts_exact_wolfe_and_bound_equalities() {
        let axes = Axes::new_with_optuna(&continuous_space(&["x"]));
        let eval = |point: &[f64]| {
            if point[0].to_bits() == 0.5_f64.to_bits() || point[0].to_bits() == 1.0_f64.to_bits() {
                0.001
            } else {
                0.0
            }
        };
        let at_wolfe_boundary = |_: &[f64]| Some(vec![0.9]);
        let context = super::LineSearchContext {
            eval: &eval,
            analytic: &at_wolfe_boundary,
            axes: &axes,
            upper: &[2.0],
            x: &[0.0],
            direction: &[1.0],
            loss: 0.0,
            slope: -1.0,
            maximum: 2.0,
        };
        let mut search = super::LineSearchState {
            left: 0.0,
            right: f64::INFINITY,
            best: None,
        };
        assert!(super::line_search_step(&context, 0.5, &mut search));

        let at_negative_slope = |_: &[f64]| Some(vec![1.0]);
        let context = super::LineSearchContext {
            eval: &eval,
            analytic: &at_negative_slope,
            axes: &axes,
            upper: &[2.0],
            x: &[0.0],
            direction: &[1.0],
            loss: 0.0,
            slope: -1.0,
            maximum: 1.0,
        };
        let mut search = super::LineSearchState {
            left: 0.0,
            right: f64::INFINITY,
            best: None,
        };
        assert!(super::line_search_step(&context, 1.0, &mut search));

        let at_moderate_slope = |_: &[f64]| Some(vec![1.0]);
        let context = super::LineSearchContext {
            eval: &eval,
            analytic: &at_moderate_slope,
            axes: &axes,
            upper: &[2.0],
            x: &[0.0],
            direction: &[1.0],
            loss: 0.0,
            slope: -2.0,
            maximum: 2.0,
        };
        let mut search = super::LineSearchState {
            left: 0.0,
            right: f64::INFINITY,
            best: None,
        };
        assert!(super::line_search_step(&context, 0.5, &mut search));
    }

    #[test]
    fn line_search_uses_its_twentieth_backtracking_evaluation() {
        let axes = Axes::new_with_optuna(&continuous_space(&["x"]));
        let start = 0.25;
        let target = start + 2.0_f64.powi(-19);
        let eval = |point: &[f64]| {
            if point[0].to_bits() == target.to_bits() {
                0.002 * 2.0_f64.powi(-19)
            } else {
                f64::NAN
            }
        };
        let gradient = |_: &[f64]| Some(vec![-0.5]);
        let result = super::acquisition_line_search(
            &eval,
            &gradient,
            &axes,
            &[10.0],
            &[start],
            (0.0, &[-1.0], false),
            &[1.0],
        )
        .expect("the twentieth backtracking trial is finite and satisfies Wolfe");
        assert_eq!(
            result
                .0
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![target.to_bits()]
        );
    }

    #[test]
    fn discrete_choice_threshold_enumerates_every_choice() {
        let choices: Vec<f64> = (0..super::MAX_EXHAUSTIVE)
            .map(|choice| f64::from(u32::try_from(choice).unwrap()))
            .collect();
        let kind = super::AxisKind::Discrete {
            choices: choices.clone(),
            categorical: false,
        };
        let axes = Axes::new(&continuous_space(&["x"]), /* mixed */ false);
        assert_eq!(
            super::discrete_choices(&kind, &axes, 0, &[0.5]),
            Some(choices)
        );

        let integer_space = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_int(0, 4).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let integer_axes = Axes::new(&integer_space, /* mixed */ true);
        let mut point = vec![0.0];
        let mut value = 0.0;
        assert!(!super::refine_discrete_axes(
            &|_: &[f64]| 0.0,
            &integer_axes,
            &mut point,
            &mut value,
        ));
        assert_eq!(point, vec![0.0]);
        assert_eq!(value.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn roulette_selection_ignores_zero_weight_candidates() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        let selected = super::optuna_start_indices(&[2.0, 1.0, f64::NEG_INFINITY], 0, &mut rng);
        assert_eq!(selected, vec![0, 1]);
        let mut expected_rng = Xoshiro256PlusPlus::seed_from_u64(3);
        let _ = expected_rng.random::<f64>();
        assert_eq!(
            rng.random::<f64>().to_bits(),
            expected_rng.random::<f64>().to_bits()
        );

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        assert_eq!(
            super::roulette_batch(&[1.0], &[0.0], 1, &mut rng).len(),
            0,
            "zero-weight candidates must not be selected"
        );
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(13);
        assert_eq!(
            super::roulette_batch(&[1.0, 1.0], &[1.0, 0.0], 2, &mut rng),
            vec![0]
        );
    }

    #[test]
    fn local_search_handles_a_zero_derivative_at_a_cauchy_breakpoint() {
        let axes = Axes::new(&continuous_space(&["x", "y"]), /* mixed */ false);
        let tiny = 2.0_f64.powi(-540);
        let eval = |point: &[f64]| point[0] + point[1].powi(2) + tiny * point[1];
        let gradient = |point: &[f64]| Some(vec![1.0, 2.0 * point[1] + tiny]);

        let (point, value) =
            super::bounded_local_search_with_gradient(&eval, &gradient, &axes, vec![0.5, 0.0]);

        // At the accepted point (1, tiny), both y terms underflow to zero,
        // so the returned acquisition is exactly 1.
        assert_eq!(point[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(point[1].to_bits(), tiny.to_bits());
        assert_eq!(value.to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn local_search_accepts_the_curvature_equality_candidate() {
        let axes = Axes::new(&continuous_space(&["x", "y"]), /* mixed */ false);
        let start = 2.0_f64.powi(-100);
        let eval = |point: &[f64]| {
            1.25 * point[1] - point[1].powi(2) - 2.0_f64.powi(30) * (point[0] - start) * point[1]
        };
        let gradient = |point: &[f64]| {
            Some(vec![
                -2.0_f64.powi(30) * point[1],
                1.25 - 2.0 * point[1] - 2.0_f64.powi(30) * (point[0] - start),
            ])
        };

        let (point, value) =
            super::bounded_local_search_with_gradient(&eval, &gradient, &axes, vec![start, 0.0]);

        // At y=1/2, 5y/4-y² is 3/8; the tiny x offset contributes a
        // nonnegative correction. The quarter-step candidate is only 1/4.
        assert!(value >= 0.375, "{value}");
        assert!(point[1] > 0.5, "{point:?}");
    }

    #[test]
    fn projected_gradient_preserves_negative_zero_at_both_bounds() {
        let axes = Axes::new(&continuous_space(&["x", "y"]), /* mixed */ false);
        let eval = |point: &[f64]| point[1];
        let analytic = |_: &[f64]| Some(vec![0.0, 1.0]);
        let negative_zero = (-0.0_f64).to_bits();

        for x in [[0.0, 0.5], [1.0, 0.5]] {
            let (_, gradient) =
                super::acquisition_loss_gradient(&eval, &analytic, &axes, &[1.0, 1.0], &x);
            let projected = super::projected_gradient(&x, &gradient, &[1.0, 1.0]);
            assert_eq!(
                projected[0].to_bits(),
                negative_zero,
                "x={x:?}, gradient={gradient:?}"
            );
        }
    }
}
