//! The acquisition maximizer: Sobol candidates, roulette local starts and the
//! bounded L-BFGS local search with discrete moves.

use super::extended_path::{Axes, AxisKind, MAX_EXHAUSTIVE};
use crate::gp::linalg;
use crate::gp::{OPTUNA_CANDIDATES, OPTUNA_LOCAL_STARTS, Result};
use atune_core::id::{TrialId, TrialNumber};
use atune_core::sampler::{Qmc, Sampler};
use atune_core::seed;
use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
use atune_core::study::StudyView;
use atune_core::trial::TrialMeta;
use rand::RngExt;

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
        let mut elapsed = 0.0;
        for (time, axis) in breaks {
            let displacement: Vec<f64> = point.iter().zip(x).map(|(a, b)| a - b).collect();
            let correction = self.product(&displacement);
            let derivative = linalg::dot(gradient, &path) + linalg::dot(&correction, &path);
            if derivative >= 0.0 {
                break;
            }
            let curvature = linalg::dot(&path, &self.product(&path));
            let optimum = if curvature > 0.0 {
                -derivative / curvature
            } else {
                f64::INFINITY
            };
            let interval = time - elapsed;
            let step = optimum.min(interval);
            if !step.is_finite() {
                break;
            }
            let point_path_bounds = point.iter_mut().zip(&path).zip(upper);
            for ((slot, delta), bound) in point_path_bounds {
                *slot = (*slot + step * delta).clamp(0.0, *bound);
            }
            if optimum <= interval {
                break;
            }
            point[axis] = if path[axis] > 0.0 { upper[axis] } else { 0.0 };
            path[axis] = 0.0;
            elapsed = time;
        }
        point
    }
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
    let mut best_x = x.clone();
    let mut best_value = eval(&x);
    let (mut loss, mut gradient) = acquisition_loss_gradient(eval, analytic, axes, upper, &x);
    let mut history: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();

    for iteration in 0..OPTUNA_LBFGS_ITERATIONS {
        let projected_norm = x
            .iter()
            .zip(&gradient)
            .zip(upper)
            .map(|((value, grad), bound)| (value - (value - grad).clamp(0.0, *bound)).abs())
            .fold(0.0, f64::max);
        if projected_norm < 1e-2 {
            break;
        }
        let projected: Vec<f64> = x
            .iter()
            .zip(&gradient)
            .zip(upper)
            .map(|((value, grad), bound)| {
                if (*value <= 0.0 && *grad > 0.0) || (*value >= *bound && *grad < 0.0) {
                    0.0
                } else {
                    *grad
                }
            })
            .collect();
        let mut direction = bounded_lbfgs_direction(&x, &gradient, upper, &history);
        for (axis, delta) in direction.iter_mut().enumerate() {
            if (x[axis] <= 0.0 && *delta < 0.0) || (x[axis] >= upper[axis] && *delta > 0.0) {
                *delta = 0.0;
            }
        }
        if linalg::dot(&gradient, &direction) >= 0.0 {
            history.clear();
            direction = projected.iter().map(|g| -g).collect();
        }
        let directional = linalg::dot(&gradient, &direction);
        if !directional.is_finite() || directional >= -1e-12 {
            break;
        }
        let Some((candidate, candidate_loss, candidate_gradient)) = acquisition_line_search(
            eval,
            analytic,
            axes,
            upper,
            &x,
            (loss, &gradient, iteration == 0),
            &direction,
        ) else {
            break;
        };
        let reduction = loss - candidate_loss;
        let tolerance = 1e7 * f64::EPSILON * loss.abs().max(candidate_loss.abs()).max(1.0);
        let s: Vec<f64> = candidate.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = candidate_gradient
            .iter()
            .zip(&gradient)
            .map(|(a, b)| a - b)
            .collect();
        let sy = linalg::dot(&s, &y);
        if sy > 1e-12 {
            if history.len() == OPTUNA_LBFGS_HISTORY {
                history.remove(0);
            }
            history.push((s, y, 1.0 / sy));
        }
        x = candidate;
        loss = candidate_loss;
        gradient = candidate_gradient;
        let value = -loss;
        if value > best_value {
            best_value = value;
            best_x.clone_from(&x);
        }
        if reduction <= tolerance {
            break;
        }
    }
    (best_x, best_value)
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
    let maximum = if first_iteration {
        maximum.min(1.0)
    } else {
        maximum
    };
    if maximum <= 0.0 {
        return None;
    }
    let mut step = 1.0_f64.min(maximum);
    let mut left = 0.0;
    let mut right = f64::INFINITY;
    let mut best = None;
    for _ in 0..20 {
        let candidate: Vec<f64> = x
            .iter()
            .zip(direction)
            .zip(upper)
            .map(|((value, delta), bound)| (value + step * delta).clamp(0.0, *bound))
            .collect();
        let candidate_loss = -eval(&candidate);
        if !candidate_loss.is_finite() || candidate_loss > loss + 1e-3 * step * slope {
            right = step;
        } else {
            let (_, candidate_gradient) =
                acquisition_loss_gradient(eval, analytic, axes, upper, &candidate);
            let next_slope = linalg::dot(&candidate_gradient, direction);
            let converged =
                next_slope.abs() <= -0.9 * slope || (step >= maximum && next_slope < 0.0);
            best = Some((candidate, candidate_loss, candidate_gradient));
            if converged {
                return best;
            }
            if next_slope >= 0.0 {
                right = step;
            } else {
                left = step;
            }
        }
        step = if right.is_finite() {
            0.5 * (left + right)
        } else {
            (2.0 * step).min(maximum)
        };
    }
    best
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
        let mut improved = false;
        for (axis, kind) in axes.kinds.iter().enumerate() {
            let choices = match kind {
                AxisKind::Discrete {
                    choices,
                    categorical,
                } if *categorical || choices.len() <= MAX_EXHAUSTIVE => choices.clone(),
                AxisKind::Discrete { choices, .. } => {
                    let index = choices.partition_point(|choice| *choice < point[axis]);
                    let mut neighbors = Vec::new();
                    let mut stride = (choices.len() / 4).max(1);
                    while stride > 0 {
                        for neighbor in [index.saturating_sub(stride), index.saturating_add(stride)]
                        {
                            if let Some(&choice) = choices.get(neighbor) {
                                neighbors.push(choice);
                            }
                        }
                        stride /= 2;
                    }
                    neighbors
                }
                AxisKind::Snapped => [0.25, -0.25, 0.125, -0.125]
                    .iter()
                    .map(|delta| axes.snap(axis, (point[axis] + delta).clamp(0.0, 1.0)))
                    .collect(),
                AxisKind::Continuous => continue,
            };
            for choice in choices {
                let mut candidate = point.clone();
                candidate[axis] = choice;
                let candidate_value = eval(&candidate);
                if candidate_value > value {
                    point = candidate;
                    value = candidate_value;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
    (point, value)
}

/// Optuna's modified roulette: best first, then exp(log acquisition - max)
/// without replacement, leaving room for the supplied warm starts.
pub(crate) fn optuna_start_indices(
    scores: &[f64],
    warm_starts: usize,
    rng: &mut impl RngExt,
) -> Vec<usize> {
    let Some(best) = scores
        .iter()
        .enumerate()
        .max_by(|a, b| {
            a.1.partial_cmp(b.1)
                .unwrap_or_else(|| a.1.total_cmp(b.1))
                .then_with(|| b.0.cmp(&a.0))
        })
        .map(|(index, _)| index)
    else {
        return Vec::new();
    };
    let mut selected = vec![best];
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
    let count = OPTUNA_LOCAL_STARTS
        .saturating_sub(warm_starts + 1)
        .min(weights.iter().filter(|w| **w > 0.0).count());
    // NumPy RandomState.choice draws a batch from a fixed CDF, retains
    // each index's first occurrence, then zeros those weights before the
    // next batch. Reweighting after each draw consumes a different stream.
    while selected.len() < count + 1 {
        let total: f64 = weights.iter().sum();
        if total <= 0.0 || !total.is_finite() {
            break;
        }
        let mut cumulative = 0.0;
        let cdf: Vec<f64> = weights
            .iter()
            .map(|weight| {
                cumulative += weight;
                cumulative / total
            })
            .collect();
        let mut batch = Vec::new();
        for _ in 0..count + 1 - selected.len() {
            let draw = rng.random::<f64>();
            let index = cdf
                .partition_point(|probability| *probability <= draw)
                .min(weights.len() - 1);
            if weights[index] > 0.0 && !batch.contains(&index) {
                batch.push(index);
            }
        }
        for index in batch {
            selected.push(index);
            weights[index] = 0.0;
        }
    }
    selected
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
                    atune_core::error::Error::Sampler(
                        "gp Sobol candidate is missing a parameter".into(),
                    )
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
    use super::{Axes, bounded_lbfgs, bounded_local_search};
    use atune_core::space::{Distribution, ParamSpec, SpaceSchema};

    #[test]
    fn local_search_refines_free_axis_when_another_axis_is_at_its_bound() {
        let space = SpaceSchema::try_new([
            ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
            ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap();
        let axes = Axes::new(&space, false);
        // SciPy 1.15.3: minimize(lambda x: 1e8*x[0]+(x[1]-.371)**2,
        // [0., .9], jac=lambda x: [1e8, 2*(x[1]-.371)],
        // bounds=[(0,1)]*2, method="L-BFGS-B").x == [0., .371].
        // The exact constrained maximizer is [0, .371]. The large outward
        // gradient on x must not prevent optimization of the free y axis.
        let eval = |x: &[f64]| -100_000_000.0 * x[0] - (x[1] - 0.371).powi(2);
        let (point, value) = bounded_lbfgs(&eval, &axes, vec![0.0, 0.9]);
        assert!(point[0].abs() < 1e-10);
        assert!((point[1] - 0.371).abs() < 1e-5, "{point:?}");
        assert!(value > -1e-10, "{value}");
    }

    #[test]
    fn local_search_combines_discrete_moves_with_continuous_refinement() {
        let space = SpaceSchema::try_new([
            ParamSpec::try_new("x", Distribution::try_new_with_int(0, 1000).unwrap()).unwrap(),
            ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap();
        let axes = Axes::new(&space, true);
        let eval = |x: &[f64]| -(x[0] - 0.731).powi(2) - (x[1] - 0.371).powi(2);
        let (point, value) = bounded_local_search(&eval, &axes, vec![0.0, 0.9]);
        assert!((point[0] - 0.731).abs() < 1e-10);
        assert!((point[1] - 0.371).abs() < 1e-5, "{point:?}");
        assert!(value > -1e-10, "{value}");
    }
    #[test]
    fn lengthscale_preconditioning_refines_anisotropic_and_boundary_starts() {
        let space = SpaceSchema::try_new([
            ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
            ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap();
        let mut axes = Axes::new_with_optuna(&space);
        axes.lengthscales = vec![0.0001, 10.0];
        let eval = |x: &[f64]| -((x[0] - 0.371) / 0.0001).powi(2) - ((x[1] - 1.2) / 10.0).powi(2);
        let (point, value) = bounded_lbfgs(&eval, &axes, vec![0.7, 0.2]);
        assert!((point[0] - 0.371).abs() < 1e-8, "{point:?}");
        assert!((point[1] - 1.0).abs() < 1e-8, "{point:?}");
        assert!((value + 0.0004).abs() < 1e-8, "{value}");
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
        let (point, value) = bounded_lbfgs(&eval, &axes, start.clone());
        assert_eq!(point[0].to_bits(), start[0].to_bits());
        assert!(value.abs() < f64::EPSILON);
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
}
