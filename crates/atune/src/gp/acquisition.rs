//! The extended acquisition path of [`GpEi`]: the Optuna-style search (on by
//! default), ARD and mixed-space models, constrained, pending-aware and
//! multi-objective acquisitions.
//!
//! [`GpEi::sample_relative`](atune_core::sampler::Sampler::sample_relative)
//! routes here when any of these settings is on, which includes the default
//! configuration; the parent module's path serves the configuration with
//! every setting off. Every piece follows Optuna's `GPSampler`
//! (`optuna/samplers/_gp/sampler.py`, `optuna/_gp/acqf.py`,
//! `optuna/_gp/optim_mixed.py`):
//!
//! - **Constraints** (`LogCEI`): one GP per recorded constraint, and the
//!   acquisition is `log EI + Σ_j ln P[c_j(x) ≤ 0]`, assuming independence
//!   (Gardner et al. 2014, *Bayesian Optimization with Inequality Constraints*).
//!   The incumbent is the best **feasible** observation; with none, the EI term
//!   is dropped and only the feasibility terms drive the search, as Optuna does.
//! - **Pending points**: running trials are conditioned on at their posterior
//!   mean — the **kriging believer** of Ginsbourger et al. 2010, *Kriging Is
//!   Well-Suited to Parallelize Optimization*, which Optuna uses for its
//!   constraint and `LogEHVI` acquisitions — so the variance, and with it the
//!   acquisition, collapses where a sibling is already evaluating. The incumbent
//!   stays the best real observation.
//! - **Multi-objective** (`LogEHVI`): one GP per objective and the log expected
//!   hypervolume improvement of [`ehvi`](super::ehvi).
//! - **Mixed space** (`optim_mixed.py`): categorical axes use the Hamming
//!   distance in the kernel; candidates are snapped to legal values; and the
//!   local search tries every choice of a categorical axis, or of a discrete axis
//!   with at most 16 values, instead of a continuous step.
// Design provenance: the determinism contract — `docs/concepts/determinism.md`.

use super::ehvi::{NonDominatedBoxes, base_samples, reference_point};
use super::{
    ACQ_STREAM, DEPTH_ARD, DEPTH_CONSTRAINTS, DEPTH_MIXED, DEPTH_MULTI, DEPTH_OPTUNA_SEARCH,
    DEPTH_PENDING, Gp, GpEi, HyperFit, INITIAL_REFINE_STEP, MAX_TRAIN, OPTUNA_CANDIDATES,
    OPTUNA_LOCAL_STARTS, OPTUNA_STARTUP_TRIALS, Result, warmup_draw,
};
use atune_core::id::{TrialId, TrialNumber};
use atune_core::pareto::{is_feasible, total_violation};
use atune_core::sampler::{Qmc, Random, Sampler};
use atune_core::seed::{rng_from_seed, seed_for_name};
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::TrialMeta;
use rand::RngExt;

/// The largest number of running trials conditioned on (the most recent).
pub const MAX_PENDING: usize = 128;

/// The largest discrete axis the local search enumerates exhaustively,
/// Optuna's `MAX_INT_EXHAUSTIVE_SEARCH_PARAMS`.
const MAX_EXHAUSTIVE: usize = 16;

/// Optuna's `stabilizing_noise`, added to the posterior variance of the
/// feasibility and hypervolume terms.
const STABILIZING_NOISE: f64 = 1e-12;

/// Two unit coordinates closer than this are the same discrete choice.
const CHOICE_TOL: f64 = 1e-12;

/// The stream prefix each constraint model's MLE multi-start is seeded on.
const CONSTRAINT_STREAM: &str = "gp-ei-constraint";

/// The stream prefix each extra objective model's MLE multi-start is seeded on.
const OBJECTIVE_STREAM: &str = "gp-ei-objective";

/// L-BFGS history size for acquisition maximization.
const OPTUNA_LBFGS_HISTORY: usize = 10;
/// Upper bound on local acquisition iterations.
const OPTUNA_LBFGS_ITERATIONS: usize = 200;
/// Finite-difference spacing in lengthscale-preconditioned coordinates.
const OPTUNA_GRADIENT_STEP: f64 = 1e-5;

/// Dot product for equal-length optimizer vectors.
fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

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
        let alpha = rho * dot(s, &q);
        alphas.push(alpha);
        for (qv, yv) in q.iter_mut().zip(y) {
            *qv -= alpha * yv;
        }
    }
    let scale = history.last().map_or(1.0, |(s, y, _)| {
        let yy = dot(y, y);
        if yy > 0.0 { dot(s, y) / yy } else { 1.0 }
    });
    let mut r: Vec<f64> = q.into_iter().map(|v| v * scale).collect();
    for ((s, y, rho), alpha) in history.iter().zip(alphas.into_iter().rev()) {
        let beta = rho * dot(y, &r);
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
        let scale = history.last().map_or(1.0, |(_, y, rho)| dot(y, y) * rho);
        let mut hessian = Self {
            scale,
            updates: Vec::new(),
        };
        for (s, y, rho) in history {
            let bs = hessian.product(s);
            let sbs = dot(s, &bs);
            if sbs > 1e-12 {
                hessian.updates.push((bs, y.clone(), 1.0 / sbs, *rho));
            }
        }
        hessian
    }

    fn product(&self, vector: &[f64]) -> Vec<f64> {
        let mut result: Vec<f64> = vector.iter().map(|v| self.scale * v).collect();
        for (bs, y, inverse_sbs, inverse_sy) in &self.updates {
            let positive = dot(y, vector) * inverse_sy;
            let negative = dot(bs, vector) * inverse_sbs;
            for ((slot, yi), bsi) in result.iter_mut().zip(y).zip(bs) {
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
            let derivative = dot(gradient, &path) + dot(&correction, &path);
            if derivative >= 0.0 {
                break;
            }
            let curvature = dot(&path, &self.product(&path));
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
            for ((slot, delta), bound) in point.iter_mut().zip(&path).zip(upper) {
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
        if dot(&gradient, &direction) >= 0.0 {
            history.clear();
            direction = projected.iter().map(|g| -g).collect();
        }
        let directional = dot(&gradient, &direction);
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
        let sy = dot(&s, &y);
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
    let slope = dot(gradient, direction);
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
            let next_slope = dot(&candidate_gradient, direction);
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
fn bounded_local_search_with_gradient(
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
pub(super) fn optuna_start_indices(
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
pub(super) fn optuna_candidates(
    study: &StudyView,
    space: &SpaceSchema,
    axes: &Axes,
    dim: usize,
    seed: u64,
) -> Result<Vec<Vec<f64>>> {
    // Generate in the unit box: mapping through the original distribution and
    // back would quantize stepped axes even when mixed-space search is off,
    // and introduce avoidable roundoff on log and wide continuous ranges.
    let unit = Distribution::float(0.0, 1.0)?;
    let specs: Result<Vec<_>> = space
        .iter()
        .map(|spec| ParamSpec::new(spec.name(), unit.clone()))
        .collect();
    let unit_space = SpaceSchema::new(specs?)?;
    let qmc = Qmc::new()
        .with_schema_order(true)
        .with_scramble(seed_for_name(seed, "gp-ei-optuna-sobol"));
    let mut candidates = Vec::with_capacity(OPTUNA_CANDIDATES);
    for index in 0..OPTUNA_CANDIDATES {
        let number = u64::try_from(index).unwrap_or(u64::MAX);
        // Per-point derived seeds keep QMC's fallback axes varied beyond the
        // embedded Sobol table; the scramble itself stays fixed for the design.
        let meta = TrialMeta::derive(TrialId::new(number + 1), TrialNumber::new(number), seed);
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
        candidates.push(point);
    }
    Ok(candidates)
}

/// How one axis is searched.
#[derive(Debug, Clone)]
enum AxisKind {
    /// A continuous axis (or any axis when the mixed-space search is off).
    Continuous,
    /// A finite axis with its sorted legal unit coordinates.
    Discrete {
        /// The legal unit coordinates.
        choices: Vec<f64>,
        /// Whether the axis is categorical (always searched exhaustively).
        categorical: bool,
    },
    /// A finite axis too large to enumerate: stepped continuously, then snapped.
    Snapped,
}

/// The per-axis search plan of a space.
#[derive(Debug, Clone)]
pub(super) struct Axes {
    /// How each axis is searched.
    kinds: Vec<AxisKind>,
    /// The kernel's categorical mask (all `false` without the mixed search).
    categorical: Vec<bool>,
    /// Each axis's distribution, for snapping.
    dists: Vec<Distribution>,
    /// Offset and width mapping native unit coordinates into half-step padded bounds.
    padding: Vec<Option<(f64, f64)>>,
    /// Continuous optimizer preconditioning; unit scales on the legacy path.
    lengthscales: Vec<f64>,
}

impl Axes {
    /// The plan for `space`; without `mixed` every axis is continuous, exactly
    /// the default search.
    pub(super) fn new(space: &SpaceSchema, mixed: bool) -> Self {
        let mut kinds = Vec::with_capacity(space.len());
        let mut categorical = Vec::with_capacity(space.len());
        let mut dists = Vec::with_capacity(space.len());
        for spec in space {
            let dist = spec.distribution().clone();
            let is_cat = matches!(dist, Distribution::Cat { .. } | Distribution::Bool);
            let kind = if !mixed || dist.cardinality().is_none() {
                AxisKind::Continuous
            } else if let Some(values) = dist.grid_values() {
                let mut choices: Vec<f64> = values
                    .iter()
                    .filter_map(|value| dist.to_unit(value).ok())
                    .collect();
                choices.sort_by(f64::total_cmp);
                choices.dedup_by(|a, b| (*a - *b).abs() <= CHOICE_TOL);
                AxisKind::Discrete {
                    choices,
                    categorical: is_cat,
                }
            } else {
                AxisKind::Snapped
            };
            categorical.push(mixed && is_cat);
            kinds.push(kind);
            dists.push(dist);
        }
        Self {
            kinds,
            categorical,
            dists,
            padding: vec![None; space.len()],
            lengthscales: vec![1.0; space.len()],
        }
    }

    /// Optuna searches finite axes discretely, with half-step padded numeric
    /// bounds, even when the independent mixed-space setting is off.
    pub(super) fn optuna(space: &SpaceSchema) -> Self {
        let mut axes = Self::new(space, true);
        axes.padding = axes.dists.iter().map(Self::padded_transform).collect();
        for (axis, kind) in axes.kinds.iter_mut().enumerate() {
            if let AxisKind::Discrete { choices, .. } = kind
                && let Some((offset, width)) = axes.padding[axis]
            {
                for choice in choices {
                    *choice = offset + *choice * width;
                }
            }
        }
        axes
    }

    /// Affine mapping from the distribution's native normalization to
    /// Optuna `search_space.py`'s bounds padded before any logarithm.
    #[allow(
        clippy::cast_precision_loss,
        reason = "integer bounds are guarded below 2^52 before exact conversion to double GP coordinates"
    )]
    fn padded_transform(dist: &Distribution) -> Option<(f64, f64)> {
        let (low, high, step, log) = match dist {
            Distribution::Float {
                low,
                high,
                step: Some(step),
                log,
            } => (*low, *high, *step, *log),
            Distribution::Int {
                low,
                high,
                step,
                log,
            } if low.unsigned_abs() < (1_u64 << 52)
                && high.unsigned_abs() < (1_u64 << 52)
                && *step < (1_i64 << 52) =>
            {
                (*low as f64, *high as f64, *step as f64, *log)
            }
            _ => return None,
        };
        let (padded_low, padded_high) = (low - 0.5 * step, high + 0.5 * step);
        if !padded_low.is_finite()
            || !padded_high.is_finite()
            || padded_low >= low
            || padded_high <= high
            || (log && padded_low <= 0.0)
        {
            return None;
        }
        let (low, high, padded_low, padded_high) = if log {
            (low.ln(), high.ln(), padded_low.ln(), padded_high.ln())
        } else {
            (low, high, padded_low, padded_high)
        };
        let span = padded_high - padded_low;
        if !span.is_finite() || span <= 0.0 {
            return None;
        }
        Some(((low - padded_low) / span, (high - low) / span))
    }

    /// Records and choices use the same normalization as acquisition search.
    pub(super) fn normalize(&self, axis: usize, value: &ParamValue) -> Result<f64> {
        let unit = self.dists[axis].to_unit(value)?;
        Ok(match self.padding[axis] {
            Some((offset, width)) => offset + unit * width,
            None => unit,
        })
    }

    /// Decode padded coordinates through the distribution's legal grid.
    pub(super) fn decode(&self, axis: usize, unit: f64) -> Result<ParamValue> {
        let native = match self.padding[axis] {
            Some((offset, width)) if width > 0.0 => (unit - offset) / width,
            Some(_) => 0.0,
            None => unit,
        };
        self.dists[axis].from_unit(native)
    }

    /// Snaps a finite axis's coordinate to its legal value's coordinate.
    fn snap(&self, axis: usize, u: f64) -> f64 {
        match (self.kinds.get(axis), self.dists.get(axis)) {
            (Some(AxisKind::Discrete { .. } | AxisKind::Snapped), Some(_)) => self
                .decode(axis, u)
                .and_then(|value| self.normalize(axis, &value))
                .unwrap_or(u),
            _ => u,
        }
    }

    /// Snaps every finite axis of `x` in place.
    fn snap_point(&self, x: &mut [f64]) {
        for (axis, slot) in x.iter_mut().enumerate() {
            *slot = self.snap(axis, *slot);
        }
    }
}

/// The completed trials as model inputs, aligned row by row.
#[derive(Debug, Default)]
struct Observations {
    /// Unit-space inputs.
    inputs: Vec<Vec<f64>>,
    /// Objective vectors (one entry per objective).
    values: Vec<Vec<f64>>,
    /// Recorded constraint vectors (empty when the trial recorded none).
    constraints: Vec<Vec<f64>>,
}

/// The unit coordinates of a trial's parameters, or `None` when one is missing
/// or out of support.
fn unit_point(params: &Assignment, space: &SpaceSchema, axes: &Axes) -> Option<Vec<f64>> {
    let mut point = Vec::with_capacity(space.len());
    for (axis, spec) in space.into_iter().enumerate() {
        let recorded = params.get(spec.name())?;
        point.push(axes.normalize(axis, recorded).ok()?);
    }
    Some(point)
}

/// Collects the completed trials with every parameter and a finite objective
/// vector of the study's arity, capped at the most recent [`MAX_TRAIN`] — the
/// same filter and window as the default path's training data.
fn observations(
    study: &StudyView,
    space: &SpaceSchema,
    axes: &Axes,
    n_objectives: usize,
) -> Observations {
    let mut obs = Observations::default();
    for trial in study.completed() {
        let values: Vec<f64> = if n_objectives == 1 {
            match trial.single_objective_value() {
                Some(value) => vec![value],
                None => continue,
            }
        } else {
            match trial.objective_value() {
                Some(values) if values.len() == n_objectives => values.to_vec(),
                _ => continue,
            }
        };
        if values.iter().any(|value| !value.is_finite()) {
            continue;
        }
        let Some(point) = unit_point(&trial.params, space, axes) else {
            continue;
        };
        obs.inputs.push(point);
        obs.values.push(values);
        obs.constraints.push(trial.constraints.clone());
    }
    if obs.inputs.len() > MAX_TRAIN {
        let drop = obs.inputs.len() - MAX_TRAIN;
        obs.inputs.drain(0..drop);
        obs.values.drain(0..drop);
        obs.constraints.drain(0..drop);
    }
    obs
}

/// The unit coordinates of the running trials (other than `trial`) that have
/// every parameter recorded, the most recent [`MAX_PENDING`].
fn pending_points(
    study: &StudyView,
    space: &SpaceSchema,
    axes: &Axes,
    trial: &TrialMeta,
) -> Vec<Vec<f64>> {
    let mut points: Vec<Vec<f64>> = study
        .running()
        .filter(|running| running.id != trial.id)
        .filter_map(|running| unit_point(&running.params, space, axes))
        .collect();
    if points.len() > MAX_PENDING {
        let drop = points.len() - MAX_PENDING;
        points.drain(0..drop);
    }
    points
}

/// Whether `candidate` beats `incumbent` under `direction` (strictly).
fn better(candidate: f64, incumbent: f64, direction: Direction) -> bool {
    match direction {
        Direction::Minimize => candidate < incumbent,
        Direction::Maximize => candidate > incumbent,
    }
}

/// Each model conditioned on `pending` by the kriging believer; a model whose
/// augmented covariance cannot be factored is kept unconditioned.
fn condition_all(models: Vec<Gp>, pending: &[Vec<f64>]) -> Vec<Gp> {
    models
        .into_iter()
        .map(|gp| match gp.condition_on_pending(pending) {
            Ok(conditioned) => conditioned,
            Err(_) => gp,
        })
        .collect()
}

/// The kriging believer's fantasy values of pending point `k` (one per
/// objective, standardized), or `None` when a constraint model believes it
/// infeasible. Each model appends its fantasies after its own observed rows, in
/// pending order. A fantasy is treated as observed, as the classic kriging
/// believer does, so it can become the incumbent or join the front: otherwise a
/// running trial whose believed value already beats the incumbent leaves EI
/// unchanged and the next ask duplicates it.
fn believed_row(objectives: &[Gp], constraints: &[Gp], k: usize) -> Option<Vec<f64>> {
    let feasible = constraints.iter().all(|gp| {
        gp.targets
            .get(gp.observed + k)
            .is_some_and(|&t| t.mul_add(gp.target_std, gp.target_mean) <= 0.0)
    });
    if !feasible {
        return None;
    }
    objectives
        .iter()
        .map(|gp| gp.targets.get(gp.observed + k).copied())
        .collect()
}

/// How many kriging-believer fantasies every objective model carries.
fn fantasy_count(objectives: &[Gp]) -> usize {
    objectives
        .iter()
        .map(|gp| gp.targets.len() - gp.observed)
        .min()
        .unwrap_or(0)
}

/// The single-objective target: logEI over the first strictly-best feasible
/// observation (scanned exactly as `Gp::best_input`), which also becomes the
/// first warm start, or over a feasible believed value that beats it;
/// [`Target::FeasibilityOnly`] when no observation is feasible.
fn single_target(
    objective: &Gp,
    constraints: &[Gp],
    feasible: &[bool],
    obs: &Observations,
    direction: Direction,
    starts: &mut Vec<Vec<f64>>,
) -> Target {
    let mut best: Option<(usize, f64)> = None;
    for (index, (&target, &ok)) in objective
        .targets
        .iter()
        .take(objective.observed)
        .zip(feasible)
        .enumerate()
    {
        if ok && best.is_none_or(|(_, incumbent)| better(target, incumbent, direction)) {
            best = Some((index, target));
        }
    }
    let Some((index, mut value)) = best else {
        return Target::FeasibilityOnly;
    };
    if let Some(input) = obs.inputs.get(index) {
        starts.push(input.clone());
    }
    // A feasible believed value can become the incumbent; it is never a warm
    // start, since proposing a running trial's point again is what pending
    // points exist to prevent.
    let objectives = core::slice::from_ref(objective);
    for k in 0..fantasy_count(objectives) {
        if let Some(&believed) = believed_row(objectives, constraints, k)
            .as_ref()
            .and_then(|row| row.first())
            && better(believed, value, direction)
        {
            value = believed;
        }
    }
    Target::Single {
        best: value,
        direction,
    }
}

/// The multi-objective target: log EHVI over the feasible observations in the
/// maximization frame of the standardized objectives, with every non-dominated
/// one as a warm start. `None` when the box partition is too large.
fn multi_target(
    objectives: &[Gp],
    constraints: &[Gp],
    feasible: &[bool],
    obs: &Observations,
    directions: &[Direction],
    seed: u64,
    starts: &mut Vec<Vec<f64>>,
) -> Option<Target> {
    let signs: Vec<f64> = directions
        .iter()
        .map(|d| match d {
            Direction::Maximize => 1.0,
            Direction::Minimize => -1.0,
        })
        .collect();
    let mut front_inputs = Vec::new();
    let mut front_values = Vec::new();
    for (index, ok) in feasible.iter().enumerate() {
        if !ok {
            continue;
        }
        let row: Option<Vec<f64>> = objectives
            .iter()
            .zip(&signs)
            .map(|(gp, sign)| gp.targets.get(index).map(|t| sign * t))
            .collect();
        if let (Some(row), Some(input)) = (row, obs.inputs.get(index)) {
            front_values.push(row);
            front_inputs.push(input.clone());
        }
    }
    if front_values.is_empty() {
        return Some(Target::FeasibilityOnly);
    }
    // Feasible believed rows join the front (not the warm starts, which pair
    // with `front_inputs`), so a running trial's region stops promising volume.
    let mut box_values = front_values.clone();
    for k in 0..fantasy_count(objectives) {
        if let Some(row) = believed_row(objectives, constraints, k) {
            box_values.push(row.iter().zip(&signs).map(|(t, sign)| sign * t).collect());
        }
    }
    let reference = reference_point(&box_values, directions.len());
    let boxes = NonDominatedBoxes::new(&box_values, &reference)?;
    for (input, value) in front_inputs.iter().zip(&front_values) {
        let dominated = front_values.iter().any(|other| {
            other.iter().zip(value).all(|(a, b)| a >= b)
                && other.iter().zip(value).any(|(a, b)| a > b)
        });
        if !dominated {
            starts.push(input.clone());
        }
    }
    Some(Target::Multi {
        boxes,
        samples: base_samples(seed, directions.len()),
        signs,
    })
}

/// The input of the observation with the least total constraint violation
/// (the first on a tie).
fn least_violating(obs: &Observations) -> Option<Vec<f64>> {
    let mut least: Option<(usize, f64)> = None;
    for (index, recorded) in obs.constraints.iter().enumerate() {
        let violation = total_violation(recorded);
        if least.is_none_or(|(_, best)| violation < best) {
            least = Some((index, violation));
        }
    }
    least.and_then(|(index, _)| obs.inputs.get(index).cloned())
}

/// What the objective term of the acquisition measures.
#[derive(Debug)]
enum Target {
    /// Log expected improvement over the best feasible standardized target.
    Single {
        /// The incumbent, in the objective model's standardized frame.
        best: f64,
        /// The direction of the single objective.
        direction: Direction,
    },
    /// Log expected hypervolume improvement over the feasible front.
    Multi {
        /// The non-dominated box partition (maximization frame).
        boxes: NonDominatedBoxes,
        /// The fixed standard-normal base samples, one row per sample.
        samples: Vec<Vec<f64>>,
        /// `+1` for a maximized objective, `−1` for a minimized one.
        signs: Vec<f64>,
    },
    /// No feasible observation yet: only the feasibility terms count.
    FeasibilityOnly,
}

/// A fully assembled acquisition function over the unit hypercube.
#[derive(Debug)]
struct Acquisition {
    /// One model per objective.
    objectives: Vec<Gp>,
    /// The objective term.
    target: Target,
    /// One model per modeled constraint; feasibility is `c ≤ 0`.
    constraints: Vec<Gp>,
}

impl Gp {
    /// Analytic derivatives of the standardized posterior with respect to x.
    /// Matérn-5/2: `dk/dx_d = -(5/3) σ_f² (1+r) exp(-r) w_d (x_d-X_id)`,
    /// where `r = sqrt(5 Σ_d w_d δ_d²)`. Hamming axes have zero derivative.
    fn posterior_gradient(&self, x: &[f64]) -> (f64, f64, Vec<f64>, Vec<f64>) {
        let cross: Vec<f64> = self
            .inputs
            .iter()
            .map(|xi| self.kernel.eval(x, xi))
            .collect();
        let mean = dot(&cross, &self.alpha);
        let whitened = self.chol.solve_lower(&cross);
        let raw_variance = self.kernel.signal_variance() - dot(&whitened, &whitened);
        let beta = self.chol.solve(&cross);
        let weights = match &self.kernel {
            super::GpKernel::Iso(kernel) => vec![1.0 / kernel.lengthscale().powi(2); self.dim],
            super::GpKernel::Ard(kernel) => kernel.inverse_squared_lengthscales().to_vec(),
        };
        let categorical = match &self.kernel {
            super::GpKernel::Iso(_) => &[][..],
            super::GpKernel::Ard(kernel) => kernel.categorical(),
        };
        let mut dmean = vec![0.0; self.dim];
        let mut dvariance = vec![0.0; self.dim];
        for (i, xi) in self.inputs.iter().enumerate() {
            let squared: f64 = x
                .iter()
                .zip(xi)
                .zip(&weights)
                .enumerate()
                .map(|(axis, ((a, b), w))| {
                    w * super::kernel::axis_squared_difference(
                        *a,
                        *b,
                        categorical.get(axis).copied().unwrap_or(false),
                    )
                })
                .sum();
            let r = (5.0 * squared).sqrt();
            let factor = -(5.0 / 3.0) * self.kernel.signal_variance() * (1.0 + r) * (-r).exp();
            for axis in 0..self.dim {
                if categorical.get(axis).copied().unwrap_or(false) {
                    continue;
                }
                let derivative = factor * weights[axis] * (x[axis] - xi[axis]);
                dmean[axis] += self.alpha[i] * derivative;
                if raw_variance > 0.0 {
                    dvariance[axis] -= 2.0 * beta[i] * derivative;
                }
            }
        }
        (mean, raw_variance.max(0.0), dmean, dvariance)
    }

    /// d log EI = sign Φ(u)/h(u) dμ/σ + [1-u Φ(u)/h(u)] dσ/σ.
    fn log_ei_gradient(&self, x: &[f64], direction: Direction, best: f64) -> Option<Vec<f64>> {
        let (mean, variance, dmean, dvariance) = self.posterior_gradient(x);
        if variance <= 0.0 {
            return None;
        }
        let sigma = variance.sqrt();
        let sign = match direction {
            Direction::Minimize => -1.0,
            Direction::Maximize => 1.0,
        };
        let u = sign * (mean - best) / sigma;
        let ratio = if u <= super::NEG_INV_SQRT_EPS {
            -u - 2.0 / u
        } else {
            (super::log_std_normal_cdf(u) - super::log_h(u)).exp()
        };
        let gradient: Vec<f64> = dmean
            .iter()
            .zip(&dvariance)
            .map(|(dm, dv)| sign * ratio * dm / sigma + (1.0 - u * ratio) * dv / (2.0 * variance))
            .collect();
        gradient.iter().all(|g| g.is_finite()).then_some(gradient)
    }
}

impl Acquisition {
    /// Scalar unconstrained logEI has a deterministic analytic gradient.
    /// Other acquisitions retain bounded differences in preconditioned space.
    fn gradient(&self, x: &[f64]) -> Option<Vec<f64>> {
        if self.constraints.is_empty()
            && let Target::Single { best, direction } = self.target
        {
            return self.objectives.first()?.log_ei_gradient(x, direction, best);
        }
        None
    }

    /// The acquisition value at unit-space `x` (larger is better).
    fn eval(&self, x: &[f64]) -> f64 {
        let mut total = match &self.target {
            Target::Single { best, direction } => {
                self.objectives.first().map_or(f64::NEG_INFINITY, |gp| {
                    gp.log_ei_with_best(x, *direction, *best)
                })
            }
            Target::Multi {
                boxes,
                samples,
                signs,
            } => {
                let moments: Vec<(f64, f64)> = self
                    .objectives
                    .iter()
                    .zip(signs)
                    .map(|(gp, sign)| {
                        let (mean, variance) = gp.posterior_standardized(x);
                        (sign * mean, (variance + STABILIZING_NOISE).sqrt())
                    })
                    .collect();
                let posterior: Vec<Vec<f64>> = samples
                    .iter()
                    .map(|xi| {
                        moments
                            .iter()
                            .zip(xi)
                            .map(|((mean, sigma), z)| sigma.mul_add(*z, *mean))
                            .collect()
                    })
                    .collect();
                boxes.log_ehvi(&posterior)
            }
            Target::FeasibilityOnly => 0.0,
        };
        for gp in &self.constraints {
            total += gp.log_prob_below(x, 0.0);
        }
        total
    }
}

impl GpEi {
    /// Whether any depth or search setting routes a decision through this
    /// module.
    pub(super) const fn uses_extended_path(&self) -> bool {
        self.config.depth != 0
    }

    /// Fits one model with the configured kernel: the ARD/Hamming kernel by MAP
    /// when ARD is on or a categorical axis is modeled, else the default
    /// isotropic fit.
    fn fit_model(
        &self,
        inputs: &[Vec<f64>],
        targets: &[f64],
        categorical: &[bool],
        seed: u64,
    ) -> Result<Gp> {
        if self.config.has(DEPTH_ARD) || categorical.iter().any(|c| *c) {
            Gp::fit_map(inputs, targets, categorical, self.config.has(DEPTH_ARD))
        } else {
            match self.config.hyper_fit {
                HyperFit::Mle => Gp::fit_mle(inputs, targets, seed),
                HyperFit::MedianHeuristic => Gp::fit(inputs, targets),
            }
        }
    }

    /// One model per objective; `None` when a fit fails (the caller falls back
    /// to the space-filling draw).
    fn fit_objectives(
        &self,
        obs: &Observations,
        axes: &Axes,
        n_objectives: usize,
        seed: u64,
    ) -> Option<Vec<Gp>> {
        let mut objectives = Vec::with_capacity(n_objectives);
        for objective in 0..n_objectives {
            let targets: Vec<f64> = obs
                .values
                .iter()
                .map(|v| v.get(objective).copied().unwrap_or(0.0))
                .collect();
            // The first objective keeps the trial seed (the default path's), the
            // others are derived on their own streams.
            let model_seed = if objective == 0 {
                seed
            } else {
                seed_for_name(seed, &format!("{OBJECTIVE_STREAM}-{objective}"))
            };
            objectives.push(
                self.fit_model(&obs.inputs, &targets, &axes.categorical, model_seed)
                    .ok()?,
            );
        }
        Some(objectives)
    }

    /// One model per constraint index recorded by at least two trials (none
    /// when the setting is off); `None` when a fit fails.
    fn fit_constraints(&self, obs: &Observations, axes: &Axes, seed: u64) -> Option<Vec<Gp>> {
        let mut constraints = Vec::new();
        if !self.config.has(DEPTH_CONSTRAINTS) {
            return Some(constraints);
        }
        let count = obs.constraints.iter().map(Vec::len).max().unwrap_or(0);
        for index in 0..count {
            let mut inputs = Vec::new();
            let mut values = Vec::new();
            for (point, recorded) in obs.inputs.iter().zip(&obs.constraints) {
                if let Some(value) = recorded.get(index).copied().filter(|v| v.is_finite()) {
                    inputs.push(point.clone());
                    values.push(value);
                }
            }
            if inputs.len() < 2 {
                continue;
            }
            let model_seed = seed_for_name(seed, &format!("{CONSTRAINT_STREAM}-{index}"));
            constraints.push(
                self.fit_model(&inputs, &values, &axes.categorical, model_seed)
                    .ok()?,
            );
        }
        Some(constraints)
    }

    /// The extended decision: models, acquisition, and the mixed-space search.
    ///
    /// With every setting inert (no Optuna-style search, no constraints
    /// recorded, nothing running, a single objective, isotropic kernel, no
    /// mixed search) this is bit-identical to the parent module's path: the
    /// same model, incumbent, start, candidate stream and refinement.
    pub(super) fn sample_extended(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        if self.config.has(DEPTH_OPTUNA_SEARCH) && study.completed().count() < OPTUNA_STARTUP_TRIALS
        {
            return Random::new().sample_relative(study, trial, space);
        }
        let directions = study.directions().to_vec();
        let n_objectives = directions.len();
        if n_objectives == 0 || (n_objectives > 1 && !self.config.has(DEPTH_MULTI)) {
            return warmup_draw(study, trial, space);
        }
        let dim = space.len();
        let mut axes = if self.config.has(DEPTH_OPTUNA_SEARCH) {
            Axes::optuna(space)
        } else {
            Axes::new(space, self.config.has(DEPTH_MIXED))
        };
        let obs = observations(study, space, &axes, n_objectives);
        if !self.config.has(DEPTH_OPTUNA_SEARCH) && obs.inputs.len() < self.warmup(dim).max(2) {
            return warmup_draw(study, trial, space);
        }
        let seed = trial.sampler_seed;

        let Some(mut objectives) = self.fit_objectives(&obs, &axes, n_objectives, seed) else {
            return warmup_draw(study, trial, space);
        };
        let feasible: Vec<bool> = obs
            .constraints
            .iter()
            .map(|c| !self.config.has(DEPTH_CONSTRAINTS) || is_feasible(c))
            .collect();
        let Some(mut constraints) = self.fit_constraints(&obs, &axes, seed) else {
            return warmup_draw(study, trial, space);
        };
        if self.config.has(DEPTH_PENDING) {
            let pending = pending_points(study, space, &axes, trial);
            if !pending.is_empty() {
                objectives = condition_all(objectives, &pending);
                constraints = condition_all(constraints, &pending);
            }
        }

        let mut starts: Vec<Vec<f64>> = Vec::new();
        let target =
            if let ([direction], Some(objective)) = (directions.as_slice(), objectives.first()) {
                single_target(
                    objective,
                    &constraints,
                    &feasible,
                    &obs,
                    *direction,
                    &mut starts,
                )
            } else {
                let Some(target) = multi_target(
                    &objectives,
                    &constraints,
                    &feasible,
                    &obs,
                    &directions,
                    seed,
                    &mut starts,
                ) else {
                    return warmup_draw(study, trial, space);
                };
                target
            };
        if matches!(target, Target::FeasibilityOnly) {
            if constraints.is_empty() {
                // A constant acquisition carries no information.
                return warmup_draw(study, trial, space);
            }
            if !self.config.has(DEPTH_OPTUNA_SEARCH)
                && let Some(input) = least_violating(&obs)
            {
                starts.push(input);
            }
        }

        let acquisition = Acquisition {
            objectives,
            target,
            constraints,
        };
        let winner = if self.config.has(DEPTH_OPTUNA_SEARCH) {
            axes.lengthscales = acquisition
                .objectives
                .first()
                .map_or_else(|| vec![1.0; dim], Gp::lengthscales);
            Self::maximize_optuna(&acquisition, &axes, starts, study, space, dim, seed)?
        } else {
            self.maximize_extended(&acquisition, &axes, starts, dim, seed)
        };
        let mut assignment = Assignment::new();
        for (axis, spec) in space.into_iter().enumerate() {
            let coord = winner.get(axis).copied().unwrap_or(0.5);
            assignment.insert(spec.name(), axes.decode(axis, coord)?);
        }
        Ok(assignment)
    }

    /// Optuna-style acquisition search: a seeded scrambled Sobol design and
    /// bounded, preconditioned local searches from roulette and warm starts.
    fn maximize_optuna(
        acquisition: &Acquisition,
        axes: &Axes,
        starts: Vec<Vec<f64>>,
        study: &StudyView,
        space: &SpaceSchema,
        dim: usize,
        seed: u64,
    ) -> Result<Vec<f64>> {
        let candidates: Vec<(f64, Vec<f64>)> = optuna_candidates(study, space, axes, dim, seed)?
            .into_iter()
            .map(|point| (acquisition.eval(&point), point))
            .collect();
        let mut rng = rng_from_seed(seed_for_name(seed, ACQ_STREAM));
        let mut starts = starts;
        // Optuna reserves at most half the starts for uniformly selected
        // Pareto observations; scalar EI supplies exactly its incumbent.
        if matches!(acquisition.target, Target::Multi { .. }) {
            let count = (OPTUNA_LOCAL_STARTS / 2).min(starts.len());
            for i in 0..count {
                let chosen = rng.random_range(i..starts.len());
                starts.swap(i, chosen);
            }
            starts.truncate(count);
        }
        let selected = optuna_start_indices(
            &candidates.iter().map(|c| c.0).collect::<Vec<_>>(),
            starts.len(),
            &mut rng,
        );
        let search_starts = selected
            .into_iter()
            .filter_map(|i| candidates.get(i).map(|c| c.1.clone()))
            .chain(starts);
        let mut best_x = vec![0.5; dim];
        let mut best_acq = f64::NEG_INFINITY;
        for point in search_starts {
            let (candidate, candidate_value) = bounded_local_search_with_gradient(
                &|x| acquisition.eval(x),
                &|x| acquisition.gradient(x),
                axes,
                point,
            );
            if candidate_value > best_acq {
                best_acq = candidate_value;
                best_x = candidate;
            }
        }
        Ok(best_x)
    }

    /// Maximizes `acquisition` over `[0, 1]^d`: the warm starts, a seeded
    /// candidate set, and deterministic coordinate refinement. Without the
    /// mixed search this is exactly the default path's search; with it,
    /// candidates are snapped to legal values and finite axes are searched over
    /// their choices (`optim_mixed.py`'s exhaustive search).
    fn maximize_extended(
        &self,
        acquisition: &Acquisition,
        axes: &Axes,
        starts: Vec<Vec<f64>>,
        dim: usize,
        seed: u64,
    ) -> Vec<f64> {
        let mut rng = rng_from_seed(seed_for_name(seed, ACQ_STREAM));
        let mut starts = starts.into_iter();
        let mut best_x = starts.next().unwrap_or_else(|| vec![0.5; dim]);
        axes.snap_point(&mut best_x);
        let mut best_acq = acquisition.eval(&best_x);
        for mut start in starts {
            axes.snap_point(&mut start);
            let acq = acquisition.eval(&start);
            if acq > best_acq {
                best_acq = acq;
                best_x = start;
            }
        }

        for _ in 0..self.config.candidates {
            let mut candidate: Vec<f64> = (0..dim).map(|_| rng.random::<f64>()).collect();
            axes.snap_point(&mut candidate);
            let acq = acquisition.eval(&candidate);
            if acq > best_acq {
                best_acq = acq;
                best_x = candidate;
            }
        }

        let mut step = INITIAL_REFINE_STEP;
        for _ in 0..self.config.refinement_rounds {
            for axis in 0..dim {
                match axes.kinds.get(axis) {
                    Some(AxisKind::Discrete {
                        choices,
                        categorical,
                    }) if *categorical || choices.len() <= MAX_EXHAUSTIVE => {
                        let current = best_x.get(axis).copied().unwrap_or(0.5);
                        for &choice in choices {
                            if (choice - current).abs() <= CHOICE_TOL {
                                continue;
                            }
                            let mut candidate = best_x.clone();
                            if let Some(slot) = candidate.get_mut(axis) {
                                *slot = choice;
                            }
                            let acq = acquisition.eval(&candidate);
                            if acq > best_acq {
                                best_acq = acq;
                                best_x = candidate;
                            }
                        }
                    }
                    _ => {
                        for &delta in &[step, -step] {
                            let mut candidate = best_x.clone();
                            if let Some(slot) = candidate.get_mut(axis) {
                                *slot = axes.snap(axis, (*slot + delta).clamp(0.0, 1.0));
                            }
                            let acq = acquisition.eval(&candidate);
                            if acq > best_acq {
                                best_acq = acq;
                                best_x = candidate;
                            }
                        }
                    }
                }
            }
            step *= 0.5;
        }
        best_x
    }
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
#[allow(clippy::unwrap_used, reason = "tests may panic")]
mod search_tests {
    use super::{Axes, bounded_lbfgs, bounded_local_search};
    use atune_core::space::{Distribution, ParamSpec, SpaceSchema};

    #[test]
    fn local_search_refines_free_axis_when_another_axis_is_at_its_bound() {
        let space = SpaceSchema::new([
            ParamSpec::new("x", Distribution::float(0.0, 1.0).unwrap()).unwrap(),
            ParamSpec::new("y", Distribution::float(0.0, 1.0).unwrap()).unwrap(),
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
        let space = SpaceSchema::new([
            ParamSpec::new("x", Distribution::int(0, 1000).unwrap()).unwrap(),
            ParamSpec::new("y", Distribution::float(0.0, 1.0).unwrap()).unwrap(),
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
    fn analytic_ard_posterior_and_logei_gradient_match_independent_golden() {
        use super::super::{ArdMatern52, Gp, GpKernel};
        use atune_core::study::Direction;
        let gp = Gp::build_general(
            vec![vec![0.1, 0.2], vec![0.8, 0.7], vec![0.35, 0.9]],
            vec![-1.0, 0.4, 0.9],
            GpKernel::Ard(ArdMatern52::new(vec![4.0, 25.0], 1.3, vec![false; 2])),
            0.001,
            0.0,
            1.0,
            3,
        )
        .unwrap();
        // Independent 60-digit mpmath kernel matrix, linear solve and
        // differentiation of the normal EI integral (not Rust equations).
        let (mean, variance, dmean, dvariance) = gp.posterior_gradient(&[0.42, 0.38]);
        for (got, expected) in [
            (mean, -0.399_243_180_242_193_7),
            (variance, 0.976_900_268_454_299_9),
            (dmean[0], 0.659_156_447_082_635),
            (dmean[1], 2.780_618_434_342_999),
            (dvariance[0], 0.633_378_792_722_071_2),
            (dvariance[1], 2.045_749_303_493_190_5),
        ] {
            assert!((got - expected).abs() < 1e-12, "{got} != {expected}");
        }
        let minimize = gp
            .log_ei_gradient(&[0.42, 0.38], Direction::Minimize, -1.0)
            .unwrap();
        assert!((minimize[0] + 0.442_251_460_605_953_7).abs() < 1e-12);
        assert!((minimize[1] + 2.503_811_059_378_118).abs() < 1e-12);
        let negated = Gp::build_general(
            gp.inputs.clone(),
            gp.targets.iter().map(|y| -y).collect(),
            gp.kernel.clone(),
            0.001,
            0.0,
            1.0,
            3,
        )
        .unwrap();
        let maximize = negated
            .log_ei_gradient(&[0.42, 0.38], Direction::Maximize, 1.0)
            .unwrap();
        assert_eq!(
            minimize.iter().map(|g| g.to_bits()).collect::<Vec<_>>(),
            maximize.iter().map(|g| g.to_bits()).collect::<Vec<_>>()
        );
        for best in [-1.0, -20.0, -1e7] {
            let gradient = gp
                .log_ei_gradient(&[0.42, 0.38], Direction::Minimize, best)
                .unwrap();
            for axis in 0..2 {
                let mut left = vec![0.42, 0.38];
                let mut right = left.clone();
                left[axis] -= 1e-6;
                right[axis] += 1e-6;
                let difference = (gp.log_ei_with_best(&right, Direction::Minimize, best)
                    - gp.log_ei_with_best(&left, Direction::Minimize, best))
                    / 2e-6;
                assert!((gradient[axis] - difference).abs() < 1e-5 * difference.abs().max(1.0));
            }
        }
    }

    #[test]
    fn lengthscale_preconditioning_refines_anisotropic_and_boundary_starts() {
        let space = SpaceSchema::new([
            ParamSpec::new("x", Distribution::float(0.0, 1.0).unwrap()).unwrap(),
            ParamSpec::new("y", Distribution::float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap();
        let mut axes = Axes::optuna(&space);
        axes.lengthscales = vec![0.0001, 10.0];
        let eval = |x: &[f64]| -((x[0] - 0.371) / 0.0001).powi(2) - ((x[1] - 1.2) / 10.0).powi(2);
        let (point, value) = bounded_lbfgs(&eval, &axes, vec![0.7, 0.2]);
        assert!((point[0] - 0.371).abs() < 1e-8, "{point:?}");
        assert!((point[1] - 1.0).abs() < 1e-8, "{point:?}");
        assert!((value + 0.0004).abs() < 1e-8, "{value}");
    }
    #[test]
    fn stationary_start_keeps_exact_coordinates_after_preconditioning() {
        let space =
            SpaceSchema::new(
                [ParamSpec::new("x", Distribution::float(0.0, 1.0).unwrap()).unwrap()],
            )
            .unwrap();
        let mut axes = Axes::optuna(&space);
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
        let space =
            SpaceSchema::new(
                [ParamSpec::new("x", Distribution::float(0.0, 1.0).unwrap()).unwrap()],
            )
            .unwrap();
        let axes = Axes::optuna(&space);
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
