//! Extended GP-EI acquisition models and search orchestration.

use super::search as search_impl;
use crate::gp::ehvi::{self, NonDominatedBoxes};
use crate::gp::{
    ACQ_STREAM, DEPTH_ARD, DEPTH_CONSTRAINTS, DEPTH_MIXED, DEPTH_MULTI, DEPTH_OPTUNA_SEARCH,
    DEPTH_PENDING, Gp, GpEi, GpKernel, HyperFit, INITIAL_REFINE_STEP, MAX_TRAIN,
    OPTUNA_LOCAL_STARTS, OPTUNA_STARTUP_TRIALS, Posterior, Result, kernel, linalg,
};
use crate::{gp, sampler_utils};
use atune_core::sampler::{Random, Sampler};
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::TrialMeta;
use atune_core::{pareto, seed};
use core::slice;
use rand::RngExt;

/// The largest number of running trials conditioned on (the most recent).
pub const MAX_PENDING: usize = 128;

/// The largest discrete axis the local search enumerates exhaustively,
/// Optuna's `MAX_INT_EXHAUSTIVE_SEARCH_PARAMS`.
pub(super) const MAX_EXHAUSTIVE: usize = 16;

/// Optuna's `stabilizing_noise`, added to the posterior variance of the
/// feasibility and hypervolume terms.
const STABILIZING_NOISE: f64 = 1e-12;

/// Two unit coordinates closer than this are the same discrete choice.
const CHOICE_TOL: f64 = 1e-12;

/// The stream prefix each constraint model's MLE multi-start is seeded on.
const CONSTRAINT_STREAM: &str = "gp-ei-constraint";

/// The stream prefix each extra objective model's MLE multi-start is seeded on.
const OBJECTIVE_STREAM: &str = "gp-ei-objective";

/// How one axis is searched.
#[derive(Debug, Clone)]
pub(in crate::gp) enum AxisKind {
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
pub(in crate::gp) struct Axes {
    /// How each axis is searched.
    pub(super) kinds: Vec<AxisKind>,
    /// The kernel's categorical mask (all `false` without the mixed search).
    categorical: Vec<bool>,
    /// Each axis's distribution, for snapping.
    dists: Vec<Distribution>,
    /// Offset and width mapping native unit coordinates into half-step padded bounds.
    padding: Vec<Option<(f64, f64)>>,
    /// Continuous optimizer preconditioning; unit scales on the legacy path.
    pub(super) lengthscales: Vec<f64>,
}

impl Axes {
    /// The plan for `space`; without `mixed` every axis is continuous, exactly
    /// the default search.
    pub(in crate::gp) fn new(space: &SpaceSchema, mixed: bool) -> Self {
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
    pub(in crate::gp) fn new_with_optuna(space: &SpaceSchema) -> Self {
        let mut axes = Self::new(space, /* mixed */ true);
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
    fn padded_transform(dist: &Distribution) -> Option<(f64, f64)> {
        let (low, high, step, log) = Self::padded_bounds(dist)?;
        let (padded_low, padded_high) = (low - 0.5 * step, high + 0.5 * step);
        if !Self::padded_bounds_valid(low, high, padded_low, padded_high, log) {
            return None;
        }
        let (low, high, padded_low, padded_high) =
            Self::log_bounds(low, high, padded_low, padded_high, log);
        let span = padded_high - padded_low;
        if !span.is_finite() || span <= 0.0 {
            return None;
        }
        Some(((low - padded_low) / span, (high - low) / span))
    }

    /// Returns the legal numeric grid and whether its bounds use logarithms.
    #[expect(
        clippy::cast_precision_loss,
        reason = "integer bounds are guarded below 2^52 before exact conversion to double GP coordinates"
    )]
    fn padded_bounds(dist: &Distribution) -> Option<(f64, f64, f64, bool)> {
        Some(match dist {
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
        })
    }

    fn padded_bounds_valid(
        low: f64,
        high: f64,
        padded_low: f64,
        padded_high: f64,
        log: bool,
    ) -> bool {
        padded_low.is_finite()
            && padded_high.is_finite()
            && padded_low < low
            && padded_high > high
            && (!log || padded_low > 0.0)
    }

    fn log_bounds(
        low: f64,
        high: f64,
        padded_low: f64,
        padded_high: f64,
        log: bool,
    ) -> (f64, f64, f64, f64) {
        if log {
            (low.ln(), high.ln(), padded_low.ln(), padded_high.ln())
        } else {
            (low, high, padded_low, padded_high)
        }
    }

    /// Records and choices use the same normalization as acquisition search.
    pub(in crate::gp) fn normalize(&self, axis: usize, value: &ParamValue) -> Result<f64> {
        let unit = self.dists[axis].to_unit(value)?;
        Ok(match self.padding[axis] {
            Some((offset, width)) => offset + unit * width,
            None => unit,
        })
    }

    /// Decode padded coordinates through the distribution's legal grid.
    pub(in crate::gp) fn decode(&self, axis: usize, unit: f64) -> Result<ParamValue> {
        let native = match self.padding[axis] {
            Some((offset, width)) if width > 0.0 => (unit - offset) / width,
            Some(_) => 0.0,
            None => unit,
        };
        self.dists[axis].from_unit(native)
    }

    /// Snaps a finite axis's coordinate to its legal value's coordinate.
    pub(super) fn snap(&self, axis: usize, u: f64) -> f64 {
        match (self.kinds.get(axis), self.dists.get(axis)) {
            (Some(AxisKind::Discrete { .. } | AxisKind::Snapped), Some(_)) => self
                .decode(axis, u)
                .and_then(|value| self.normalize(axis, &value))
                .unwrap_or(u),
            _ => u,
        }
    }

    /// Snaps every finite axis of `x` in place.
    pub(super) fn snap_point(&self, x: &mut [f64]) {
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

struct SearchModels {
    axes: Axes,
    observations: Observations,
    objectives: Vec<Gp>,
    constraints: Vec<Gp>,
    feasible: Vec<bool>,
}

struct SearchPlan {
    axes: Axes,
    acquisition: Acquisition,
    starts: Vec<Vec<f64>>,
}

fn decode_assignment(space: &SpaceSchema, axes: &Axes, winner: &[f64]) -> Result<Assignment> {
    let mut assignment = Assignment::new();
    for (axis, spec) in space.into_iter().enumerate() {
        let coord = winner.get(axis).copied().unwrap_or(0.5);
        assignment.insert(spec.name(), axes.decode(axis, coord)?);
    }
    Ok(assignment)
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
        .map(|gp| gp.condition_on_pending(pending).unwrap_or(gp))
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
    let observed_targets = objective
        .targets
        .iter()
        .take(objective.observed)
        .zip(feasible)
        .enumerate();
    for (index, (&target, &ok)) in observed_targets {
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
    let objectives = slice::from_ref(objective);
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
    let signs = objective_signs(directions);
    let (front_inputs, front_values) = feasible_front(objectives, feasible, obs, &signs);
    if front_values.is_empty() {
        return Some(Target::FeasibilityOnly);
    }
    // Feasible believed rows join the front (not the warm starts, which pair
    // with `front_inputs`), so a running trial's region stops promising volume.
    let box_values = feasible_box_values(objectives, constraints, &front_values, &signs);
    let reference = ehvi::reference_point(&box_values, directions.len());
    let boxes = NonDominatedBoxes::new(&box_values, &reference)?;
    append_nondominated_starts(&front_inputs, &front_values, starts);
    Some(Target::Multi {
        boxes,
        samples: ehvi::base_samples(seed, directions.len()),
        signs,
    })
}

fn objective_signs(directions: &[Direction]) -> Vec<f64> {
    directions
        .iter()
        .map(|d| match d {
            Direction::Maximize => 1.0,
            Direction::Minimize => -1.0,
        })
        .collect()
}

fn acquisition_target(
    directions: &[Direction],
    objectives: &[Gp],
    constraints: &[Gp],
    feasible: &[bool],
    obs: &Observations,
    seed: u64,
    starts: &mut Vec<Vec<f64>>,
) -> Option<Target> {
    if let ([direction], Some(objective)) = (directions, objectives.first()) {
        Some(single_target(
            objective,
            constraints,
            feasible,
            obs,
            *direction,
            starts,
        ))
    } else {
        multi_target(
            objectives,
            constraints,
            feasible,
            obs,
            directions,
            seed,
            starts,
        )
    }
}

fn feasible_front(
    objectives: &[Gp],
    feasible: &[bool],
    obs: &Observations,
    signs: &[f64],
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut front_inputs = Vec::new();
    let mut front_values = Vec::new();
    for (index, ok) in feasible.iter().enumerate() {
        if !ok {
            continue;
        }
        let row: Option<Vec<f64>> = objectives
            .iter()
            .zip(signs)
            .map(|(gp, sign)| gp.targets.get(index).map(|t| sign * t))
            .collect();
        if let (Some(row), Some(input)) = (row, obs.inputs.get(index)) {
            front_values.push(row);
            front_inputs.push(input.clone());
        }
    }
    (front_inputs, front_values)
}

fn feasible_box_values(
    objectives: &[Gp],
    constraints: &[Gp],
    front_values: &[Vec<f64>],
    signs: &[f64],
) -> Vec<Vec<f64>> {
    let mut box_values = front_values.to_vec();
    for k in 0..fantasy_count(objectives) {
        if let Some(row) = believed_row(objectives, constraints, k) {
            box_values.push(row.iter().zip(signs).map(|(t, sign)| sign * t).collect());
        }
    }
    box_values
}

fn append_nondominated_starts(
    front_inputs: &[Vec<f64>],
    front_values: &[Vec<f64>],
    starts: &mut Vec<Vec<f64>>,
) {
    for (input, value) in front_inputs.iter().zip(front_values) {
        let dominated = front_values.iter().any(|other| {
            other.iter().zip(value).all(|(a, b)| a >= b)
                && other.iter().zip(value).any(|(a, b)| a > b)
        });
        if !dominated {
            starts.push(input.clone());
        }
    }
}

/// The input of the observation with the least total constraint violation
/// (the first on a tie).
fn least_violating(obs: &Observations) -> Option<Vec<f64>> {
    let mut least: Option<usize> = None;
    for (index, recorded) in obs.constraints.iter().enumerate() {
        if least
            .is_none_or(|best| pareto::compare_violations(recorded, &obs.constraints[best]).is_lt())
        {
            least = Some(index);
        }
    }
    let index = least?;
    obs.inputs.get(index).cloned()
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

struct BestCandidate {
    point: Vec<f64>,
    value: f64,
}

impl BestCandidate {
    fn consider(&mut self, acquisition: &Acquisition, point: Vec<f64>) {
        let value = acquisition.eval(&point);
        if value > self.value {
            self.value = value;
            self.point = point;
        }
    }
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
        let mean = linalg::dot(&cross, &self.alpha);
        let whitened = self.chol.solve_lower(&cross);
        let raw_variance = self.kernel.signal_variance() - linalg::dot(&whitened, &whitened);
        let beta = self.chol.solve(&cross);
        let weights = match &self.kernel {
            GpKernel::Iso(kernel) => vec![1.0 / kernel.lengthscale().powi(2); self.dim],
            GpKernel::Ard(kernel) => kernel.inverse_squared_lengthscales().to_vec(),
        };
        let categorical = match &self.kernel {
            GpKernel::Iso(_) => &[][..],
            GpKernel::Ard(kernel) => kernel.categorical(),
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
                    w * kernel::axis_squared_difference(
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
        let ratio = if u <= gp::NEG_INV_SQRT_EPS {
            -u - 2.0 / u
        } else {
            (gp::log_std_normal_cdf(u) - gp::log_h(u)).exp()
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
        // A constant acquisition carries no information, so downstream search
        // must keep deterministic start and tie behavior.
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
                        let Posterior { mean, variance } = gp.posterior_standardized(x);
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
    pub(in crate::gp) const fn uses_extended_path(&self) -> bool {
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
            Gp::try_new_with_map(inputs, targets, categorical, self.config.has(DEPTH_ARD))
        } else {
            match self.config.hyper_fit {
                HyperFit::Mle => Gp::try_new_with_mle(inputs, targets, seed),
                HyperFit::MedianHeuristic => Gp::try_new(inputs, targets),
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
                seed::seed_for_name(seed, &format!("{OBJECTIVE_STREAM}-{objective}"))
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
            let model_seed = seed::seed_for_name(seed, &format!("{CONSTRAINT_STREAM}-{index}"));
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
    pub(in crate::gp) fn sample_extended(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        if self.config.has(DEPTH_OPTUNA_SEARCH) && study.completed().count() < OPTUNA_STARTUP_TRIALS
        {
            return Random::new().sample_relative(study, trial, space);
        }
        let directions = study.directions();
        let n_objectives = directions.len();
        if n_objectives == 0 || (n_objectives > 1 && !self.config.has(DEPTH_MULTI)) {
            return sampler_utils::warmup_draw(study, trial, space);
        }
        let dim = space.len();
        let seed = trial.sampler_seed;
        let Some(models) = self.fit_search_models(study, trial, space, n_objectives, seed) else {
            return sampler_utils::warmup_draw(study, trial, space);
        };
        let Some(mut plan) = self.build_search_plan(models, directions, seed) else {
            return sampler_utils::warmup_draw(study, trial, space);
        };
        let winner = if self.config.has(DEPTH_OPTUNA_SEARCH) {
            plan.axes.lengthscales = plan
                .acquisition
                .objectives
                .first()
                .map_or_else(|| vec![1.0; dim], Gp::lengthscales);
            Self::maximize_optuna(
                &plan.acquisition,
                &plan.axes,
                plan.starts,
                study,
                space,
                dim,
                seed,
            )?
        } else {
            self.maximize_extended(&plan.acquisition, &plan.axes, plan.starts, dim, seed)
        };
        decode_assignment(space, &plan.axes, &winner)
    }

    fn fit_search_models(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
        n_objectives: usize,
        seed: u64,
    ) -> Option<SearchModels> {
        let dim = space.len();
        let axes = if self.config.has(DEPTH_OPTUNA_SEARCH) {
            Axes::new_with_optuna(space)
        } else {
            Axes::new(space, self.config.has(DEPTH_MIXED))
        };
        let observations = observations(study, space, &axes, n_objectives);
        if !self.config.has(DEPTH_OPTUNA_SEARCH)
            && observations.inputs.len() < self.warmup(dim).max(2)
        {
            return None;
        }
        let objectives = self.fit_objectives(&observations, &axes, n_objectives, seed)?;
        let feasible = observations
            .constraints
            .iter()
            .map(|c| !self.config.has(DEPTH_CONSTRAINTS) || pareto::is_feasible(c))
            .collect();
        let constraints = self.fit_constraints(&observations, &axes, seed)?;
        let (objectives, constraints) =
            self.condition_pending(study, trial, space, &axes, objectives, constraints);
        Some(SearchModels {
            axes,
            observations,
            objectives,
            constraints,
            feasible,
        })
    }

    fn condition_pending(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
        axes: &Axes,
        objectives: Vec<Gp>,
        constraints: Vec<Gp>,
    ) -> (Vec<Gp>, Vec<Gp>) {
        if self.config.has(DEPTH_PENDING) {
            let pending = pending_points(study, space, axes, trial);
            if !pending.is_empty() {
                return (
                    condition_all(objectives, &pending),
                    condition_all(constraints, &pending),
                );
            }
        }
        (objectives, constraints)
    }

    fn build_search_plan(
        &self,
        models: SearchModels,
        directions: &[Direction],
        seed: u64,
    ) -> Option<SearchPlan> {
        let SearchModels {
            axes,
            observations,
            objectives,
            constraints,
            feasible,
        } = models;
        let mut starts = Vec::new();
        let target = acquisition_target(
            directions,
            &objectives,
            &constraints,
            &feasible,
            &observations,
            seed,
            &mut starts,
        )?;
        if matches!(target, Target::FeasibilityOnly) {
            if constraints.is_empty() {
                // A constant acquisition carries no information.
                return None;
            }
            if !self.config.has(DEPTH_OPTUNA_SEARCH)
                && let Some(input) = least_violating(&observations)
            {
                starts.push(input);
            }
        }
        Some(SearchPlan {
            axes,
            acquisition: Acquisition {
                objectives,
                target,
                constraints,
            },
            starts,
        })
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
        let candidates: Vec<(f64, Vec<f64>)> =
            search_impl::optuna_candidates(study, space, axes, dim, seed)?
                .into_iter()
                .map(|point| (acquisition.eval(&point), point))
                .collect();
        let mut rng = seed::rng_from_seed(seed::seed_for_name(seed, ACQ_STREAM));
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
        let selected = search_impl::optuna_start_indices(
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
            let (candidate, candidate_value) = search_impl::bounded_local_search_with_gradient(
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
        let mut rng = seed::rng_from_seed(seed::seed_for_name(seed, ACQ_STREAM));
        let mut best = initial_candidate(
            acquisition,
            axes,
            starts,
            dim,
            self.config.candidates,
            &mut rng,
        );
        refine_candidate(
            acquisition,
            axes,
            &mut best,
            dim,
            self.config.refinement_rounds,
        );
        best.point
    }
}

fn initial_candidate(
    acquisition: &Acquisition,
    axes: &Axes,
    starts: Vec<Vec<f64>>,
    dim: usize,
    candidate_count: usize,
    rng: &mut impl RngExt,
) -> BestCandidate {
    let mut starts = starts.into_iter();
    let mut point = starts.next().unwrap_or_else(|| vec![0.5; dim]);
    axes.snap_point(&mut point);
    let mut best = BestCandidate {
        value: acquisition.eval(&point),
        point,
    };
    for mut start in starts {
        axes.snap_point(&mut start);
        best.consider(acquisition, start);
    }
    for _ in 0..candidate_count {
        let mut candidate: Vec<f64> = (0..dim).map(|_| rng.random::<f64>()).collect();
        axes.snap_point(&mut candidate);
        best.consider(acquisition, candidate);
    }
    best
}

fn refine_candidate(
    acquisition: &Acquisition,
    axes: &Axes,
    best: &mut BestCandidate,
    dim: usize,
    refinement_rounds: usize,
) {
    let mut step = INITIAL_REFINE_STEP;
    for _ in 0..refinement_rounds {
        for axis in 0..dim {
            refine_axis(acquisition, axes, best, axis, step);
        }
        step *= 0.5;
    }
}

fn refine_axis(
    acquisition: &Acquisition,
    axes: &Axes,
    best: &mut BestCandidate,
    axis_index: usize,
    step: f64,
) {
    match axes.kinds.get(axis_index) {
        Some(AxisKind::Discrete {
            choices,
            categorical,
        }) if *categorical || choices.len() <= MAX_EXHAUSTIVE => {
            let current = best.point.get(axis_index).copied().unwrap_or(0.5);
            for &choice in choices {
                if (choice - current).abs() <= CHOICE_TOL {
                    continue;
                }
                let mut candidate = best.point.clone();
                if let Some(slot) = candidate.get_mut(axis_index) {
                    *slot = choice;
                }
                best.consider(acquisition, candidate);
            }
        }
        _ => {
            for &delta in &[step, -step] {
                let mut candidate = best.point.clone();
                if let Some(slot) = candidate.get_mut(axis_index) {
                    *slot = axes.snap(axis_index, (*slot + delta).clamp(0.0, 1.0));
                }
                best.consider(acquisition, candidate);
            }
        }
    }
}

#[cfg(test)]
mod search_tests {
    use super::{Acquisition, BestCandidate, Target};
    use crate::gp::{Gp, GpEi};
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::seed;
    use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, Scale, SpaceSchema};
    use atune_core::study::{Direction, StudyView};
    use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};

    /// Builds a one-objective minimization acquisition for fixed observations.
    fn scalar_acquisition(inputs: &[Vec<f64>], targets: &[f64]) -> Acquisition {
        Acquisition {
            objectives: vec![Gp::try_new(inputs, targets).expect("fixed observations are valid")],
            target: Target::Single {
                best: 0.0,
                direction: Direction::Minimize,
            },
            constraints: Vec::new(),
        }
    }

    /// Builds a valid one-dimensional study history with ascending values.
    fn populated_view(count: usize) -> (StudyView, SpaceSchema) {
        let study_id = StudyId::new(1);
        let space = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).expect("the unit interval is valid"),
        )
        .expect("x is a valid parameter")])
        .expect("one parameter forms a valid space");
        let mut view = StudyView::new(study_id, vec![Direction::Minimize], Some(space.clone()));
        for number in 0..count {
            let mut trial = FrozenTrial::new(
                TrialId::new(u64::try_from(number).expect("fixture index fits u64") + 1),
                TrialNumber::new(u64::try_from(number).expect("fixture index fits u64")),
                study_id,
                0,
            );
            trial.state = TrialState::Complete;
            trial.distributions.insert(
                "x".to_owned(),
                space
                    .into_iter()
                    .next()
                    .expect("the fixture has one parameter")
                    .distribution()
                    .clone(),
            );
            let mut params = Assignment::new();
            params.insert(
                "x",
                ParamValue::F64(
                    f64::from(u32::try_from(number).expect("fixture index fits u32"))
                        / f64::from(u32::try_from(count.max(1)).expect("fixture count fits u32")),
                ),
            );
            trial.params = params;
            trial.values = Some(vec![f64::from(
                u32::try_from(number).expect("fixture index fits u32"),
            )]);
            view.upsert(trial);
        }
        (view, space)
    }

    #[test]
    fn optuna_model_fit_bypasses_the_same_below_warmup_history() {
        let (view, space) = populated_view(3);
        let trial = TrialMeta::new_with_study_seed(TrialId::new(4), TrialNumber::new(3), 17);

        let ordinary = GpEi::new()
            .with_optuna_search(false)
            .with_warmup(10)
            .fit_search_models(&view, &trial, &space, 1, 17);
        assert!(
            ordinary.is_none(),
            "ordinary GP-EI waits for 10 trials before fitting"
        );

        let optuna = GpEi::new()
            .with_optuna_search(true)
            .fit_search_models(&view, &trial, &space, 1, 17);

        let models = optuna.expect("Optuna search fits with these 3 startup trials");
        let left = models.objectives[0].posterior(&[0.1]);
        let right = models.objectives[0].posterior(&[0.8]);
        assert!(left.mean.is_finite() && right.mean.is_finite());
        assert!(left.variance.is_finite() && left.variance > 0.0);
        assert!(
            (left.variance - right.variance).abs() > 1e-12,
            "the fitted posterior varies between probes"
        );
    }

    #[test]
    fn ordinary_model_fit_starts_at_the_warmup_boundary() {
        let (view, space) = populated_view(10);
        let trial = TrialMeta::new_with_study_seed(TrialId::new(11), TrialNumber::new(10), 17);

        let models = GpEi::new()
            .with_warmup(10)
            .fit_search_models(&view, &trial, &space, 1, 17);

        assert!(models.is_some(), "the tenth observation reaches warmup");
    }

    #[test]
    fn ordinary_model_fit_accepts_exactly_the_warmup_count() {
        let (view, space) = populated_view(10);
        let trial = TrialMeta::new_with_study_seed(TrialId::new(11), TrialNumber::new(10), 17);

        let models = GpEi::new()
            .with_optuna_search(false)
            .with_warmup(10)
            .fit_search_models(&view, &trial, &space, 1, 17);

        assert!(models.is_some(), "the tenth observation reaches warmup");
    }

    #[test]
    fn padded_bounds_require_finite_strict_padding_and_positive_log_bounds() {
        let cases = [
            (1.0, 3.0, f64::NEG_INFINITY, 3.5, false, false),
            (1.0, 3.0, 0.5, f64::INFINITY, false, false),
            (1.0, 3.0, 1.0, 3.5, false, false),
            (1.0, 3.0, 0.5, 3.0, false, false),
            (1.0, 3.0, -0.5, 3.5, false, true),
            (1.0, 3.0, 0.0, 3.5, true, false),
            (1.0, 3.0, -0.5, 3.5, true, false),
            (1.0, 3.0, 0.5, 3.5, true, true),
        ];

        for (low, high, padded_low, padded_high, log, expected) in cases {
            assert_eq!(
                super::Axes::padded_bounds_valid(low, high, padded_low, padded_high, log),
                expected,
                "bounds ({low}, {high}) padded to ({padded_low}, {padded_high}), log={log}"
            );
        }
    }

    #[test]
    fn configured_warm_start_is_the_initial_candidate() {
        let acquisition = scalar_acquisition(&[vec![0.0], vec![1.0]], &[0.0, 1.0]);
        let space = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).expect("the unit interval is valid"),
        )
        .expect("x is a valid parameter")])
        .expect("one parameter forms a valid space");
        let axes = super::Axes::new(&space, false);
        let candidate = vec![0.25];
        assert!(acquisition.eval(&candidate) > acquisition.eval(&[0.5]));
        let mut rng = seed::rng_from_seed(seed::seed_for_name(17, super::ACQ_STREAM));

        let best =
            super::initial_candidate(&acquisition, &axes, vec![candidate.clone()], 1, 0, &mut rng);

        assert_eq!(best.point, candidate);
    }

    #[test]
    fn seeded_candidate_search_can_improve_on_the_warm_start() {
        let acquisition = scalar_acquisition(&[vec![0.5]], &[0.0]);
        let space = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).expect("the unit interval is valid"),
        )
        .expect("x is a valid parameter")])
        .expect("one parameter forms a valid space");
        let axes = super::Axes::new(&space, false);
        let mut rng = seed::rng_from_seed(seed::seed_for_name(17, super::ACQ_STREAM));

        let best = super::initial_candidate(&acquisition, &axes, Vec::new(), 1, 1, &mut rng);

        assert!(
            best.value > acquisition.eval(&[0.5]),
            "the seeded candidate improves on the default midpoint"
        );
    }

    /// Runs one exhaustive mixed-axis refinement and returns its decoded value.
    fn refined_value(acquisition: &Acquisition, distribution: Distribution) -> ParamValue {
        let parameter = ParamSpec::try_new("x", distribution).expect("the parameter is valid");
        let space = SpaceSchema::try_new([parameter]).expect("one parameter forms a valid space");
        let axes = super::Axes::new(&space, true);
        let mut best = BestCandidate {
            point: vec![0.5],
            value: acquisition.eval(&[0.5]),
        };

        super::refine_axis(acquisition, &axes, &mut best, 0, 0.001);

        let assignment = super::decode_assignment(&space, &axes, &best.point)
            .expect("the winning point decodes");
        *assignment.get("x").expect("the assignment contains x")
    }

    #[test]
    fn exhaustive_refinement_selects_the_known_improving_assignment() {
        let acquisition = Acquisition {
            objectives: vec![
                Gp::try_new(&[vec![0.0], vec![0.5], vec![1.0]], &[1.0, 0.0, 1.0])
                    .expect("the three observations define a model"),
            ],
            target: Target::Single {
                best: 0.0,
                direction: Direction::Maximize,
            },
            constraints: Vec::new(),
        };
        let stepped = Distribution::try_new_with_float_options(0.0, 1.0, Scale::Linear, Some(0.5))
            .expect("the three-point float grid is valid");
        let categorical =
            Distribution::try_new_with_categorical_labels(["left", "middle", "right"])
                .expect("three categorical choices are valid");

        // The GP observations and EI are symmetric; the two endpoint choices
        // tie above the center, so ordered choices retain the left endpoint.
        // Mutation equivalence at refine_axis: only maximize_extended calls
        // it, with Axes::new (Optuna's padded axes use another optimizer).
        // This caller snaps every incumbent, and Axes::new deduplicates
        // coordinates within CHOICE_TOL. Linear grids have at most 15
        // intervals, hence spacing >= 1/15; log grids have at most 15
        // intervals across at most 1455 natural-log units, hence spacing >
        // ln(16/15)/1455 > 4e-5; u32-indexed categories have spacing >
        // 1/(2^32-1) > 2e-10. Round-trip error is below 1e-12 at these unit
        // coordinates. Thus <= and < skip the same snapped choice. The
        // minus-to-plus mutant may reevaluate that identical choice, but
        // BestCandidate::consider rejects equal scores.
        assert_eq!(refined_value(&acquisition, stepped), ParamValue::F64(0.0));
        assert_eq!(refined_value(&acquisition, categorical), ParamValue::Cat(0));
    }

    #[test]
    fn exhaustive_refinement_includes_the_maximum_numeric_grid_size() {
        let acquisition = scalar_acquisition(&[vec![0.5]], &[0.0]);
        let distribution =
            Distribution::try_new_with_float_options(0.0, 1.0, Scale::Linear, Some(1.0 / 15.0))
                .expect("sixteen evenly spaced choices are valid");

        assert!(
            matches!(
                refined_value(&acquisition, distribution),
                    ParamValue::F64(value) if value.abs() < 1e-15
            ),
            "exhaustive search reaches the lower endpoint from the midpoint"
        );
    }

    #[test]
    fn categorical_refinement_exhausts_more_than_the_numeric_limit() {
        let acquisition = scalar_acquisition(&[vec![0.5]], &[0.0]);
        let labels = (0..17).map(|index| format!("choice-{index}"));
        let categorical = Distribution::try_new_with_categorical_labels(labels)
            .expect("seventeen categorical choices are valid");

        assert_eq!(
            refined_value(&acquisition, categorical),
            ParamValue::Cat(0),
            "categorical search checks the known improving endpoint"
        );
    }

    /// The space of one float parameter `x` on the unit interval.
    fn unit_float_space() -> SpaceSchema {
        let unit = Distribution::try_new_with_float(0.0, 1.0).expect("the unit interval is valid");
        let x = ParamSpec::try_new("x", unit).expect("x is a valid parameter");
        SpaceSchema::try_new([x]).expect("one parameter forms a valid space")
    }

    #[test]
    fn refinement_rounds_move_toward_an_improving_neighbor() {
        let acquisition = scalar_acquisition(&[vec![0.5]], &[0.0]);
        let axes = super::Axes::new(&unit_float_space(), false);
        let center = [0.5];
        let mut best = BestCandidate {
            value: acquisition.eval(&center),
            point: center.to_vec(),
        };

        super::refine_candidate(&acquisition, &axes, &mut best, 1, 1);

        assert_ne!(
            best.point,
            vec![0.5],
            "one refinement round tests neighbors"
        );
    }

    #[test]
    fn refinement_visits_the_first_axis_in_multiple_dimensions() {
        let acquisition = Acquisition {
            objectives: vec![
                Gp::try_new(&[vec![0.5, 0.5]], &[0.0])
                    .expect("the center observation defines a model"),
            ],
            target: Target::Single {
                best: 0.0,
                direction: Direction::Minimize,
            },
            constraints: Vec::new(),
        };
        let space = SpaceSchema::try_new([
            ParamSpec::try_new(
                "x",
                Distribution::try_new_with_float(0.0, 1.0)
                    .expect("the first unit interval is valid"),
            )
            .expect("x is a valid parameter"),
            ParamSpec::try_new(
                "y",
                Distribution::try_new_with_float(0.0, 1.0)
                    .expect("the second unit interval is valid"),
            )
            .expect("y is a valid parameter"),
        ])
        .expect("two parameters form a valid space");
        let axes = super::Axes::new(&space, false);
        let mut best = BestCandidate {
            point: vec![0.5, 0.5],
            value: acquisition.eval(&[0.5, 0.5]),
        };

        super::refine_candidate(&acquisition, &axes, &mut best, 2, 1);

        assert!(
            (best.point[0] - 0.5).abs() > super::CHOICE_TOL,
            "refinement visits the first coordinate"
        );
    }

    #[test]
    fn symmetric_refinement_tie_keeps_the_positive_step_first() {
        let acquisition = scalar_acquisition(&[vec![0.5]], &[0.0]);
        let space = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).expect("the unit interval is valid"),
        )
        .expect("x is a valid parameter")])
        .expect("one parameter forms a valid space");
        let axes = super::Axes::new(&space, false);
        let mut best = BestCandidate {
            point: vec![0.5],
            value: acquisition.eval(&[0.5]),
        };

        super::refine_axis(&acquisition, &axes, &mut best, 0, 0.25);

        assert_eq!(best.point, vec![0.75]);
    }

    #[test]
    fn discrete_refinement_skips_choices_within_the_tolerance() {
        let acquisition = scalar_acquisition(&[vec![0.5]], &[0.0]);
        let axes = super::Axes::new(&unit_float_space(), true);
        let choice = 0.4 + super::CHOICE_TOL / 2.0;
        let mut axes = axes;
        axes.kinds[0] = super::AxisKind::Discrete {
            choices: vec![choice],
            categorical: false,
        };
        let mut best = BestCandidate {
            point: vec![0.4],
            value: f64::NEG_INFINITY,
        };

        super::refine_axis(&acquisition, &axes, &mut best, 0, 0.1);

        assert_eq!(best.point, vec![0.4]);
    }

    #[test]
    fn discrete_refinement_skips_a_choice_exactly_at_the_tolerance() {
        let acquisition = scalar_acquisition(&[vec![0.5]], &[0.0]);
        let mut axes = super::Axes::new(&unit_float_space(), true);
        axes.kinds[0] = super::AxisKind::Discrete {
            choices: vec![super::CHOICE_TOL],
            categorical: false,
        };
        let mut best = BestCandidate {
            point: vec![0.0],
            value: f64::NEG_INFINITY,
        };

        super::refine_axis(&acquisition, &axes, &mut best, 0, 0.1);

        assert_eq!(best.point, vec![0.0]);
    }

    #[test]
    fn optuna_axis_normalization_and_decoding_use_the_half_step_padding() {
        let distribution =
            Distribution::try_new_with_float_options(1.0, 3.0, Scale::Linear, Some(1.0))
                .expect("the stepped float grid is valid");
        let parameter = ParamSpec::try_new("x", distribution).expect("the parameter is valid");
        let space = SpaceSchema::try_new([parameter]).expect("one parameter forms a valid space");
        let axes = super::Axes::new_with_optuna(&space);

        // Padding [1, 3] to [0.5, 3.5] puts 2 at the exact midpoint.
        let midpoint = axes
            .normalize(0, &ParamValue::F64(2.0))
            .expect("the midpoint is legal");
        assert!((midpoint - 0.5).abs() < 1e-15);
        assert_eq!(
            axes.decode(0, midpoint).expect("the midpoint decodes"),
            ParamValue::F64(2.0)
        );
        let low = axes
            .normalize(0, &ParamValue::F64(1.0))
            .expect("the low endpoint is legal");
        assert!((low - (1.0 / 6.0)).abs() < 1e-15);
    }

    #[test]
    fn optuna_axis_keeps_native_normalization_when_padding_rounds_to_a_bound() {
        // At 2^52 the float spacing is 1.0, so a quarter-step half padding of
        // 0.125 rounds back onto the bound it pads. The axis then keeps the
        // native [lower, upper] normalization: upper maps to 1 and lower to 0.
        let base = f64::from(1_u32 << 22) * f64::from(1_u32 << 30);
        let cases = [
            (
                base,
                base + 1.0,
                base + 1.0,
                1.0,
                "the low padding rounds onto lower",
            ),
            (
                base + 1.0,
                base + 2.0,
                base + 1.0,
                0.0,
                "the high padding rounds onto upper",
            ),
        ];
        for (lower, upper, value, expected, case) in cases {
            let distribution =
                Distribution::try_new_with_float_options(lower, upper, Scale::Linear, Some(0.25))
                    .expect("the finite stepped interval is valid");
            let parameter = ParamSpec::try_new("x", distribution).expect("the parameter is valid");
            let space =
                SpaceSchema::try_new([parameter]).expect("one parameter forms a valid space");
            let axes = super::Axes::new_with_optuna(&space);

            let normalized = axes
                .normalize(0, &ParamValue::F64(value))
                .expect("the endpoint is legal");
            assert!(
                (normalized - expected).abs() < 1e-15,
                "{case}: {normalized}"
            );
        }
    }

    #[test]
    fn tied_candidate_keeps_the_first_proposal() {
        let acquisition = Acquisition {
            objectives: Vec::new(),
            target: Target::FeasibilityOnly,
            constraints: Vec::new(),
        };
        let mut best = BestCandidate {
            point: vec![0.25],
            value: 0.0,
        };

        best.consider(&acquisition, vec![0.75]);

        assert_eq!(best.point, vec![0.25]);

        let improving = scalar_acquisition(&[vec![0.0], vec![1.0]], &[0.0, 1.0]);
        assert!(improving.eval(&[0.75]).is_finite());
        let mut candidate = BestCandidate {
            point: vec![0.25],
            value: f64::NEG_INFINITY,
        };
        candidate.consider(&improving, vec![0.75]);
        assert_eq!(
            candidate.point,
            vec![0.75],
            "an improving proposal is considered"
        );
    }

    #[test]
    fn optuna_log_integer_normalization_stays_finite_when_log_span_collapses() {
        let low = 1_i64 << 51;
        let distribution = Distribution::try_new_with_int_options(low, low + 1, Scale::Log, 1)
            .expect("the adjacent log integers are valid");
        let parameter = ParamSpec::try_new("x", distribution).expect("the parameter is valid");
        let space = SpaceSchema::try_new([parameter]).expect("one parameter forms a valid space");
        let axes = super::Axes::new_with_optuna(&space);

        let normalized_low = axes
            .normalize(0, &ParamValue::I64(low))
            .expect("the low endpoint is legal");
        let normalized_high = axes
            .normalize(0, &ParamValue::I64(low + 1))
            .expect("the high endpoint is legal");
        assert!(normalized_low.is_finite() && normalized_low.abs() <= f64::EPSILON);
        assert!(normalized_high.is_finite() && (normalized_high - 1.0).abs() <= f64::EPSILON);
    }

    #[test]
    fn fantasy_box_values_apply_the_objective_sign_to_zero_exactly() {
        let objective = Gp::try_new(&[vec![0.0]], &[0.0])
            .expect("one finite observation defines a model")
            .condition_on_pending(&[vec![0.5]])
            .expect("the pending point is inside the unit box");

        let values = super::feasible_box_values(&[objective], &[], &[], &[-1.0]);

        assert_eq!(values.len(), 1);
        assert_eq!(values[0].len(), 1);
        assert_eq!(values[0][0].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn least_violating_orders_finite_vectors_when_sums_overflow() {
        let obs = super::Observations {
            inputs: vec![vec![0.0], vec![1.0]],
            constraints: vec![vec![1.5e308, 1.0e308], vec![1.0e308, 1.0e308]],
            values: Vec::new(),
        };

        assert_eq!(super::least_violating(&obs), Some(vec![1.0]));
    }

    #[test]
    fn analytic_ard_posterior_and_logei_gradient_match_independent_golden() {
        use crate::gp::{ArdMatern52, Gp, GpKernel};
        use atune_core::study::Direction;
        let gp = Gp::try_new_with_gp_kernel(
            vec![vec![0.1, 0.2], vec![0.8, 0.7], vec![0.35, 0.9]],
            vec![-1.0, 0.4, 0.9],
            GpKernel::Ard(ArdMatern52::new(vec![4.0, 25.0], 1.3, vec![false; 2])),
            0.001,
            0.0,
            1.0,
            3,
        )
        .expect("the independent ARD fixture is valid");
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
            .expect("the finite minimizing gradient exists");
        assert!((minimize[0] + 0.442_251_460_605_953_7).abs() < 1e-12);
        assert!((minimize[1] + 2.503_811_059_378_118).abs() < 1e-12);
        let negated = Gp::try_new_with_gp_kernel(
            gp.inputs.clone(),
            gp.targets.iter().map(|y| -y).collect(),
            gp.kernel.clone(),
            0.001,
            0.0,
            1.0,
            3,
        )
        .expect("negating the fixed targets keeps the model valid");
        let maximize = negated
            .log_ei_gradient(&[0.42, 0.38], Direction::Maximize, 1.0)
            .expect("the finite maximizing gradient exists");
        assert_eq!(
            minimize.iter().map(|g| g.to_bits()).collect::<Vec<_>>(),
            maximize.iter().map(|g| g.to_bits()).collect::<Vec<_>>()
        );
        for best in [-1.0, -20.0, -1e7] {
            let gradient = gp
                .log_ei_gradient(&[0.42, 0.38], Direction::Minimize, best)
                .expect("the finite minimizing gradient exists");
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
}
