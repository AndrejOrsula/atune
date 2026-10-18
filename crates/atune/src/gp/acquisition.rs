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

mod search;

use super::ehvi::{NonDominatedBoxes, base_samples, reference_point};
use super::{
    ACQ_STREAM, DEPTH_ARD, DEPTH_CONSTRAINTS, DEPTH_MIXED, DEPTH_MULTI, DEPTH_OPTUNA_SEARCH,
    DEPTH_PENDING, Gp, GpEi, HyperFit, INITIAL_REFINE_STEP, MAX_TRAIN, OPTUNA_CANDIDATES,
    OPTUNA_LOCAL_STARTS, OPTUNA_STARTUP_TRIALS, Result, dot, warmup_draw,
};
use atune_core::pareto::{is_feasible, total_violation};
use atune_core::sampler::{Random, Sampler};
use atune_core::seed::{rng_from_seed, seed_for_name};
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::TrialMeta;
use rand::RngExt;
use search::bounded_local_search_with_gradient;
pub(super) use search::{optuna_candidates, optuna_start_indices};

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
    #[expect(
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
    let (index, _) = least?;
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
        let directions = study.directions();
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
        let target = if let ([direction], Some(objective)) = (directions, objectives.first()) {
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
                directions,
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

#[cfg(test)]
mod search_tests {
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
}
