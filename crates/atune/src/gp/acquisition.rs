//! The opt-in acquisition path of [`GpEi`]: ARD and mixed-space models,
//! constrained, pending-aware and multi-objective acquisitions.
//!
//! [`GpEi::sample_relative`](atune_core::sampler::Sampler::sample_relative)
//! routes here only when one of the opt-in settings is on; the default path in
//! the parent module is untouched. Every piece follows Optuna's `GPSampler`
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
    ACQ_STREAM, DEPTH_ARD, DEPTH_CONSTRAINTS, DEPTH_MIXED, DEPTH_MULTI, DEPTH_PENDING, Gp, GpEi,
    HyperFit, INITIAL_REFINE_STEP, MAX_TRAIN, Result, warmup_draw,
};
use atune_core::pareto::{is_feasible, total_violation};
use atune_core::seed::{rng_from_seed, seed_for_name};
use atune_core::space::{Assignment, Distribution, SpaceSchema};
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
struct Axes {
    /// How each axis is searched.
    kinds: Vec<AxisKind>,
    /// The kernel's categorical mask (all `false` without the mixed search).
    categorical: Vec<bool>,
    /// Each axis's distribution, for snapping.
    dists: Vec<Distribution>,
}

impl Axes {
    /// The plan for `space`; without `mixed` every axis is continuous, exactly
    /// the default search.
    fn new(space: &SpaceSchema, mixed: bool) -> Self {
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
        }
    }

    /// Snaps a finite axis's coordinate to its legal value's coordinate.
    fn snap(&self, axis: usize, u: f64) -> f64 {
        match (self.kinds.get(axis), self.dists.get(axis)) {
            (Some(AxisKind::Discrete { .. } | AxisKind::Snapped), Some(dist)) => dist
                .from_unit(u)
                .and_then(|value| dist.to_unit(&value))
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
fn unit_point(params: &Assignment, space: &SpaceSchema) -> Option<Vec<f64>> {
    let mut point = Vec::with_capacity(space.len());
    for spec in space {
        let recorded = params.get(spec.name())?;
        point.push(spec.distribution().to_unit(recorded).ok()?);
    }
    Some(point)
}

/// Collects the completed trials with every parameter and a finite objective
/// vector of the study's arity, capped at the most recent [`MAX_TRAIN`] — the
/// same filter and window as the default path's training data.
fn observations(study: &StudyView, space: &SpaceSchema, n_objectives: usize) -> Observations {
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
        let Some(point) = unit_point(&trial.params, space) else {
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
fn pending_points(study: &StudyView, space: &SpaceSchema, trial: &TrialMeta) -> Vec<Vec<f64>> {
    let mut points: Vec<Vec<f64>> = study
        .running()
        .filter(|running| running.id != trial.id)
        .filter_map(|running| unit_point(&running.params, space))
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

impl Acquisition {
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
    /// Whether any opt-in setting routes a decision through this module.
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

    /// The opt-in decision: models, acquisition, and the mixed-space search.
    ///
    /// With every opt-in setting inert (no constraints recorded, nothing
    /// running, a single objective, isotropic kernel, no mixed search) this is
    /// bit-identical to the default path: the same model, incumbent, start,
    /// candidate stream and refinement.
    pub(super) fn sample_extended(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        let directions = study.directions().to_vec();
        let n_objectives = directions.len();
        if n_objectives == 0 || (n_objectives > 1 && !self.config.has(DEPTH_MULTI)) {
            return warmup_draw(study, trial, space);
        }
        let dim = space.len();
        let axes = Axes::new(space, self.config.has(DEPTH_MIXED));
        let obs = observations(study, space, n_objectives);
        if obs.inputs.len() < self.warmup(dim).max(2) {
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
            let pending = pending_points(study, space, trial);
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
            if let Some(input) = least_violating(&obs) {
                starts.push(input);
            }
        }

        let acquisition = Acquisition {
            objectives,
            target,
            constraints,
        };
        let winner = self.maximize_extended(&acquisition, &axes, starts, dim, seed);
        let mut assignment = Assignment::new();
        for (axis, spec) in space.into_iter().enumerate() {
            let coord = winner.get(axis).copied().unwrap_or(0.5);
            assignment.insert(spec.name(), spec.distribution().from_unit(coord)?);
        }
        Ok(assignment)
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
