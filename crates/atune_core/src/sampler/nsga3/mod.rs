//! NSGA-III — the reference-point-based many-objective genetic algorithm.
//!
//! [`Nsga2`](crate::sampler::Nsga2) keeps its population spread along the
//! Pareto front with crowding distance, which works well for two or three
//! objectives and degrades beyond: in many dimensions almost every solution is
//! mutually non-dominated, and crowding distance stops telling a well-spread
//! population from a clustered one. NSGA-III (Deb & Jain 2014, "An Evolutionary
//! Many-Objective Optimization Algorithm Using Reference-Point-Based
//! Nondominated Sorting Approach, Part I", IEEE TEC 18(4)) replaces crowding
//! with **reference directions**: a structured set of points on the unit
//! simplex, and survival that keeps the population close to as many of their
//! rays as possible. The implementation follows the paper in the form Optuna's
//! `NSGAIIISampler` (`optuna/samplers/_nsgaiii/`) implements it.
//!
//! # The algorithm, precisely
//!
//! Breeding is NSGA-II's, reused verbatim from
//! [`nsga2::variation`](crate::sampler::nsga2::variation): two parents by
//! [binary tournament](crate::sampler::nsga2::variation::binary_tournament),
//! SBX crossover and polynomial mutation for numeric genes, uniform crossover
//! and re-choice for categorical ones. The tournament compares **rank only** —
//! every crowding value is `0`, so a tie goes to the second draw — which is the
//! dominance-only tournament Optuna's NSGA-III inherits from its NSGA-II child
//! generation; diversity is survival's job here, not selection's.
//!
//! Survival, once a whole generation of children has been evaluated:
//!
//! 1. Pool parents and children and **non-dominated-sort** them
//!    ([`fast_non_dominated_sort`], constraint-aware). Accept whole fronts while
//!    they fit in [`population_size`](Nsga3::population_size).
//! 2. If a front does not fit, **normalize** the accepted members plus that
//!    front: translate by the ideal point, find each axis's extreme point by an
//!    achievement scalarizing function, and rescale by the intercepts of the
//!    hyperplane through them.
//! 3. **Associate** each member with the closest reference line (perpendicular
//!    distance to the ray through a reference point).
//! 4. **Niche-preserving selection** fills the remaining places from the
//!    splitting front: repeatedly take the least-crowded reference point that
//!    still has a candidate, and admit its closest candidate if no accepted
//!    member sits on it yet, a random one otherwise.
//!
//! The reference points default to the **Das–Dennis** lattice with
//! [`DEFAULT_DIVIDING_PARAMETER`] divisions per axis (Optuna's
//! `dividing_parameter=3`), built for the study's objective count — `C(M+p−1,
//! p)` points, reduced if it would exceed [`MAX_REFERENCE_POINTS`] (never below
//! one division: the `M` axis directions). A caller
//! may supply its own with [`with_reference_points`](Nsga3::with_reference_points).
//!
//! # Constraints, state and determinism
//!
//! Exactly as for [`Nsga2`](crate::sampler::Nsga2): constraint values recorded
//! with
//! [`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints)
//! rank a feasible solution above every infeasible one
//! ([`constrained_dominates`](crate::pareto::constrained_dominates)); the
//! population, part-filled offspring buffer and in-flight jobs ride the
//! sampler-state seam and are validated on restore; a child whose objectives
//! or constraints are not all finite, or whose evaluated point is not the bred
//! point, is not admitted.
//!
//! Every draw comes from a [`ChaCha8Rng`]: breeding is seeded from the per-trial
//! [`sampler_seed`](crate::trial::TrialMeta::sampler_seed), and survival's
//! niche draws from a seed the sampler captures (derived from the first trial
//! it breeds) and persists, keyed per generation. A **single worker with a fixed
//! seed** is fully reproducible and a reopen continues exactly; a parallel
//! study is **replayable, not pre-determined**, like NSGA-II.
// Design provenance:
// typed state, not an attribute junk drawer — `docs/concepts/storage.md`.

mod niching;

use crate::error::{Error, Result};
use crate::pareto::{Point, fast_non_dominated_sort, non_domination_ranks};
use crate::sampler::nsga2::variation::{
    GeneKind, binary_tournament, crossover, mutate, random_unit_vector,
};
use crate::sampler::nsga2::{
    DEFAULT_CROSSOVER_ETA, DEFAULT_MUTATION_ETA, DEFAULT_POPULATION_SIZE, DEFAULT_SWAPPING_PROB,
    MAX_POPULATION_SIZE, MIN_POPULATION_SIZE,
};
use crate::sampler::{Random, Sampler, SamplerState};
use crate::seed::{rng_from_seed, seed_for_name};
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::storage::StateBlob;
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialMeta};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

/// The default number of divisions per objective axis of the Das–Dennis
/// reference lattice — Optuna's `dividing_parameter=3`.
///
/// Three objectives at `p = 3` give `10` reference points; Deb & Jain use
/// `p = 12` (`91` points) with a population of `92` for that case. The
/// population should be at least the reference-point count for every direction
/// to be able to hold a member.
pub const DEFAULT_DIVIDING_PARAMETER: usize = 3;

/// The most reference points survival will work with.
///
/// Association costs `population × reference points` distance evaluations per
/// generation, so the count is a per-generation cost; `4096` is far above any
/// practical lattice (Deb & Jain's largest is `275`) while bounding it. A
/// Das–Dennis lattice that would exceed it is built with fewer divisions, down
/// to one division (the axis directions, one point per objective, so only a
/// study with more objectives than this exceeds it);
/// [`with_reference_points`](Nsga3::with_reference_points) refuses a larger set.
pub const MAX_REFERENCE_POINTS: usize = 4096;

/// The cap on in-flight jobs the sampler remembers (see the NSGA-II
/// counterpart: the live count is the study's parallelism).
const MAX_PENDING_JOBS: usize = 4096;

/// The state blob producer tag, also the breeding RNG's stream name.
const STATE_KIND: &str = "nsga3";

/// The state blob schema version.
const STATE_VERSION: u32 = 1;

/// The reference-point-based many-objective genetic algorithm (NSGA-III) as a
/// [`Sampler`].
///
/// The builder mirrors [`Nsga2`](crate::sampler::Nsga2)'s — population size and
/// the variation knobs — plus the reference-point settings. Hand it to a study
/// through [`StudyBuilder::sampler`](crate::study::StudyBuilder::sampler). See
/// the [module documentation](self) for the algorithm.
///
/// ```
/// use atune_core::sampler::Nsga3;
///
/// let nsga3 = Nsga3::with_population_size(92)?.with_dividing_parameter(12)?;
/// assert_eq!(nsga3.population_size(), 92);
/// // Three objectives at twelve divisions: the classic 91 reference points.
/// assert_eq!(nsga3.reference_points(3).len(), 91);
/// assert_eq!(nsga3.generation(), 0);
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug)]
pub struct Nsga3 {
    /// The operator knobs, immutable after construction.
    params: Params,
    /// Caller-supplied reference points, or `None` for the Das–Dennis default.
    reference_points: Option<Vec<Vec<f64>>>,
    /// The evolving population, behind interior mutability so `&self` suffices.
    state: Mutex<Nsga3State>,
}

/// The NSGA-III knobs.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Params {
    /// How many children make one generation.
    population_size: usize,
    /// The SBX distribution index `η_c`.
    crossover_eta: f64,
    /// The polynomial-mutation distribution index `η_m`.
    mutation_eta: f64,
    /// The uniform-crossover swap probability for categorical genes.
    swapping_prob: f64,
    /// The per-gene mutation probability, or `None` for the customary `1/d`.
    mutation_rate: Option<f64>,
    /// Das–Dennis divisions per objective axis.
    dividing_parameter: usize,
}

impl Params {
    /// The customary constants.
    const fn defaults() -> Self {
        Self {
            population_size: DEFAULT_POPULATION_SIZE,
            crossover_eta: DEFAULT_CROSSOVER_ETA,
            mutation_eta: DEFAULT_MUTATION_ETA,
            swapping_prob: DEFAULT_SWAPPING_PROB,
            mutation_rate: None,
            dividing_parameter: DEFAULT_DIVIDING_PARAMETER,
        }
    }
}

impl Default for Nsga3 {
    /// A sampler with [`DEFAULT_POPULATION_SIZE`], the customary operator
    /// constants and the default Das–Dennis lattice.
    fn default() -> Self {
        Self::new()
    }
}

impl Nsga3 {
    /// A sampler with [`DEFAULT_POPULATION_SIZE`], `η_c = η_m = 20` and
    /// [`DEFAULT_DIVIDING_PARAMETER`] divisions.
    #[must_use]
    pub fn new() -> Self {
        Self::build(Params::defaults())
    }

    /// A sampler with an explicit population size.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] outside [`MIN_POPULATION_SIZE`] ..=
    /// [`MAX_POPULATION_SIZE`], the bounds [`Nsga2`](crate::sampler::Nsga2)
    /// uses for the same reasons.
    pub fn with_population_size(population_size: usize) -> Result<Self> {
        if !(MIN_POPULATION_SIZE..=MAX_POPULATION_SIZE).contains(&population_size) {
            return Err(Error::InvalidSpace(format!(
                "nsga3 population size must be in [{MIN_POPULATION_SIZE}, \
                 {MAX_POPULATION_SIZE}], got {population_size}"
            )));
        }
        Ok(Self::build(Params {
            population_size,
            ..Params::defaults()
        }))
    }

    /// Sets the Das–Dennis divisions per objective axis (default
    /// [`DEFAULT_DIVIDING_PARAMETER`]). Ignored when explicit
    /// [reference points](Nsga3::with_reference_points) are set.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for `0`, which would put a single reference
    /// point at the origin, where no reference line exists.
    pub fn with_dividing_parameter(mut self, divisions: usize) -> Result<Self> {
        if divisions == 0 {
            return Err(Error::InvalidSpace(
                "nsga3 dividing parameter must be at least 1".into(),
            ));
        }
        self.params.dividing_parameter = divisions;
        Ok(self)
    }

    /// Replaces the Das–Dennis lattice with caller-chosen reference points
    /// (Optuna's `reference_points`), one per row, in the normalized objective
    /// space (minimization form: a maximized objective's axis is its negation).
    ///
    /// Only each point's **direction** matters — association measures the
    /// distance to the ray through it. The row length must equal the study's
    /// objective count, which [`sample_relative`](Sampler::sample_relative)
    /// checks.
    ///
    /// ```
    /// use atune_core::sampler::Nsga3;
    ///
    /// let nsga3 = Nsga3::new().with_reference_points(vec![vec![1.0, 0.0], vec![1.0, 1.0]])?;
    /// assert_eq!(nsga3.reference_points(2).len(), 2);
    /// assert!(Nsga3::new().with_reference_points(vec![vec![0.0, 0.0]]).is_err());
    /// # Ok::<(), atune_core::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] when the set is empty or above
    /// [`MAX_REFERENCE_POINTS`], the rows are empty or of unequal length, or a
    /// row has a non-finite entry or is the zero vector.
    pub fn with_reference_points(mut self, points: Vec<Vec<f64>>) -> Result<Self> {
        let refuse = |why: &str| Err(Error::InvalidSpace(format!("nsga3 reference points {why}")));
        if points.is_empty() || points.len() > MAX_REFERENCE_POINTS {
            return refuse(&format!(
                "must number between 1 and {MAX_REFERENCE_POINTS}, got {}",
                points.len()
            ));
        }
        let width = points.first().map_or(0, Vec::len);
        if width == 0 || points.iter().any(|row| row.len() != width) {
            return refuse("must all have the same, non-zero length");
        }
        if points
            .iter()
            .any(|row| row.iter().any(|value| !value.is_finite()) || row.iter().all(|v| *v == 0.0))
        {
            return refuse("must be finite and non-zero");
        }
        self.reference_points = Some(points);
        Ok(self)
    }

    /// Sets the SBX distribution index `η_c` (default
    /// [`DEFAULT_CROSSOVER_ETA`]); a non-finite or negative value restores the
    /// default.
    #[must_use]
    pub fn with_crossover_eta(mut self, eta: f64) -> Self {
        self.params.crossover_eta = sane_eta(eta, DEFAULT_CROSSOVER_ETA);
        self
    }

    /// Sets the polynomial-mutation distribution index `η_m` (default
    /// [`DEFAULT_MUTATION_ETA`]); a non-finite or negative value restores the
    /// default.
    #[must_use]
    pub fn with_mutation_eta(mut self, eta: f64) -> Self {
        self.params.mutation_eta = sane_eta(eta, DEFAULT_MUTATION_ETA);
        self
    }

    /// Sets the categorical uniform-crossover swap probability (default
    /// [`DEFAULT_SWAPPING_PROB`]), clamped into `[0, 1]`.
    #[must_use]
    pub fn with_swapping_prob(mut self, probability: f64) -> Self {
        self.params.swapping_prob = if probability.is_finite() {
            probability.clamp(0.0, 1.0)
        } else {
            DEFAULT_SWAPPING_PROB
        };
        self
    }

    /// Sets the per-gene mutation probability, overriding the customary `1/d`.
    ///
    /// Clamped into `[0, 1]`; a non-finite value restores the `1/d` default.
    #[must_use]
    pub fn with_mutation_rate(mut self, rate: f64) -> Self {
        self.params.mutation_rate = if rate.is_finite() {
            Some(rate.clamp(0.0, 1.0))
        } else {
            None
        };
        self
    }

    /// How many children make one generation.
    #[must_use]
    pub const fn population_size(&self) -> usize {
        self.params.population_size
    }

    /// The SBX distribution index `η_c`.
    #[must_use]
    pub const fn crossover_eta(&self) -> f64 {
        self.params.crossover_eta
    }

    /// The polynomial-mutation distribution index `η_m`.
    #[must_use]
    pub const fn mutation_eta(&self) -> f64 {
        self.params.mutation_eta
    }

    /// The categorical uniform-crossover swap probability.
    #[must_use]
    pub const fn swapping_prob(&self) -> f64 {
        self.params.swapping_prob
    }

    /// The Das–Dennis divisions per objective axis.
    #[must_use]
    pub const fn dividing_parameter(&self) -> usize {
        self.params.dividing_parameter
    }

    /// The reference points survival uses for a study with `n_objectives`
    /// objectives: the caller's set if one was supplied, otherwise the
    /// Das–Dennis lattice (reduced to at most [`MAX_REFERENCE_POINTS`], or to
    /// the `n_objectives` axis directions if even that is more).
    #[must_use]
    pub fn reference_points(&self, n_objectives: usize) -> Vec<Vec<f64>> {
        self.reference_points.clone().unwrap_or_else(|| {
            niching::default_reference_points(
                n_objectives,
                self.params.dividing_parameter,
                MAX_REFERENCE_POINTS,
            )
        })
    }

    /// How many generations have closed. `0` while the initial population is
    /// still being evaluated, or if the state lock is poisoned (an inspection
    /// accessor, not a decision path).
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.state.lock().map_or(0, |state| state.generation)
    }

    /// The current elite population's objective vectors: front by front, and
    /// within a front by ascending pool index (surviving parents before
    /// surviving children). Empty while the initial population is still being
    /// evaluated.
    #[must_use]
    pub fn elite_values(&self) -> Vec<Vec<f64>> {
        self.state.lock().map_or_else(
            |_| Vec::new(),
            |state| {
                state
                    .elite
                    .iter()
                    .map(|individual| individual.values.clone())
                    .collect()
            },
        )
    }

    /// Builds a sampler from validated parameters.
    fn build(params: Params) -> Self {
        Self {
            params,
            reference_points: None,
            state: Mutex::new(Nsga3State {
                population_size: params.population_size,
                ..Nsga3State::default()
            }),
        }
    }

    /// Locks the interior state, mapping a poisoned lock to a sampler error.
    fn lock_state(&self) -> Result<MutexGuard<'_, Nsga3State>> {
        self.state
            .lock()
            .map_err(|_| Error::Sampler("nsga3 state lock was poisoned".into()))
    }
}

impl Sampler for Nsga3 {
    /// The study's declared space, verbatim; a define-by-run study yields an
    /// empty relative space (every parameter takes the uniform fallback), as
    /// for [`Nsga2`](crate::sampler::Nsga2).
    ///
    /// # Errors
    ///
    /// Never.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::empty))
    }

    /// Breeds this trial's configuration: a uniform point while the initial
    /// population is evaluated, a tournament-selected crossover-and-mutation
    /// afterwards. Every value is produced by
    /// [`Distribution::from_unit`] and so lies in its support.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if explicit reference points do not have one
    /// coordinate per study direction, or the state lock is poisoned;
    /// [`Error::InvalidSpace`] if a declared distribution is malformed;
    /// [`Error::Backpressure`] when 4096 jobs are already in flight.
    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        let mut assignment = Assignment::new();
        if space.is_empty() {
            return Ok(assignment);
        }
        let n_objectives = study.directions().len();
        if let Some(width) = self
            .reference_points
            .as_ref()
            .and_then(|points| points.first())
            .map(Vec::len)
            && n_objectives != 0
            && width != n_objectives
        {
            return Err(Error::Sampler(format!(
                "nsga3 reference points have {width} coordinates but the study has \
                 {n_objectives} objectives"
            )));
        }
        let dim = space.len();

        let genes = {
            let mut state = self.lock_state()?;
            if state.dim == 0 {
                state.dim = dim;
            }
            if state.dim != dim {
                drop(state);
                for spec in space {
                    let value =
                        Random::new().draw(trial.sampler_seed, spec.name(), spec.distribution())?;
                    assignment.insert(spec.name(), value);
                }
                return Ok(assignment);
            }
            if state.survival_seed.is_none() {
                state.survival_seed = Some(seed_for_name(trial.sampler_seed, "nsga3/survival"));
            }
            let mut rng = rng_from_seed(seed_for_name(trial.sampler_seed, STATE_KIND));
            let genes = state.breed(&self.params, space, study.directions(), &mut rng);
            state.record_job(trial.number.get(), genes.clone())?;
            genes
        };

        for (index, spec) in space.iter().enumerate() {
            // `genes` has one coordinate per schema entry by construction.
            let coordinate = genes.get(index).copied().unwrap_or(0.5);
            assignment.insert(spec.name(), spec.distribution().from_unit(coordinate)?);
        }
        Ok(assignment)
    }

    /// The uniform draw keyed on `(sampler seed, name)`, as every population
    /// sampler's fallback.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `dist` is malformed.
    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        Random::new().draw(trial.sampler_seed, name, dist)
    }

    /// Admits the finished trial to the offspring buffer and, once a full
    /// generation has been evaluated, runs reference-point survival.
    ///
    /// The admission rules are [`Nsga2`](crate::sampler::Nsga2)'s: the pending
    /// job is released first; the child is admitted only with one finite value
    /// per direction, finite constraints, and an evaluated point equal to the
    /// bred one.
    ///
    /// # Errors
    ///
    /// Never — a poisoned lock skips the update rather than failing the trial.
    fn after_trial(&self, study: &StudyView, trial: &FrozenTrial) -> Result<()> {
        let Ok(mut state) = self.lock_state() else {
            return Ok(());
        };
        let Some(genes) = state.take_job(trial.number.get()) else {
            return Ok(());
        };
        let Some(values) = trial.objective_value() else {
            return Ok(());
        };
        let directions = study.directions();
        if values.len() != directions.len() || values.iter().any(|value| !value.is_finite()) {
            return Ok(());
        }
        if trial.constraints.iter().any(|value| !value.is_finite()) {
            return Ok(());
        }
        let Some(space) = study.space() else {
            return Ok(());
        };
        if !evaluated_the_bred_config(space, &trial.params, &genes) {
            return Ok(());
        }
        state.admit(
            Individual {
                genes,
                values: values.to_vec(),
                constraints: trial.constraints.clone(),
            },
            directions,
            || self.reference_points(directions.len()),
        );
        Ok(())
    }

    /// The whole population as a versioned blob.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the lock is poisoned or serialization fails.
    fn state(&self) -> Result<Option<SamplerState>> {
        let state = self.lock_state()?;
        Ok(Some(StateBlob::encode(STATE_KIND, STATE_VERSION, &*state)?))
    }

    /// Rebuilds the population from a persisted blob, **validated against the
    /// live sampler** exactly as [`Nsga2`](crate::sampler::Nsga2) validates its
    /// own.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the blob is not an NSGA-III blob of the expected
    /// version, was saved for a different population size, fails validation,
    /// cannot be decoded, or the lock is poisoned.
    fn restore_state(&self, blob: &SamplerState) -> Result<()> {
        if !blob.is(STATE_KIND, STATE_VERSION) {
            return Err(Error::Sampler(format!(
                "nsga3 cannot restore a {}/v{} state blob (expected {STATE_KIND}/v{STATE_VERSION})",
                blob.kind, blob.version
            )));
        }
        let restored: Nsga3State = blob.decode()?;
        restored.validate(self.params.population_size)?;
        let mut state = self.lock_state()?;
        *state = restored;
        Ok(())
    }

    /// A no-op: breeding is keyed on the per-trial seed and survival on the
    /// persisted survival seed, so there is no auxiliary stream to move.
    fn reseed(&self, _seed: u64) {}
}

/// Clamps a distribution index to something a spread factor can be computed
/// from, falling back to `fallback`.
fn sane_eta(eta: f64, fallback: f64) -> f64 {
    if eta.is_finite() && eta >= 0.0 {
        eta
    } else {
        fallback
    }
}

/// The customary per-gene mutation probability `1/d` (`0` for an empty
/// genome).
#[allow(
    clippy::cast_precision_loss,
    reason = "a parameter count is far below 2^53"
)]
fn default_rate(dim: usize) -> f64 {
    if dim == 0 { 0.0 } else { 1.0 / dim as f64 }
}

/// Which variation operators each declared parameter takes (numeric for
/// `Float`/`Int`, categorical for `Cat`/`Bool`), as for NSGA-II.
fn gene_kinds(space: &SpaceSchema) -> Vec<GeneKind> {
    space
        .iter()
        .map(|spec| match spec.distribution() {
            Distribution::Float { .. } | Distribution::Int { .. } => GeneKind::Numeric,
            Distribution::Cat { .. } | Distribution::Bool => GeneKind::Categorical,
        })
        .collect()
}

/// Whether the point a finished trial evaluated is the one its job bred —
/// the forward-mapped exact comparison [`Nsga2`](crate::sampler::Nsga2) and
/// [`Dehb`](crate::sampler::Dehb) carry. A third copy; lifting one shared copy
/// into [`sampler`](crate::sampler) remains the recorded follow-up.
fn evaluated_the_bred_config(space: &SpaceSchema, params: &Assignment, genes: &[f64]) -> bool {
    if space.len() != genes.len() {
        return false;
    }
    space.iter().enumerate().all(|(index, spec)| {
        let (Some(recorded), Some(coordinate)) = (params.get(spec.name()), genes.get(index)) else {
            return false;
        };
        spec.distribution()
            .from_unit(*coordinate)
            .is_ok_and(|bred| bred == *recorded)
    })
}

// =========================================================================
// The evolving state (serialized through the sampler-state seam)
// =========================================================================

/// One evaluated member of the population.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Individual {
    /// The genome: one unit coordinate in `[0, 1]` per declared parameter.
    genes: Vec<f64>,
    /// The objective values, one per study direction. All finite.
    values: Vec<f64>,
    /// The constraint values, if the trial recorded any (`≤ 0` satisfied).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    constraints: Vec<f64>,
}

/// The mutable NSGA-III state persisted through
/// [`Scope::Sampler`](crate::storage::Scope).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Nsga3State {
    /// The generation length the population is shaped for.
    population_size: usize,
    /// The genome length; `0` before the first sample.
    dim: usize,
    /// The objective count; `0` before the first admission.
    n_objectives: usize,
    /// How many generations have closed.
    generation: u64,
    /// The seed survival's niche draws derive from, captured from the first
    /// bred trial; `None` before it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    survival_seed: Option<u64>,
    /// The parent population.
    elite: Vec<Individual>,
    /// Children evaluated since the last generation closed.
    offspring: Vec<Individual>,
    /// The still-in-flight jobs, `trial number → genome`.
    pending: BTreeMap<u64, Vec<f64>>,
}

impl Nsga3State {
    /// Breeds one child. The RNG stream: `d` draws for an initial individual;
    /// for a bred one, two `random_range` per parent, then `d` crossover and
    /// `2d` mutation draws — NSGA-II's documented stream.
    fn breed(
        &self,
        params: &Params,
        space: &SpaceSchema,
        directions: &[Direction],
        rng: &mut ChaCha8Rng,
    ) -> Vec<f64> {
        let dim = space.len();
        if self.elite.is_empty() {
            return random_unit_vector(rng, dim);
        }
        let points: Vec<Point<'_>> = self
            .elite
            .iter()
            .map(|individual| Point::new(&individual.values, &individual.constraints))
            .collect();
        let ranks = non_domination_ranks(&points, directions);
        // Rank-only tournament: with no crowding, an equal-rank pair goes to the
        // second draw (see the module documentation).
        let crowding = vec![0.0; ranks.len()];
        let first = binary_tournament(&ranks, &crowding, rng);
        let second = binary_tournament(&ranks, &crowding, rng);
        let kinds = gene_kinds(space);
        let rate = params.mutation_rate.unwrap_or_else(|| default_rate(dim));
        let parent_a = first
            .and_then(|index| self.elite.get(index))
            .map_or_else(|| vec![0.5; dim], |individual| individual.genes.clone());
        let parent_b = second
            .and_then(|index| self.elite.get(index))
            .map_or_else(|| parent_a.clone(), |individual| individual.genes.clone());
        let mut child = crossover(
            &parent_a,
            &parent_b,
            &kinds,
            params.crossover_eta,
            params.swapping_prob,
            rng,
        );
        mutate(&mut child, &kinds, params.mutation_eta, rate, rng);
        child
    }

    /// Records an in-flight job, refusing work at [`MAX_PENDING_JOBS`].
    ///
    /// # Errors
    ///
    /// [`Error::Backpressure`] when the map is full.
    fn record_job(&mut self, trial_number: u64, genes: Vec<f64>) -> Result<()> {
        if self.pending.len() >= MAX_PENDING_JOBS && !self.pending.contains_key(&trial_number) {
            return Err(Error::Backpressure(format!(
                "nsga3 already holds {MAX_PENDING_JOBS} in-flight jobs; finish or fail some before \
                 asking for more"
            )));
        }
        self.pending.insert(trial_number, genes);
        Ok(())
    }

    /// Consumes a finished trial's pending job, if it has one.
    fn take_job(&mut self, trial_number: u64) -> Option<Vec<f64>> {
        self.pending.remove(&trial_number)
    }

    /// Adds an evaluated child and closes the generation once it is full.
    ///
    /// The reference points are built only when a generation actually closes.
    fn admit(
        &mut self,
        individual: Individual,
        directions: &[Direction],
        references: impl FnOnce() -> Vec<Vec<f64>>,
    ) {
        if self.n_objectives == 0 {
            self.n_objectives = individual.values.len();
        }
        if individual.values.len() != self.n_objectives || individual.genes.len() != self.dim {
            return;
        }
        self.offspring.push(individual);
        if self.offspring.len() >= self.population_size {
            self.survive(directions, &references());
        }
    }

    /// Reference-point survival (Deb & Jain 2014, Algorithm 1): whole fronts
    /// while they fit, then niche-preserving selection from the splitting front.
    ///
    /// The splitting front's survivors are re-sorted by pool index, so the
    /// stored order (parents before children within a front) never depends on
    /// the order the niche draws picked them in.
    fn survive(&mut self, directions: &[Direction], references: &[Vec<f64>]) {
        let mut pool = core::mem::take(&mut self.elite);
        pool.append(&mut self.offspring);
        let points: Vec<Point<'_>> = pool
            .iter()
            .map(|individual| Point::new(&individual.values, &individual.constraints))
            .collect();
        let fronts = fast_non_dominated_sort(&points, directions);
        let seed = seed_for_name(
            self.survival_seed.unwrap_or(0),
            &format!("generation/{}", self.generation),
        );

        let mut chosen: Vec<usize> = Vec::with_capacity(self.population_size);
        for front in &fronts {
            if chosen.len() >= self.population_size {
                break;
            }
            let room = self.population_size - chosen.len();
            if front.len() <= room {
                chosen.extend(front.iter().copied());
                continue;
            }
            let mut truncated = niche_truncate(
                &pool,
                &chosen,
                front,
                room,
                directions,
                references,
                &mut rng_from_seed(seed),
            );
            truncated.sort_unstable();
            chosen.append(&mut truncated);
            break;
        }

        self.elite = chosen
            .into_iter()
            .filter_map(|index| pool.get(index).cloned())
            .collect();
        self.offspring.clear();
        self.generation += 1;
    }

    /// Checks a restored blob against the live sampler and against itself.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] naming the first inconsistency.
    fn validate(&self, live_population_size: usize) -> Result<()> {
        if self.population_size != live_population_size {
            return Err(Error::Sampler(format!(
                "nsga3 state was saved for a population of {} but this sampler runs {}: reopen \
                 the study with the population size it was created with, or start a new study",
                self.population_size, live_population_size
            )));
        }
        if self.elite.len() > self.population_size || self.offspring.len() > self.population_size {
            return Err(Error::Sampler(format!(
                "nsga3 state holds {} elite and {} offspring for a population of {}",
                self.elite.len(),
                self.offspring.len(),
                self.population_size
            )));
        }
        if self.pending.len() > MAX_PENDING_JOBS {
            return Err(Error::Sampler(format!(
                "nsga3 state holds {} in-flight jobs, above the {MAX_PENDING_JOBS} cap",
                self.pending.len()
            )));
        }
        for individual in self.elite.iter().chain(&self.offspring) {
            check_genes(&individual.genes, self.dim)?;
            if individual.values.len() != self.n_objectives {
                return Err(Error::Sampler(format!(
                    "nsga3 state holds an individual with {} objective values, not {}",
                    individual.values.len(),
                    self.n_objectives
                )));
            }
            if individual
                .values
                .iter()
                .chain(&individual.constraints)
                .any(|value| !value.is_finite())
            {
                return Err(Error::Sampler(
                    "nsga3 state holds a non-finite objective or constraint value".into(),
                ));
            }
        }
        for genes in self.pending.values() {
            check_genes(genes, self.dim)?;
        }
        if self.dim == 0 && !(self.elite.is_empty() && self.offspring.is_empty()) {
            return Err(Error::Sampler(
                "nsga3 state has individuals but no genome dimension".into(),
            ));
        }
        Ok(())
    }
}

/// Picks `room` pool indices from the splitting `front` by normalization,
/// association and niche-preserving selection, given the already-`chosen`
/// pool indices.
///
/// The objective matrix is the chosen members followed by the front, each
/// vector in minimization form (a maximized objective negated). Without usable
/// reference points (zero objectives, or a set whose width does not match —
/// which `sample_relative` refuses up front) it degrades to the front's first
/// `room` members, a deterministic rule rather than a panic.
fn niche_truncate(
    pool: &[Individual],
    chosen: &[usize],
    front: &[usize],
    room: usize,
    directions: &[Direction],
    references: &[Vec<f64>],
    rng: &mut ChaCha8Rng,
) -> Vec<usize> {
    let usable = !directions.is_empty()
        && !references.is_empty()
        && references.iter().all(|row| row.len() == directions.len());
    if !usable {
        return front.iter().copied().take(room).collect();
    }
    let members: Vec<usize> = chosen.iter().chain(front).copied().collect();
    let mut objectives: Vec<Vec<f64>> = members
        .iter()
        .map(|index| {
            pool.get(*index).map_or_else(
                || vec![0.0; directions.len()],
                |individual| {
                    individual
                        .values
                        .iter()
                        .zip(directions)
                        .map(|(value, direction)| match direction {
                            Direction::Minimize => *value,
                            Direction::Maximize => -*value,
                        })
                        .collect()
                },
            )
        })
        .collect();
    niching::normalize(&mut objectives);
    let association = niching::associate(&objectives, references);
    niching::niche_select(&association, chosen.len(), room, rng)
        .into_iter()
        .filter_map(|row| members.get(row).copied())
        .collect()
}

/// Checks one genome: the right length, every coordinate finite in `[0, 1]`.
fn check_genes(genes: &[f64], dim: usize) -> Result<()> {
    if genes.len() != dim {
        return Err(Error::Sampler(format!(
            "nsga3 state holds a genome of {} coordinates, not {dim}",
            genes.len()
        )));
    }
    if genes
        .iter()
        .any(|gene| !gene.is_finite() || *gene < 0.0 || *gene > 1.0)
    {
        return Err(Error::Sampler(
            "nsga3 state holds a genome coordinate outside [0, 1]".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
