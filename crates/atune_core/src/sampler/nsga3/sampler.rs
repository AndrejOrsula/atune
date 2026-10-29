use crate::error::{Error, Result};
use crate::sampler::genetic::{self, FitnessCache, Individual, Operators};
use crate::sampler::nsga2::{
    DEFAULT_CROSSOVER_ETA, DEFAULT_MUTATION_ETA, DEFAULT_POPULATION_SIZE, DEFAULT_SWAPPING_PROB,
    MAX_POPULATION_SIZE, MIN_POPULATION_SIZE,
};
use crate::sampler::{Random, Sampler, SamplerState};
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::storage::StateBlob;
use crate::study::StudyView;
use crate::trial::{FrozenTrial, TrialMeta};
use std::sync::{Mutex, MutexGuard};

use super::niching;
use super::state::Nsga3State;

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
pub(super) const MAX_PENDING_JOBS: usize = 4096;

/// The state blob producer tag, also the breeding RNG's stream name.
pub(super) const STATE_KIND: &str = "nsga3";

/// The state blob schema version.
pub(super) const STATE_VERSION: u32 = 1;

/// The reference-point-based many-objective genetic algorithm (NSGA-III) as a
/// [`Sampler`].
///
/// The builder mirrors [`Nsga2`](crate::sampler::Nsga2)'s — population size and
/// the variation knobs — plus the reference-point settings. Hand it to a study
/// through [`StudyBuilder::sampler`](crate::study::StudyBuilder::sampler). See
/// the [module documentation](crate::sampler::nsga3) for the algorithm.
///
/// ```
/// use atune_core::sampler::Nsga3;
///
/// let nsga3 = Nsga3::try_new_with_population_size(92)?.with_dividing_parameter(12)?;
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
    /// The elite's tournament ranking, shared by the children of a generation.
    fitness: FitnessCache,
}

/// The NSGA-III knobs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Params {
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
    const fn new() -> Self {
        Self {
            population_size: DEFAULT_POPULATION_SIZE,
            crossover_eta: DEFAULT_CROSSOVER_ETA,
            mutation_eta: DEFAULT_MUTATION_ETA,
            swapping_prob: DEFAULT_SWAPPING_PROB,
            mutation_rate: None,
            dividing_parameter: DEFAULT_DIVIDING_PARAMETER,
        }
    }

    /// The variation knobs the shared breeding step reads.
    pub(super) const fn operators(&self) -> Operators {
        Operators {
            crossover_eta: self.crossover_eta,
            mutation_eta: self.mutation_eta,
            swapping_prob: self.swapping_prob,
            mutation_rate: self.mutation_rate,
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
        Self::new_with_params(Params::new())
    }

    /// A sampler with an explicit population size.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] outside [`MIN_POPULATION_SIZE`] ..=
    /// [`MAX_POPULATION_SIZE`], the bounds [`Nsga2`](crate::sampler::Nsga2)
    /// uses for the same reasons.
    pub fn try_new_with_population_size(population_size: usize) -> Result<Self> {
        if !(MIN_POPULATION_SIZE..=MAX_POPULATION_SIZE).contains(&population_size) {
            return Err(Error::InvalidSpace(format!(
                "nsga3 population size must be in [{MIN_POPULATION_SIZE}, \
                 {MAX_POPULATION_SIZE}], got {population_size}"
            )));
        }
        Ok(Self::new_with_params(Params {
            population_size,
            ..Params::new()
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
    /// Nsga3::new()
    ///     .with_reference_points(vec![vec![0.0, 0.0]])
    ///     .expect_err("a zero vector cannot be a reference direction");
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
        self.params.crossover_eta = genetic::sane_eta(eta, DEFAULT_CROSSOVER_ETA);
        self
    }

    /// Sets the polynomial-mutation distribution index `η_m` (default
    /// [`DEFAULT_MUTATION_ETA`]); a non-finite or negative value restores the
    /// default.
    #[must_use]
    pub fn with_mutation_eta(mut self, eta: f64) -> Self {
        self.params.mutation_eta = genetic::sane_eta(eta, DEFAULT_MUTATION_ETA);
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
        self.params.mutation_rate = rate.is_finite().then(|| rate.clamp(0.0, 1.0));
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
    fn new_with_params(params: Params) -> Self {
        Self {
            params,
            reference_points: None,
            state: Mutex::new(Nsga3State {
                population_size: params.population_size,
                ..Nsga3State::default()
            }),
            fitness: FitnessCache::default(),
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
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::new))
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
            genetic::release_failed_jobs(&mut state.pending, study);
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
                state.survival_seed = Some(crate::seed::seed_for_name(
                    trial.sampler_seed,
                    "nsga3/survival",
                ));
            }
            let mut rng = crate::seed::rng_from_seed(crate::seed::seed_for_name(
                trial.sampler_seed,
                STATE_KIND,
            ));
            let genes = state.breed(
                &self.params,
                space,
                study.directions(),
                &self.fitness,
                &mut rng,
            );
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
        if !genetic::evaluated_the_bred_config(space, &trial.params, &genes) {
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
    /// [`Error::Incompatible`] if the blob is not an NSGA-III blob of the
    /// expected version. [`Error::Storage`] if the payload cannot be decoded.
    /// [`Error::Sampler`] if the blob was saved for a different population
    /// size, fails validation, or the lock is poisoned.
    fn restore_state(&self, blob: &SamplerState) -> Result<()> {
        blob.ensure_schema(STATE_KIND, STATE_VERSION, "sampler state")?;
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

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
