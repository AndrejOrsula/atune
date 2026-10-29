use super::state::{Nsga2State, STATE_KIND, STATE_VERSION};
use crate::error::{Error, Result};
use crate::sampler::genetic::{self, FitnessCache, Individual, Operators};
use crate::sampler::{Random, Sampler, SamplerState};
use crate::seed;
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::storage::StateBlob;
use crate::study::StudyView;
use crate::trial::{FrozenTrial, TrialMeta};
use std::sync::{Mutex, MutexGuard};

/// The default population size — the number of trials in one generation.
///
/// `50` is the customary NSGA-II default (and Optuna's). Smaller populations
/// converge faster but cover the front more thinly; the front's resolution can
/// never exceed the population.
pub const DEFAULT_POPULATION_SIZE: usize = 50;

/// The default SBX distribution index `η_c` (see [`super::variation::sbx_child`]).
///
/// `20` is the value the NSGA-II literature uses almost universally: children
/// stay close to their parents, so the search exploits a good region rather than
/// scattering out of it.
pub const DEFAULT_CROSSOVER_ETA: f64 = 20.0;

/// The default polynomial-mutation distribution index `η_m` (see
/// [`super::variation::polynomial_delta`]).
pub const DEFAULT_MUTATION_ETA: f64 = 20.0;

/// The default probability that a **categorical** gene is taken from the second
/// parent in uniform crossover.
///
/// `0.5` is unbiased: neither parent is privileged.
pub const DEFAULT_SWAPPING_PROB: f64 = 0.5;

/// The smallest legal population: a tournament needs somebody to compare.
pub const MIN_POPULATION_SIZE: usize = 2;

/// The largest legal population.
///
/// The whole population rides a JSON [`StateBlob`](crate::storage::StateBlob) that the study loop
/// re-serializes after **every** trial, so its size is a per-trial cost, not a
/// one-off. `1024` is far above any practical NSGA-II population (the literature
/// runs 50–200) while bounding the blob at `1024 × d` coordinates plus their
/// objective vectors — the "no allocation sized by an unbounded count" rule,
/// applied to state as well as to memory.
pub const MAX_POPULATION_SIZE: usize = 1024;

/// The elitist non-dominated sorting genetic algorithm (NSGA-II) as a
/// [`Sampler`].
///
/// Hand it to a study through
/// [`StudyBuilder::sampler`](crate::study::StudyBuilder::sampler). It works for
/// any number of objectives — with one direction it degenerates to an ordinary
/// elitist GA, which is a legitimate (if unusual) single-objective sampler — and
/// over any mix of parameter kinds. See the
/// [module documentation](crate::sampler::nsga2) for the algorithm.
///
/// ```
/// use atune_core::sampler::Nsga2;
///
/// let nsga2 = Nsga2::try_new_with_population_size(24)?;
/// assert_eq!(nsga2.population_size(), 24);
/// assert_eq!(nsga2.generation(), 0);
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug)]
pub struct Nsga2 {
    /// The operator knobs, immutable after construction.
    pub(super) params: Params,
    /// The evolving population, behind interior mutability so `&self` suffices.
    pub(super) state: Mutex<Nsga2State>,
    /// The elite's tournament ranking, shared by the children of a generation.
    pub(super) fitness: FitnessCache,
}

/// The NSGA-II operator knobs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Params {
    /// How many children make one generation.
    pub(super) population_size: usize,
    /// The SBX distribution index `η_c`.
    pub(super) crossover_eta: f64,
    /// The polynomial-mutation distribution index `η_m`.
    pub(super) mutation_eta: f64,
    /// The uniform-crossover swap probability for categorical genes.
    pub(super) swapping_prob: f64,
    /// The per-gene mutation probability, or `None` for the customary `1/d`.
    pub(super) mutation_rate: Option<f64>,
}

impl Params {
    /// The customary NSGA-II constants.
    pub(super) const fn new() -> Self {
        Self {
            population_size: DEFAULT_POPULATION_SIZE,
            crossover_eta: DEFAULT_CROSSOVER_ETA,
            mutation_eta: DEFAULT_MUTATION_ETA,
            swapping_prob: DEFAULT_SWAPPING_PROB,
            mutation_rate: None,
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

impl Default for Nsga2 {
    /// A sampler with [`DEFAULT_POPULATION_SIZE`] and the customary operator
    /// constants.
    fn default() -> Self {
        Self::new()
    }
}

impl Nsga2 {
    /// A sampler with [`DEFAULT_POPULATION_SIZE`] and the customary
    /// `η_c = η_m = 20`.
    #[must_use]
    pub fn new() -> Self {
        Self::new_with_params(Params::new())
    }

    /// A sampler with an explicit population size.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] outside [`MIN_POPULATION_SIZE`] ..=
    /// [`MAX_POPULATION_SIZE`]. A population of one has nothing to hold a
    /// tournament between and no front to spread along; the upper bound keeps
    /// the persisted state blob bounded.
    pub fn try_new_with_population_size(population_size: usize) -> Result<Self> {
        if !(MIN_POPULATION_SIZE..=MAX_POPULATION_SIZE).contains(&population_size) {
            return Err(Error::InvalidSpace(format!(
                "nsga2 population size must be in [{MIN_POPULATION_SIZE}, \
                 {MAX_POPULATION_SIZE}], got {population_size}"
            )));
        }
        Ok(Self::new_with_params(Params {
            population_size,
            ..Params::new()
        }))
    }

    /// Sets the SBX distribution index `η_c` (default
    /// [`DEFAULT_CROSSOVER_ETA`]).
    ///
    /// A non-finite or negative value is refused back to the default rather than
    /// producing a meaningless spread factor.
    #[must_use]
    pub fn with_crossover_eta(mut self, eta: f64) -> Self {
        self.params.crossover_eta = genetic::sane_eta(eta, DEFAULT_CROSSOVER_ETA);
        self
    }

    /// Sets the polynomial-mutation distribution index `η_m` (default
    /// [`DEFAULT_MUTATION_ETA`]).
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

    /// How many generations have closed (a generation closes when
    /// [`population_size`](Nsga2::population_size) children have been evaluated
    /// and survival has run).
    ///
    /// `0` while the initial population is still being evaluated. Returns `0` if
    /// the state lock is poisoned — this is an inspection accessor, not a
    /// decision path.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.state.lock().map_or(0, |state| state.generation)
    }

    /// The current elite population's objective vectors, in **pool order**.
    ///
    /// The population NSGA-II is breeding from right now, ordered the way the
    /// survival step left it: front by front, and *within*
    /// each front by ascending pool index — which means surviving parents before
    /// surviving children, since the pool is the previous elite followed by the
    /// offspring. Crowding distance decides **which** members of the splitting
    /// front survive, not the order they come back in: the truncated front is
    /// re-sorted by index afterwards, so this order is stable and does not leak
    /// the crowding ranking. Empty while the initial population is still being
    /// evaluated. Useful for a report or a test; not a decision path.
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
            state: Mutex::new(Nsga2State {
                population_size: params.population_size,
                ..Nsga2State::default()
            }),
            fitness: FitnessCache::default(),
        }
    }

    /// Locks the interior state, mapping a poisoned lock to a sampler error
    /// rather than panicking (the no-panic rule).
    fn lock_state(&self) -> Result<MutexGuard<'_, Nsga2State>> {
        self.state
            .lock()
            .map_err(|_| Error::Sampler("nsga2 state lock was poisoned".into()))
    }
}

impl Sampler for Nsga2 {
    /// The study's declared space, verbatim.
    ///
    /// NSGA-II evolves a fixed-dimension genome, so it wants a declared
    /// [`SpaceSchema`]. A define-by-run study (no declared space) yields an empty
    /// relative space, which routes every parameter through
    /// [`sample_independent`](Sampler::sample_independent)'s uniform fallback —
    /// a genetic algorithm is a static-space method.
    ///
    /// # Errors
    ///
    /// Never.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::new))
    }

    /// Breeds this trial's configuration: one NSGA-II child.
    ///
    /// While the initial population is being evaluated (before the first
    /// generation closes) the child is a fresh uniform point; afterwards it is
    /// two tournament-selected parents crossed and mutated.
    ///
    /// Every returned value lies in its declared support — it is produced through
    /// [`Distribution::from_unit`](crate::space::Distribution::from_unit) of a
    /// unit coordinate in `[0, 1]`, so `contains` holds for every kind (log,
    /// stepped, categorical, boolean).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if a declared distribution is malformed;
    /// [`Error::Sampler`] if the state lock is poisoned.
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
        let dim = space.len();

        let genes = {
            let mut state = self.lock_state()?;
            genetic::release_failed_jobs(&mut state.pending, study);
            if state.dim == 0 {
                state.dim = dim;
            }
            // A space whose dimension differs from what the population was built
            // for (a define-by-run study that drifted its parameter count) cannot
            // ride the fixed-dimension genome: fall back to the uniform draw for
            // each parameter, which is exactly `Random`'s.
            if state.dim != dim {
                drop(state);
                for spec in space {
                    let value =
                        Random::new().draw(trial.sampler_seed, spec.name(), spec.distribution())?;
                    assignment.insert(spec.name(), value);
                }
                return Ok(assignment);
            }
            let mut rng = seed::rng_from_seed(seed::seed_for_name(trial.sampler_seed, STATE_KIND));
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

    /// The uniform draw for a parameter the relative space did not cover — the
    /// same fallback [`Tpe`](crate::sampler::Tpe) and [`Dehb`](crate::sampler::Dehb)
    /// use, keyed on `(sampler seed, name)`.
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
    /// generation has been evaluated, runs elitist survival.
    ///
    /// The trial's pending job is taken **unconditionally and first** — a job is
    /// pending exactly while its trial is in flight — so every path out of this
    /// method releases it and the persisted state cannot grow without bound on
    /// the paths that admit nothing.
    ///
    /// A child is admitted only if all of the following hold; otherwise it is
    /// dropped, which is never an error:
    ///
    /// - the trial has an objective value with one entry per study direction,
    ///   and every entry is **finite** (a non-finite objective could not win a
    ///   Pareto comparison anyway, and JSON would round-trip it back as `null`);
    /// - its recorded constraint values, if any, are all finite;
    /// - the evaluated point **is** the bred point. The study loop samples every
    ///   trial, including one created from a
    ///   [`TrialTemplate`](crate::trial::TrialTemplate) (enqueued, retried or
    ///   forked by PBT) whose fixed values then override the bred draw.
    ///   Admission re-derives the evaluated
    ///   configuration from the trial's recorded parameters and compares it to
    ///   the job's genome, so a template's objectives can never be recorded as
    ///   the fitness of a genome nobody ran.
    ///
    /// # Errors
    ///
    /// Never — a failure here must not fail the trial, so a poisoned lock is
    /// swallowed (the update is simply skipped).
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
        // The job was bred against the declared space; a study without one never
        // records a job in the first place (`sample_relative` returns early).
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
        );
        Ok(())
    }

    /// The whole population as a versioned blob — the elite, the part-filled
    /// offspring buffer, the generation counter and the in-flight jobs.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned or the state cannot be
    /// serialized.
    fn state(&self) -> Result<Option<SamplerState>> {
        let state = self.lock_state()?;
        Ok(Some(StateBlob::encode(STATE_KIND, STATE_VERSION, &*state)?))
    }

    /// Rebuilds the population from a persisted blob so a reopened study
    /// continues identically.
    ///
    /// The blob is **validated against the live sampler** before it is adopted:
    /// the population size must match (a population sized for a different
    /// generation length is a different search), and every shape must be
    /// internally consistent — one genome length, one objective count, genes
    /// that are finite coordinates in `[0, 1]`, finite objectives and
    /// constraints. Adopting an inconsistent population would leave later
    /// generations ranking vectors of mismatched arity, so it is refused rather
    /// than silently reinitialised: discarding the saved population would throw
    /// away the study's whole search state without telling anyone.
    ///
    /// # Errors
    ///
    /// [`Error::Incompatible`] if the blob is not an NSGA-II blob of the
    /// expected version. [`Error::Storage`] if the payload cannot be decoded.
    /// [`Error::Sampler`] if the blob was saved for a different population
    /// size, fails validation, or the lock is poisoned.
    fn restore_state(&self, blob: &SamplerState) -> Result<()> {
        blob.ensure_schema(STATE_KIND, STATE_VERSION, "sampler state")?;
        let restored: Nsga2State = blob.decode()?;
        restored.validate(self.params.population_size)?;
        let mut state = self.lock_state()?;
        *state = restored;
        Ok(())
    }

    /// A no-op: NSGA-II's randomness is keyed on
    /// [`TrialMeta::sampler_seed`](crate::trial::TrialMeta::sampler_seed) and the
    /// study seed, so there is no auxiliary stream for a reseed to move — the
    /// same argument [`Tpe`](crate::sampler::Tpe) and [`Dehb`](crate::sampler::Dehb)
    /// document.
    fn reseed(&self, _seed: u64) {}
}
