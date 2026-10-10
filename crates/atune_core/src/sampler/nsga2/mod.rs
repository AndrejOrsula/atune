//! NSGA-II — the elitist non-dominated sorting genetic algorithm, and atune's
//! multi-objective sampler.
//!
//! Multi-objective is the one part of this design that was prepared from the
//! start and never filled: a trial's
//! [`values`](crate::trial::FrozenTrial::values) is a `Vec<f64>`,
//! [`Scheduler::on_report`](crate::scheduler::Scheduler::on_report) takes a
//! values **slice** so pruning is multi-objective-aware from day one, and
//! [`StudyView::best`](crate::study::StudyView::best) deliberately answers
//! `None` for a multi-objective study because a Pareto front has no total
//! order. [`Nsga2`] and the [`pareto`](crate::pareto) module are what fill it.
//!
//! # The algorithm, precisely
//!
//! NSGA-II (Deb, Pratap, Agarwal & Meyarivan 2002) is a **generational**
//! genetic algorithm whose whole contribution is *how it ranks a population*:
//!
//! 1. **Non-dominated sorting** ([`fast_non_dominated_sort`]) partitions the
//!    population into fronts — front `0` is the Pareto set, front `1` what is
//!    left once it is removed, and so on. Rank is the primary fitness.
//! 2. **Crowding distance** ([`crowding_distance`]) measures how isolated a
//!    solution is inside its own front, and is the secondary fitness. It is what
//!    keeps the population spread along the front instead of clustering on one
//!    convenient corner of it.
//! 3. **Binary tournament** ([`binary_tournament`]) on `(rank, crowding)` picks
//!    two parents.
//! 4. **Variation** in the transform layer's unit hypercube produces one child:
//!    [SBX](variation::sbx_child) crossover (`η_c` =
//!    [`DEFAULT_CROSSOVER_ETA`]) and [polynomial
//!    mutation](variation::polynomial_delta) (`η_m` =
//!    [`DEFAULT_MUTATION_ETA`], per-parameter rate `1/d`) for numeric genes;
//!    **uniform** crossover and re-choice for categorical ones, because a
//!    categorical is not an interval (see [`variation`]).
//! 5. **Elitist survival**: once a whole generation of children has been
//!    evaluated, parents *and* children are pooled, non-dominated-sorted, and
//!    the next generation is filled front by front — the splitting front
//!    truncated by decreasing crowding distance. Elitism is why a solution found
//!    in generation 3 cannot be lost in generation 4.
//!
//! One atune trial is one child. The first
//! [`population_size`](Nsga2::population_size) trials are a uniform random
//! initial population; from then on every trial is bred.
//!
//! # Constraints: feasibility first
//!
//! An objective may record constraint values with
//! [`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints)
//! (**`≤ 0` satisfied, `> 0` violated**). Ranking then uses
//! [`constrained_dominates`](crate::pareto::constrained_dominates): a feasible
//! solution beats an infeasible one whatever their objectives say, and two
//! infeasible ones are ranked by total violation — so an infeasible population
//! is driven toward feasibility first and toward the front afterwards. A study
//! that records no constraints is ranked by plain Pareto dominance and pays
//! nothing for the feature.
//!
//! The values reach this sampler through
//! [`FrozenTrial::constraints`](crate::trial::FrozenTrial::constraints), which
//! the study loop fills at trial end from the trial's typed constraint blob —
//! the same channel the per-seed replicate fan uses (typed state,
//! never an attribute junk drawer). See [`crate::pareto::constraint`] for the
//! full recording mechanism.
//!
//! # State: NSGA-II is stateful
//!
//! A population *is* state: it cannot be recomputed from the study history,
//! because which of two mutually non-dominated solutions survived a truncation
//! depends on crowding distances computed against a population that no longer
//! exists. So [`Nsga2`] carries its elite, its part-filled offspring buffer and
//! its in-flight jobs through the sampler-state seam
//! ([`state`](Sampler::state)/[`restore_state`](Sampler::restore_state)), and a
//! study torn down and reopened continues with the exact population it left.
//!
//! [`restore_state`](Sampler::restore_state) **validates the blob against the
//! live sampler** — the population size, the configuration dimension, the
//! objective count, every vector length, and that every gene is a finite
//! coordinate in `[0, 1]` — and reports a typed
//! [`Error::Sampler`] rather than adopting a population shaped for a different
//! search (the trap DEHB and CMA-ES each paid for). Nothing non-finite ever
//! reaches the blob: a child whose objectives or constraints are not all finite
//! is **not admitted** to the population, because `serde_json` writes a
//! non-finite `f64` as `null` and it would come back meaning something else
//! entirely.
//!
//! # Determinism
//!
//! Every draw — the initial population, both tournament picks, the SBX spread
//! factors, the mutation coins and magnitudes — comes from a
//! [`ChaCha8Rng`] seeded from the study seed through
//! the per-trial [`sampler_seed`](crate::trial::TrialMeta::sampler_seed), never
//! from ambient entropy. Under a **single worker with a fixed seed** NSGA-II is
//! fully reproducible, and a reopen restores the population exactly (an
//! acceptance test pins it).
//!
//! It does **not** get the trial-number-indexed promise of the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/):
//! NSGA-II is population-based and therefore
//! history-dependent — which children have been evaluated when a generation
//! closes decides what survives, and under
//! [`parallelism`](crate::study::StudyBuilder::parallelism) that is thread
//! scheduling. A parallel NSGA-II study is **replayable, not pre-determined**,
//! exactly like [`Tpe`](crate::sampler::Tpe) and [`Dehb`](crate::sampler::Dehb).
//! As with DEHB, a resume is exact when the previous handle stopped on a **trial
//! boundary** (the loop persists seam state at trial end, not at ask); a handle
//! torn down between an ask and its tell simply re-issues that job.
// Design provenance:
// typed state, not an attribute junk drawer — `docs/concepts/storage.md`.

pub mod variation;

use crate::error::{Error, Result};
use crate::pareto::{Point, crowding_distance, fast_non_dominated_sort};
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
use variation::{GeneKind, binary_tournament, crossover, mutate, random_unit_vector};

/// The default population size — the number of trials in one generation.
///
/// `50` is the customary NSGA-II default (and Optuna's). Smaller populations
/// converge faster but cover the front more thinly; the front's resolution can
/// never exceed the population.
pub const DEFAULT_POPULATION_SIZE: usize = 50;

/// The default SBX distribution index `η_c` (see [`variation::sbx_child`]).
///
/// `20` is the value the NSGA-II literature uses almost universally: children
/// stay close to their parents, so the search exploits a good region rather than
/// scattering out of it.
pub const DEFAULT_CROSSOVER_ETA: f64 = 20.0;

/// The default polynomial-mutation distribution index `η_m` (see
/// [`variation::polynomial_delta`]).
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
/// The whole population rides a JSON [`StateBlob`] that the study loop
/// re-serializes after **every** trial, so its size is a per-trial cost, not a
/// one-off. `1024` is far above any practical NSGA-II population (the literature
/// runs 50–200) while bounding the blob at `1024 × d` coordinates plus their
/// objective vectors — the "no allocation sized by an unbounded count" rule,
/// applied to state as well as to memory.
pub const MAX_POPULATION_SIZE: usize = 1024;

/// The cap on in-flight jobs the sampler remembers.
///
/// A job is recorded at ask and consumed at trial end, so the live count is the
/// study's parallelism. The cap exists only so that a pathological caller — one
/// that asks for trials it never tells back — cannot grow the state blob without
/// bound; at `4096` it is orders of magnitude above any real worker count, and
/// the entry it evicts is always the oldest trial number, which is certainly no
/// longer in flight.
const MAX_PENDING_JOBS: usize = 4096;

/// The state blob producer tag.
const STATE_KIND: &str = "nsga2";

/// The state blob schema version.
const STATE_VERSION: u32 = 1;

/// The elitist non-dominated sorting genetic algorithm (NSGA-II) as a
/// [`Sampler`].
///
/// Hand it to a study through
/// [`StudyBuilder::sampler`](crate::study::StudyBuilder::sampler). It works for
/// any number of objectives — with one direction it degenerates to an ordinary
/// elitist GA, which is a legitimate (if unusual) single-objective sampler — and
/// over any mix of parameter kinds. See the [module documentation](self) for the
/// algorithm.
///
/// ```
/// use atune_core::sampler::Nsga2;
///
/// let nsga2 = Nsga2::with_population_size(24)?;
/// assert_eq!(nsga2.population_size(), 24);
/// assert_eq!(nsga2.generation(), 0);
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug)]
pub struct Nsga2 {
    /// The operator knobs, immutable after construction.
    params: Params,
    /// The evolving population, behind interior mutability so `&self` suffices.
    state: Mutex<Nsga2State>,
}

/// The NSGA-II operator knobs.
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
}

impl Params {
    /// The customary NSGA-II constants.
    const fn defaults() -> Self {
        Self {
            population_size: DEFAULT_POPULATION_SIZE,
            crossover_eta: DEFAULT_CROSSOVER_ETA,
            mutation_eta: DEFAULT_MUTATION_ETA,
            swapping_prob: DEFAULT_SWAPPING_PROB,
            mutation_rate: None,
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
        Self::build(Params::defaults())
    }

    /// A sampler with an explicit population size.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] outside [`MIN_POPULATION_SIZE`] ..=
    /// [`MAX_POPULATION_SIZE`]. A population of one has nothing to hold a
    /// tournament between and no front to spread along; the upper bound keeps
    /// the persisted state blob bounded.
    pub fn with_population_size(population_size: usize) -> Result<Self> {
        if !(MIN_POPULATION_SIZE..=MAX_POPULATION_SIZE).contains(&population_size) {
            return Err(Error::InvalidSpace(format!(
                "nsga2 population size must be in [{MIN_POPULATION_SIZE}, \
                 {MAX_POPULATION_SIZE}], got {population_size}"
            )));
        }
        Ok(Self::build(Params {
            population_size,
            ..Params::defaults()
        }))
    }

    /// Sets the SBX distribution index `η_c` (default
    /// [`DEFAULT_CROSSOVER_ETA`]).
    ///
    /// A non-finite or negative value is refused back to the default rather than
    /// producing a meaningless spread factor.
    #[must_use]
    pub fn with_crossover_eta(mut self, eta: f64) -> Self {
        self.params.crossover_eta = sane_eta(eta, DEFAULT_CROSSOVER_ETA);
        self
    }

    /// Sets the polynomial-mutation distribution index `η_m` (default
    /// [`DEFAULT_MUTATION_ETA`]).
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
    fn build(params: Params) -> Self {
        Self {
            params,
            state: Mutex::new(Nsga2State {
                population_size: params.population_size,
                ..Nsga2State::default()
            }),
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
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::empty))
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
    /// [`Error::Sampler`] if the blob is not an NSGA-II blob of the expected
    /// version, was saved for a different population size, fails validation,
    /// cannot be decoded, or the lock is poisoned.
    fn restore_state(&self, blob: &SamplerState) -> Result<()> {
        if !blob.is(STATE_KIND, STATE_VERSION) {
            return Err(Error::Sampler(format!(
                "nsga2 cannot restore a {}/v{} state blob (expected {STATE_KIND}/v{STATE_VERSION})",
                blob.kind, blob.version
            )));
        }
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

/// Clamps a distribution index to something a spread factor can be computed
/// from, falling back to `fallback`.
fn sane_eta(eta: f64, fallback: f64) -> f64 {
    if eta.is_finite() && eta >= 0.0 {
        eta
    } else {
        fallback
    }
}

/// The customary per-gene mutation probability `1/d` — one gene changed per
/// child in expectation.
///
/// `0` for an empty genome (there is nothing to mutate). A real search space is
/// far below `2^53` parameters, so the cast is exact.
#[allow(
    clippy::cast_precision_loss,
    reason = "a parameter count is far below 2^53"
)]
fn default_rate(dim: usize) -> f64 {
    if dim == 0 { 0.0 } else { 1.0 / dim as f64 }
}

/// Which variation operators each declared parameter takes.
///
/// [`Float`](Distribution::Float) and [`Int`](Distribution::Int) are numeric —
/// their unit coordinate is a position on a monotone axis, whatever the log or
/// step settings do to the mapping. [`Cat`](Distribution::Cat) and
/// [`Bool`](Distribution::Bool) are labels (see [`variation`]).
fn gene_kinds(space: &SpaceSchema) -> Vec<GeneKind> {
    space
        .iter()
        .map(|spec| match spec.distribution() {
            Distribution::Float { .. } | Distribution::Int { .. } => GeneKind::Numeric,
            Distribution::Cat { .. } | Distribution::Bool => GeneKind::Categorical,
        })
        .collect()
}

/// Whether the point a finished trial actually evaluated is the one its job bred.
///
/// The genome is one unit coordinate per schema entry, in schema order, and
/// [`sample_relative`](Sampler::sample_relative) turned each into the value the
/// study loop wrote to storage. Mapping the genome *forward* again and comparing
/// the resulting [`ParamValue`]s is therefore an **exact** equality test (it
/// re-runs the same pure function on the same input), where comparing unit
/// coordinates would need a tolerance — `to_unit ∘ from_unit` is not the identity
/// for a stepped, integral or categorical support.
///
/// `false` — drop the job, admit nothing — when the shape disagrees, a declared
/// parameter is missing from the record, its distribution cannot map the
/// coordinate, or any value differs. All four mean the trial evaluated something
/// other than the bred configuration. This is the guard
/// [`Dehb`](crate::sampler::Dehb) also carries; it is duplicated here rather
/// than shared — a follow-up should lift one copy into
/// [`sampler`](crate::sampler).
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

/// One member of the population: its genome and what it scored.
///
/// Only **evaluated** individuals are ever stored, so there is no `Option`
/// fitness to mean "not yet run" — and therefore no way for a non-finite value
/// to round-trip through JSON as `null` and silently change meaning.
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

/// The mutable NSGA-II state persisted through
/// [`Scope::Sampler`](crate::storage::Scope).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Nsga2State {
    /// The generation length the population is shaped for.
    ///
    /// Persisted so a restore can **refuse** a blob from a differently-sized
    /// search instead of adopting a population that the live sampler would then
    /// truncate or over-fill.
    population_size: usize,
    /// The genome length the population was built for; `0` before the first
    /// sample.
    dim: usize,
    /// The objective count the population was scored under; `0` before the first
    /// admission.
    n_objectives: usize,
    /// How many generations have closed.
    generation: u64,
    /// The parent population: front by front, and within each front by ascending
    /// **pool** index (surviving parents before surviving children).
    ///
    /// Crowding distance selects the splitting front's survivors and is then
    /// discarded as an ordering — [`survive`](Nsga2State::survive) re-sorts the
    /// truncated front by index, so the stored order never depends on distances
    /// that were computed against a population which no longer exists.
    elite: Vec<Individual>,
    /// Children evaluated since the last generation closed.
    offspring: Vec<Individual>,
    /// The still-in-flight jobs, `trial number → genome`, so
    /// [`after_trial`](Sampler::after_trial) can check what was evaluated
    /// against what was bred.
    pending: BTreeMap<u64, Vec<f64>>,
}

impl Nsga2State {
    /// Breeds one child: a fresh uniform point while the initial population is
    /// still being evaluated, a tournament-selected crossover-and-mutation
    /// afterwards.
    ///
    /// The RNG stream is documented and load-bearing: `d` draws for an initial
    /// individual; for a bred one, two `random_range` per parent (four in all)
    /// then `d` crossover draws then `2d` mutation draws — a function of `d`
    /// alone, so a resumed study reproduces it (see [`variation`]).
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
        // Rank and crowding are recomputed here rather than cached on the
        // population: a crowding distance is `∞` at every front boundary, and an
        // infinity in the persisted blob is exactly the `null` round-trip trap
        // this module refuses to walk into.
        //
        // Crowding is computed **per front**, never over the pooled population:
        // the crowded-comparison operator only consults it between individuals
        // of equal rank, and the `∞` boundary values are meant to protect each
        // front's own extremes. Measuring it globally would hand the infinities
        // to the population's extremes instead and rank every other front's
        // boundary as ordinary interior.
        let (ranks, crowding) = rank_and_crowd(&points, directions);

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

    /// Records an in-flight job, refusing the work once the map is at
    /// [`MAX_PENDING_JOBS`].
    ///
    /// Evicting the oldest entry instead would be worse than failing: the
    /// evicted job's genes are the only way its trial's result can re-enter the
    /// population, so the sampler would keep answering while quietly ceasing to
    /// learn from a growing share of the study.
    ///
    /// # Errors
    ///
    /// [`Error::Backpressure`] when [`MAX_PENDING_JOBS`] jobs are already in
    /// flight.
    fn record_job(&mut self, trial_number: u64, genes: Vec<f64>) -> Result<()> {
        if self.pending.len() >= MAX_PENDING_JOBS && !self.pending.contains_key(&trial_number) {
            return Err(Error::Backpressure(format!(
                "nsga2 already holds {MAX_PENDING_JOBS} in-flight jobs; finish or fail some before \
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

    /// Adds an evaluated child to the offspring buffer and closes the generation
    /// once it is full.
    fn admit(&mut self, individual: Individual, directions: &[Direction]) {
        if self.n_objectives == 0 {
            self.n_objectives = individual.values.len();
        }
        if individual.values.len() != self.n_objectives || individual.genes.len() != self.dim {
            return;
        }
        self.offspring.push(individual);
        if self.offspring.len() >= self.population_size {
            self.survive(directions);
        }
    }

    /// Elitist survival: pool parents and children, non-dominated-sort, and fill
    /// the next generation front by front, truncating the splitting front by
    /// decreasing crowding distance.
    ///
    /// Parents come first in the pool, so the crowding tie-break inside the
    /// splitting front resolves to the incumbent — a deterministic rule that does
    /// not depend on the order children happened to finish in.
    fn survive(&mut self, directions: &[Direction]) {
        let mut pool = core::mem::take(&mut self.elite);
        pool.append(&mut self.offspring);
        let points: Vec<Point<'_>> = pool
            .iter()
            .map(|individual| Point::new(&individual.values, &individual.constraints))
            .collect();
        let fronts = fast_non_dominated_sort(&points, directions);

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
            let distance = crowding_distance(&points, front, directions.len());
            let mut order: Vec<usize> = (0..front.len()).collect();
            order.sort_by(|a, b| {
                let left = distance.get(*a).copied().unwrap_or(0.0);
                let right = distance.get(*b).copied().unwrap_or(0.0);
                right
                    .total_cmp(&left)
                    .then_with(|| front.get(*a).cmp(&front.get(*b)))
            });
            let mut truncated: Vec<usize> = order
                .into_iter()
                .take(room)
                .filter_map(|position| front.get(position).copied())
                .collect();
            truncated.sort_unstable();
            chosen.append(&mut truncated);
            break;
        }

        // Rebuild the elite by index. Taking the pool apart in one pass keeps the
        // survivors' order the selection order above.
        let survivors: Vec<Individual> = chosen
            .into_iter()
            .filter_map(|index| pool.get(index).cloned())
            .collect();
        self.elite = survivors;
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
                "nsga2 state was saved for a population of {} but this sampler runs {}: reopen \
                 the study with the population size it was created with, or start a new study",
                self.population_size, live_population_size
            )));
        }
        if self.elite.len() > self.population_size || self.offspring.len() > self.population_size {
            return Err(Error::Sampler(format!(
                "nsga2 state holds {} elite and {} offspring for a population of {}",
                self.elite.len(),
                self.offspring.len(),
                self.population_size
            )));
        }
        if self.pending.len() > MAX_PENDING_JOBS {
            return Err(Error::Sampler(format!(
                "nsga2 state holds {} in-flight jobs, above the {MAX_PENDING_JOBS} cap",
                self.pending.len()
            )));
        }
        for individual in self.elite.iter().chain(&self.offspring) {
            check_genes(&individual.genes, self.dim)?;
            if individual.values.len() != self.n_objectives {
                return Err(Error::Sampler(format!(
                    "nsga2 state holds an individual with {} objective values, not {}",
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
                    "nsga2 state holds a non-finite objective or constraint value (a JSON `null` \
                     round-trip would silently change its meaning)"
                        .into(),
                ));
            }
        }
        for genes in self.pending.values() {
            check_genes(genes, self.dim)?;
        }
        if self.dim == 0 && !(self.elite.is_empty() && self.offspring.is_empty()) {
            return Err(Error::Sampler(
                "nsga2 state has individuals but no genome dimension".into(),
            ));
        }
        Ok(())
    }
}

/// The crowded-comparison fitness of a whole population: each point's
/// non-domination rank, and its crowding distance **within its own front**.
///
/// Both vectors are indexed like `points`. Splitting the crowding computation by
/// front is what the definition asks for — the operator only consults it between
/// equal-rank individuals, and the `∞` values exist to protect each front's own
/// extremes, not the population's.
fn rank_and_crowd(points: &[Point<'_>], directions: &[Direction]) -> (Vec<usize>, Vec<f64>) {
    let mut ranks = vec![usize::MAX; points.len()];
    let mut crowding = vec![0.0_f64; points.len()];
    for (rank, front) in fast_non_dominated_sort(points, directions)
        .into_iter()
        .enumerate()
    {
        let distance = crowding_distance(points, &front, directions.len());
        for (position, index) in front.into_iter().enumerate() {
            if let Some(slot) = ranks.get_mut(index) {
                *slot = rank;
            }
            if let (Some(slot), Some(value)) = (crowding.get_mut(index), distance.get(position)) {
                *slot = *value;
            }
        }
    }
    (ranks, crowding)
}

/// Checks one genome: the right length, and every coordinate a finite unit
/// coordinate.
fn check_genes(genes: &[f64], dim: usize) -> Result<()> {
    if genes.len() != dim {
        return Err(Error::Sampler(format!(
            "nsga2 state holds a genome of {} coordinates, not {dim}",
            genes.len()
        )));
    }
    if genes
        .iter()
        .any(|gene| !gene.is_finite() || *gene < 0.0 || *gene > 1.0)
    {
        return Err(Error::Sampler(
            "nsga2 state holds a genome coordinate outside [0, 1]".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
