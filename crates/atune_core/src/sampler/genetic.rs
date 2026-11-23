//! The private machinery the population samplers share.
//!
//! [`Nsga2`](crate::sampler::Nsga2), [`Nsga3`](crate::sampler::Nsga3) and
//! [`Dehb`](crate::sampler::Dehb) each evolve a population of unit-hypercube
//! genomes through the sampler-state seam, and each needs the same handful of
//! pieces: the uniform initial genome, the bred-configuration admission guard,
//! the persisted [`Individual`] with its restore validation, and (for the two
//! NSGA variants) the knob sanitizers, the tournament-crossover-mutation
//! breeding step and the release of abandoned pending jobs. One copy lives
//! here so the samplers cannot drift apart; each sampler keeps its own
//! algorithm (ranking, survival, DE) and its own error wording, which is
//! passed in.

use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::id::TrialNumber;
use crate::pareto::Point;
use crate::sampler::nsga2::variation::GeneKind;
use crate::sampler::nsga2::{MAX_POPULATION_SIZE, MIN_POPULATION_SIZE, variation};
use crate::space::{Assignment, Distribution, SpaceSchema};
use crate::trial::{FrozenTrial, TrialState};
use crate::view::StudyView;
use core::iter;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Mutex;

/// A fresh uniform-random unit vector in `[0, 1]^d`, drawing exactly one `f64`
/// per dimension.
pub(super) fn random_unit_vector(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f64> {
    use rand::RngExt;

    (0..dim).map(|_| rng.random::<f64>()).collect()
}

/// Converts a unit-coordinate genome to a schema assignment in declaration order.
pub(super) fn assignment_from_genes(space: &SpaceSchema, genes: &[f64]) -> Result<Assignment> {
    let mut assignment = Assignment::new();
    for (index, spec) in space.iter().enumerate() {
        // `genes` has one coordinate per schema entry by construction.
        let coordinate = genes.get(index).copied().unwrap_or(0.5);
        assignment.insert(spec.name(), spec.distribution().from_unit(coordinate)?);
    }
    Ok(assignment)
}

/// Whether the point a finished trial actually evaluated is the one its job bred.
///
/// The genome is one unit coordinate per schema entry, in schema order, and the
/// sampler's [`sample_relative`](crate::sampler::Sampler::sample_relative)
/// turned each into the value the study loop wrote to storage. Mapping the
/// genome *forward* again and comparing the resulting
/// [`ParamValue`](crate::space::ParamValue)s is therefore an **exact** equality
/// test (it re-runs the same pure function on the same input), where comparing
/// unit coordinates would need a tolerance — `to_unit ∘ from_unit` is not the
/// identity for a stepped, integral or categorical support.
///
/// `false` — drop the job, admit or select nothing — when the shape disagrees, a
/// declared parameter is missing from the record, its distribution cannot map
/// the coordinate, or any value differs. All four mean the trial evaluated
/// something other than the bred configuration (for example a
/// [`TrialTemplate`](crate::trial::TrialTemplate) whose fixed values overrode
/// the bred draw).
pub(super) fn evaluated_the_bred_config(
    space: &SpaceSchema,
    params: &Assignment,
    genes: &[f64],
) -> bool {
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

/// Drops the pending job of every trial `study` already reports
/// [`Failed`](TrialState::Failed).
///
/// A failed trial's job is normally consumed by
/// [`after_trial`](crate::sampler::Sampler::after_trial). A reservation the
/// study loop abandons after sampling (its claim failed) is marked failed in
/// storage without that callback, so its job would otherwise stay in the map,
/// and in every later state blob, for the life of the study; enough of them
/// fill the bounded map and every later ask is refused with backpressure. A
/// failed trial is never admitted, so dropping its job early changes no
/// selection: a later `after_trial` for it finds no job and returns, exactly as
/// it would after consuming one. [`Dehb`](crate::sampler::Dehb) applies the
/// same rule to its own job map.
pub(super) fn release_failed_jobs(pending: &mut BTreeMap<u64, Vec<f64>>, study: &StudyView) {
    pending.retain(|&number, _| {
        study
            .get(TrialNumber::new(number))
            .is_none_or(|trial| trial.state != TrialState::Failed)
    });
}

/// Clamps a distribution index to something a spread factor can be computed
/// from, falling back to `fallback`.
pub(super) fn sane_eta(eta: f64, fallback: f64) -> f64 {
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
#[expect(
    clippy::cast_precision_loss,
    reason = "a parameter count is far below 2^53"
)]
pub(super) fn default_rate(dim: usize) -> f64 {
    if dim == 0 { 0.0 } else { 1.0 / dim as f64 }
}

/// Which variation operators each declared parameter takes.
///
/// [`Float`](Distribution::Float) and [`Int`](Distribution::Int) are numeric —
/// their unit coordinate is a position on a monotone axis, whatever the log or
/// step settings do to the mapping. [`Cat`](Distribution::Cat) and
/// [`Bool`](Distribution::Bool) are labels (see
/// [`variation`](crate::sampler::nsga2::variation)).
pub(super) fn gene_kinds(space: &SpaceSchema) -> Vec<GeneKind> {
    space
        .iter()
        .map(|spec| match spec.distribution() {
            Distribution::Float { .. } | Distribution::Int { .. } => GeneKind::Numeric,
            Distribution::Cat { .. } | Distribution::Bool => GeneKind::Categorical,
        })
        .collect()
}

/// The variation knobs an NSGA breeding step reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Operators {
    /// The SBX distribution index `η_c`.
    pub(super) crossover_eta: f64,
    /// The polynomial-mutation distribution index `η_m`.
    pub(super) mutation_eta: f64,
    /// The uniform-crossover swap probability for categorical genes.
    pub(super) swapping_prob: f64,
    /// The per-gene mutation probability, or `None` for the customary `1/d`.
    pub(super) mutation_rate: Option<f64>,
}

/// Checks that `population_size` lies in
/// [`MIN_POPULATION_SIZE`]..=[`MAX_POPULATION_SIZE`].
pub(super) fn validate_population_size(
    population_size: usize,
    sampler: &'static str,
) -> Result<()> {
    if !(MIN_POPULATION_SIZE..=MAX_POPULATION_SIZE).contains(&population_size) {
        return Err(Error::InvalidSpace(format!(
            "{sampler} population size must be in [{MIN_POPULATION_SIZE}, \
             {MAX_POPULATION_SIZE}], got {population_size}"
        )));
    }
    Ok(())
}

/// Clones the objective vectors of `elite` in iteration order.
pub(super) fn elite_values<'a>(elite: impl IntoIterator<Item = &'a Individual>) -> Vec<Vec<f64>> {
    elite
        .into_iter()
        .map(|individual| individual.values.clone())
        .collect()
}

/// Validates `trial` against the shared NSGA admission rules and builds its
/// [`Individual`] paired with `study`'s optimization directions.
pub(super) fn admissible_individual<'a>(
    study: &'a StudyView,
    trial: &FrozenTrial,
    genes: Vec<f64>,
) -> Option<(Individual, &'a [Direction])> {
    let values = trial.objective_value()?;
    let directions = study.directions();
    if values.len() != directions.len() || values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    if trial.constraints.iter().any(|value| !value.is_finite()) {
        return None;
    }
    // The job was bred against the declared space; a study without one never
    // records a job in the first place (`sample_relative` returns early).
    let space = study.space()?;
    if !evaluated_the_bred_config(space, &trial.params, &genes) {
        return None;
    }
    Some((
        Individual {
            genes,
            values: values.to_vec(),
            constraints: trial.constraints.clone(),
        },
        directions,
    ))
}

/// The tournament's `(rank, crowding)` vectors for the last elite they were
/// computed from, kept in memory so the children of one generation share one
/// ranking instead of each re-sorting the same elite.
///
/// It is never persisted: it lives beside the sampler state, not in it, because
/// a crowding distance is `∞` at every front boundary and an infinity is what
/// [`StateBlob::encode`](crate::storage::StateBlob::encode) refuses. It is keyed
/// by the elite's objective and constraint bits, in order, and by the study
/// directions, so any change to the elite (a closed generation, a restored blob,
/// another worker's state) misses and recomputes. A hit returns exactly what the
/// recomputation would, because the fitness function draws no randomness and
/// reads nothing else.
#[derive(Debug, Default)]
pub(super) struct FitnessCache(Mutex<Fitness>);

/// The cached vectors and the inputs they were computed from.
#[derive(Debug, Default)]
struct Fitness {
    /// [`fitness_key`] of the elite and directions `ranks` and `crowding` were
    /// computed for; empty before the first computation, which no key matches.
    key: Vec<u64>,
    /// The tournament ranks, indexed like the elite.
    ranks: Vec<usize>,
    /// The tournament crowding distances, indexed like the elite.
    crowding: Vec<f64>,
    /// How many times the vectors were computed, for the cache tests.
    #[cfg(test)]
    computed: usize,
}

impl FitnessCache {
    /// How many times the vectors were computed.
    #[cfg(test)]
    pub(super) fn computed(&self) -> usize {
        self.0
            .lock()
            .expect("fitness cache is not poisoned")
            .computed
    }
}

impl Fitness {
    /// Recomputes the vectors with `fitness` unless they were computed for this
    /// exact elite and these directions.
    fn refresh(
        &mut self,
        elite: &[Individual],
        directions: &[Direction],
        fitness: impl FnOnce(&[Point<'_>], &[Direction]) -> (Vec<usize>, Vec<f64>),
    ) {
        if self.key.iter().copied().eq(fitness_key(elite, directions)) {
            return;
        }
        let points: Vec<Point<'_>> = elite
            .iter()
            .map(|individual| Point::new(&individual.values, &individual.constraints))
            .collect();
        let (ranks, crowding) = fitness(&points, directions);
        self.key = fitness_key(elite, directions).collect();
        self.ranks = ranks;
        self.crowding = crowding;
        #[cfg(test)]
        {
            self.computed += 1;
        }
    }
}

/// Every input the fitness vectors depend on, as bits: the elite's length, each
/// member's objective and constraint counts and bits in elite order, then one
/// bit per direction. Each variable-length part carries its length, so two
/// different inputs never share a key.
fn fitness_key<'a>(
    elite: &'a [Individual],
    directions: &'a [Direction],
) -> impl Iterator<Item = u64> + 'a {
    let members = elite.iter().flat_map(|individual| {
        iter::once(individual.values.len() as u64)
            .chain(individual.values.iter().map(|value| value.to_bits()))
            .chain(iter::once(individual.constraints.len() as u64))
            .chain(individual.constraints.iter().map(|value| value.to_bits()))
    });
    iter::once(elite.len() as u64).chain(members).chain(
        directions
            .iter()
            .map(|direction| u64::from(matches!(direction, Direction::Maximize))),
    )
}

/// Breeds one NSGA child from `elite`: a fresh uniform point while the elite is
/// empty, otherwise two binary-tournament parents crossed and mutated.
///
/// `fitness` turns the elite's points and `directions` into the tournament's
/// `(rank, crowding)` vectors, indexed like `elite`. It runs only when `cache`
/// holds no vectors for this elite and these directions, or the cache mutex is
/// poisoned (in which case the contents are ignored and vectors recomputed
/// locally). It draws no randomness, so the RNG stream is the documented one —
/// `d` draws for an initial individual; for a bred one, two `random_range` per
/// parent (four in all), then `d` crossover draws, then `2d` mutation draws.
pub(super) fn breed(
    elite: &[Individual],
    space: &SpaceSchema,
    operators: Operators,
    directions: &[Direction],
    cache: &FitnessCache,
    rng: &mut ChaCha8Rng,
    fitness: impl FnOnce(&[Point<'_>], &[Direction]) -> (Vec<usize>, Vec<f64>),
) -> Vec<f64> {
    let dim = space.len();
    if elite.is_empty() {
        return random_unit_vector(rng, dim);
    }
    let (first, second) = if let Ok(mut cached) = cache.0.lock() {
        cached.refresh(elite, directions, fitness);
        let first = variation::binary_tournament(&cached.ranks, &cached.crowding, rng);
        let second = variation::binary_tournament(&cached.ranks, &cached.crowding, rng);
        (first, second)
    } else {
        let mut recomputed = Fitness::default();
        recomputed.refresh(elite, directions, fitness);
        let first = variation::binary_tournament(&recomputed.ranks, &recomputed.crowding, rng);
        let second = variation::binary_tournament(&recomputed.ranks, &recomputed.crowding, rng);
        (first, second)
    };
    let kinds = gene_kinds(space);
    let rate = operators.mutation_rate.unwrap_or_else(|| default_rate(dim));
    let parent_a = first
        .and_then(|index| elite.get(index))
        .map_or_else(|| vec![0.5; dim], |individual| individual.genes.clone());
    let parent_b = second
        .and_then(|index| elite.get(index))
        .map_or_else(|| parent_a.clone(), |individual| individual.genes.clone());

    let mut child = variation::crossover(
        &parent_a,
        &parent_b,
        &kinds,
        operators.crossover_eta,
        operators.swapping_prob,
        rng,
    );
    variation::mutate(&mut child, &kinds, operators.mutation_eta, rate, rng);
    child
}

#[cfg(test)]
mod tests {
    use super::{FitnessCache, Individual, Operators};
    use crate::pareto;
    use crate::pareto::Point;
    use crate::space::{Distribution, ParamSpec, SpaceSchema};
    use crate::study::Direction;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    #[test]
    fn poisoned_fitness_cache_recomputes_without_changing_child_or_rng() {
        let elite = [
            Individual {
                genes: vec![0.1, 0.9],
                values: vec![0.0, 10.0],
                constraints: vec![],
            },
            Individual {
                genes: vec![0.4, 0.6],
                values: vec![5.0, 5.0],
                constraints: vec![],
            },
            Individual {
                genes: vec![0.8, 0.2],
                values: vec![10.0, 0.0],
                constraints: vec![],
            },
        ];
        let space = SpaceSchema::try_new([
            ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
            ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap();
        let operators = Operators {
            crossover_eta: 20.0,
            mutation_eta: 20.0,
            swapping_prob: 0.5,
            mutation_rate: None,
        };
        let directions = [Direction::Minimize, Direction::Minimize];
        let poisonable = Arc::new(FitnessCache::default());
        let poisoner = Arc::clone(&poisonable);
        assert!(
            thread::spawn(move || {
                let mut fitness = poisoner.0.lock().expect("fresh cache lock");
                fitness.ranks = vec![99, 0, 99];
                fitness.crowding = vec![0.0, f64::INFINITY, 0.0];
                panic!("poison the deliberately wrong cache contents");
            })
            .join()
            .is_err()
        );
        assert!(poisonable.0.is_poisoned());

        let recomputed = AtomicBool::new(false);
        let fitness = |points: &[Point<'_>], directions: &[Direction]| {
            recomputed.store(true, Ordering::Relaxed);
            let ranks = pareto::non_domination_ranks(points, directions);
            let crowding = vec![0.0; ranks.len()];
            (ranks, crowding)
        };
        let mut poisoned_rng = ChaCha8Rng::seed_from_u64(4711);
        let poisoned_child = super::breed(
            &elite,
            &space,
            operators,
            &directions,
            &poisonable,
            &mut poisoned_rng,
            fitness,
        );
        assert!(recomputed.load(Ordering::Relaxed));
        assert!(poisonable.0.is_poisoned());

        let healthy = FitnessCache::default();
        let mut healthy_rng = ChaCha8Rng::seed_from_u64(4711);
        let healthy_child = super::breed(
            &elite,
            &space,
            operators,
            &directions,
            &healthy,
            &mut healthy_rng,
            |points, directions| {
                let ranks = pareto::non_domination_ranks(points, directions);
                let crowding = vec![0.0; ranks.len()];
                (ranks, crowding)
            },
        );
        assert_eq!(
            poisoned_child
                .iter()
                .map(|gene| gene.to_bits())
                .collect::<Vec<_>>(),
            healthy_child
                .iter()
                .map(|gene| gene.to_bits())
                .collect::<Vec<_>>(),
        );
        assert_eq!(poisoned_rng.random::<u64>(), healthy_rng.random::<u64>());
    }
}

// =========================================================================
// The persisted population (serialized through the sampler-state seam)
// =========================================================================

/// One member of an NSGA population: its genome and what it scored.
///
/// Only **evaluated** individuals are ever stored, so there is no `Option`
/// fitness to mean "not yet run" — and, as admission refuses non-finite
/// objectives and constraints, no non-finite value for the state blob to refuse.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Individual {
    /// The genome: one unit coordinate in `[0, 1]` per declared parameter.
    pub(super) genes: Vec<f64>,
    /// The objective values, one per study direction. All finite.
    pub(super) values: Vec<f64>,
    /// The constraint values, if the trial recorded any (`≤ 0` satisfied).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) constraints: Vec<f64>,
}

/// A borrowed view of a restored NSGA population, for validation against the
/// live sampler and against itself.
pub(super) struct RestoredPopulation<'population> {
    /// The sampler's state kind, which prefixes every error message.
    pub(super) kind: &'static str,
    /// The generation length the blob was saved for.
    pub(super) population_size: usize,
    /// The genome length; `0` before the first sample.
    pub(super) dim: usize,
    /// The objective count; `0` before the first admission.
    pub(super) n_objectives: usize,
    /// The parent population.
    pub(super) elite: &'population [Individual],
    /// Children evaluated since the last generation closed.
    pub(super) offspring: &'population [Individual],
    /// The still-in-flight jobs, `trial number → genome`.
    pub(super) pending: &'population BTreeMap<u64, Vec<f64>>,
    /// The sampler's in-flight job cap.
    pub(super) max_pending: usize,
    /// The full error message for a non-finite objective or constraint value.
    pub(super) non_finite: &'static str,
}

impl RestoredPopulation<'_> {
    /// Checks the population against the live sampler's generation length and
    /// against itself.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] naming the first inconsistency.
    pub(super) fn validate(&self, live_population_size: usize) -> Result<()> {
        self.validate_population_size(live_population_size)?;
        self.validate_collection_sizes()?;
        self.validate_pending_count()?;
        self.validate_individuals()?;
        self.validate_pending_genomes()?;
        self.validate_dimension()?;
        Ok(())
    }

    fn validate_population_size(&self, live_population_size: usize) -> Result<()> {
        let kind = self.kind;
        if self.population_size != live_population_size {
            return Err(Error::Sampler(format!(
                "{kind} state was saved for a population of {} but this sampler runs {}: reopen \
                 the study with the population size it was created with, or start a new study",
                self.population_size, live_population_size
            )));
        }
        Ok(())
    }

    fn validate_collection_sizes(&self) -> Result<()> {
        let kind = self.kind;
        if self.elite.len() > self.population_size || self.offspring.len() > self.population_size {
            return Err(Error::Sampler(format!(
                "{kind} state holds {} elite and {} offspring for a population of {}",
                self.elite.len(),
                self.offspring.len(),
                self.population_size
            )));
        }
        Ok(())
    }

    fn validate_pending_count(&self) -> Result<()> {
        let kind = self.kind;
        if self.pending.len() > self.max_pending {
            return Err(Error::Sampler(format!(
                "{kind} state holds {} in-flight jobs, above the {} cap",
                self.pending.len(),
                self.max_pending
            )));
        }
        Ok(())
    }

    fn validate_individuals(&self) -> Result<()> {
        let kind = self.kind;
        for individual in self.elite.iter().chain(self.offspring) {
            check_genes(kind, &individual.genes, self.dim)?;
            if individual.values.len() != self.n_objectives {
                return Err(Error::Sampler(format!(
                    "{kind} state holds an individual with {} objective values, not {}",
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
                return Err(Error::Sampler(self.non_finite.into()));
            }
        }
        Ok(())
    }

    fn validate_pending_genomes(&self) -> Result<()> {
        let kind = self.kind;
        for genes in self.pending.values() {
            check_genes(kind, genes, self.dim)?;
        }
        Ok(())
    }

    fn validate_dimension(&self) -> Result<()> {
        let kind = self.kind;
        if self.dim == 0 && !(self.elite.is_empty() && self.offspring.is_empty()) {
            return Err(Error::Sampler(format!(
                "{kind} state has individuals but no genome dimension"
            )));
        }
        Ok(())
    }
}

/// Checks one genome: the right length, and every coordinate a finite unit
/// coordinate.
fn check_genes(kind: &str, genes: &[f64], dim: usize) -> Result<()> {
    if genes.len() != dim {
        return Err(Error::Sampler(format!(
            "{kind} state holds a genome of {} coordinates, not {dim}",
            genes.len()
        )));
    }
    if genes
        .iter()
        .any(|gene| !gene.is_finite() || *gene < 0.0 || *gene > 1.0)
    {
        return Err(Error::Sampler(format!(
            "{kind} state holds a genome coordinate outside [0, 1]"
        )));
    }
    Ok(())
}
