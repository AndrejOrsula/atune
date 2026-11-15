use super::api::Params;
use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::pareto::{self, Point};
use crate::sampler::genetic::{self, FitnessCache, Individual, RestoredPopulation};
use crate::space::SpaceSchema;
use core::mem;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The cap on in-flight jobs the sampler remembers.
///
/// A job is recorded at ask and consumed at trial end, so the live count is the
/// study's parallelism. The cap exists only so that a pathological caller — one
/// that asks for trials it never tells back — cannot grow the state blob without
/// bound; at `4096` it is orders of magnitude above any real worker count, and
/// the entry it evicts is always the oldest trial number, which is certainly no
/// longer in flight.
pub(super) const MAX_PENDING_JOBS: usize = 4096;

/// The state blob producer tag.
pub(super) const STATE_KIND: &str = "nsga2";

/// The state blob schema version.
pub(super) const STATE_VERSION: u32 = 1;

/// The mutable NSGA-II state persisted through
/// [`Scope::Sampler`](crate::storage::Scope).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Nsga2State {
    /// The generation length the population is shaped for.
    ///
    /// Persisted so a restore can **refuse** a blob from a differently-sized
    /// search instead of adopting a population that the live sampler would then
    /// truncate or over-fill.
    pub(super) population_size: usize,
    /// The genome length the population was built for; `0` before the first
    /// sample.
    pub(super) dim: usize,
    /// The objective count the population was scored under; `0` before the first
    /// admission.
    pub(super) n_objectives: usize,
    /// How many generations have closed.
    pub(super) generation: u64,
    /// The parent population: front by front, and within each front by ascending
    /// **pool** index (surviving parents before surviving children).
    ///
    /// Crowding distance selects the splitting front's survivors and is then
    /// discarded as an ordering — [`survive`](Nsga2State::survive) re-sorts the
    /// truncated front by index, so the stored order never depends on distances
    /// that were computed against a population which no longer exists.
    pub(super) elite: Vec<Individual>,
    /// Children evaluated since the last generation closed.
    pub(super) offspring: Vec<Individual>,
    /// The still-in-flight jobs, `trial number → genome`, so
    /// [`after_trial`](crate::sampler::Sampler::after_trial) can check what was evaluated
    /// against what was bred.
    pub(super) pending: BTreeMap<u64, Vec<f64>>,
}

impl Nsga2State {
    /// Breeds one child: a fresh uniform point while the initial population is
    /// still being evaluated, a tournament-selected crossover-and-mutation
    /// afterwards.
    ///
    /// The RNG stream is documented and load-bearing: `d` draws for an initial
    /// individual; for a bred one, two `random_range` per parent (four in all)
    /// then `d` crossover draws then `2d` mutation draws — a function of `d`
    /// alone, so a resumed study reproduces it (see [`crate::sampler::nsga2::variation`]).
    pub(super) fn breed(
        &self,
        params: &Params,
        space: &SpaceSchema,
        directions: &[Direction],
        fitness: &FitnessCache,
        rng: &mut ChaCha8Rng,
    ) -> Vec<f64> {
        // Rank and crowding are cached beside the population, never on it: a
        // crowding distance is `∞` at every front boundary, and an infinity in
        // the persisted state is what `StateBlob::encode` refuses.
        //
        // Crowding is computed **per front**, never over the pooled population:
        // the crowded-comparison operator only consults it between individuals
        // of equal rank, and the `∞` boundary values are meant to protect each
        // front's own extremes. Measuring it globally would hand the infinities
        // to the population's extremes instead and rank every other front's
        // boundary as ordinary interior.
        genetic::breed(
            &self.elite,
            space,
            params.operators(),
            directions,
            fitness,
            rng,
            rank_and_crowd,
        )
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
    pub(super) fn record_job(&mut self, trial_number: u64, genes: Vec<f64>) -> Result<()> {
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
    pub(super) fn take_job(&mut self, trial_number: u64) -> Option<Vec<f64>> {
        self.pending.remove(&trial_number)
    }

    /// Adds an evaluated child to the offspring buffer and closes the generation
    /// once it is full.
    pub(super) fn admit(&mut self, individual: Individual, directions: &[Direction]) {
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
    pub(super) fn survive(&mut self, directions: &[Direction]) {
        let mut pool = mem::take(&mut self.elite);
        pool.append(&mut self.offspring);
        let points: Vec<Point<'_>> = pool
            .iter()
            .map(|individual| Point::new(&individual.values, &individual.constraints))
            .collect();
        let fronts = pareto::fast_non_dominated_sort(&points, directions);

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
            let distance = pareto::crowding_distance(&points, front, directions.len());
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
    pub(super) fn validate(&self, live_population_size: usize) -> Result<()> {
        RestoredPopulation {
            kind: STATE_KIND,
            population_size: self.population_size,
            dim: self.dim,
            n_objectives: self.n_objectives,
            elite: &self.elite,
            offspring: &self.offspring,
            pending: &self.pending,
            max_pending: MAX_PENDING_JOBS,
            non_finite: "nsga2 state holds a non-finite objective or constraint value (a JSON \
                         `null` round-trip would silently change its meaning)",
        }
        .validate(live_population_size)
    }
}

/// The crowded-comparison fitness of a whole population: each point's
/// non-domination rank, and its crowding distance **within its own front**.
///
/// Both vectors are indexed like `points`. Splitting the crowding computation by
/// front is what the definition asks for — the operator only consults it between
/// equal-rank individuals, and the `∞` values exist to protect each front's own
/// extremes, not the population's.
pub(super) fn rank_and_crowd(
    points: &[Point<'_>],
    directions: &[Direction],
) -> (Vec<usize>, Vec<f64>) {
    let mut ranks = vec![usize::MAX; points.len()];
    let mut crowding = vec![0.0_f64; points.len()];
    for (rank, front) in pareto::fast_non_dominated_sort(points, directions)
        .into_iter()
        .enumerate()
    {
        let distance = pareto::crowding_distance(points, &front, directions.len());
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
