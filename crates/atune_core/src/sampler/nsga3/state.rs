use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::pareto::Point;
use crate::sampler::genetic::{self, FitnessCache, Individual, RestoredPopulation};
use crate::space::SpaceSchema;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use super::niching;
use super::sampler::{MAX_PENDING_JOBS, Params, STATE_KIND};
use crate::{pareto, seed};
use core::mem;

/// The mutable NSGA-III state persisted through
/// [`Scope::Sampler`](crate::storage::Scope).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Nsga3State {
    /// The generation length the population is shaped for.
    pub(super) population_size: usize,
    /// The genome length; `0` before the first sample.
    pub(super) dim: usize,
    /// The objective count; `0` before the first admission.
    pub(super) n_objectives: usize,
    /// How many generations have closed.
    pub(super) generation: u64,
    /// The seed survival's niche draws derive from, captured from the first
    /// bred trial; `None` before it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) survival_seed: Option<u64>,
    /// The parent population.
    pub(super) elite: Vec<Individual>,
    /// Children evaluated since the last generation closed.
    pub(super) offspring: Vec<Individual>,
    /// The still-in-flight jobs, `trial number → genome`.
    pub(super) pending: BTreeMap<u64, Vec<f64>>,
}

impl Nsga3State {
    /// Breeds one child. The RNG stream: `d` draws for an initial individual;
    /// for a bred one, two `random_range` per parent, then `d` crossover and
    /// `2d` mutation draws — NSGA-II's documented stream.
    pub(super) fn breed(
        &self,
        params: &Params,
        space: &SpaceSchema,
        directions: &[Direction],
        fitness: &FitnessCache,
        rng: &mut ChaCha8Rng,
    ) -> Vec<f64> {
        genetic::breed(
            &self.elite,
            space,
            params.operators(),
            directions,
            fitness,
            rng,
            |points, directions| {
                let ranks = pareto::non_domination_ranks(points, directions);
                // Rank-only tournament: with no crowding, an equal-rank pair goes
                // to the second draw (see the module documentation).
                let crowding = vec![0.0; ranks.len()];
                (ranks, crowding)
            },
        )
    }

    /// Records an in-flight job, refusing work at [`MAX_PENDING_JOBS`].
    ///
    /// # Errors
    ///
    /// [`Error::Backpressure`] when the map is full.
    pub(super) fn record_job(&mut self, trial_number: u64, genes: Vec<f64>) -> Result<()> {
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
    pub(super) fn take_job(&mut self, trial_number: u64) -> Option<Vec<f64>> {
        self.pending.remove(&trial_number)
    }

    /// Adds an evaluated child and closes the generation once it is full.
    ///
    /// The reference points are built only when a generation actually closes.
    pub(super) fn admit(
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
    pub(super) fn survive(&mut self, directions: &[Direction], references: &[Vec<f64>]) {
        let mut pool = mem::take(&mut self.elite);
        pool.append(&mut self.offspring);
        let points: Vec<Point<'_>> = pool
            .iter()
            .map(|individual| Point::new(&individual.values, &individual.constraints))
            .collect();
        let fronts = pareto::fast_non_dominated_sort(&points, directions);
        let seed = seed::seed_for_name(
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
                &mut seed::rng_from_seed(seed),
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
            non_finite: "nsga3 state holds a non-finite objective or constraint value",
        }
        .validate(live_population_size)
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
pub(super) fn niche_truncate(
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
