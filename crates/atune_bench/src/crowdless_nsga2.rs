//! The regression sentinel for [`Nsga2`]: the *same* genetic algorithm with
//! **crowding distance deleted**.
//!
//! NSGA-II's contribution is not that it uses a genetic algorithm on a
//! multi-objective problem — it is *how it ranks a population*: non-domination
//! rank first, **crowding distance** second. The second half is the entire
//! diversity mechanism. Rank alone cannot separate two mutually non-dominated
//! solutions, and once a run has converged nearly the whole population is rank
//! `0`, so from that moment on crowding distance is doing *all* of the deciding —
//! in the parent tournament and in the survival truncation alike.
//!
//! A claim like that is only worth asserting if something would notice when it
//! stopped being true, so this module ships the ablation the oracle measures
//! against: NSGA-II with the crowded-comparison operator's second key replaced by
//! a constant.
//!
//! # It is an ablation, not a second algorithm
//!
//! Everything except crowding is the real sampler's
//! (`crates/atune_core/src/sampler/nsga2/mod.rs`), on purpose — including the
//! operators themselves, which are *called* rather than re-implemented:
//!
//! | Piece | Here | [`Nsga2`] |
//! |---|---|---|
//! | initial population | `random_unit_vector`, one uniform draw per gene | same function |
//! | parent selection | [`variation::binary_tournament`] on `(rank, **0**)` | `binary_tournament` on `(rank, crowding)` |
//! | crossover / mutation | [`variation::crossover`] / [`variation::mutate`], `η_c = η_m = 20`, rate `1/d` | same functions, same constants |
//! | survival | pool parents + children, [`pareto::fast_non_dominated_sort`], fill front by front | same |
//! | splitting-front truncation | **by pool order** | by decreasing crowding distance |
//! | admission guard | evaluated-is-the-bred-config, finite objectives | same |
//! | RNG | `ChaCha8Rng` seeded `seed_for_name(sampler_seed, "nsga2")` | same |
//!
//! The RNG tag is deliberately the *same* string, so for a given
//! `(study seed, trial number)` both samplers consume the identical draw stream:
//! the sentinel is a **paired** comparison in which crowding distance is the only
//! moving part. That is what makes "the crowding-blind variant loses the
//! diversity margin" a statement about crowding distance rather than about two
//! unrelated searchers.
//!
//! Note what the ablation is *not*: it is not a weak searcher. It keeps elitism,
//! non-dominated sorting and the whole variation machinery, so it still converges
//! toward the front — it simply has no pressure to stay spread along it. That is
//! precisely the failure the diversity axis exists to catch, and precisely the
//! one a hypervolume-only gate can miss.
//!
//! # Why it is here and not in the facade
//!
//! It is a *benchmark fixture*. `atune` ships one NSGA-II; shipping a second,
//! deliberately weakened one as public API would be a maintenance liability and
//! an invitation to use it. `atune_bench` is `publish = false`, which is exactly
//! where an ablation belongs — the same reasoning that put
//! [`IsotropicEs`](crate::isotropic_es::IsotropicEs) and
//! [`DeKnobs::new_with_degenerate`](crate::dehb_bench::DeKnobs::new_with_degenerate) here.
//!
//! # Determinism
//!
//! Identical to the real sampler's: every draw comes from a `ChaCha8Rng` keyed on
//! the trial's `sampler_seed`, never ambient entropy, so a single-worker run with
//! a fixed study seed is fully reproducible
//! (`docs/concepts/determinism.md`). Like every population-based sampler it
//! is history-dependent, so it does not get trial-number-indexed determinism
//! under parallelism — and, being a bench fixture, it never persists state at all
//! ([`state`](Sampler::state) returns `None`).
//!
//! [`Nsga2`]: atune_core::sampler::Nsga2
//! [`fast_non_dominated_sort`]: atune_core::pareto::fast_non_dominated_sort

use atune_core::error::{Error, Result};
use atune_core::pareto;
use atune_core::pareto::Point;
use atune_core::sampler::nsga2::variation;
use atune_core::sampler::nsga2::variation::GeneKind;
use atune_core::sampler::{
    DEFAULT_CROSSOVER_ETA, DEFAULT_MUTATION_ETA, DEFAULT_SWAPPING_PROB, MAX_POPULATION_SIZE,
    MIN_POPULATION_SIZE, Random, Sampler,
};
use atune_core::seed;
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

/// The RNG tag — the real sampler's, so the two consume the same draw stream.
const RNG_TAG: &str = "nsga2";

/// NSGA-II with crowding distance deleted: the diversity ablation.
///
/// See the [module documentation](self) for exactly which single piece differs
/// from [`Nsga2`](atune_core::sampler::Nsga2).
#[derive(Debug)]
pub struct CrowdlessNsga2 {
    /// How many children make one generation.
    population_size: usize,
    /// The evolving population, behind interior mutability so `&self` suffices.
    state: Mutex<Population>,
}

impl CrowdlessNsga2 {
    /// An ablation with an explicit population size, matching the real sampler's
    /// bounds so a paired comparison can always be configured.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] outside
    /// [`MIN_POPULATION_SIZE`] ..= [`MAX_POPULATION_SIZE`].
    pub fn try_new_with_population_size(population_size: usize) -> Result<Self> {
        if !(MIN_POPULATION_SIZE..=MAX_POPULATION_SIZE).contains(&population_size) {
            return Err(Error::InvalidSpace(format!(
                "crowdless nsga2 population size must be in [{MIN_POPULATION_SIZE}, \
                 {MAX_POPULATION_SIZE}], got {population_size}"
            )));
        }
        Ok(Self {
            population_size,
            state: Mutex::new(Population::default()),
        })
    }

    /// How many children make one generation.
    #[must_use]
    pub const fn population_size(&self) -> usize {
        self.population_size
    }

    /// How many generations have closed.
    ///
    /// `0` if the state lock is poisoned — an inspection accessor, not a decision
    /// path.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.state.lock().map_or(0, |state| state.generation)
    }

    /// Locks the interior state, mapping a poisoned lock to a sampler error
    /// rather than panicking (library paths return `Result`).
    fn lock_state(&self) -> Result<MutexGuard<'_, Population>> {
        self.state
            .lock()
            .map_err(|_| Error::Sampler("crowdless nsga2 state lock was poisoned".into()))
    }
}

impl Sampler for CrowdlessNsga2 {
    /// The study's declared space, verbatim — as [`Nsga2`](atune_core::sampler::Nsga2).
    ///
    /// # Errors
    ///
    /// Never.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::new))
    }

    /// Breeds one child, exactly as the real sampler does but with a crowding
    /// distance of zero everywhere.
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
            if state.dim != dim {
                drop(state);
                for spec in space {
                    let value =
                        Random::new().draw(trial.sampler_seed, spec.name(), spec.distribution())?;
                    assignment.insert(spec.name(), value);
                }
                return Ok(assignment);
            }
            let mut rng = seed::rng_from_seed(seed::seed_for_name(trial.sampler_seed, RNG_TAG));
            let genes = state.breed(space, study.directions(), &mut rng);
            state.pending.insert(trial.number.get(), genes.clone());
            genes
        };

        for (index, spec) in space.iter().enumerate() {
            let coordinate = genes.get(index).copied().unwrap_or(0.5);
            assignment.insert(spec.name(), spec.distribution().from_unit(coordinate)?);
        }
        Ok(assignment)
    }

    /// The uniform draw for a parameter the relative space did not cover.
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

    /// Admits the finished trial and, once a generation is full, runs survival.
    ///
    /// # Errors
    ///
    /// Never — a failure here must not fail the trial.
    fn after_trial(&self, study: &StudyView, trial: &FrozenTrial) -> Result<()> {
        let Ok(mut state) = self.lock_state() else {
            return Ok(());
        };
        let Some(genes) = state.pending.remove(&trial.number.get()) else {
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
        // A seam interaction: the loop samples for every trial and then lets a
        // template's fixed values win, so a cached proposal must be checked
        // against what was actually evaluated.
        if !evaluated_the_bred_config(space, &trial.params, &genes) {
            return Ok(());
        }
        let individual = Member {
            genes,
            values: values.to_vec(),
            constraints: trial.constraints.clone(),
        };
        state.admit(self.population_size, individual, directions);
        Ok(())
    }

    /// A bench fixture keeps no persisted state.
    ///
    /// # Errors
    ///
    /// Never.
    fn state(&self) -> Result<Option<atune_core::sampler::SamplerState>> {
        Ok(None)
    }

    /// A no-op, as the real sampler's: the randomness is keyed on the trial's
    /// sampler seed.
    fn reseed(&self, _seed: u64) {}
}

/// One member of the population: its genome and what it scored.
#[derive(Debug, Clone, Default, PartialEq)]
struct Member {
    /// One unit coordinate in `[0, 1]` per declared parameter.
    genes: Vec<f64>,
    /// The objective values, one per study direction. All finite.
    values: Vec<f64>,
    /// The constraint values, if the trial recorded any (`≤ 0` satisfied).
    constraints: Vec<f64>,
}

/// The evolving population.
#[derive(Debug, Default)]
struct Population {
    /// The genome length the population was built for; `0` before the first
    /// sample.
    dim: usize,
    /// How many generations have closed.
    generation: u64,
    /// The parent population.
    elite: Vec<Member>,
    /// Children evaluated since the last generation closed.
    offspring: Vec<Member>,
    /// The still-in-flight jobs, `trial number → genome`.
    pending: BTreeMap<u64, Vec<f64>>,
}

impl Population {
    /// Breeds one child — a fresh uniform point until the first generation has
    /// been evaluated, a tournament-selected crossover-and-mutation afterwards.
    ///
    /// The one line that differs from the real sampler: `crowding` is a vector of
    /// zeros instead of the per-front crowding distances, so the crowded
    /// comparison degenerates to rank alone.
    fn breed(
        &self,
        space: &SpaceSchema,
        directions: &[Direction],
        rng: &mut ChaCha8Rng,
    ) -> Vec<f64> {
        let dim = space.len();
        if self.elite.is_empty() {
            return variation::random_unit_vector(rng, dim);
        }
        let points: Vec<Point<'_>> = self
            .elite
            .iter()
            .map(|member| Point::new(&member.values, &member.constraints))
            .collect();
        let mut ranks = vec![usize::MAX; points.len()];
        for (rank, front) in pareto::fast_non_dominated_sort(&points, directions)
            .into_iter()
            .enumerate()
        {
            for index in front {
                if let Some(slot) = ranks.get_mut(index) {
                    *slot = rank;
                }
            }
        }
        // The ablation, in one line.
        let crowding = vec![0.0_f64; points.len()];

        let first = variation::binary_tournament(&ranks, &crowding, rng);
        let second = variation::binary_tournament(&ranks, &crowding, rng);
        let kinds = gene_kinds(space);
        let rate = default_rate(dim);
        let parent_a = first
            .and_then(|index| self.elite.get(index))
            .map_or_else(|| vec![0.5; dim], |member| member.genes.clone());
        let parent_b = second
            .and_then(|index| self.elite.get(index))
            .map_or_else(|| parent_a.clone(), |member| member.genes.clone());

        let mut child = variation::crossover(
            &parent_a,
            &parent_b,
            &kinds,
            DEFAULT_CROSSOVER_ETA,
            DEFAULT_SWAPPING_PROB,
            rng,
        );
        variation::mutate(&mut child, &kinds, DEFAULT_MUTATION_ETA, rate, rng);
        child
    }

    /// Adds an evaluated child and closes the generation once it is full.
    fn admit(&mut self, population_size: usize, member: Member, directions: &[Direction]) {
        if member.genes.len() != self.dim {
            return;
        }
        self.offspring.push(member);
        if self.offspring.len() >= population_size {
            self.survive(population_size, directions);
        }
    }

    /// Elitist survival with the splitting front truncated by **pool order**
    /// instead of by decreasing crowding distance.
    ///
    /// Parents come first in the pool, exactly as in the real sampler, so the
    /// truncation still resolves to the incumbent — what is lost is only the
    /// preference for *isolated* members, which is the whole point.
    fn survive(&mut self, population_size: usize, directions: &[Direction]) {
        let mut pool = core::mem::take(&mut self.elite);
        pool.append(&mut self.offspring);
        let points: Vec<Point<'_>> = pool
            .iter()
            .map(|member| Point::new(&member.values, &member.constraints))
            .collect();
        let fronts = pareto::fast_non_dominated_sort(&points, directions);

        let mut chosen: Vec<usize> = Vec::with_capacity(population_size);
        for front in &fronts {
            if chosen.len() >= population_size {
                break;
            }
            let room = population_size - chosen.len();
            if front.len() <= room {
                chosen.extend(front.iter().copied());
                continue;
            }
            let mut truncated: Vec<usize> = front.iter().copied().take(room).collect();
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
}

/// Which variation operators each declared parameter takes — the real sampler's
/// rule.
fn gene_kinds(space: &SpaceSchema) -> Vec<GeneKind> {
    space
        .iter()
        .map(|spec| match spec.distribution() {
            Distribution::Float { .. } | Distribution::Int { .. } => GeneKind::Numeric,
            Distribution::Cat { .. } | Distribution::Bool => GeneKind::Categorical,
        })
        .collect()
}

/// The customary per-gene mutation probability `1/d`.
fn default_rate(dim: usize) -> f64 {
    if dim == 0 {
        0.0
    } else {
        1.0 / f64::from(u32::try_from(dim).unwrap_or(u32::MAX))
    }
}

/// Whether the point a finished trial actually evaluated is the one its job bred
/// — the real sampler's guard, same forward-mapping comparison.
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

#[cfg(test)]
mod tests {
    use super::CrowdlessNsga2;
    use atune_core::sampler::{MAX_POPULATION_SIZE, Nsga2};

    #[test]
    fn the_ablation_shares_the_real_samplers_population_bounds() {
        let _ = CrowdlessNsga2::try_new_with_population_size(1)
            .expect_err("population size is too small");
        let _ = CrowdlessNsga2::try_new_with_population_size(MAX_POPULATION_SIZE + 1)
            .expect_err("population size exceeds the maximum");
        let ablation = CrowdlessNsga2::try_new_with_population_size(24).unwrap();
        assert_eq!(ablation.population_size(), 24);
        assert_eq!(ablation.generation(), 0);
        // The real sampler agrees on both bounds, which is what makes a paired
        // comparison configurable at every size.
        let _ = Nsga2::try_new_with_population_size(1).expect_err("population size is too small");
        let _ = Nsga2::try_new_with_population_size(MAX_POPULATION_SIZE + 1)
            .expect_err("population size exceeds the maximum");
    }
}
