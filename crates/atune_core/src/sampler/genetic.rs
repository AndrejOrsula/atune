//! The private machinery the population samplers share.
//!
//! [`Nsga2`](crate::sampler::Nsga2), [`Nsga3`](crate::sampler::Nsga3) and
//! [`Dehb`](crate::sampler::Dehb) each evolve a population of unit-hypercube
//! genomes through the sampler-state seam, and each needs the same handful of
//! pieces: the uniform initial genome, the bred-configuration admission guard,
//! the persisted [`Individual`] with its restore validation, and (for the two
//! NSGA variants) the knob sanitizers and the tournament-crossover-mutation
//! breeding step. One copy lives here so the samplers cannot drift apart; each
//! sampler keeps its own algorithm (ranking, survival, DE) and its own error
//! wording, which is passed in.

use crate::error::{Error, Result};
use crate::pareto::Point;
use crate::sampler::nsga2::variation::{GeneKind, binary_tournament, crossover, mutate};
use crate::space::{Assignment, Distribution, SpaceSchema};
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A fresh uniform-random unit vector in `[0, 1]^d`, drawing exactly one `f64`
/// per dimension.
pub(super) fn random_unit_vector(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f64> {
    (0..dim).map(|_| rng.random::<f64>()).collect()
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

/// Breeds one NSGA child from `elite`: a fresh uniform point while the elite is
/// empty, otherwise two binary-tournament parents crossed and mutated.
///
/// `fitness` turns the elite's points into the tournament's `(rank, crowding)`
/// vectors, indexed like `elite`; it draws no randomness, so the RNG stream is
/// the documented one — `d` draws for an initial individual; for a bred one, two
/// `random_range` per parent (four in all), then `d` crossover draws, then `2d`
/// mutation draws.
pub(super) fn breed(
    elite: &[Individual],
    space: &SpaceSchema,
    operators: Operators,
    rng: &mut ChaCha8Rng,
    fitness: impl FnOnce(&[Point<'_>]) -> (Vec<usize>, Vec<f64>),
) -> Vec<f64> {
    let dim = space.len();
    if elite.is_empty() {
        return random_unit_vector(rng, dim);
    }
    let points: Vec<Point<'_>> = elite
        .iter()
        .map(|individual| Point::new(&individual.values, &individual.constraints))
        .collect();
    let (ranks, crowding) = fitness(&points);

    let first = binary_tournament(&ranks, &crowding, rng);
    let second = binary_tournament(&ranks, &crowding, rng);
    let kinds = gene_kinds(space);
    let rate = operators.mutation_rate.unwrap_or_else(|| default_rate(dim));
    let parent_a = first
        .and_then(|index| elite.get(index))
        .map_or_else(|| vec![0.5; dim], |individual| individual.genes.clone());
    let parent_b = second
        .and_then(|index| elite.get(index))
        .map_or_else(|| parent_a.clone(), |individual| individual.genes.clone());

    let mut child = crossover(
        &parent_a,
        &parent_b,
        &kinds,
        operators.crossover_eta,
        operators.swapping_prob,
        rng,
    );
    mutate(&mut child, &kinds, operators.mutation_eta, rate, rng);
    child
}

// =========================================================================
// The persisted population (serialized through the sampler-state seam)
// =========================================================================

/// One member of an NSGA population: its genome and what it scored.
///
/// Only **evaluated** individuals are ever stored, so there is no `Option`
/// fitness to mean "not yet run" — and therefore no way for a non-finite value
/// to round-trip through JSON as `null` and silently change meaning.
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
pub(super) struct RestoredPopulation<'a> {
    /// The sampler's state kind, which prefixes every error message.
    pub(super) kind: &'static str,
    /// The generation length the blob was saved for.
    pub(super) population_size: usize,
    /// The genome length; `0` before the first sample.
    pub(super) dim: usize,
    /// The objective count; `0` before the first admission.
    pub(super) n_objectives: usize,
    /// The parent population.
    pub(super) elite: &'a [Individual],
    /// Children evaluated since the last generation closed.
    pub(super) offspring: &'a [Individual],
    /// The still-in-flight jobs, `trial number → genome`.
    pub(super) pending: &'a BTreeMap<u64, Vec<f64>>,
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
        let kind = self.kind;
        if self.population_size != live_population_size {
            return Err(Error::Sampler(format!(
                "{kind} state was saved for a population of {} but this sampler runs {}: reopen \
                 the study with the population size it was created with, or start a new study",
                self.population_size, live_population_size
            )));
        }
        if self.elite.len() > self.population_size || self.offspring.len() > self.population_size {
            return Err(Error::Sampler(format!(
                "{kind} state holds {} elite and {} offspring for a population of {}",
                self.elite.len(),
                self.offspring.len(),
                self.population_size
            )));
        }
        if self.pending.len() > self.max_pending {
            return Err(Error::Sampler(format!(
                "{kind} state holds {} in-flight jobs, above the {} cap",
                self.pending.len(),
                self.max_pending
            )));
        }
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
        for genes in self.pending.values() {
            check_genes(kind, genes, self.dim)?;
        }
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
