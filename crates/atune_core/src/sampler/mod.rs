//! The sampler seam: how a trial's parameters are chosen.
//!
//! # Deliberate divergences from prior art
//!
//! Every one of these is a fix for something that hurt in a framework we
//! looked at:
//!
//! - **Fallible everywhere.** Sampling returns
//!   [`Result`]. An infallible `sample()` forces
//!   implementations to panic when a space is exhausted or a numeric
//!   decomposition fails, and a panicking sampler takes the whole study down.
//! - **Joint-space aware.** [`Sampler::sample_relative`] receives the entire
//!   relative space at once, so a sampler can model correlations between
//!   parameters. A strictly per-parameter API cannot express that, no matter
//!   how good the sampler is.
//! - **State is data, not object innards.** [`Sampler::state`] returns a
//!   serializable [`StateBlob`](crate::storage::StateBlob) that the framework
//!   persists. No pickled objects, no in-instance caches that quietly break
//!   multi-process runs.
//! - **Pending trials are always visible.**
//!   [`StudyView::running`](crate::study::StudyView::running) exposes
//!   in-flight trials to every sampler, so constant-liar and qEI-style
//!   repulsion is possible without each sampler plumbing its own bookkeeping.
//! - **Seeds are handed in, not taken.** The framework precomputes
//!   [`TrialMeta::sampler_seed`](crate::trial::TrialMeta::sampler_seed); a stateless sampler that seeds
//!   [`ChaCha8Rng`](rand_chacha::ChaCha8Rng) from it is deterministic per
//!   trial number by construction.
//!
//! # The built-in samplers
//!
//! | Sampler | Chooses | Keyed on | Determinism |
//! |---|---|---|---|
//! | [`Random`] | uniformly over each support, independently | `(sampler seed, parameter name)` | strongest (stateless) |
//! | [`Grid`] | every point of a finite space, once each | the trial number | strongest (stateless) |
//! | [`Qmc`] | a low-discrepancy Sobol (default) or Halton point, filling space evenly | the trial number | strongest (stateless) |
//! | [`Tpe`] | the point a learned density ratio prefers | the history it is shown | single-worker + replay |
//! | [`Dehb`] | a differential-evolution child of a per-fidelity population | the DE state it carries | single-worker + replay |
//! | [`Nsga2`] | a crossover-and-mutation child of a Pareto-ranked population | the population it carries | single-worker + replay |
//! | [`Nsga3`] | an NSGA-II child, kept by reference-direction survival | the population it carries | single-worker + replay |
//!
//! [`Random`], [`Grid`] and [`Qmc`] are **stateless**: their draw is a pure
//! function of the trial number and the space, so they carry the strongest
//! promise the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)
//! offers. `Random` never draws sequentially from one per-trial RNG —
//! each parameter gets its own stream, derived with
//! [`seed_for_name`](crate::seed::seed_for_name), so a value is stable when the
//! search space gains, loses or reorders a parameter, and
//! [`Sampler::sample_relative`] and [`Sampler::sample_independent`] agree by
//! construction.
//!
//! [`Tpe`] is **history-dependent** — it learns from completed and pending
//! trials — so it deliberately does *not* get trial-number determinism under parallelism. It
//! keeps no hidden mutable state (everything is recomputed from the
//! [`StudyView`](crate::study::StudyView) each decision), which buys it single-worker determinism plus
//! replayability instead; its own documentation states this precisely.
//!
//! [`Dehb`] is the first genuinely **stateful** sampler: it carries DE
//! populations, one per multi-fidelity budget, that cannot be recomputed from
//! history — so it is the first real consumer of the sampler-state seam
//! ([`state`](Sampler::state)/[`restore_state`](Sampler::restore_state)), and a
//! study reopened from storage continues with the exact populations it left.
//! Like [`Tpe`] it is single-worker deterministic and parallel-replayable.
//!
//! [`Nsga2`] is the general **multi-objective** sampler: it carries a Pareto-ranked
//! population, ranks it by non-domination and crowding distance
//! ([`pareto`](crate::pareto)), and answers the question
//! [`StudyView::best`](crate::study::StudyView::best) deliberately refuses for a
//! multi-objective study. Like [`Dehb`] it is stateful, single-worker
//! deterministic and parallel-replayable.
//!
//! [`Nsga3`] is its **many-objective** counterpart: it breeds the same way but
//! replaces crowding distance with survival along reference directions, which
//! keeps a population spread where, beyond three objectives, nearly every
//! solution is non-dominated. It carries the same promises as [`Nsga2`].

use crate::error::{Error, Result};
use crate::space::{Assignment, SpaceSchema};
use crate::trial::TrialMeta;

mod api;

pub use api::{Sampler, SamplerState};

pub mod dehb;
mod genetic;
mod grid;
pub mod nsga2;
pub mod nsga3;
mod qmc;
mod random;
pub(crate) mod tpe;

pub use dehb::{DEFAULT_CROSSOVER_PROB, DEFAULT_MUTATION_FACTOR, Dehb, MAX_TOTAL_POP_SIZE};
pub use grid::Grid;
pub use nsga2::{
    DEFAULT_CROSSOVER_ETA, DEFAULT_MUTATION_ETA, DEFAULT_POPULATION_SIZE, DEFAULT_SWAPPING_PROB,
    MAX_POPULATION_SIZE, MIN_POPULATION_SIZE, Nsga2,
};
pub use nsga3::{DEFAULT_DIVIDING_PARAMETER, MAX_REFERENCE_POINTS, Nsga3};
pub use qmc::{HALTON_DIMENSIONS, Qmc, QmcSequence, SOBOL_DIMENSIONS, SOBOL_POINTS};
pub use random::Random;
pub use tpe::Tpe;

/// Draws each parameter uniformly, keyed by the trial seed and parameter name.
pub(crate) fn sample_uniform_space(trial: &TrialMeta, space: &SpaceSchema) -> Result<Assignment> {
    let mut assignment = Assignment::new();
    for spec in space {
        let value = Random::new().draw(trial.sampler_seed, spec.name(), spec.distribution())?;
        assignment.insert(spec.name(), value);
    }
    Ok(assignment)
}

/// Clamps a finite probability into `[0.0, 1.0]`, returning
/// `non_finite_fallback` when `value` is `NaN` or infinite.
#[must_use]
pub(crate) fn clamp_finite_probability(value: f64, non_finite_fallback: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        non_finite_fallback
    }
}

/// Refuses to record a new in-flight trial when a sampler's pending map has
/// reached `max`.
///
/// # Errors
///
/// [`Error::Backpressure`] when `pending_len >= max` and the trial is not
/// already in the pending map.
pub(crate) fn check_pending_capacity(
    pending_len: usize,
    trial_already_pending: bool,
    max: usize,
    algorithm: &str,
    item: &str,
) -> Result<()> {
    if pending_len >= max && !trial_already_pending {
        return Err(Error::Backpressure(format!(
            "{algorithm} already holds {max} in-flight {item}; finish or fail some \
             before asking for more"
        )));
    }
    Ok(())
}
