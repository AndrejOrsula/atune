//! The sampler interface: how a trial's parameters are chosen.
//!
//! <a id="deliberate-divergences-from-prior-art"></a>
//!
//! # Interface
//!
//! Sampling errors are explicit. The interface supports joint spaces and
//! persists algorithm state in typed, versioned blobs.
//!
//! # The built-in samplers
//!
//! | Sampler | Chooses | Keyed on | Determinism |
//! |---|---|---|---|
//! | [`Random`] | uniformly over each support, independently | `(sampler seed, parameter name)` | stateless |
//! | [`Grid`] | every point of a finite space, once each | the trial number | stateless |
//! | [`Qmc`] | a low-discrepancy Sobol (default) or Halton point, filling space evenly | the trial number | stateless |
//! | [`Tpe`] | the point a learned density ratio prefers | the history it is shown | single-worker + replay |
//! | [`Dehb`] | a differential-evolution child of a per-fidelity population | the DE state it carries | single-worker + replay |
//! | [`Nsga2`] | a crossover-and-mutation child of a Pareto-ranked population | the population it carries | single-worker + replay |
//! | [`Nsga3`] | an NSGA-II child, kept by reference-direction survival | the population it carries | single-worker + replay |
//!
//! [`Random`], [`Grid`], and [`Qmc`] are stateless: their draws depend on the
//! trial number and space. `Random` derives a separate stream for each
//! parameter with [`seed_for_name`](crate::seed::seed_for_name), so adding,
//! removing, or reordering other parameters does not change its value. Its
//! relative and independent sampling paths produce the same draw per parameter.
//!
//! [`Tpe`] is history-dependent. With one worker it is deterministic; in
//! parallel studies, completion order can change its choices. The recorded
//! history is replayable.
//!
//! [`Dehb`] persists its per-budget differential-evolution populations, so a
//! resumed study continues from them. Like [`Tpe`], it is
//! deterministic with one worker and replayable from history.
//!
//! [`Nsga2`] ranks a saved population by non-domination and crowding distance
//! ([`pareto`](crate::pareto)). It is deterministic with one worker and
//! replayable from history.
//!
//! [`Nsga3`] uses reference-direction survival to maintain diversity across
//! many objectives. It has the same determinism guarantees as [`Nsga2`].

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
