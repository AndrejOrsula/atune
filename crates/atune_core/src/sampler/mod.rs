//! The sampler seam: how a trial's parameters are chosen.
//!
//! # Deliberate divergences from prior art
//!
//! Every one of these is a fix for something that hurt in a framework we
//! looked at:
//!
//! - **Fallible everywhere.** Sampling returns [`Result`]. An infallible
//!   `sample()` forces implementations to panic when a space is exhausted or a
//!   numeric decomposition fails, and a panicking sampler takes the whole
//!   study down.
//! - **Joint-space aware.** [`Sampler::sample_relative`] receives the entire
//!   relative space at once, so a sampler can model correlations between
//!   parameters. A strictly per-parameter API cannot express that, no matter
//!   how good the sampler is.
//! - **State is data, not object innards.** [`Sampler::state`] returns a
//!   serializable [`StateBlob`] that the framework persists. No pickled
//!   objects, no in-instance caches that quietly break multi-process runs.
//! - **Pending trials are always visible.** [`StudyView::running`] exposes
//!   in-flight trials to every sampler, so constant-liar and qEI-style
//!   repulsion is possible without each sampler plumbing its own bookkeeping.
//! - **Seeds are handed in, not taken.** The framework precomputes
//!   [`TrialMeta::sampler_seed`]; a stateless sampler that seeds
//!   [`ChaCha8Rng`](rand_chacha::ChaCha8Rng) from it is deterministic per
//!  trial number by construction.
//!
//! # The built-in samplers
//!
//! | Sampler | Chooses | Keyed on | Determinism |
//! |---|---|---|---|
//! | [`Random`] | uniformly over each support, independently | `(sampler seed, parameter name)` | strongest (stateless) |
//! | [`Grid`] | every point of a finite space, once each | the trial number | strongest (stateless) |
//! | [`Qmc`] | a low-discrepancy Sobol point, filling space evenly | the trial number | strongest (stateless) |
//! | [`Tpe`] | the point a learned density ratio prefers | the history it is shown | single-worker + replay |
//!
//! [`Random`], [`Grid`] and [`Qmc`] are **stateless**: their draw is a pure
//! function of the trial number and the space, so they carry the strongest
//! determinism promise the framework offers.
//! `Random` never draws sequentially from one per-trial RNG —
//! each parameter gets its own stream, derived with
//! [`seed_for_name`](crate::seed::seed_for_name), so a value is stable when the
//! search space gains, loses or reorders a parameter, and
//! [`Sampler::sample_relative`] and [`Sampler::sample_independent`] agree by
//! construction.
//!
//! [`Tpe`] is **history-dependent** — it learns from completed and pending
//! trials — so it deliberately does *not* get trial-number determinism under parallelism. It
//! keeps no hidden mutable state (everything is recomputed from the
//! [`StudyView`] each decision), which buys it single-worker determinism plus
//! replayability instead; its own documentation states this precisely.
//!
//! # Status
//!
//! The trait is frozen. Besides `Random` and `Grid`, this module provides the
//! history-dependent [`Tpe`] and the quasi-random [`Qmc`].

mod grid;
mod qmc;
mod random;
mod tpe;

pub use grid::Grid;
pub use qmc::{Qmc, SOBOL_DIMENSIONS};
pub use random::Random;
pub use tpe::Tpe;

use crate::error::Result;
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::storage::StateBlob;
use crate::study::StudyView;
use crate::trial::TrialMeta;

/// Sampler state as the framework persists it.
///
/// An alias rather than a distinct type: sampler state and scheduler state are
/// the same kind of thing — a typed, versioned blob in a
/// [`Scope`](crate::storage::Scope).
pub type SamplerState = StateBlob;

/// Chooses parameter values for a trial.
///
/// Object-safe and `Send + Sync`: a study holds `Arc<dyn Sampler>` and calls
/// it from every worker thread. Implementations must therefore keep any
/// interior mutability behind a lock — and prefer, where possible, to be
/// stateless and derive everything from
/// [`TrialMeta::sampler_seed`](crate::trial::TrialMeta::sampler_seed).
///
/// # Determinism
///
/// A *stateless* sampler must produce, for a given `(study seed, trial
/// number, space)`, the same assignment on every machine, in every thread, in
/// every completion order. History-dependent samplers (TPE and later) cannot
/// promise that under parallelism; they promise single-worker determinism plus
/// replay, and **must say so in their own documentation**.
pub trait Sampler: Send + Sync {
    /// Determines the joint space to sample in one shot for this trial.
    ///
    /// When the study declares a static [`SpaceSchema`], the answer is
    /// normally that schema. Define-by-run studies infer it from history
    /// instead — which is why this can fail.
    ///
    /// Returning an empty schema is legal and means "sample everything
    /// independently".
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`](crate::error::Error::Sampler) if the space cannot be
    /// inferred.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema>;

    /// Samples the joint space for a trial.
    ///
    /// The returned assignment must bind every parameter in `space` and
    /// nothing else; each value must lie in its declared support.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`](crate::error::Error::Sampler) on failure;
    /// [`Error::SpaceExhausted`](crate::error::Error::SpaceExhausted) when an
    /// exhaustive sampler has handed out every configuration.
    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment>;

    /// Samples one parameter that the relative space did not cover.
    ///
    /// This is the fallback for define-by-run code that suggests a parameter
    /// nobody has seen before.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`](crate::error::Error::Sampler) on failure.
    fn sample_independent(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue>;

    /// Called once a trial reaches a terminal state.
    ///
    /// History-dependent samplers update their model here. The default does
    /// nothing, which is correct for every stateless sampler.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`](crate::error::Error::Sampler) on failure. A failure
    /// here does not fail the trial.
    fn after_trial(&self, study: &StudyView, trial: &crate::trial::FrozenTrial) -> Result<()> {
        let _ = (study, trial);
        Ok(())
    }

    /// The sampler's persistable state, if it has any.
    ///
    /// The framework writes it to [`Scope::Sampler`](crate::storage::Scope) so
    /// that another process can pick the study up. Stateless samplers return
    /// `None`, which is the default.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`](crate::error::Error::Sampler) if the state cannot be
    /// serialized.
    fn state(&self) -> Result<Option<SamplerState>> {
        Ok(None)
    }

    /// Reseeds the sampler.
    ///
    /// Needed for the parallel-worker case, where two workers must not draw
    /// the same auxiliary randomness. Per-trial sampling seeds arrive through
    /// [`TrialMeta`] instead and are unaffected by this call.
    fn reseed(&self, seed: u64);
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::{Sampler, SamplerState};
    use crate::error::Result;
    use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
    use crate::study::StudyView;
    use crate::trial::TrialMeta;

    /// A do-nothing sampler, present only to prove the seam is implementable
    /// and object-safe with the documented defaults.
    #[derive(Debug)]
    struct NullSampler;

    impl Sampler for NullSampler {
        fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
            Ok(SpaceSchema::empty())
        }

        fn sample_relative(
            &self,
            _study: &StudyView,
            _trial: &TrialMeta,
            _space: &SpaceSchema,
        ) -> Result<Assignment> {
            Ok(Assignment::new())
        }

        fn sample_independent(
            &self,
            _study: &StudyView,
            _trial: &TrialMeta,
            _name: &str,
            dist: &Distribution,
        ) -> Result<ParamValue> {
            dist.from_unit(0.0)
        }

        fn reseed(&self, _seed: u64) {}
    }

    #[test]
    fn the_seam_is_object_safe_and_defaults_are_inert() {
        let sampler: std::sync::Arc<dyn Sampler> = std::sync::Arc::new(NullSampler);
        let view = StudyView::new(crate::id::StudyId::new(0), vec![], None);
        assert!(sampler.infer_relative_space(&view).unwrap().is_empty());
        let state: Option<SamplerState> = sampler.state().unwrap();
        assert!(state.is_none(), "stateless samplers persist nothing");
        sampler.reseed(1);
    }
}
