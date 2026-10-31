use crate::error::{Error, Result};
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
    /// [`Error::Sampler`] if the space cannot be
    /// inferred.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema>;

    /// Samples the joint space for a trial.
    ///
    /// The returned assignment must bind every parameter in `space` and
    /// nothing else; each value must lie in its declared support.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] on failure;
    /// [`Error::SpaceExhausted`] when an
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
    /// [`Error::Sampler`] on failure.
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
    /// This runs inside the study's finalization, so it must not wait on the
    /// study's workers: not on a
    /// [`Study::optimize`](crate::study::Study::optimize) of the same study
    /// (for example by joining the thread running it), whose `ask` is refused
    /// with backpressure until this returns and retries rather than fails,
    /// and not on a thread using one of the study's live
    /// [`TrialCtx`](crate::objective::TrialCtx) values, whose suggest and
    /// report calls wait until this returns. Either way neither ever finishes.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] on failure. A failure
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
    /// [`Error::Sampler`] if the state cannot be
    /// serialized.
    fn state(&self) -> Result<Option<SamplerState>> {
        Ok(None)
    }

    /// Whether this sampler enumerates a snapshot of the space it was
    /// constructed with, rather than the space each ask presents.
    ///
    /// The sampler states this itself because it is not observable from the
    /// outside: a snapshotting sampler has `state() == None` yet still cannot
    /// honour a growing bound — the snapshot's cardinality would change
    /// underneath the enumeration. A study that declares an open search space
    /// refuses such a sampler at `create`. The default is `false`, which is
    /// correct for every sampler that asks the space it is handed.
    fn snapshots_space(&self) -> bool {
        false
    }

    /// Whether this sampler reads [`FrozenTrial::constraints`] on the views it
    /// is asked with.
    ///
    /// Constraint values live in a per-trial state blob, not on the trial
    /// record, so a view synced from storage carries none. A sampler that
    /// returns `true` has the study attach them to every completed and pruned
    /// trial of its ask-time view, at the cost of one state read per newly
    /// synced finished trial. The default is `false`: the view stays raw and
    /// the sampler pays nothing. [`after_trial`](Sampler::after_trial) receives
    /// the finishing trial's constraints either way.
    ///
    /// [`FrozenTrial::constraints`]: crate::trial::FrozenTrial::constraints
    fn reads_constraints(&self) -> bool {
        false
    }

    /// Restores a sampler from a previously [persisted](Sampler::state) blob.
    ///
    /// The framework calls this **once**, when a study is constructed or
    /// resumed, before any sampling: it reads
    /// [`Scope::Sampler`](crate::storage::Scope) and, if a blob is present,
    /// hands it here so a stateful sampler continues from exactly where the last
    /// handle left off. A stateful sampler holds its state behind interior
    /// mutability (as [`Patient`](crate::scheduler::Patient) and the Wilcoxon
    /// machinery already do), so `&self` is enough to overwrite it.
    ///
    /// The default rejects a blob: stateless samplers persist nothing, so a
    /// blob here belongs to a different sampler or an incompatible prior
    /// implementation. Silently accepting it would make an algorithm switch
    /// look like a successful resume. A stateful sampler overrides both methods
    /// together, and the pair must round-trip **exactly** — a study torn down
    /// and resumed must reproduce, bit for bit, what a never-closed study would
    /// have sampled next.
    ///
    /// # Errors
    ///
    /// [`Error::Incompatible`] if the
    /// default restore receives a blob; [`Error::Sampler`]
    /// if an overriding implementation cannot decode it.
    fn restore_state(&self, blob: &SamplerState) -> Result<()> {
        Err(Error::Incompatible {
            param: "sampler state".into(),
            reason: format!(
                "stateless sampler cannot restore `{}` v{}",
                blob.kind, blob.version
            ),
        })
    }

    /// Reseeds the sampler.
    ///
    /// Needed for the parallel-worker case, where two workers must not draw
    /// the same auxiliary randomness. Per-trial sampling seeds arrive through
    /// [`TrialMeta`] instead and are unaffected by this call.
    fn reseed(&self, seed: u64);
}

#[cfg(test)]
mod tests {
    use super::{Sampler, SamplerState};
    use crate::error::Result;
    use crate::sampler::Random;
    use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
    use crate::study::StudyView;
    use crate::trial::TrialMeta;

    /// A do-nothing sampler, present only to prove the seam is implementable
    /// and object-safe with the documented defaults.
    #[derive(Debug)]
    struct NullSampler;

    impl Sampler for NullSampler {
        fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
            Ok(SpaceSchema::new())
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
        // A state-less sampler must not silently accept state from another
        // algorithm. That would make a sampler switch look like a valid resume.
        assert!(matches!(
            sampler.restore_state(&crate::storage::StateBlob::new(
                "another-sampler",
                1,
                serde_json::json!({}),
            )),
            Err(crate::error::Error::Incompatible { .. })
        ));
        sampler.reseed(1);
    }

    #[test]
    fn random_rejects_foreign_state() {
        let sampler = Random::new();
        assert!(sampler.state().unwrap().is_none());
        assert!(matches!(
            sampler.restore_state(&crate::storage::StateBlob::new(
                "stateful-sampler",
                1,
                serde_json::json!({ "generation": 3 }),
            )),
            Err(crate::error::Error::Incompatible { .. })
        ));
    }
}
