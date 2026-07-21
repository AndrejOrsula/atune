//! The live wiring behind one running trial.
//!
//! [`TrialCtx`](crate::objective::TrialCtx) is the *public* half of a running
//! trial; this module is the private half it is built on. Keeping the handles
//! here — rather than in [`objective`](crate::objective) — is what lets the
//! study loop grow its plumbing without touching the frozen public method
//! signatures an objective calls.

use crate::clock::Clock;
use crate::error::Result;
use crate::id::{StudyId, TrialId};
use crate::sampler::Sampler;
use crate::scheduler::Scheduler;
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::storage::Storage;
use crate::study::StudyView;
use std::collections::BTreeMap;

/// Everything a running trial needs beyond its own identity.
///
/// Borrowed from the [`Study`](crate::study::Study) that produced it, so a
/// context can never outlive the handles it talks to, and cheap to build: the
/// only owned pieces are the study snapshot and the trial's own bookkeeping.
pub(crate) struct TrialRuntime<'a> {
    /// The study this trial belongs to.
    ///
    /// Needed so checkpoint references can be keyed by
    /// [`checkpoint_scope`](crate::checkpoint::checkpoint_scope), which is a
    /// [`Scope::Named`](crate::storage::Scope::Named) slot per `(study, trial)`.
    pub(crate) study: StudyId,
    /// The backend every write goes to.
    pub(crate) storage: &'a dyn Storage,
    /// The sampler consulted for parameters the relative sample did not cover.
    pub(crate) sampler: &'a dyn Sampler,
    /// The scheduler consulted on every report.
    pub(crate) scheduler: &'a dyn Scheduler,
    /// The injected clock — the only source of time on this path.
    pub(crate) clock: &'a dyn Clock,
    /// The study snapshot taken at ask time, one sync per decision point.
    pub(crate) view: StudyView,
    /// The relative (joint) space the sample below was drawn from.
    pub(crate) space: SpaceSchema,
    /// The joint sample precomputed at ask time and already persisted.
    pub(crate) relative: Assignment,
    /// Parameters fixed by the trial's [`TrialTemplate`](crate::trial::TrialTemplate).
    ///
    /// They outrank everything else and are persisted (with their
    /// distribution) on the first suggest that names them.
    pub(crate) fixed: Assignment,
    /// What a suggest has resolved so far, for replay.
    pub(crate) resolved: Assignment,
    /// The distribution each resolved parameter was suggested with, for the
    /// repeat-suggest compatibility check.
    pub(crate) recorded: BTreeMap<String, Distribution>,
    /// Which retry attempt this trial is; `0` for a first attempt.
    pub(crate) attempt: u32,
    /// Set once a scheduler has answered [`Decision::Prune`](crate::scheduler::Decision::Prune).
    pub(crate) pruned: bool,
    /// Set once a scheduler has answered [`Decision::Pause`](crate::scheduler::Decision::Pause).
    ///
    /// Like [`pruned`](Self::pruned) this is authoritative regardless of whether
    /// the objective propagated the [`Error::TrialPaused`](crate::error::Error::TrialPaused)
    /// sentinel: the study loop records the trial [`Paused`](crate::trial::TrialState::Paused)
    /// on the strength of this flag.
    pub(crate) paused: bool,
    /// [`Fork`](crate::scheduler::Decision::Fork) requests a scheduler emitted
    /// from [`on_report`](crate::scheduler::Scheduler::on_report) during this
    /// trial.
    ///
    /// A fork does not stop the reporting trial, so these are buffered here and
    /// materialized into child trials by the study loop once the trial ends.
    pub(crate) forks: Vec<ForkRequest>,
    /// The checkpoint reference a forked child (its parent's) or a resumed trial
    /// (its own) starts from, resolved at ask time.
    ///
    /// `None` for an ordinary trial. Exposed to the objective through
    /// [`TrialCtx::parent_checkpoint`](crate::objective::TrialCtx::parent_checkpoint)
    /// and, for a subprocess trial, handed down as the
    /// [`ENV_CHECKPOINT`](crate::exec::ENV_CHECKPOINT) environment variable.
    pub(crate) parent_checkpoint: Option<String>,
    /// The current replicate of a multi-seed fan, if the study loop is driving
    /// one.
    ///
    /// When `Some`, the trial is being evaluated as one replicate of a
    /// [`SeedProtocol`](crate::seed_protocol::SeedProtocol) fan: the objective's
    /// seed comes from this replicate rather than from the trial, and reports
    /// are captured per replicate instead of being written onto the shared
    /// trial (whose intermediate stream is a fan of `k` runs, not one). `None`
    /// is the ordinary single-evaluation path, byte-for-byte unchanged.
    pub(crate) fan: Option<FanContext>,
    /// When `true`, `suggest` resolves parameters without writing them to
    /// storage.
    ///
    /// The final re-evaluation stage re-runs the objective against an
    /// already-finished trial's fixed configuration; that trial is immutable, so
    /// its parameters must be *read* (replayed from `fixed`) without any
    /// `write_params`. It is `false` on every ordinary trial, so the normal path
    /// still persists exactly one batch per trial.
    pub(crate) readonly_params: bool,
}

/// The live state of one replicate while a multi-seed fan is being evaluated.
///
/// The study loop sets this before each replicate run and drains its captured
/// reports afterwards; the objective reads its seed through
/// [`TrialCtx::replicate_seed`](crate::objective::TrialCtx::replicate_seed).
pub(crate) struct FanContext {
    /// Which replicate is currently being evaluated, `0`-based.
    pub(crate) replicate: u32,
    /// The seed this replicate runs under (common-random-numbers or independent,
    /// per the protocol's pairing).
    pub(crate) seed: u64,
    /// Intermediate reports captured during this replicate, keyed by step.
    pub(crate) captured: Vec<(u64, Vec<f64>)>,
}

/// A [`Fork`](crate::scheduler::Decision::Fork) a scheduler requested while a
/// trial was reporting.
///
/// Buffered on the [`TrialRuntime`] and drained by the study loop when the trial
/// ends: a fork does not stop the trial that reported it, so it is materialized
/// into a child trial afterwards rather than mid-evaluation.
#[derive(Debug, Clone)]
pub(crate) struct ForkRequest {
    /// The trial to copy the checkpoint and base parameters from.
    pub(crate) parent: TrialId,
    /// The parameters that differ from the parent's (an exploit-and-explore
    /// perturbation).
    pub(crate) mutation: Assignment,
}

/// The only value of a single-valued distribution.
///
/// Single-valued parameters skip sampling entirely (
/// so the loop needs the value without asking a sampler for it. Finite
/// supports answer from their grid; anything else falls back to the centre
/// coordinate, which [`Distribution::from_unit`] maps to the same point.
///
/// # Errors
///
/// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if `dist` is
/// malformed, propagated from [`Distribution::from_unit`].
pub(crate) fn sole_value(dist: &Distribution) -> Result<ParamValue> {
    match dist.grid_values().as_deref() {
        Some([only]) => Ok(*only),
        _ => dist.from_unit(0.5),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::sole_value;
    use crate::space::{Distribution, ParamValue};

    #[test]
    fn single_valued_supports_answer_without_a_sampler() {
        assert_eq!(
            sole_value(&Distribution::int(3, 3).unwrap()).unwrap(),
            ParamValue::I64(3)
        );
        assert_eq!(
            sole_value(&Distribution::cat_labels(["only"]).unwrap()).unwrap(),
            ParamValue::Cat(0)
        );
        // A degenerate continuous range has no grid, but still one value.
        assert_eq!(
            sole_value(&Distribution::float(2.5, 2.5).unwrap()).unwrap(),
            ParamValue::F64(2.5)
        );
    }
}
