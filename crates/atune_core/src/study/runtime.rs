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
    /// The resource **step** the [`parent_checkpoint`](Self::parent_checkpoint)
    /// was recorded at, resolved from the same `(step, reference)` pair at ask
    /// time.
    ///
    /// `Some(step)` alongside every `Some(parent_checkpoint)` (a fork child reads
    /// its parent's latest step; a resumed trial reads its own), and `None`
    /// whenever `parent_checkpoint` is `None`. It is what lets a resuming
    /// objective **continue** the resource axis — reporting at
    /// `step + progress` rather than restarting at zero and colliding with a rung
    /// cohort it has already outgrown — through
    /// [`TrialCtx::parent_step`](crate::objective::TrialCtx::parent_step).
    pub(crate) parent_step: Option<u64>,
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
    /// Set by the study the first time **any** trial of it records constraint
    /// values.
    ///
    /// The gate that keeps constrained studies free for everybody else: the
    /// study loop only reads a finishing trial's constraint blob when this says
    /// one may exist, so an ordinary study pays no extra storage read per trial
    /// (the same shape as the `protocol.fans()` gate on the replicate fan). It
    /// is a `&AtomicBool` because a context is handed out per trial while the
    /// flag belongs to the study, and several worker threads may set it at once.
    pub(crate) constraints_recorded: &'a std::sync::atomic::AtomicBool,
    /// What this context is allowed to record about its trial.
    pub(crate) writes: WriteScope,
}

/// How much of a trial a running context may write.
///
/// Three states rather than two independent flags, because two of the three
/// combinations are meaningful and the fourth is not: a context either owns its
/// trial completely, owns everything *except* the already-settled parameters, or
/// owns nothing at all. Conflating the last two — the shape a first attempt at
/// this took — silently stops a **resumed** trial from recording its constraints
/// and its checkpoint, which it must be able to do: it is a live trial that has
/// not recorded them yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WriteScope {
    /// An ordinary trial: everything it records is persisted.
    Full,
    /// A **resumed** trial: its parameters were written when it was first asked,
    /// so `suggest` replays them from `fixed` without a redundant
    /// `write_params`. Everything else — intermediate reports, constraints,
    /// checkpoints — is recorded normally.
    ParamsSettled,
    /// A replay of a **finished** trial: nothing may be written onto it.
    ///
    /// Set only by the held-out re-evaluation stage
    /// ([`Study::reevaluate`](crate::study::Study::reevaluate)), which re-runs
    /// the objective over an already-finished trial's fixed configuration under
    /// the test seeds. Finished trials are immutable, so
    /// [`record_constraints`](crate::objective::TrialCtx::record_constraints) and
    /// [`record_checkpoint`](crate::objective::TrialCtx::record_checkpoint) are
    /// no-ops there: a test replicate that overwrote the trial's tune-stage
    /// constraints would change which trials
    /// [`Study::pareto_front`](crate::study::Study::pareto_front) reports, and one
    /// that overwrote its checkpoint reference would point a later fork at a
    /// **test-seed** run directory.
    FinishedReplay,
}

impl TrialRuntime<'_> {
    /// Whether `suggest` must resolve a parameter without persisting it.
    pub(crate) const fn params_are_settled(&self) -> bool {
        !matches!(self.writes, WriteScope::Full)
    }

    /// Whether nothing at all may be recorded onto this trial.
    pub(crate) const fn trial_is_immutable(&self) -> bool {
        matches!(self.writes, WriteScope::FinishedReplay)
    }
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
    /// The constraint values *this replicate* recorded, if it recorded any.
    ///
    /// Captured per replicate for the same reason `captured` is: the trial's one
    /// constraint slot is shared by all `k` runs, so writing each replicate's
    /// values straight to it would leave the trial carrying whichever replicate
    /// happened to run last — and a configuration that violated on two seeds out
    /// of three would be ranked feasible. The study loop drains this after each
    /// replicate and stores the componentwise worst
    /// ([`worst_constraints`](crate::pareto::worst_constraints)) as the trial's
    /// values, keeping the per-replicate vectors on the fan.
    pub(crate) constraints: Option<Vec<f64>>,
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
