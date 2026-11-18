//! Trials: state, snapshots, handles and deltas.
//!
//! A trial is one evaluation of one configuration. Its life is a small state
//! machine — the guide walks it in [Studies and
//! trials](https://andrejorsula.github.io/atune/latest/concepts/study-and-trial/):
//!
//! ```text
//! Waiting ──ask──► Running ──tell──► Complete
//!                    │ ├──report──► (intermediate values, heartbeat)
//!                    │ ├──scheduler──► Pruned | Paused ──resume──► Running
//!                    └──panic/err──► Failed { error, retries }
//! ```
//!
//! Three rules matter beyond the diagram:
//!
//! - **Finished trials are immutable.** `Complete`, `Pruned` and `Failed` are
//!   terminal; storage rejects writes to them.
//! - **A pruned trial adopts its last intermediate value** as its objective
//!   value ([`FrozenTrial::objective_value`]). ASHA's correctness depends on
//!   it.
//! - **Failed trials are invisible to samplers** but their record, parameters
//!   and error text survive. Losing them (as some prior art does) throws away
//!   the most interesting data a tuning run produces.

use crate::attrs::UserAttrs;
use crate::error::Result;
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::seed::Stream;
use crate::seed_protocol::ReplicateResult;
use crate::space::{Assignment, Distribution};
use crate::{error, seed};
use core::fmt;
use core::fmt::{Display, Formatter};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Where a trial is in its life cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TrialState {
    /// Created, not yet picked up by a worker.
    Waiting,
    /// A worker is evaluating it.
    Running,
    /// Suspended by a scheduler, with a checkpoint reference; may resume.
    ///
    /// Legal in the state machine from the start, so that storage backends
    /// and journal formats needed no breaking change when pausing schedulers
    /// arrived.
    Paused,
    /// Finished successfully; `values` hold the objective.
    Complete,
    /// Stopped early by a scheduler; the last intermediate value is the
    /// objective.
    Pruned,
    /// Stopped by an error; `error` holds the reason.
    Failed,
}

impl TrialState {
    /// The stable lowercase spelling, such as `"complete"` or `"pruned"`.
    ///
    /// Storage text columns, the Python API, and the CLI reports all use this
    /// spelling, so it is written out here rather than derived from `Debug`:
    /// a change to an unrelated derive must not be able to rewrite it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Waiting => "waiting",
            Self::Running => "running",
            Self::Paused => "paused",
            Self::Complete => "complete",
            Self::Pruned => "pruned",
            Self::Failed => "failed",
        }
    }

    /// `true` for the terminal states: `Complete`, `Pruned`, `Failed`.
    ///
    /// Finished trials are immutable.
    #[must_use]
    pub const fn is_finished(self) -> bool {
        matches!(self, Self::Complete | Self::Pruned | Self::Failed)
    }

    /// `true` if a worker is expected to be making progress on the trial.
    ///
    /// `Paused` counts as *active but not progressing*: it is not finished and
    /// it still owns its checkpoint, so it is not `is_active`.
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Running)
    }

    /// Whether `self -> next` is a legal transition.
    ///
    /// | From | To |
    /// |---|---|
    /// | `Waiting` | `Running`, `Failed` |
    /// | `Running` | `Complete`, `Pruned`, `Paused`, `Failed`, `Waiting` |
    /// | `Paused` | `Running`, `Pruned`, `Failed` |
    /// | terminal | — |
    ///
    /// `Running -> Waiting` is legal but unused in-tree: stale-worker fail-over
    /// ([`fail_over_stale`](crate::storage::failover::fail_over_stale)) moves the
    /// trial to `Failed` and, when the policy requeues, creates a replacement
    /// trial instead of returning the original to the pool. A transition to
    /// the same state is never legal — the caller has already lost the race
    /// (see [`Storage::try_transition`](crate::storage::Storage::try_transition)).
    #[must_use]
    pub const fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Waiting, Self::Running | Self::Failed)
                | (
                    Self::Running,
                    Self::Complete | Self::Pruned | Self::Paused | Self::Failed | Self::Waiting,
                )
                | (Self::Paused, Self::Running | Self::Pruned | Self::Failed)
        )
    }
}

/// Writes [`as_str`](TrialState::as_str).
impl Display for TrialState {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

/// One intermediate report recorded on a [`FrozenTrial`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "(u64, Vec<f64>)", into = "(u64, Vec<f64>)")]
pub struct Intermediate {
    /// The resource step of the report.
    pub step: u64,
    /// The objective values reported at `step`.
    pub values: Vec<f64>,
}

impl From<(u64, Vec<f64>)> for Intermediate {
    fn from((step, values): (u64, Vec<f64>)) -> Self {
        Self { step, values }
    }
}

impl From<Intermediate> for (u64, Vec<f64>) {
    fn from(intermediate: Intermediate) -> Self {
        (intermediate.step, intermediate.values)
    }
}

/// The immutable snapshot of a trial.
///
/// This is what storage hands to samplers, schedulers and the study view. It
/// is a value: cloning one and holding it while other workers advance the
/// study is safe and is the intended usage.
///
/// Objective values are a `Vec<f64>` from day one — [multi-objective is not a
/// later bolt-on](https://andrejorsula.github.io/atune/latest/howto/multi-objective-and-constraints/)
/// — and neither are intermediate
/// values, which are keyed by the study's declared
/// [`ResourceUnit`](crate::study::ResourceUnit).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrozenTrial {
    /// Storage-global identity.
    pub id: TrialId,
    /// Per-study ordinal; the determinism key (see [`crate::id`]).
    pub number: TrialNumber,
    /// The owning study.
    pub study: StudyId,
    /// Life-cycle state.
    pub state: TrialState,
    /// The sampled parameters, sorted by name.
    pub params: Assignment,
    /// The distribution each parameter was sampled from, as recorded at
    /// sampling time. Kept per trial because a define-by-run space may drift
    /// between trials.
    pub distributions: BTreeMap<String, Distribution>,
    /// The final objective values, once known.
    pub values: Option<Vec<f64>>,
    /// Intermediate reports, in report order.
    pub intermediates: Vec<Intermediate>,
    /// Creation time, from the study's [`Clock`](crate::clock::Clock).
    pub created_at_millis: u64,
    /// Completion time, once finished.
    pub finished_at_millis: Option<u64>,
    /// Last heartbeat; used to detect a dead worker.
    pub heartbeat_millis: Option<u64>,
    /// How many times this trial has been retried.
    ///
    /// Written by the fail-over path, not by the study loop. When a policy
    /// requeues a trial it took from a dead worker, the
    /// [`ReplacementSpec`](crate::storage::ReplacementSpec) handed to the
    /// finalization outbox carries the failed trial's count plus one, and the
    /// backend stamps that onto the replacement it creates. A trial nobody
    /// failed over therefore reads `0`, and all backends agree.
    ///
    /// This is only the *count*. Which trial replaced which, and why, is
    /// recorded by the study loop as typed state — see
    /// [`RetryRecord`](crate::study::RetryRecord).
    pub retries: u32,
    /// Why the trial failed, if it did. Preserved for failed trials on
    /// purpose. Written through
    /// [`Storage::set_error`](crate::storage::Storage::set_error).
    pub error: Option<String>,
    /// The worker that owns (or last owned) the trial.
    ///
    /// **Ownership moves with the transition into
    /// [`Running`](TrialState::Running).** Whoever starts a trial — or restarts
    /// one after a fail-over — is stamped here, and a worker that merely
    /// *adjudicates* somebody else's stale trial is not, which is what stops a
    /// sweeping process from being recorded as the owner of every trial it
    /// failed over.
    /// [`TrialLifecycleStorage::claim`](crate::storage::TrialLifecycleStorage::claim)
    /// stamps the claimant for the same reason. A backend that has a worker
    /// identity also stamps it at creation, so a freshly created trial names the
    /// process that created it rather than reading `None`.
    ///
    /// **It is not a cross-backend invariant**, because that identity belongs to
    /// the *handle* rather than to the history:
    /// [`JournalStorage`](crate::storage::JournalStorage) takes it from
    /// [`JournalOptions::worker`](crate::storage::JournalOptions::worker) and
    /// `atune::storage::SqliteStorage` from `SqliteOptions::worker`, while
    /// [`MemStorage`](crate::storage::MemStorage) has no identity at all — every
    /// handle to it is the same process — so it stamps only the claim, and a
    /// trial it created but never leased stays `None`. One sequence of
    /// operations replayed against two backends may therefore differ here
    /// legitimately, which is why the differential suites blank the field before
    /// comparing records.
    pub worker: Option<WorkerId>,
    /// The trial this one was forked from, copied verbatim from the
    /// [`TrialTemplate`] it was created with.
    ///
    /// Purely **descriptive**: nothing samples from it or filters on it. It
    /// exists because PBT-style lineage has to be recorded when the child is
    /// created, and the journal format would otherwise have had to change to
    /// grow the field later.
    pub parent: Option<TrialId>,
    /// The per-seed sub-results of a [multi-seed
    /// fan](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/).
    ///
    /// A trial run under a [`SeedProtocol`](crate::seed_protocol::SeedProtocol)
    /// with a fan width above one evaluates the *same* configuration under
    /// several seeds; each replicate carries its index, its seed and its own
    /// objective value(s). The trial-level [`values`](FrozenTrial::values) is
    /// the [`Aggregate`](crate::seed_protocol::Aggregate) over these — the one
    /// number the sampler ranks — while the per-seed values are kept here and
    /// never lost to aggregation.
    ///
    /// **The authoritative fan lives in a per-trial state blob** — the frozen
    /// [`Storage`](crate::storage::Storage) trait has no method to write it onto
    /// the record, so the study loop persists it with
    /// [`put_state`](crate::storage::Storage::put_state) on the independently
    /// keyed [`fan_scope`](crate::seed_protocol::fan_scope) (blob kind
    /// [`FAN_BLOB_KIND`](crate::seed_protocol::FAN_BLOB_KIND)). This field is
    /// therefore **empty** on a snapshot read straight from storage — the
    /// sampler's hot path pays nothing for it and needs only the aggregate — and
    /// is filled on demand by the fan-aware readers on
    /// [`Study`](crate::study::Study) (see
    /// [`Study::trial_fan`](crate::study::Study::trial_fan)). It is data, not the
    /// trait: it round-trips through serde and defaults to empty, so a trial
    /// written before the protocol existed reads back as a single implicit
    /// replicate (an empty fan).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replicates: Vec<ReplicateResult>,
    /// The typed constraint values the trial recorded, if any — see
    /// [Constraints](https://andrejorsula.github.io/atune/latest/howto/multi-objective-and-constraints/).
    ///
    /// **`≤ 0` is satisfied, `> 0` is violated** — the convention the whole
    /// feasibility-first machinery rests on
    /// ([`pareto::constraint`](crate::pareto::constraint)). An objective records
    /// them with
    /// [`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints);
    /// [`Nsga2`](crate::sampler::Nsga2) ranks with them through
    /// [`constrained_dominates`](crate::pareto::constrained_dominates), so a
    /// feasible trial outranks an infeasible one whatever their objectives say.
    ///
    /// **The authoritative values live in a per-trial state blob**, exactly as
    /// the replicate fan does and for the same reason — the frozen
    /// [`Storage`](crate::storage::Storage) trait has no method to write them
    /// onto the record — so this field is **empty** on a snapshot read straight
    /// from storage. The study loop fills it on the finishing trial before
    /// [`after_trial`](crate::sampler::Sampler::after_trial), which is the
    /// sampler's channel, fills every completed and pruned trial of the
    /// ask-time view for a sampler that
    /// [`reads_constraints`](crate::sampler::Sampler::reads_constraints), and
    /// [`Study::trial_constraints`](crate::study::Study::trial_constraints) /
    /// [`Study::pareto_front`](crate::study::Study::pareto_front) fill it on
    /// demand for a reader. It round-trips through serde and defaults to empty,
    /// so a trial written before constraints existed reads back as one that
    /// declared none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<f64>,
    /// User-owned JSON metadata, keyed deterministically by string.
    ///
    /// The `atune:` namespace is reserved for generated interoperability
    /// metadata and cannot be written through public setters.
    #[serde(default, skip_serializing_if = "UserAttrs::is_empty")]
    pub user_attrs: UserAttrs,
}

impl FrozenTrial {
    /// A freshly created, `Waiting` trial with no parameters.
    #[must_use]
    pub fn new(id: TrialId, number: TrialNumber, study: StudyId, created_at_millis: u64) -> Self {
        Self {
            id,
            number,
            study,
            state: TrialState::Waiting,
            params: Assignment::new(),
            distributions: BTreeMap::new(),
            values: None,
            intermediates: Vec::new(),
            created_at_millis,
            finished_at_millis: None,
            heartbeat_millis: None,
            retries: 0,
            error: None,
            worker: None,
            parent: None,
            replicates: Vec::new(),
            constraints: Vec::new(),
            user_attrs: UserAttrs::new(),
        }
    }

    /// The most recent intermediate report, if any.
    #[must_use]
    pub fn last_intermediate(&self) -> Option<&Intermediate> {
        self.intermediates.last()
    }

    /// The value a sampler should treat as this trial's objective.
    ///
    /// | State | Value |
    /// |---|---|
    /// | `Complete` | the recorded `values` |
    /// | `Pruned` | the recorded `values` if present, else the **last intermediate** |
    /// | anything else | `None` |
    ///
    /// The pruned rule is Optuna's, and it is what makes successive-halving
    /// schedulers correct: a trial stopped at rung *k* still contributes the
    /// performance it had reached.
    ///
    /// ```
    /// use atune_core::id::{StudyId, TrialId, TrialNumber};
    /// use atune_core::trial::{FrozenTrial, Intermediate, TrialState};
    ///
    /// let mut trial = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(0), 0);
    /// trial.intermediates.push(Intermediate { step: 10, values: vec![0.7] });
    /// trial.intermediates.push(Intermediate { step: 20, values: vec![0.4] });
    /// trial.state = TrialState::Pruned;
    ///
    /// assert_eq!(trial.objective_value(), Some(&[0.4][..]));
    /// ```
    #[must_use]
    pub fn objective_value(&self) -> Option<&[f64]> {
        match self.state {
            TrialState::Complete => self.values.as_deref(),
            TrialState::Pruned => self.values.as_deref().or_else(|| {
                let last = self.last_intermediate()?;
                (!last.values.is_empty()).then_some(last.values.as_slice())
            }),
            _ => None,
        }
    }

    /// The trial's constraint values as the [`pareto`](crate::pareto)
    /// comparison layer wants them: `None` when the trial declared none.
    ///
    /// An empty list is *not* a declaration — see
    /// [`Point::new`](crate::pareto::Point::new).
    #[must_use]
    pub fn declared_constraints(&self) -> Option<&[f64]> {
        if self.constraints.is_empty() {
            None
        } else {
            Some(&self.constraints)
        }
    }

    /// The single objective value, for single-objective studies.
    ///
    /// `None` if the trial has no objective value yet, or if it has more than
    /// one (use [`objective_value`](FrozenTrial::objective_value)).
    #[must_use]
    pub fn single_objective_value(&self) -> Option<f64> {
        match self.objective_value() {
            Some([value]) => Some(*value),
            _ => None,
        }
    }

    /// `true` if the trial is in a terminal state.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.state.is_finished()
    }

    /// The lightweight handle a sampler sees, given the study's seed.
    #[must_use]
    pub fn meta(&self, study_seed: u64) -> TrialMeta {
        TrialMeta::new_with_study_seed(self.id, self.number, study_seed)
    }
}

/// What storage returns when a trial is created.
///
/// Deliberately smaller than [`FrozenTrial`]: creation only establishes
/// identity, ordinal and birth time. Anything else is a subsequent write.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrialRecord {
    /// Storage-global identity.
    pub id: TrialId,
    /// Per-study ordinal, contiguous and race-safe.
    pub number: TrialNumber,
    /// The owning study.
    pub study: StudyId,
    /// State at creation — normally [`TrialState::Waiting`].
    pub state: TrialState,
    /// Creation time, from the study's [`Clock`](crate::clock::Clock).
    pub created_at_millis: u64,
}

impl TrialRecord {
    /// Creates a record for a newly created trial.
    #[must_use]
    pub const fn new(
        id: TrialId,
        number: TrialNumber,
        study: StudyId,
        state: TrialState,
        created_at_millis: u64,
    ) -> Self {
        Self {
            id,
            number,
            study,
            state,
            created_at_millis,
        }
    }
}

/// A request to create a trial with something already decided.
///
/// Covers two cases:
///
/// - **enqueued trials**: fixed parameters the user wants evaluated, which
///   take priority over sampling ([what a trial's parameters actually
///   are](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/));
/// - **forks**: a child of `parent`, used by PBT-style schedulers. Storage
///   persists the reference onto [`FrozenTrial::parent`] and does nothing
///   else with it.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TrialTemplate {
    /// Parameters that must not be sampled.
    pub fixed: Assignment,
    /// The trial this one forks from, if any.
    pub parent: Option<TrialId>,
}

impl TrialTemplate {
    /// A template with fixed parameters and no parent.
    #[must_use]
    pub fn new_with_fixed_params(params: Assignment) -> Self {
        Self {
            fixed: params,
            parent: None,
        }
    }

    /// A template that forks `parent`, carrying mutated parameters.
    #[must_use]
    pub fn new_with_parent_and_mutation(parent: TrialId, mutation: Assignment) -> Self {
        Self {
            fixed: mutation,
            parent: Some(parent),
        }
    }

    /// `true` if nothing is fixed and there is no parent.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fixed.is_empty() && self.parent.is_none()
    }
}

/// The lightweight handle a sampler receives for the trial it is sampling.
///
/// # Why the seed is precomputed
///
/// `sampler_seed` is `seed_for(study_seed, number, Stream::Sampler)`, derived
/// by the framework *before* the sampler is called. A stateless sampler
/// therefore does not need — and must not use — any ambient randomness: it
/// seeds [`ChaCha8Rng`](rand_chacha::ChaCha8Rng) from this value and is
/// automatically deterministic **per trial number**, regardless of which
/// worker runs the trial, in which order trials complete, or how many threads
/// exist. That is the [determinism
/// contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/),
/// and it is what lets a multithreaded study evaluate exactly the
/// configuration set a single-threaded one would.
///
/// ```
/// use atune_core::id::{TrialId, TrialNumber};
/// use atune_core::seed::{Stream, seed_for};
/// use atune_core::trial::TrialMeta;
///
/// let meta = TrialMeta::new_with_study_seed(TrialId::new(99), TrialNumber::new(3), 42);
/// assert_eq!(meta.sampler_seed, seed_for(42, 3, Stream::Sampler));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TrialMeta {
    /// Storage-global identity.
    pub id: TrialId,
    /// Per-study ordinal — what the seed is derived from.
    pub number: TrialNumber,
    /// The precomputed [`Stream::Sampler`] seed for this trial.
    pub sampler_seed: u64,
}

impl TrialMeta {
    /// Builds a handle from an already-derived seed.
    #[must_use]
    pub const fn new(id: TrialId, number: TrialNumber, sampler_seed: u64) -> Self {
        Self {
            id,
            number,
            sampler_seed,
        }
    }

    /// Builds a handle, deriving the sampler seed from the study seed.
    #[must_use]
    pub const fn new_with_study_seed(id: TrialId, number: TrialNumber, study_seed: u64) -> Self {
        Self {
            id,
            number,
            sampler_seed: seed::seed_for(study_seed, number.get(), Stream::Sampler),
        }
    }
}

/// One change to one trial, as seen through
/// [`Storage::sync`](crate::storage::Storage::sync).
///
/// This is coarse: a delta is a whole-trial snapshot plus a sequence
/// number. That is all the in-memory backend needs, and it makes the merge in
/// [`StudyView::apply`](crate::study::StudyView::apply) a replace.
///
/// The journal backend may refine the wire format into finer-grained ops
/// (`param written`, `value reported`); it will still be able to present them
/// as whole-trial deltas here, so this type is not a dead end.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialDelta {
    /// Monotonically increasing sequence number within the study. A
    /// [`Cursor`](crate::storage::Cursor) is compared against it.
    pub seq: u64,
    /// The trial's state after the change.
    pub trial: FrozenTrial,
}

impl TrialDelta {
    /// Wraps a snapshot as a delta.
    #[must_use]
    pub const fn new(seq: u64, trial: FrozenTrial) -> Self {
        Self { seq, trial }
    }
}

/// Convenience: the objective values of a completed trial, or an error.
///
/// Exists so that call sites which *require* a value do not have to invent an
/// error message each time.
///
/// # Errors
///
/// [`Error::NotFound`](crate::error::Error::NotFound) if the trial has no
/// objective value.
pub fn require_objective_value(trial: &FrozenTrial) -> Result<&[f64]> {
    trial.objective_value().ok_or_else(|| {
        error::Error::NotFound(format!(
            "trial {} ({:?}) has no objective value",
            trial.id, trial.state
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::{FrozenTrial, Intermediate, TrialDelta, TrialMeta, TrialState, TrialTemplate};
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::seed;
    use crate::seed::Stream;
    use crate::seed_protocol::ReplicateResult;
    use crate::space::{Assignment, ParamValue};

    fn trial() -> FrozenTrial {
        FrozenTrial::new(TrialId::new(7), TrialNumber::new(3), StudyId::new(1), 1_000)
    }

    #[test]
    fn state_spellings_are_stable() {
        for (state, text) in [
            (TrialState::Waiting, "waiting"),
            (TrialState::Running, "running"),
            (TrialState::Paused, "paused"),
            (TrialState::Complete, "complete"),
            (TrialState::Pruned, "pruned"),
            (TrialState::Failed, "failed"),
        ] {
            assert_eq!(state.as_str(), text);
            assert_eq!(state.to_string(), text);
        }
    }

    #[test]
    fn terminal_states_are_finished() {
        for state in [TrialState::Complete, TrialState::Pruned, TrialState::Failed] {
            assert!(state.is_finished(), "{state:?}");
            assert!(!state.is_active());
        }
        for state in [TrialState::Waiting, TrialState::Running, TrialState::Paused] {
            assert!(!state.is_finished(), "{state:?}");
        }
        assert!(TrialState::Running.is_active());
        assert!(!TrialState::Paused.is_active());
    }

    #[test]
    fn legal_transitions_match_the_documented_table() {
        use TrialState::{Complete, Failed, Paused, Pruned, Running, Waiting};

        assert!(Waiting.can_transition_to(Running));
        assert!(Waiting.can_transition_to(Failed));
        assert!(!Waiting.can_transition_to(Complete));
        assert!(!Waiting.can_transition_to(Paused));

        for target in [Complete, Pruned, Paused, Failed, Waiting] {
            assert!(Running.can_transition_to(target), "Running -> {target:?}");
        }

        assert!(Paused.can_transition_to(Running));
        assert!(Paused.can_transition_to(Pruned));
        assert!(!Paused.can_transition_to(Complete));

        // Terminal states are terminal, and nothing transitions to itself.
        for terminal in [Complete, Pruned, Failed] {
            for target in [Waiting, Running, Paused, Complete, Pruned, Failed] {
                assert!(
                    !terminal.can_transition_to(target),
                    "{terminal:?} -> {target:?} must be illegal"
                );
            }
        }
        for state in [Waiting, Running, Paused] {
            assert!(!state.can_transition_to(state), "{state:?} -> itself");
        }
    }

    /// The ASHA-critical rule.
    #[test]
    fn pruned_trials_adopt_their_last_intermediate_value() {
        let mut trial = trial();
        trial.intermediates.push(Intermediate {
            step: 1,
            values: vec![0.9],
        });
        trial.intermediates.push(Intermediate {
            step: 2,
            values: vec![0.5],
        });

        trial.state = TrialState::Running;
        assert_eq!(trial.objective_value(), None, "unfinished trials have none");

        trial.state = TrialState::Pruned;
        assert_eq!(trial.objective_value(), Some(&[0.5][..]));
        assert_eq!(trial.single_objective_value(), Some(0.5));
        assert_eq!(
            trial.last_intermediate(),
            Some(&Intermediate {
                step: 2,
                values: vec![0.5]
            })
        );

        // An explicit value wins over the intermediate when storage recorded one.
        trial.values = Some(vec![0.25]);
        assert_eq!(trial.objective_value(), Some(&[0.25][..]));
    }

    #[test]
    fn complete_and_failed_trials_report_what_they_have() {
        let mut trial = trial();
        trial.state = TrialState::Complete;
        trial.values = Some(vec![1.0, 2.0]);
        assert_eq!(trial.objective_value(), Some(&[1.0, 2.0][..]));
        assert_eq!(
            trial.single_objective_value(),
            None,
            "two objectives are not one"
        );

        trial.state = TrialState::Failed;
        trial.error = Some("boom".into());
        assert_eq!(
            trial.objective_value(),
            None,
            "a failed trial contributes no objective value"
        );
        assert_eq!(trial.error.as_deref(), Some("boom"), "but keeps its error");
        let _ =
            super::require_objective_value(&trial).expect_err("missing objective value must fail");
    }

    #[test]
    fn a_pruned_trial_without_intermediates_has_no_value() {
        let mut trial = trial();
        trial.state = TrialState::Pruned;
        assert_eq!(trial.objective_value(), None);
    }

    /// The sampler seed must be a pure function of the study seed and the
    /// trial *number* — never of the id.
    #[test]
    fn trial_meta_precomputes_the_sampler_seed_from_the_number() {
        let a = TrialMeta::new_with_study_seed(TrialId::new(1), TrialNumber::new(5), 77);
        let b = TrialMeta::new_with_study_seed(TrialId::new(999), TrialNumber::new(5), 77);
        assert_eq!(
            a.sampler_seed, b.sampler_seed,
            "id must not affect the seed"
        );
        assert_eq!(a.sampler_seed, seed::seed_for(77, 5, Stream::Sampler));

        let other = TrialMeta::new_with_study_seed(TrialId::new(1), TrialNumber::new(6), 77);
        assert_ne!(a.sampler_seed, other.sampler_seed);

        let manual = TrialMeta::new(TrialId::new(1), TrialNumber::new(5), 12);
        assert_eq!(manual.sampler_seed, 12);
        assert_eq!(
            trial().meta(77).sampler_seed,
            seed::seed_for(77, 3, Stream::Sampler)
        );
    }

    #[test]
    fn templates_carry_fixed_params_and_parents() {
        assert!(TrialTemplate::default().is_empty());

        let mut fixed = Assignment::new();
        fixed.insert("lr", ParamValue::F64(0.1));
        let enqueued = TrialTemplate::new_with_fixed_params(fixed.clone());
        assert_eq!(enqueued.parent, None);
        assert!(!enqueued.is_empty());

        let forked = TrialTemplate::new_with_parent_and_mutation(TrialId::new(4), fixed);
        assert_eq!(forked.parent, Some(TrialId::new(4)));
        assert_eq!(forked.fixed.get("lr"), Some(&ParamValue::F64(0.1)));
    }

    #[test]
    fn snapshots_and_deltas_round_trip_through_serde() {
        let mut trial = trial();
        trial.state = TrialState::Complete;
        trial.params.insert("lr", ParamValue::F64(0.5));
        trial.values = Some(vec![0.1]);
        trial.intermediates.push(Intermediate {
            step: 1,
            values: vec![0.2],
        });
        trial.error = Some("nothing broke, but the field must survive".into());
        trial.parent = Some(TrialId::new(2));
        trial.replicates = vec![ReplicateResult::new(0, 777, vec![0.375])];

        let delta = TrialDelta::new(9, trial.clone());
        let json = serde_json::to_string(&delta).unwrap();
        let back: TrialDelta = serde_json::from_str(&json).unwrap();
        assert_eq!(back, delta);
        assert_eq!(back.seq, 9);
        assert_eq!(back.trial, trial);
    }

    #[test]
    fn a_new_trial_starts_waiting_and_empty() {
        let trial = trial();
        assert_eq!(trial.state, TrialState::Waiting);
        assert!(!trial.is_finished());
        assert!(trial.params.is_empty());
        assert_eq!(trial.retries, 0);
        assert_eq!(trial.created_at_millis, 1_000);
        assert_eq!(trial.finished_at_millis, None);
        assert_eq!(trial.worker, None);
        assert_eq!(trial.error, None);
        assert_eq!(trial.parent, None, "a trial has no parent unless forked");
        assert!(trial.replicates.is_empty(), "a fresh trial has no fan");
    }

    #[test]
    fn frozen_trial_intermediates_serde_matches_tuple_golden_bytes() {
        let golden = r#"{"id":7,"number":3,"study":1,"state":"Pruned","params":{},"distributions":{},"values":null,"intermediates":[[1,[0.2,0.4]],[3,[0.1,0.3]]],"created_at_millis":1000,"finished_at_millis":null,"heartbeat_millis":null,"retries":0,"error":null,"worker":null,"parent":null}"#;
        let decoded: FrozenTrial =
            serde_json::from_str(golden).expect("deserialize FrozenTrial with intermediates");
        assert_eq!(decoded.objective_value(), Some(&[0.1, 0.3][..]));
        let encoded = serde_json::to_string(&decoded).expect("serialize FrozenTrial");
        assert_eq!(encoded, golden);
    }
}
