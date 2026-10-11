//! Atomic trial ownership and lifecycle capability.
//!
//! [`Storage`](crate::storage::Storage) remains the compatible CRUD/read-model
//! seam. This module is a
//! deliberately narrow opt-in capability for backends that can make trial
//! ownership, leases, and terminal transitions one transaction.  The types in
//! this module are capability values, not wire DTOs: backends may encode them
//! privately when a transport adapter is added later.

use crate::attrs::validate_user_attr_key;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, WorkerId};
use crate::space::{Distribution, ParamValue};
use crate::storage::finalization::{
    FinalizationAcquireRequest, FinalizationObservation, FinalizationToken,
};
use crate::storage::{
    FinalizationIntent, OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion,
    OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPage, OutboxPageRequest, OutboxPhase,
    OutboxRecord, ReplacementOutcome, Scope, StateBlob,
};
use crate::telemetry::OperationId;
use crate::trial::{TrialState, TrialTemplate};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Plans one lifecycle-owned state replacement from the only facts that can
/// affect its schema decision.
///
/// The planner intentionally compares headers only. State blobs are opaque at
/// this layer, so a same-header replacement (including malformed JSON for an
/// unknown/plugin payload) is valid; concrete core readers own payload
/// decoding. Backends call this while holding their lock/transaction and keep
/// serialization and durable commit mechanics local.
#[doc(hidden)]
pub fn plan_state_replacement(existing: Option<&StateBlob>, replacement: &StateBlob) -> Result<()> {
    if let Some(existing) = existing {
        existing.ensure_schema_compatible(replacement)?;
    }
    Ok(())
}

/// The bounded current trial facts needed by the pure lifecycle planner.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifecycleTrialFacts {
    /// The trial identity under consideration.
    pub trial: TrialId,
    /// The owning study.
    pub study: StudyId,
    /// The durable trial state.
    pub state: TrialState,
    /// The lifecycle owner, if one is present.
    pub owner: Option<WorkerId>,
    /// The current owner epoch.
    pub epoch: u64,
    /// The durable heartbeat timestamp.
    pub heartbeat_millis: Option<u64>,
    /// The durable heartbeat sequence.
    pub heartbeat_seq: u64,
    /// Whether the backend has lifecycle metadata for this trial.
    pub managed: bool,
}

impl LifecycleTrialFacts {
    /// Creates a bounded trial fact set.
    #[must_use]
    #[allow(clippy::too_many_arguments, reason = "the fact boundary is explicit")]
    pub const fn new(
        trial: TrialId,
        study: StudyId,
        state: TrialState,
        owner: Option<WorkerId>,
        epoch: u64,
        heartbeat_millis: Option<u64>,
        heartbeat_seq: u64,
        managed: bool,
    ) -> Self {
        Self {
            trial,
            study,
            state,
            owner,
            epoch,
            heartbeat_millis,
            heartbeat_seq,
            managed,
        }
    }
}

/// The bounded facts for one effect's resume target.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifecycleEffectTarget {
    /// The target trial.
    pub trial: TrialId,
    /// The target's owning study.
    pub study: StudyId,
    /// The target's current state.
    pub state: TrialState,
}

impl LifecycleEffectTarget {
    /// Creates one effect target fact.
    #[must_use]
    pub const fn new(trial: TrialId, study: StudyId, state: TrialState) -> Self {
        Self {
            trial,
            study,
            state,
        }
    }
}

/// The bounded current facts consumed by [`plan_lifecycle`].
///
/// The planner deliberately receives summaries and the state entries relevant
/// to the request, rather than a backend handle or a mutable storage image.
/// Backends gather these facts while holding their lock/transaction, then keep
/// serialization and durable application local.
#[doc(hidden)]
#[derive(Debug)]
pub struct LifecycleFacts<'a> {
    trial: LifecycleTrialFacts,
    objectives: usize,
    constraint_arity: Option<u32>,
    created_trials: u64,
    next_number: u64,
    study_seq: u64,
    next_trial: TrialId,
    seen: &'a BTreeMap<String, Distribution>,
    states: &'a BTreeMap<Scope, StateBlob>,
    outbox: Option<&'a OutboxRecord>,
    effect_targets: &'a [LifecycleEffectTarget],
}

impl<'a> LifecycleFacts<'a> {
    /// Creates bounded facts for one lifecycle planning decision.
    #[must_use]
    #[allow(clippy::too_many_arguments, reason = "the fact boundary is explicit")]
    pub fn new(
        trial: LifecycleTrialFacts,
        objectives: usize,
        constraint_arity: Option<u32>,
        created_trials: u64,
        next_number: u64,
        study_seq: u64,
        next_trial: TrialId,
        seen: &'a BTreeMap<String, Distribution>,
        states: &'a BTreeMap<Scope, StateBlob>,
        outbox: Option<&'a OutboxRecord>,
        effect_targets: &'a [LifecycleEffectTarget],
    ) -> Self {
        Self {
            trial,
            objectives,
            constraint_arity,
            created_trials,
            next_number,
            study_seq,
            next_trial,
            seen,
            states,
            outbox,
            effect_targets,
        }
    }
}

/// One lifecycle request presented to the pure semantic planner.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub enum LifecycleRequest<'a> {
    /// Claim a reservation or paused trial.
    Claim(&'a ClaimRequest),
    /// Apply an owner/epoch-fenced mutation.
    Fenced(&'a FencedMutationRequest),
    /// Commit a terminal outcome and its initial intent.
    Terminal {
        /// The owner-fenced terminal request.
        request: &'a TerminalRequest,
        /// The finalization intent to persist with the terminal outcome.
        intent: &'a FinalizationIntent,
    },
    /// Conditionally win stale-worker failure.
    FailStale(&'a FailStaleRequest),
    /// Advance one outbox phase.
    AdvanceOutbox(&'a OutboxAdvanceRequest),
    /// Create the replacement described by one outbox effect.
    CreateReplacement(OutboxEffectKey),
    /// Replace state on a terminal lifecycle-managed trial.
    FinalizedState(&'a FinalizedStateRequest),
}

/// A validated semantic lifecycle plan.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq)]
pub enum LifecyclePlan {
    /// Claim plan with the next owner epoch and heartbeat sequence.
    Claim {
        /// The claimed trial.
        trial: TrialId,
        /// The new owner.
        worker: WorkerId,
        /// The new owner epoch.
        epoch: u64,
        /// The new heartbeat sequence.
        heartbeat_seq: u64,
    },
    /// Fenced mutation plan.
    Fenced {
        /// Whether the mutation releases ownership by pausing.
        pause: bool,
        /// The resulting study constraint arity.
        constraint_arity: Option<u32>,
    },
    /// Terminal transition and outbox key plan.
    Terminal {
        /// The durable outbox key.
        key: OutboxKey,
    },
    /// The stale observation did not win the race.
    StaleRaceLost,
    /// The stale observation won and creates this outbox key.
    StaleWon {
        /// The durable outbox key.
        key: OutboxKey,
    },
    /// Outbox phase plan.
    AdvanceOutbox {
        /// The resulting durable phase.
        phase: OutboxPhase,
        /// Whether the backend must persist the supplied payload.
        changed: bool,
    },
    /// Replacement creation is budget-exhausted and consumes nothing.
    ReplacementExhausted,
    /// Replacement creation plan.
    CreateReplacement {
        /// The replacement trial id.
        trial: TrialId,
        /// The replacement's per-study number.
        number: u64,
        /// The typed replacement lineage state to persist.
        metadata: StateBlob,
    },
    /// Finalized state replacement plan.
    FinalizedState,
}

/// One parameter/distribution/value entry written by a lifecycle operation.
pub type ParamWrite = (String, Distribution, ParamValue);

/// The result of an atomic budget reservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReservationOutcome {
    /// The durable created-record budget is already exhausted.
    Exhausted,
    /// A waiting trial was durably created and reserved for the caller.
    Created(TrialReservation),
}

/// Alias emphasizing that the outcome belongs to the reserve-and-create
/// operation.
pub type ReserveOutcome = ReservationOutcome;

/// Opaque capability proving that a trial was created by a lifecycle reserve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TrialReservation {
    trial: TrialId,
}

impl TrialReservation {
    pub(crate) const fn new(trial: TrialId) -> Self {
        Self::from_parts(trial)
    }

    /// Constructs a reservation value for a backend implementation.
    ///
    /// The value is an opaque capability at the API boundary; a backend must
    /// still validate that the referenced record is its own reserved trial.
    #[doc(hidden)]
    #[must_use]
    pub const fn from_parts(trial: TrialId) -> Self {
        Self { trial }
    }

    /// The reserved trial's storage identity.
    #[must_use]
    pub const fn trial_id(self) -> TrialId {
        self.trial
    }
}

/// Opaque owner/epoch fence returned by a successful claim.
///
/// A token is valid only while its trial is `Running` with the same worker and
/// epoch.  Reclaiming a paused trial advances the epoch, fencing every older
/// token even when the old worker later comes back to life.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TrialOwnerToken {
    trial: TrialId,
    worker: WorkerId,
    epoch: u64,
}

impl TrialOwnerToken {
    pub(crate) const fn new(trial: TrialId, worker: WorkerId, epoch: u64) -> Self {
        Self::from_parts(trial, worker, epoch)
    }

    /// Constructs an owner token for a backend implementation.
    ///
    /// The backend owns token validation; callers must not treat construction
    /// as proof that the token is currently live.
    #[doc(hidden)]
    #[must_use]
    pub const fn from_parts(trial: TrialId, worker: WorkerId, epoch: u64) -> Self {
        Self {
            trial,
            worker,
            epoch,
        }
    }

    /// The token's trial.
    #[must_use]
    pub const fn trial_id(self) -> TrialId {
        self.trial
    }

    /// The worker that owns the token.
    #[must_use]
    pub const fn worker(self) -> WorkerId {
        self.worker
    }

    /// The monotonically increasing ownership epoch.
    #[must_use]
    pub const fn epoch(self) -> u64 {
        self.epoch
    }
}

/// A read-only complete lease observation used for conditional failover.
///
/// The heartbeat sequence is intentionally separate from the timestamp.  Two
/// observations with the same timestamp are still distinguishable when one
/// heartbeat was renewed in between them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LeaseObservation {
    trial: TrialId,
    state: TrialState,
    owner: Option<WorkerId>,
    epoch: u64,
    heartbeat_millis: Option<u64>,
    heartbeat_seq: u64,
}

impl LeaseObservation {
    pub(crate) const fn new(
        trial: TrialId,
        state: TrialState,
        owner: Option<WorkerId>,
        epoch: u64,
        heartbeat_millis: Option<u64>,
        heartbeat_seq: u64,
    ) -> Self {
        Self::from_parts(trial, state, owner, epoch, heartbeat_millis, heartbeat_seq)
    }

    /// Constructs a lease observation for a backend implementation.
    ///
    /// The observation is a snapshot, not an authorization check; conditional
    /// failover must compare all parts atomically before writing.
    #[doc(hidden)]
    #[must_use]
    pub const fn from_parts(
        trial: TrialId,
        state: TrialState,
        owner: Option<WorkerId>,
        epoch: u64,
        heartbeat_millis: Option<u64>,
        heartbeat_seq: u64,
    ) -> Self {
        Self {
            trial,
            state,
            owner,
            epoch,
            heartbeat_millis,
            heartbeat_seq,
        }
    }

    /// The observed trial.
    #[must_use]
    pub const fn trial_id(self) -> TrialId {
        self.trial
    }

    /// The observed trial state.
    #[must_use]
    pub const fn state(self) -> TrialState {
        self.state
    }

    /// The currently fenced worker, if the trial is owned.
    #[must_use]
    pub const fn owner(self) -> Option<WorkerId> {
        self.owner
    }

    /// The observed ownership epoch.
    #[must_use]
    pub const fn epoch(self) -> u64 {
        self.epoch
    }

    /// The last supplied heartbeat timestamp.
    #[must_use]
    pub const fn heartbeat_millis(self) -> Option<u64> {
        self.heartbeat_millis
    }

    /// The monotonically increasing heartbeat observation sequence.
    #[must_use]
    pub const fn heartbeat_seq(self) -> u64 {
        self.heartbeat_seq
    }
}

/// Input to [`TrialLifecycleStorage::reserve_and_create_if_budget`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReserveAndCreateRequest {
    /// The study receiving the new trial.
    pub study: StudyId,
    /// The maximum number of durably created records, or `None` for no limit.
    pub max_trials: Option<u64>,
    /// Optional fixed parameters or parent lineage for the new trial.
    pub template: Option<TrialTemplate>,
    /// The lifecycle operation this call belongs to, for cross-process
    /// correlation. [`OperationId::NONE`] when the caller has none — an honest
    /// gap, never a fabricated correlation.
    pub operation: OperationId,
}

impl ReserveAndCreateRequest {
    /// Creates an empty-template reservation request.
    #[must_use]
    pub const fn new(study: StudyId, max_trials: Option<u64>) -> Self {
        Self {
            study,
            max_trials,
            template: None,
            operation: OperationId::NONE,
        }
    }

    /// Adds a creation template to the request.
    #[must_use]
    pub fn with_template(mut self, template: TrialTemplate) -> Self {
        self.template = Some(template);
        self
    }
    /// Tags the request with the lifecycle operation it belongs to.
    ///
    /// Defaulted rather than required: a backend must work for a caller with
    /// no correlation to offer, and a required id would only ever be satisfied
    /// with a fresh one that correlates nothing.
    #[must_use]
    pub const fn with_operation(mut self, operation: OperationId) -> Self {
        self.operation = operation;
        self
    }
}

/// Input to the conditional reservation-abandon operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbandonRequest {
    /// The unclaimed reservation to abandon.
    pub reservation: TrialReservation,
    /// The durable failure reason.
    pub reason: String,
    /// The lifecycle operation this call belongs to, for cross-process
    /// correlation. [`OperationId::NONE`] when the caller has none — an honest
    /// gap, never a fabricated correlation.
    pub operation: OperationId,
}

impl AbandonRequest {
    /// Creates an abandon request.
    #[must_use]
    pub fn new(reservation: TrialReservation, reason: impl Into<String>) -> Self {
        Self {
            reservation,
            reason: reason.into(),
            operation: OperationId::NONE,
        }
    }
    /// Tags the request with the lifecycle operation it belongs to.
    ///
    /// Defaulted rather than required: a backend must work for a caller with
    /// no correlation to offer, and a required id would only ever be satisfied
    /// with a fresh one that correlates nothing.
    #[must_use]
    pub const fn with_operation(mut self, operation: OperationId) -> Self {
        self.operation = operation;
        self
    }
}

/// The two trial kinds that can be atomically claimed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClaimTarget {
    /// A trial returned by a successful budget reservation.
    Reservation(TrialReservation),
    /// A lifecycle-managed trial currently paused and eligible for reclaim.
    Paused(TrialId),
}

impl ClaimTarget {
    /// Builds a paused-trial claim target.
    #[must_use]
    pub const fn paused(trial: TrialId) -> Self {
        Self::Paused(trial)
    }
}

/// Input to an atomic claim.
#[derive(Debug, Clone, PartialEq)]
pub struct ClaimRequest {
    /// The reserved or paused trial to claim.
    pub target: ClaimTarget,
    /// The worker taking ownership.
    pub worker: WorkerId,
    /// The caller's initial heartbeat timestamp.
    pub heartbeat_millis: u64,
    /// Parameters to write as part of the claim.
    pub params: Vec<ParamWrite>,
    /// An optional trial-keyed state blob to write as part of the claim.
    pub state: Option<(Scope, StateBlob)>,
    /// The lifecycle operation this call belongs to, for cross-process
    /// correlation. [`OperationId::NONE`] when the caller has none — an honest
    /// gap, never a fabricated correlation.
    pub operation: OperationId,
}

impl ClaimRequest {
    /// Creates a claim with no initial parameters or state.
    #[must_use]
    pub const fn new(target: ClaimTarget, worker: WorkerId, heartbeat_millis: u64) -> Self {
        Self {
            target,
            worker,
            heartbeat_millis,
            params: Vec::new(),
            state: None,
            operation: OperationId::NONE,
        }
    }

    /// Adds the initial parameter batch.
    #[must_use]
    pub fn with_params(mut self, params: Vec<ParamWrite>) -> Self {
        self.params = params;
        self
    }

    /// Adds one initial trial-keyed state write.
    #[must_use]
    pub fn with_state(mut self, scope: Scope, blob: StateBlob) -> Self {
        self.state = Some((scope, blob));
        self
    }
    /// Tags the request with the lifecycle operation it belongs to.
    ///
    /// Defaulted rather than required: a backend must work for a caller with
    /// no correlation to offer, and a required id would only ever be satisfied
    /// with a fresh one that correlates nothing.
    #[must_use]
    pub const fn with_operation(mut self, operation: OperationId) -> Self {
        self.operation = operation;
        self
    }
}

/// Input to a lease renewal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenewRequest {
    /// The owner/epoch fence being renewed.
    pub token: TrialOwnerToken,
    /// The caller's new heartbeat timestamp.
    pub heartbeat_millis: u64,
    /// The lifecycle operation this call belongs to, for cross-process
    /// correlation. [`OperationId::NONE`] when the caller has none — an honest
    /// gap, never a fabricated correlation.
    pub operation: OperationId,
}

impl RenewRequest {
    /// Creates a renewal request.
    #[must_use]
    pub const fn new(token: TrialOwnerToken, heartbeat_millis: u64) -> Self {
        Self {
            token,
            heartbeat_millis,
            operation: OperationId::NONE,
        }
    }
    /// Tags the request with the lifecycle operation it belongs to.
    ///
    /// Defaulted rather than required: a backend must work for a caller with
    /// no correlation to offer, and a required id would only ever be satisfied
    /// with a fresh one that correlates nothing.
    #[must_use]
    pub const fn with_operation(mut self, operation: OperationId) -> Self {
        self.operation = operation;
        self
    }
}

/// Input to conditional stale-worker failure.
#[derive(Debug, Clone, PartialEq)]
pub struct FailStaleRequest {
    /// The complete observation the caller read before attempting failover.
    pub observation: LeaseObservation,
    /// The sweeper-local monotonic time at which its unchanged-observation
    /// proof matured. This is audit metadata, not a value to compare with the
    /// owner's heartbeat wall clock.
    pub now_millis: u64,
    /// How long the caller observed the complete lease unchanged.
    pub grace_millis: u64,
    /// The durable failure reason.
    pub reason: String,
    /// The initial finalization intent committed with the stale failure.
    pub intent: FinalizationIntent,
    /// The lifecycle operation this call belongs to, for cross-process
    /// correlation. [`OperationId::NONE`] when the caller has none — an honest
    /// gap, never a fabricated correlation.
    pub operation: OperationId,
}

impl FailStaleRequest {
    /// Creates a conditional stale-failure request.
    #[must_use]
    pub fn new(
        observation: LeaseObservation,
        now_millis: u64,
        grace_millis: u64,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            observation,
            now_millis,
            grace_millis,
            reason: reason.into(),
            intent: FinalizationIntent::default(),
            operation: OperationId::NONE,
        }
    }

    /// Adds the durable finalization intent for the stale-failure winner.
    #[must_use]
    pub fn with_intent(mut self, intent: FinalizationIntent) -> Self {
        self.intent = intent;
        self
    }
    /// Tags the request with the lifecycle operation it belongs to.
    ///
    /// Defaulted rather than required: a backend must work for a caller with
    /// no correlation to offer, and a required id would only ever be satisfied
    /// with a fresh one that correlates nothing.
    #[must_use]
    pub const fn with_operation(mut self, operation: OperationId) -> Self {
        self.operation = operation;
        self
    }
}

/// One ownership-fenced mutation.
#[derive(Debug, Clone, PartialEq)]
pub enum FencedMutation {
    /// Write sampled parameters and their distributions.
    WriteParams(Vec<ParamWrite>),
    /// Append or replace an intermediate report.
    Report {
        /// The resource step of the observation.
        step: u64,
        /// The objective values observed at that step.
        values: Vec<f64>,
    },
    /// Insert or replace one user-owned JSON attribute on the live trial.
    SetUserAttr {
        /// The user key. The `atune:` namespace is reserved.
        key: String,
        /// The portable JSON value.
        value: serde_json::Value,
    },
    /// Replace one state blob belonging to this trial.
    PutState {
        /// The trial-keyed state scope.
        scope: Scope,
        /// The replacement state blob.
        blob: StateBlob,
    },
    /// Validate the study's exact constraint arity and replace this trial's
    /// constraint blob in the same atomic operation.
    PutConstraints {
        /// The canonical constraint scope for the token's trial.
        scope: Scope,
        /// The encoded constraint vector.
        blob: StateBlob,
        /// The exact vector width, persisted as a study invariant on first use.
        arity: u32,
    },
    /// Pause the running trial for a later epoch-advancing reclaim.
    Pause,
    /// Pause the running trial and replace both study seam states atomically.
    PauseWithState {
        /// The sampler state to persist with the pause, if any.
        sampler_state: Option<StateBlob>,
        /// The scheduler state to persist with the pause, if any.
        scheduler_state: Option<StateBlob>,
    },
}

/// Input to an ownership-fenced mutation.
#[derive(Debug, Clone, PartialEq)]
pub struct FencedMutationRequest {
    /// The owner/epoch fence.
    pub token: TrialOwnerToken,
    /// The mutation to apply atomically.
    pub mutation: FencedMutation,
    /// The lifecycle operation this call belongs to, for cross-process
    /// correlation. [`OperationId::NONE`] when the caller has none — an honest
    /// gap, never a fabricated correlation.
    pub operation: OperationId,
}

impl FencedMutationRequest {
    /// Creates a fenced mutation request.
    #[must_use]
    pub const fn new(token: TrialOwnerToken, mutation: FencedMutation) -> Self {
        Self {
            token,
            mutation,
            operation: OperationId::NONE,
        }
    }
    /// Tags the request with the lifecycle operation it belongs to.
    ///
    /// Defaulted rather than required: a backend must work for a caller with
    /// no correlation to offer, and a required id would only ever be satisfied
    /// with a fresh one that correlates nothing.
    #[must_use]
    pub const fn with_operation(mut self, operation: OperationId) -> Self {
        self.operation = operation;
        self
    }
}

/// An atomic terminal result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TerminalOutcome {
    /// Record the final objective values and mark the trial complete.
    Complete(Vec<f64>),
    /// Mark the trial pruned, retaining any accepted intermediate values.
    Pruned,
    /// Record the failure reason and mark the trial failed.
    Failed(String),
}

/// Input to an atomic terminal transition.
#[derive(Debug, Clone, PartialEq)]
pub struct TerminalRequest {
    /// The owner/epoch fence.
    pub token: TrialOwnerToken,
    /// The terminal result to commit.
    pub outcome: TerminalOutcome,
    /// The lifecycle operation this call belongs to, for cross-process
    /// correlation. [`OperationId::NONE`] when the caller has none — an honest
    /// gap, never a fabricated correlation.
    pub operation: OperationId,
}

impl TerminalRequest {
    /// Creates a terminal request.
    #[must_use]
    pub const fn new(token: TrialOwnerToken, outcome: TerminalOutcome) -> Self {
        Self {
            token,
            outcome,
            operation: OperationId::NONE,
        }
    }
    /// Tags the request with the lifecycle operation it belongs to.
    ///
    /// Defaulted rather than required: a backend must work for a caller with
    /// no correlation to offer, and a required id would only ever be satisfied
    /// with a fresh one that correlates nothing.
    #[must_use]
    pub const fn with_operation(mut self, operation: OperationId) -> Self {
        self.operation = operation;
        self
    }
}

/// A post-terminal, trial-scoped state replacement.
///
/// This is intentionally separate from owner-fenced mutation: held-out
/// reevaluation appends its fan after the trial has reached a terminal state,
/// when no owner token remains valid. The lifecycle backend still owns the
/// write so raw CRUD cannot bypass trial scope or the constraint-arity gate.
#[derive(Debug, Clone, PartialEq)]
pub struct FinalizedStateRequest {
    /// The terminal trial receiving the state.
    pub trial: TrialId,
    /// The exact trial-owned state scope.
    pub scope: Scope,
    /// The typed state blob to replace atomically.
    pub blob: StateBlob,
}

impl FinalizedStateRequest {
    /// Creates a finalized-state replacement request.
    #[must_use]
    pub const fn new(trial: TrialId, scope: Scope, blob: StateBlob) -> Self {
        Self { trial, scope, blob }
    }
}

/// Atomic ownership/lifecycle operations for a storage backend.
///
/// Implementations must keep the ownership check and the corresponding write
/// in one transaction.  A backend without this capability must leave
/// [`Storage::trial_lifecycle`](crate::storage::Storage::trial_lifecycle) at
/// its default `None` rather than emulating these operations from raw CRUD.
///
/// State-bearing operations have one additional atomicity requirement. Before
/// replacing a canonical typed state scope, an implementation must compare any
/// existing blob's kind and version inside the same transaction. A blob with a
/// different kind or version is incompatible: return
/// [`Error::Incompatible`] and leave the complete
/// operation untouched. This applies to initial state in [`Self::claim`],
/// state mutations in [`Self::fenced_mutate`], outbox state in
/// [`Self::advance_outbox`], replacements in [`Self::create_replacement`], and
/// terminal state in [`Self::put_finalized_state`].
pub trait TrialLifecycleStorage: Send + Sync {
    /// Reserves and creates a waiting trial if the durable-record budget allows
    /// it. `Created` consumes a trial number; `Exhausted` consumes nothing.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] for an
    /// unknown study or [`Error::Storage`] for a
    /// backend failure.
    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome>;

    /// Conditionally abandons an as-yet-unclaimed reservation.
    ///
    /// Returns `true` when the reservation became `Failed`, and `false` when a
    /// concurrent claim or abandon already consumed it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] for an
    /// unknown reservation and [`Error::Unsupported`]
    /// when the trial was not lifecycle-managed.
    fn abandon(&self, request: AbandonRequest) -> Result<bool>;

    /// Reads the complete current lease observation for a trial.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] when the
    /// trial does not exist.
    fn observe(&self, trial: TrialId) -> Result<LeaseObservation>;

    /// Reads the study-wide finalization ownership observation.
    ///
    /// Observation is read-only: it neither creates the reserved claim state
    /// nor activates the ownership protocol.  A missing claim is returned as
    /// the vacant `(fence=0, heartbeat_seq=0, held=false)` observation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] by default, or a backend error when the
    /// reserved claim state cannot be read or decoded.
    fn observe_finalization(&self, _study: StudyId) -> Result<FinalizationObservation> {
        Err(Error::Unsupported(
            "study finalization ownership observation capability".into(),
        ))
    }

    /// Atomically acquires or reclaims the study-wide finalization claim.
    ///
    /// A held claim can be reclaimed only with an exact observation whose
    /// unchanged-grace proof was made by the caller.  Backends must compare the
    /// observation and publish the replacement [`StateBlob`] in one lock or
    /// transaction; this API intentionally has no TTL or wall-clock expiry.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] by default, typed backpressure for an
    /// ordinary contention, or a validation/storage error without changing the
    /// durable claim.
    fn acquire_finalization(
        &self,
        _request: FinalizationAcquireRequest,
    ) -> Result<FinalizationToken> {
        Err(Error::Unsupported(
            "study finalization ownership acquisition capability".into(),
        ))
    }

    /// Atomically renews a held study-wide finalization claim.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] by default or [`Error::LeaseLost`] for a
    /// stale/released token.
    fn renew_finalization(&self, _token: FinalizationToken) -> Result<FinalizationObservation> {
        Err(Error::Unsupported(
            "study finalization ownership renewal capability".into(),
        ))
    }

    /// Atomically releases a held study-wide finalization claim.
    ///
    /// Release preserves the fence and permanent protocol activation.  It does
    /// not make legacy canonical state writes safe again.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] by default or [`Error::LeaseLost`] for a
    /// stale/released token.
    fn release_finalization(&self, _token: FinalizationToken) -> Result<()> {
        Err(Error::Unsupported(
            "study finalization ownership release capability".into(),
        ))
    }

    /// Atomically claims a reservation or paused trial, writes its initial
    /// parameters/state, and starts a new owner epoch.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LeaseLost`] when the
    /// target is no longer claimable, or a validation/storage error without
    /// changing the trial.
    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken>;

    /// Renews a running owner and returns the new observation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LeaseLost`] for a
    /// stale token and leaves the trial untouched.
    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation>;

    /// Conditionally fails a running trial whose complete observed lease the
    /// caller proved unchanged for the request's grace interval. Backends must
    /// compare the complete observation atomically, but must not compare the
    /// sweeper timestamp to the owner's heartbeat timestamp: those clocks may
    /// belong to different nodes. Returns true for the sole race winner. The winner atomically
    /// commits the failed outcome and an Initial outbox record keyed by the
    /// observed trial and epoch, including the request's finalization intent.
    /// A race loss commits neither.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] when
    /// the trial is not lifecycle-managed; an observation mismatch is a normal
    /// `Ok(false)` race loss.
    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool>;

    /// Applies one mutation only if the owner/epoch token is still exact.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LeaseLost`] for a
    /// stale token and performs no write.
    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()>;

    /// Validates and commits a terminal outcome only if the owner/epoch token
    /// is still exact.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LeaseLost`] for a
    /// stale token or a validation error without partially committing the
    /// outcome.
    fn terminal(&self, request: TerminalRequest) -> Result<()>;

    /// Commits a terminal outcome together with its durable initial outbox
    /// intent.
    ///
    /// The terminal transition and the creation of the outbox record are one
    /// capability operation. A backend that cannot provide this atomic
    /// boundary must return Unsupported rather than issue a terminal write
    /// followed by a second outbox write.
    ///
    /// The default keeps older lifecycle implementations source-compatible;
    /// such an implementation must opt into this method before it can pass the
    /// outbox conformance suite.
    ///
    /// # Errors
    ///
    /// Returns the unsupported error by default. Implementations also return
    /// a lease-lost error for a stale token or a validation/storage error
    /// without changing the terminal trial.
    fn terminal_with_intent(
        &self,
        _request: TerminalRequest,
        _intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        Err(Error::Unsupported(
            "terminal finalization outbox capability".into(),
        ))
    }

    /// Commits a terminal result and initial outbox intent under a
    /// study-wide finalization owner.
    ///
    /// The owner check, terminal transition, seam-state replacement, and
    /// outbox insertion must use one backend lock or transaction.  A terminal
    /// intent with no seam-state replacement may still be admitted by a
    /// backend while another finalizer owns the study; stateful finalization
    /// must use the exact active owner token.
    ///
    /// The default is unsupported so older implementations remain source
    /// compatible while callers fail closed rather than emulating ownership
    /// with raw CRUD.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] by default. Implementations also return
    /// [`Error::LeaseLost`] for a stale owner or a validation/storage error.
    /// Ownership and validation rejection publish no mutation; a transport
    /// failure can leave the commit outcome unknown.
    fn terminal_with_intent_owned(
        &self,
        _owner: FinalizationToken,
        _request: TerminalRequest,
        _intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        Err(Error::Unsupported(
            "owned terminal finalization outbox capability".into(),
        ))
    }

    /// Atomically persists callback state and discovered intents while moving
    /// one outbox record through its explicit phases.
    ///
    /// Replaying an already advanced phase is a no-op. Skipping a phase is a
    /// conflict. The returned phase is the durable cursor; an Effects phase
    /// remains current until all discovered effects are complete.
    ///
    /// # Errors
    ///
    /// Returns the unsupported error by default, a not-found error for an
    /// unknown outbox, or a conflict when a phase is skipped or an effect
    /// replay payload differs. State blobs supplied for the current phase
    /// replace the persisted seam state before the phase advances.
    fn advance_outbox(&self, _request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        Err(Error::Unsupported(
            "outbox phase advancement capability".into(),
        ))
    }

    /// Advances one outbox phase with the caller's lifecycle operation
    /// correlation.
    ///
    /// The operation is context, not durable outbox identity: replay safety
    /// still comes from [`OutboxKey`]. [`OperationId::NONE`] is honest for
    /// recovery that has no live caller. The default delegates to
    /// [`Self::advance_outbox`] so existing third-party implementations remain
    /// source-compatible; implementations that record backend request
    /// correlation can override this method.
    ///
    /// # Errors
    ///
    /// Returns the same error as [`Self::advance_outbox`].
    fn advance_outbox_with_operation(
        &self,
        request: OutboxAdvanceRequest,
        _operation: OperationId,
    ) -> Result<OutboxPhase> {
        self.advance_outbox(request)
    }

    /// Applies one lifecycle mutation under a study-wide finalization owner.
    ///
    /// This is the finalization counterpart to [`Self::fenced_mutate`].  It
    /// returns the same unit result and requires the backend to validate the
    /// owner and apply the existing mutation plan atomically.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] by default. Implementations also return
    /// [`Error::LeaseLost`] for a stale owner or a validation/storage error.
    /// Ownership and validation rejection publish no mutation; a transport
    /// failure can leave the commit outcome unknown.
    fn mutate_owned(
        &self,
        _owner: FinalizationToken,
        _request: FencedMutationRequest,
    ) -> Result<()> {
        Err(Error::Unsupported(
            "owned finalization mutation capability".into(),
        ))
    }

    /// Advances one outbox phase under a study-wide finalization owner.
    ///
    /// The owner check and phase/state write share the backend's existing
    /// lifecycle lock or transaction.  The operation id is correlation
    /// context only and does not change outbox identity.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] by default. Implementations also return
    /// [`Error::LeaseLost`] for a stale owner or the same not-found, conflict,
    /// and storage errors as [`Self::advance_outbox`].
    fn advance_outbox_owned(
        &self,
        _owner: FinalizationToken,
        _request: OutboxAdvanceRequest,
        _operation: OperationId,
    ) -> Result<OutboxPhase> {
        Err(Error::Unsupported(
            "owned finalization outbox advancement capability".into(),
        ))
    }

    /// Reads one durable outbox record, including its replay cursor and
    /// completed effect keys.
    ///
    /// # Errors
    ///
    /// Returns the unsupported error by default or a backend storage error.
    fn get_outbox(&self, _key: OutboxKey) -> Result<Option<OutboxRecord>> {
        Err(Error::Unsupported("outbox read capability".into()))
    }

    /// Lists durable outbox records in key order, including fully-done records.
    ///
    /// # Errors
    ///
    /// Returns the unsupported error by default or a backend storage error.
    fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
        Err(Error::Unsupported("outbox listing capability".into()))
    }

    /// Reads one bounded page of study-scoped durable outbox records.
    ///
    /// The default is deliberately unsupported. A backend that only
    /// implements [`Self::list_outbox`] must not claim bounded traversal by
    /// materializing the complete history and trimming it afterwards.
    /// Implementations return records in immutable terminal-sequence and
    /// [`OutboxKey`] order, include done records, and preserve an explicit
    /// stateless continuation when the limits stop before the request's
    /// history horizon.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`] for a zero or unrepresentable limit,
    /// or a record that cannot fit the byte budget, [`Error::Conflict`] for a foreign,
    /// missing, or inconsistent cursor, and [`Error::Unsupported`] when the
    /// backend has no bounded-page capability.
    fn list_outbox_page(&self, _request: OutboxPageRequest) -> Result<OutboxPage> {
        Err(Error::Unsupported("bounded outbox page capability".into()))
    }

    /// Idempotently acknowledges an externally executed effect.
    ///
    /// # Errors
    ///
    /// Returns the unsupported error by default, a not-found error for an
    /// unknown effect, or a conflict when the effect is not externally
    /// acknowledgeable.
    fn complete_outbox_effect(&self, _request: OutboxEffectCompletion) -> Result<()> {
        Err(Error::Unsupported(
            "outbox effect completion capability".into(),
        ))
    }

    /// Acknowledges one externally executed effect with caller correlation.
    ///
    /// The effect key remains the sole idempotency identity. The default
    /// delegates to [`Self::complete_outbox_effect`] for source-compatible
    /// implementations; [`OperationId::NONE`] means no live caller (usually
    /// recovery).
    ///
    /// # Errors
    ///
    /// Returns the same error as [`Self::complete_outbox_effect`].
    fn complete_outbox_effect_with_operation(
        &self,
        request: OutboxEffectCompletion,
        _operation: OperationId,
    ) -> Result<()> {
        self.complete_outbox_effect(request)
    }

    /// Idempotently creates the replacement described by a durable effect.
    ///
    /// The effect key, rather than a caller-generated trial id, is the
    /// idempotency key. A crash after creation and before the caller receives
    /// the result therefore returns the already-created result on replay.
    ///
    /// # Errors
    ///
    /// Returns the unsupported error by default, a not-found error for an
    /// unknown effect, or a validation/storage error while creating the
    /// replacement.
    fn create_replacement(&self, _effect: OutboxEffectKey) -> Result<ReplacementOutcome> {
        Err(Error::Unsupported("outbox replacement capability".into()))
    }

    /// Creates one replacement with caller correlation.
    ///
    /// The effect key remains the sole idempotency identity. The default
    /// delegates to [`Self::create_replacement`] for source-compatible
    /// implementations; [`OperationId::NONE`] means no live caller (usually
    /// recovery).
    ///
    /// # Errors
    ///
    /// Returns the same error as [`Self::create_replacement`].
    fn create_replacement_with_operation(
        &self,
        effect: OutboxEffectKey,
        _operation: OperationId,
    ) -> Result<ReplacementOutcome> {
        self.create_replacement(effect)
    }

    /// Replaces one state blob on a terminal lifecycle-managed trial.
    ///
    /// The operation has no owner token by design, but it still requires a
    /// known terminal trial and an exact trial-owned scope. Canonical
    /// constraint state must use the arity-checked fenced operation instead.
    /// Repeating the same write is a no-op; a different blob replaces the old
    /// finalized value atomically.
    ///
    /// # Errors
    ///
    /// Returns the unsupported error by default, a not-found error for an
    /// unknown trial, or a conflict for a nonterminal trial, a foreign scope,
    /// or canonical constraint state.
    fn put_finalized_state(&self, _request: FinalizedStateRequest) -> Result<()> {
        Err(Error::Unsupported(
            "finalized trial state capability".into(),
        ))
    }

    /// Replaces finalized state with caller correlation.
    ///
    /// The operation is request context and is not persisted with the state
    /// blob. The default delegates to [`Self::put_finalized_state`] for
    /// source-compatible implementations; [`OperationId::NONE`] means no
    /// caller operation is available.
    ///
    /// # Errors
    ///
    /// Returns the same error as [`Self::put_finalized_state`].
    fn put_finalized_state_with_operation(
        &self,
        request: FinalizedStateRequest,
        _operation: OperationId,
    ) -> Result<()> {
        self.put_finalized_state(request)
    }
}

const CHECKPOINT_SCOPE_PREFIX: &str = "atune.checkpoint.";
const CONSTRAINT_SCOPE_PREFIX: &str = "atune.constraints.";
const ESTIMATE_SCOPE_PREFIX: &str = "atune.estimate.";
const FAN_SCOPE_PREFIX: &str = "atune.fan.";
const LINEAGE_SCOPE_PREFIX: &str = "atune.lineage.";
const REPLACEMENT_SCOPE_PREFIX: &str = "atune.replacement.";
const RETRY_SCOPE_PREFIX: &str = "atune.retry.";

fn named_trial_scope_id(name: &str) -> Option<TrialId> {
    [
        CHECKPOINT_SCOPE_PREFIX,
        CONSTRAINT_SCOPE_PREFIX,
        ESTIMATE_SCOPE_PREFIX,
        FAN_SCOPE_PREFIX,
        LINEAGE_SCOPE_PREFIX,
        REPLACEMENT_SCOPE_PREFIX,
        RETRY_SCOPE_PREFIX,
    ]
    .into_iter()
    .find_map(|prefix| {
        let raw = name.strip_prefix(prefix)?.parse::<u64>().ok()?;
        let trial = TrialId::new(raw);
        (name == format!("{prefix}{}", trial.get())).then_some(trial)
    })
}

fn scope_belongs_to_trial(scope: &Scope, study: StudyId, trial: TrialId) -> bool {
    match scope {
        Scope::Trial(candidate) => *candidate == trial,
        Scope::Named(candidate_study, name) => {
            *candidate_study == study && named_trial_scope_id(name) == Some(trial)
        }
        Scope::Study(_) | Scope::Sampler(_) | Scope::Scheduler(_) => false,
    }
}

fn is_constraint_scope(scope: &Scope, study: StudyId, trial: TrialId) -> bool {
    matches!(
        scope,
        Scope::Named(candidate_study, name)
            if *candidate_study == study
                && name == &format!("{CONSTRAINT_SCOPE_PREFIX}{}", trial.get())
    )
}

fn validate_param_batch(seen: &BTreeMap<String, Distribution>, batch: &[ParamWrite]) -> Result<()> {
    let mut in_batch: BTreeMap<&str, &Distribution> = BTreeMap::new();
    for (name, dist, value) in batch {
        dist.validate()?;
        let recorded = seen
            .get(name.as_str())
            .or_else(|| in_batch.get(name.as_str()).copied());
        if let Some(previous) = recorded
            && !previous.is_compatible_with(dist)
        {
            return Err(Error::Incompatible {
                param: name.clone(),
                reason: format!("recorded as {previous:?}, written as {dist:?}"),
            });
        }
        if !dist.contains(value) {
            return Err(Error::OutOfRange {
                param: name.clone(),
                detail: format!("{value:?} is not in the support of {dist:?}"),
            });
        }
        in_batch.entry(name.as_str()).or_insert(dist);
    }
    Ok(())
}

fn validate_scope_state(facts: &LifecycleFacts<'_>, scope: &Scope, blob: &StateBlob) -> Result<()> {
    plan_state_replacement(facts.states.get(scope), blob)
}

fn validate_effect(
    facts: &LifecycleFacts<'_>,
    source: TrialId,
    effect: &OutboxEffectIntent,
) -> Result<()> {
    match &effect.effect {
        OutboxEffect::Resume { trial } => {
            let target = facts
                .effect_targets
                .iter()
                .find(|candidate| candidate.trial == *trial)
                .ok_or_else(|| Error::NotFound(format!("{trial}")))?;
            if target.study != facts.trial.study {
                return Err(Error::Conflict(format!(
                    "resume effect {} crosses studies",
                    effect.id
                )));
            }
            if !matches!(target.state, TrialState::Paused | TrialState::Running) {
                return Err(Error::Conflict(format!(
                    "resume effect {} targets {:?}, not a paused trial",
                    effect.id, target.state
                )));
            }
        }
        OutboxEffect::CreateReplacement(replacement) => {
            if replacement
                .retry_of
                .is_some_and(|retry_of| retry_of != source)
            {
                return Err(Error::Conflict(format!(
                    "replacement effect {} does not retry its terminal source",
                    effect.id
                )));
            }
        }
    }
    Ok(())
}

fn validate_intent(
    facts: &LifecycleFacts<'_>,
    source: TrialId,
    intent: &FinalizationIntent,
) -> Result<()> {
    if let Some(state) = &intent.sampler_state {
        validate_scope_state(facts, &Scope::Sampler(facts.trial.study), state)?;
    }
    if let Some(state) = &intent.scheduler_state {
        validate_scope_state(facts, &Scope::Scheduler(facts.trial.study), state)?;
    }
    let mut ids = BTreeSet::new();
    for effect in &intent.effects {
        if !ids.insert(effect.id) {
            return Err(Error::Conflict(format!(
                "outbox effect id {} is duplicated",
                effect.id
            )));
        }
        validate_effect(facts, source, effect)?;
    }
    Ok(())
}

fn validate_terminal_outcome(facts: &LifecycleFacts<'_>, outcome: &TerminalOutcome) -> Result<()> {
    if let TerminalOutcome::Complete(values) = outcome
        && values.len() != facts.objectives
    {
        return Err(Error::Conflict(format!(
            "terminal complete: study declares {} objective(s), got {}",
            facts.objectives,
            values.len()
        )));
    }
    Ok(())
}

fn token_matches(facts: &LifecycleFacts<'_>, token: TrialOwnerToken) -> bool {
    facts.trial.managed
        && facts.trial.trial == token.trial_id()
        && facts.trial.state == TrialState::Running
        && facts.trial.owner == Some(token.worker())
        && facts.trial.epoch == token.epoch()
}

fn next_sequence(facts: &LifecycleFacts<'_>) -> Result<u64> {
    facts
        .study_seq
        .checked_add(1)
        .ok_or_else(|| Error::Storage("sequence counter overflowed".into()))
}

fn current_outbox<'a>(facts: &'a LifecycleFacts<'a>, key: OutboxKey) -> Result<&'a OutboxRecord> {
    if facts.trial.trial != key.trial_id() {
        return Err(Error::Conflict(format!(
            "outbox {} does not belong to {}",
            key.trial_id(),
            facts.trial.trial
        )));
    }
    let Some(record) = facts.outbox else {
        if facts.trial.epoch > key.epoch() {
            return Err(Error::LeaseLost);
        }
        return Err(Error::NotFound(format!(
            "outbox {}:{}",
            key.trial_id(),
            key.epoch()
        )));
    };
    if record.key != key {
        return Err(Error::Conflict(format!(
            "outbox facts do not match {}:{}",
            key.trial_id(),
            key.epoch()
        )));
    }
    Ok(record)
}

/// Validates one bounded lifecycle request and returns the backend-neutral
/// semantic plan. The caller must apply the returned plan while retaining the
/// same lock or transaction used to gather `facts`.
#[doc(hidden)]
#[allow(
    clippy::too_many_lines,
    reason = "one bounded planner owns lifecycle semantics"
)]
pub fn plan_lifecycle(
    facts: &LifecycleFacts<'_>,
    request: LifecycleRequest<'_>,
) -> Result<LifecyclePlan> {
    match request {
        LifecycleRequest::Claim(request) => {
            let trial = match request.target {
                ClaimTarget::Reservation(reservation) => reservation.trial_id(),
                ClaimTarget::Paused(trial) => trial,
            };
            if !facts.trial.managed {
                return Err(Error::Unsupported(
                    "claim requires the trial lifecycle capability".into(),
                ));
            }
            let required = match request.target {
                ClaimTarget::Reservation(_) => TrialState::Waiting,
                ClaimTarget::Paused(_) => TrialState::Paused,
            };
            if facts.trial.state != required || facts.trial.owner.is_some() {
                return Err(Error::LeaseLost);
            }
            validate_param_batch(facts.seen, &request.params)?;
            if let Some((scope, blob)) = &request.state {
                if !scope_belongs_to_trial(scope, facts.trial.study, trial) {
                    return Err(Error::Conflict(format!(
                        "claim state scope does not belong to {trial}"
                    )));
                }
                validate_scope_state(facts, scope, blob)?;
            }
            let epoch = facts
                .trial
                .epoch
                .checked_add(1)
                .ok_or_else(|| Error::Storage("lease epoch counter overflowed".into()))?;
            let heartbeat_seq =
                facts.trial.heartbeat_seq.checked_add(1).ok_or_else(|| {
                    Error::Storage("heartbeat sequence counter overflowed".into())
                })?;
            next_sequence(facts)?;
            Ok(LifecyclePlan::Claim {
                trial,
                worker: request.worker,
                epoch,
                heartbeat_seq,
            })
        }
        LifecycleRequest::Fenced(request) => {
            if !facts.trial.managed {
                return Err(Error::Unsupported(
                    "fenced mutation requires the trial lifecycle capability".into(),
                ));
            }
            if !token_matches(facts, request.token) {
                return Err(Error::LeaseLost);
            }
            let mut constraint_arity = facts.constraint_arity;
            let pause = match &request.mutation {
                FencedMutation::WriteParams(batch) => {
                    validate_param_batch(facts.seen, batch)?;
                    false
                }
                FencedMutation::Report { .. } => false,
                FencedMutation::SetUserAttr { key, .. } => {
                    validate_user_attr_key(key)?;
                    false
                }
                FencedMutation::PutState { scope, blob } => {
                    if !scope_belongs_to_trial(scope, facts.trial.study, facts.trial.trial) {
                        return Err(Error::Conflict(format!(
                            "fenced state scope does not belong to {}",
                            facts.trial.trial
                        )));
                    }
                    if is_constraint_scope(scope, facts.trial.study, facts.trial.trial) {
                        return Err(Error::Conflict(
                            "constraint state requires an exact-arity mutation".into(),
                        ));
                    }
                    validate_scope_state(facts, scope, blob)?;
                    false
                }
                FencedMutation::PutConstraints { scope, blob, arity } => {
                    if !is_constraint_scope(scope, facts.trial.study, facts.trial.trial) {
                        return Err(Error::Conflict(format!(
                            "constraint state scope does not belong to {}",
                            facts.trial.trial
                        )));
                    }
                    if let Some(expected) = constraint_arity
                        && expected != *arity
                    {
                        return Err(Error::Conflict(format!(
                            "study constraint arity is {expected}, got {arity}"
                        )));
                    }
                    validate_scope_state(facts, scope, blob)?;
                    constraint_arity = Some(*arity);
                    false
                }
                FencedMutation::Pause => true,
                FencedMutation::PauseWithState {
                    sampler_state,
                    scheduler_state,
                } => {
                    if let Some(state) = sampler_state {
                        validate_scope_state(facts, &Scope::Sampler(facts.trial.study), state)?;
                    }
                    if let Some(state) = scheduler_state {
                        validate_scope_state(facts, &Scope::Scheduler(facts.trial.study), state)?;
                    }
                    true
                }
            };
            next_sequence(facts)?;
            Ok(LifecyclePlan::Fenced {
                pause,
                constraint_arity,
            })
        }
        LifecycleRequest::Terminal { request, intent } => {
            if !facts.trial.managed {
                return Err(Error::Unsupported(
                    "terminal transition requires the trial lifecycle capability".into(),
                ));
            }
            if !token_matches(facts, request.token) {
                return Err(Error::LeaseLost);
            }
            validate_terminal_outcome(facts, &request.outcome)?;
            validate_intent(facts, facts.trial.trial, intent)?;
            let key = OutboxKey::from_token(request.token);
            if facts.outbox.is_some_and(|record| record.key == key) {
                return Err(Error::Conflict(format!(
                    "outbox {}:{} already exists",
                    key.trial_id(),
                    key.epoch()
                )));
            }
            next_sequence(facts)?;
            Ok(LifecyclePlan::Terminal { key })
        }
        LifecycleRequest::FailStale(request) => {
            if !facts.trial.managed {
                return Err(Error::Unsupported(
                    "stale failure requires the trial lifecycle capability".into(),
                ));
            }
            let observation = request.observation;
            if facts.trial.trial != observation.trial_id() {
                return Err(Error::Conflict(format!(
                    "stale observation {} does not match {}",
                    observation.trial_id(),
                    facts.trial.trial
                )));
            }
            let matches = facts.trial.state == observation.state()
                && facts.trial.owner == observation.owner()
                && facts.trial.epoch == observation.epoch()
                && facts.trial.heartbeat_millis == observation.heartbeat_millis()
                && facts.trial.heartbeat_seq == observation.heartbeat_seq();
            if !matches
                || facts.trial.heartbeat_millis.is_none()
                || facts.trial.state != TrialState::Running
                || facts.trial.owner.is_none()
            {
                return Ok(LifecyclePlan::StaleRaceLost);
            }
            validate_intent(facts, facts.trial.trial, &request.intent)?;
            let owner = facts.trial.owner.ok_or_else(|| {
                Error::Storage(format!(
                    "stale failure for {} has no owner",
                    facts.trial.trial
                ))
            })?;
            let key = OutboxKey::new(facts.trial.trial, owner, observation.epoch());
            if facts.outbox.is_some_and(|record| record.key == key) {
                return Err(Error::Conflict(format!(
                    "stale-failure outbox {}:{} already exists",
                    key.trial_id(),
                    key.epoch()
                )));
            }
            next_sequence(facts)?;
            Ok(LifecyclePlan::StaleWon { key })
        }
        LifecycleRequest::AdvanceOutbox(request) => {
            let key = request.key;
            let record = current_outbox(facts, key)?;
            // Replays of an already-passed phase deliberately precede every
            // payload/state/effect validation.
            if record.phase.is_done() || record.phase > request.phase {
                return Ok(LifecyclePlan::AdvanceOutbox {
                    phase: record.phase,
                    changed: false,
                });
            }
            if record.phase < request.phase {
                return Err(Error::Conflict(format!(
                    "outbox {}:{} cannot skip {:?} from {:?}",
                    key.trial_id(),
                    key.epoch(),
                    request.phase,
                    record.phase
                )));
            }
            validate_terminal_outcome(facts, &record.terminal)?;
            if let Some(state) = &request.sampler_state {
                validate_scope_state(facts, &Scope::Sampler(facts.trial.study), state)?;
            }
            if let Some(state) = &request.scheduler_state {
                validate_scope_state(facts, &Scope::Scheduler(facts.trial.study), state)?;
            }
            let existing_ids = record
                .intent
                .effects
                .iter()
                .map(|effect| effect.id)
                .collect::<BTreeSet<_>>();
            let mut new_ids = BTreeSet::new();
            let mut added = false;
            for effect in &request.effects {
                if existing_ids.contains(&effect.id) {
                    let existing = record
                        .intent
                        .effects
                        .iter()
                        .find(|candidate| candidate.id == effect.id)
                        .ok_or_else(|| {
                            Error::Conflict(format!(
                                "outbox effect {} is not recoverable",
                                effect.id
                            ))
                        })?;
                    if existing != effect {
                        return Err(Error::Conflict(format!(
                            "outbox effect {} differs on replay",
                            effect.id
                        )));
                    }
                } else if !new_ids.insert(effect.id) {
                    return Err(Error::Conflict(format!(
                        "outbox effect id {} is duplicated",
                        effect.id
                    )));
                } else {
                    validate_effect(facts, key.trial_id(), effect)?;
                    added = true;
                }
            }
            let sampler_changed = request
                .sampler_state
                .as_ref()
                .is_some_and(|state| record.intent.sampler_state.as_ref() != Some(state));
            let scheduler_changed = request
                .scheduler_state
                .as_ref()
                .is_some_and(|state| record.intent.scheduler_state.as_ref() != Some(state));
            let next = record
                .phase
                .next()
                .ok_or_else(|| Error::Conflict("a done outbox cannot be advanced".into()))?;
            let all_effects_done = record
                .intent
                .effects
                .iter()
                .chain(request.effects.iter())
                .all(|effect| record.completed_effects.contains(&effect.key(record.key)));
            let phase = if record.phase == OutboxPhase::Effects && !all_effects_done {
                record.phase
            } else {
                next
            };
            Ok(LifecyclePlan::AdvanceOutbox {
                phase,
                changed: added || sampler_changed || scheduler_changed || phase != record.phase,
            })
        }
        LifecycleRequest::CreateReplacement(effect_key) => {
            let record = current_outbox(facts, effect_key.outbox())?;
            let effect = record
                .intent
                .effects
                .iter()
                .find(|effect| effect.id == effect_key.effect_id())
                .ok_or_else(|| {
                    Error::NotFound(format!(
                        "outbox effect {}:{}",
                        effect_key.outbox().trial_id(),
                        effect_key.effect_id()
                    ))
                })?;
            let OutboxEffect::CreateReplacement(replacement) = &effect.effect else {
                return Err(Error::Conflict(
                    "outbox effect is not replacement creation".into(),
                ));
            };
            if record.completed_effects.contains(&effect_key) {
                return Err(Error::Storage(format!(
                    "outbox replacement effect {}:{} is complete without a result",
                    effect_key.outbox().trial_id(),
                    effect_key.effect_id()
                )));
            }
            validate_effect(facts, effect_key.outbox().trial_id(), effect)?;
            if replacement
                .max_trials
                .is_some_and(|limit| facts.created_trials >= limit)
            {
                return Ok(LifecyclePlan::ReplacementExhausted);
            }
            let number = facts.next_number;
            number
                .checked_add(1)
                .ok_or_else(|| Error::Storage("trial number counter overflowed".into()))?;
            next_sequence(facts)?;
            let trial = facts.next_trial;
            trial
                .get()
                .checked_add(1)
                .ok_or_else(|| Error::Storage("trial id counter overflowed".into()))?;
            let metadata = StateBlob::new(
                crate::storage::REPLACEMENT_BLOB_KIND,
                crate::storage::REPLACEMENT_BLOB_VERSION,
                serde_json::json!({
                    "attempt": replacement.attempt,
                    "retry_of": replacement.retry_of,
                }),
            );
            let scope = crate::storage::replacement_scope(facts.trial.study, trial);
            validate_scope_state(facts, &scope, &metadata)?;
            Ok(LifecyclePlan::CreateReplacement {
                trial,
                number,
                metadata,
            })
        }
        LifecycleRequest::FinalizedState(request) => {
            if facts.trial.trial != request.trial {
                return Err(Error::Conflict(format!(
                    "finalized state trial {} does not match {}",
                    request.trial, facts.trial.trial
                )));
            }
            if !facts.trial.managed {
                return Err(Error::Unsupported(
                    "put_finalized_state requires the trial lifecycle capability".into(),
                ));
            }
            if !facts.trial.state.is_finished() {
                return Err(Error::Conflict(format!(
                    "finalized state requires a terminal trial, got {:?}",
                    facts.trial.state
                )));
            }
            if !scope_belongs_to_trial(&request.scope, facts.trial.study, request.trial) {
                return Err(Error::Conflict(format!(
                    "finalized state scope does not belong to {}",
                    request.trial
                )));
            }
            if is_constraint_scope(&request.scope, facts.trial.study, request.trial) {
                return Err(Error::Conflict(
                    "constraint state requires an exact-arity mutation".into(),
                ));
            }
            validate_scope_state(facts, &request.scope, &request.blob)?;
            Ok(LifecyclePlan::FinalizedState)
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "planner tests may panic"
)]
mod planner_tests {
    use super::{
        ClaimRequest, ClaimTarget, LifecycleFacts, LifecyclePlan, LifecycleRequest,
        LifecycleTrialFacts, plan_lifecycle,
    };
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, WorkerId};
    use crate::storage::{
        FinalizationIntent, OutboxAdvanceRequest, OutboxEffectIntent, OutboxEffectKey, OutboxKey,
        OutboxPhase, OutboxRecord, ReplacementSpec, Scope, StateBlob,
    };
    use crate::trial::{TrialState, TrialTemplate};
    use std::collections::BTreeMap;

    #[test]
    fn planner_rejects_incompatible_claim_state() {
        let study = StudyId::new(3);
        let trial = TrialId::new(7);
        let scope = Scope::Trial(trial);
        let existing = StateBlob::new("checkpoint", 1, serde_json::json!({"refs": {}}));
        let replacement = StateBlob::new("other", 1, serde_json::json!({}));
        let mut states = BTreeMap::new();
        states.insert(scope.clone(), existing);
        let seen = BTreeMap::new();
        let facts = LifecycleFacts::new(
            LifecycleTrialFacts::new(trial, study, TrialState::Waiting, None, 0, None, 0, true),
            1,
            None,
            0,
            0,
            0,
            trial,
            &seen,
            &states,
            None,
            &[],
        );
        let request = ClaimRequest::new(
            ClaimTarget::Reservation(super::TrialReservation::from_parts(trial)),
            WorkerId::new(11),
            1,
        )
        .with_state(scope, replacement);
        let result = plan_lifecycle(&facts, LifecycleRequest::Claim(&request));
        assert!(matches!(result, Err(Error::Incompatible { .. })));
    }

    #[test]
    fn planner_keeps_new_effect_pending_in_effects_phase() {
        let study = StudyId::new(3);
        let trial = TrialId::new(7);
        let key = OutboxKey::new(trial, WorkerId::new(11), 1);
        let effect = OutboxEffectIntent::replacement(
            4,
            ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
        );
        let record = OutboxRecord {
            key,
            terminal: super::TerminalOutcome::Failed("stale".into()),
            phase: OutboxPhase::Effects,
            intent: FinalizationIntent::default(),
            completed_effects: Vec::new(),
        };
        let seen = BTreeMap::new();
        let states = BTreeMap::new();
        let facts = LifecycleFacts::new(
            LifecycleTrialFacts::new(trial, study, TrialState::Failed, None, 1, None, 0, true),
            1,
            None,
            1,
            8,
            1,
            TrialId::new(8),
            &seen,
            &states,
            Some(&record),
            &[],
        );
        let request = OutboxAdvanceRequest::new(key, OutboxPhase::Effects).with_effect(effect);
        let result = plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&request))
            .expect("new effects stay pending");
        assert_eq!(
            result,
            LifecyclePlan::AdvanceOutbox {
                phase: OutboxPhase::Effects,
                changed: true,
            }
        );
    }

    #[test]
    fn planner_rejects_malformed_complete_payload_but_done_replay_is_a_noop() {
        let study = StudyId::new(3);
        let trial = TrialId::new(7);
        let key = OutboxKey::new(trial, WorkerId::new(11), 1);
        let record = OutboxRecord {
            key,
            terminal: super::TerminalOutcome::Complete(Vec::new()),
            phase: OutboxPhase::Initial,
            intent: FinalizationIntent::default(),
            completed_effects: Vec::new(),
        };
        let seen = BTreeMap::new();
        let states = BTreeMap::new();
        let facts = LifecycleFacts::new(
            LifecycleTrialFacts::new(trial, study, TrialState::Complete, None, 1, None, 0, true),
            1,
            None,
            1,
            8,
            1,
            TrialId::new(8),
            &seen,
            &states,
            Some(&record),
            &[],
        );
        let request = OutboxAdvanceRequest::new(key, OutboxPhase::Initial);
        assert!(matches!(
            plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&request)),
            Err(Error::Conflict(_))
        ));

        let done_record = OutboxRecord {
            phase: OutboxPhase::Done,
            ..record.clone()
        };
        let facts = LifecycleFacts::new(
            facts.trial,
            facts.objectives,
            facts.constraint_arity,
            facts.created_trials,
            facts.next_number,
            facts.study_seq,
            facts.next_trial,
            facts.seen,
            facts.states,
            Some(&done_record),
            facts.effect_targets,
        );
        assert_eq!(
            plan_lifecycle(
                &facts,
                LifecycleRequest::AdvanceOutbox(
                    &OutboxAdvanceRequest::new(key, OutboxPhase::Done,)
                ),
            )
            .expect("done replay is a no-op"),
            LifecyclePlan::AdvanceOutbox {
                phase: OutboxPhase::Done,
                changed: false,
            }
        );
    }

    #[test]
    fn planner_rejects_completed_nonreplacement_effect_as_conflict() {
        let study = StudyId::new(3);
        let trial = TrialId::new(7);
        let key = OutboxKey::new(trial, WorkerId::new(11), 1);
        let effect = OutboxEffectIntent::resume(4, trial);
        let record = OutboxRecord {
            key,
            terminal: super::TerminalOutcome::Failed("done".into()),
            phase: OutboxPhase::Initial,
            intent: FinalizationIntent::new().with_effect(effect.clone()),
            completed_effects: vec![effect.key(key)],
        };
        let seen = BTreeMap::new();
        let states = BTreeMap::new();
        let facts = LifecycleFacts::new(
            LifecycleTrialFacts::new(trial, study, TrialState::Failed, None, 1, None, 0, true),
            1,
            None,
            1,
            8,
            1,
            TrialId::new(8),
            &seen,
            &states,
            Some(&record),
            &[],
        );

        assert!(matches!(
            plan_lifecycle(
                &facts,
                LifecycleRequest::CreateReplacement(OutboxEffectKey::new(key, effect.id())),
            ),
            Err(Error::Conflict(_))
        ));
    }
}
