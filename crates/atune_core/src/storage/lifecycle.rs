//! Atomic trial ownership and lifecycle capability.
//!
//! [`Storage`](crate::storage::Storage) remains the compatible CRUD/read-model
//! seam. This module is a
//! deliberately narrow opt-in capability for backends that can make trial
//! ownership, leases, and terminal transitions one transaction.  The types in
//! this module are capability values, not wire DTOs: backends may encode them
//! privately when a transport adapter is added later.

use crate::error::Result;
use crate::id::{StudyId, TrialId, WorkerId};
use crate::space::{Distribution, ParamValue};
use crate::storage::{FinalizationIntent, Scope, StateBlob};
use crate::telemetry::OperationId;
use crate::trial::{TrialState, TrialTemplate};
use serde::{Deserialize, Serialize};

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
/// different kind or a newer version is incompatible: return
/// [`Error::Conflict`](crate::error::Error::Conflict) and leave the complete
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
    /// Returns [`Error::NotFound`](crate::error::Error::NotFound) for an
    /// unknown study or [`Error::Storage`](crate::error::Error::Storage) for a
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
    /// Returns [`Error::NotFound`](crate::error::Error::NotFound) for an
    /// unknown reservation and [`Error::Unsupported`](crate::error::Error::Unsupported)
    /// when the trial was not lifecycle-managed.
    fn abandon(&self, request: AbandonRequest) -> Result<bool>;

    /// Reads the complete current lease observation for a trial.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`](crate::error::Error::NotFound) when the
    /// trial does not exist.
    fn observe(&self, trial: TrialId) -> Result<LeaseObservation>;

    /// Atomically claims a reservation or paused trial, writes its initial
    /// parameters/state, and starts a new owner epoch.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LeaseLost`](crate::error::Error::LeaseLost) when the
    /// target is no longer claimable, or a validation/storage error without
    /// changing the trial.
    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken>;

    /// Renews a running owner and returns the new observation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LeaseLost`](crate::error::Error::LeaseLost) for a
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
    /// Returns [`Error::Unsupported`](crate::error::Error::Unsupported) when
    /// the trial is not lifecycle-managed; an observation mismatch is a normal
    /// `Ok(false)` race loss.
    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool>;

    /// Applies one mutation only if the owner/epoch token is still exact.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LeaseLost`](crate::error::Error::LeaseLost) for a
    /// stale token and performs no write.
    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()>;

    /// Validates and commits a terminal outcome only if the owner/epoch token
    /// is still exact.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LeaseLost`](crate::error::Error::LeaseLost) for a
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
    ) -> Result<crate::storage::OutboxKey> {
        Err(crate::error::Error::Unsupported(
            "terminal finalization outbox capability".into(),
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
    fn advance_outbox(
        &self,
        _request: crate::storage::OutboxAdvanceRequest,
    ) -> Result<crate::storage::OutboxPhase> {
        Err(crate::error::Error::Unsupported(
            "outbox phase advancement capability".into(),
        ))
    }

    /// Reads one durable outbox record, including its replay cursor and
    /// completed effect keys.
    ///
    /// # Errors
    ///
    /// Returns the unsupported error by default or a backend storage error.
    fn get_outbox(
        &self,
        _key: crate::storage::OutboxKey,
    ) -> Result<Option<crate::storage::OutboxRecord>> {
        Err(crate::error::Error::Unsupported(
            "outbox read capability".into(),
        ))
    }

    /// Lists durable outbox records in key order, including fully-done records.
    ///
    /// # Errors
    ///
    /// Returns the unsupported error by default or a backend storage error.
    fn list_outbox(&self) -> Result<Vec<crate::storage::OutboxRecord>> {
        Err(crate::error::Error::Unsupported(
            "outbox listing capability".into(),
        ))
    }

    /// Idempotently acknowledges an externally executed effect.
    ///
    /// # Errors
    ///
    /// Returns the unsupported error by default, a not-found error for an
    /// unknown effect, or a conflict when the effect is not externally
    /// acknowledgeable.
    fn complete_outbox_effect(
        &self,
        _request: crate::storage::OutboxEffectCompletion,
    ) -> Result<()> {
        Err(crate::error::Error::Unsupported(
            "outbox effect completion capability".into(),
        ))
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
    fn create_replacement(
        &self,
        _effect: crate::storage::OutboxEffectKey,
    ) -> Result<crate::storage::ReplacementOutcome> {
        Err(crate::error::Error::Unsupported(
            "outbox replacement capability".into(),
        ))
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
        Err(crate::error::Error::Unsupported(
            "finalized trial state capability".into(),
        ))
    }
}
