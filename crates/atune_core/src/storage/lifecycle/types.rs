use crate::id::{StudyId, TrialId, WorkerId};
use crate::space::{Distribution, ParamValue};
use crate::storage::{FinalizationIntent, Scope, StateBlob};
use crate::telemetry::OperationId;
use crate::trial::{FrozenTrial, TrialState, TrialTemplate};
use serde::ser::SerializeTuple;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// One parameter/distribution/value entry written by a lifecycle operation.
///
/// The fixed three-field shape is serialized as the historical tuple, so
/// lifecycle and import payloads retain their existing wire representation.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamWrite {
    /// Parameter name.
    pub name: String,
    /// Declared support for the parameter.
    pub distribution: Distribution,
    /// Sampled parameter value.
    pub value: ParamValue,
}

impl Serialize for ParamWrite {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut tuple = serializer.serialize_tuple(3)?;
        tuple.serialize_element(&self.name)?;
        tuple.serialize_element(&self.distribution)?;
        tuple.serialize_element(&self.value)?;
        tuple.end()
    }
}

impl<'de> Deserialize<'de> for ParamWrite {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (name, distribution, value) =
            <(String, Distribution, ParamValue)>::deserialize(deserializer)?;
        Ok(Self {
            name,
            distribution,
            value,
        })
    }
}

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
    /// Constructs a reservation value for a backend implementation.
    ///
    /// The value is an opaque capability at the API boundary; a backend must
    /// still validate that the referenced record is its own reserved trial.
    #[must_use]
    pub const fn new(trial: TrialId) -> Self {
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
    /// Constructs an owner token for a backend implementation.
    ///
    /// The backend owns token validation; callers must not treat construction
    /// as proof that the token is currently live.
    #[must_use]
    pub const fn new(trial: TrialId, worker: WorkerId, epoch: u64) -> Self {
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
    /// Constructs a lease observation for a backend implementation.
    ///
    /// The observation is a snapshot, not an authorization check; conditional
    /// failover must compare all parts atomically before writing.
    #[must_use]
    pub const fn new(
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

/// Input to [`crate::storage::lifecycle::TrialLifecycleStorage::reserve_and_create_if_budget`].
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
    /// Creates a request to abandon `reservation` for `reason`, with no
    /// correlated operation ([`OperationId::NONE`]).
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
    pub const fn new_with_paused(trial: TrialId) -> Self {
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
#[non_exhaustive]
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
///
/// Serialization retains the legacy terminal grammar and omits pruned values.
/// In-memory lifecycle calls retain them; durable and remote backends require
/// their versioned value-bearing formats before they can do so.
#[derive(Debug, Clone, PartialEq)]
pub enum TerminalOutcome {
    /// Record the final objective values and mark the trial complete.
    Complete(Vec<f64>),
    /// Mark the trial pruned, retaining intermediates and optional objectives.
    /// `None` preserves live scheduler pruning. Supplied values must match
    /// the study's objective arity.
    Pruned(Option<Vec<f64>>),
    /// Record the failure reason and mark the trial failed.
    Failed(String),
}

impl TerminalOutcome {
    /// Sets a trial mirror's terminal state and the values or error this
    /// outcome carries; a pruned outcome without values keeps the trial's
    /// values. Shared by the in-process backends' mirrors.
    pub(crate) fn apply_to(&self, trial: &mut FrozenTrial) {
        match self {
            Self::Complete(values) => {
                trial.values = Some(values.clone());
                trial.state = TrialState::Complete;
            }
            Self::Pruned(values) => {
                if let Some(values) = values {
                    trial.values = Some(values.clone());
                }
                trial.state = TrialState::Pruned;
            }
            Self::Failed(reason) => {
                trial.error = Some(reason.clone());
                trial.state = TrialState::Failed;
            }
        }
    }
}

impl Serialize for TerminalOutcome {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // SQLite v8, journal v8 and remote atomic-import V2 carry pruned
        // values in their own encodings; this legacy serde form keeps the
        // unit encoding.
        #[derive(Serialize)]
        #[serde(rename = "TerminalOutcome")]
        enum Legacy<'values> {
            Complete(&'values [f64]),
            Pruned,
            Failed(&'values str),
        }
        match self {
            Self::Complete(values) => Legacy::Complete(values),
            Self::Pruned(_) => Legacy::Pruned,
            Self::Failed(reason) => Legacy::Failed(reason),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for TerminalOutcome {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "TerminalOutcome")]
        enum Legacy {
            Complete(Vec<f64>),
            Pruned,
            Failed(String),
        }
        Ok(match Legacy::deserialize(deserializer)? {
            Legacy::Complete(values) => Self::Complete(values),
            Legacy::Pruned => Self::Pruned(None),
            Legacy::Failed(reason) => Self::Failed(reason),
        })
    }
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
/// write so raw CRUD cannot bypass trial scope or the constraint-arity check.
#[derive(Debug, Clone, PartialEq, Eq)]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_write_serde_matches_tuple_golden_bytes() {
        let write = ParamWrite {
            name: "lr".to_owned(),
            distribution: Distribution::try_new_with_float(0.0, 1.0)
                .expect("valid float distribution"),
            value: ParamValue::F64(0.25),
        };
        let json = serde_json::to_string(&write).expect("serialize ParamWrite");
        assert_eq!(
            json,
            r#"["lr",{"Float":{"low":0.0,"high":1.0,"log":false,"step":null}},{"F64":0.25}]"#
        );
        let decoded: ParamWrite = serde_json::from_str(&json).expect("deserialize ParamWrite");
        assert_eq!(decoded, write);
    }
}
