use super::types::{
    AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest, FinalizedStateRequest,
    LeaseObservation, RenewRequest, ReservationOutcome, ReserveAndCreateRequest, TerminalRequest,
    TrialOwnerToken,
};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::storage::finalization::{
    FinalizationAcquireRequest, FinalizationObservation, FinalizationToken,
};
use crate::storage::{
    FinalizationIntent, OutboxAdvanceRequest, OutboxEffectCompletion, OutboxEffectKey, OutboxKey,
    OutboxPage, OutboxPageRequest, OutboxPhase, OutboxRecord, ReplacementOutcome,
};
use crate::telemetry::OperationId;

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
    /// observation and publish the replacement [`crate::storage::StateBlob`]
    /// in one lock or transaction; this API intentionally has no TTL or
    /// wall-clock expiry.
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
        unsupported_capability("study finalization ownership acquisition capability")
    }

    /// Atomically renews a held study-wide finalization claim.
    ///
    /// Must return in bounded time, as [`renew`](Self::renew) must: the
    /// study joins the claim's renewer before it releases the claim, so a
    /// call that blocks stalls that release.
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
    /// Must return in bounded time. The study renews from a background
    /// worker and joins it before the trial's fenced terminal commit, so a
    /// call that blocks on a stalled backend blocks that commit as well.
    /// Bound backend I/O with timeouts and report an expiry as an error other
    /// than [`Error::LeaseLost`]: it is retried within the lease grace window.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LeaseLost`] for a
    /// stale token and leaves the trial untouched.
    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation>;

    /// Renews several running owners in one call, answering each request in
    /// order with exactly what [`renew`](Self::renew) would answer for it
    /// alone, as a separate call to [`renew`](Self::renew) would answer it.
    ///
    /// A study handle renews every live trial lease it holds through one call
    /// per renewal tick. A refusal is per request: a stale token is
    /// [`Error::LeaseLost`] for its own request only, and the others still
    /// renew. Requests for the same trial apply in order. The default calls
    /// [`renew`](Self::renew) once per request; a backend that can commit the
    /// whole batch under one lock, transaction or durable write overrides it.
    /// Must return in bounded time, as [`renew`](Self::renew) must.
    ///
    /// # Errors
    ///
    /// An `Err` is a failure of the whole call (a lock, transaction or
    /// publication fault) that every request shares; as with a failed
    /// [`renew`](Self::renew), a renewal it covers may still have committed.
    fn renew_batch(&self, requests: &[RenewRequest]) -> Result<Vec<Result<LeaseObservation>>> {
        Ok(requests
            .iter()
            .map(|request| self.renew(*request))
            .collect())
    }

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
        unsupported_capability("terminal finalization outbox capability")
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
        unsupported_capability("owned terminal finalization outbox capability")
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
        unsupported_capability("owned finalization mutation capability")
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
        unsupported_capability("owned finalization outbox advancement capability")
    }

    /// Advances a sequence of outbox phases, in order, under one study-wide
    /// finalization owner during group commit.
    ///
    /// The result is that of calling [`Self::advance_outbox_owned`] once per
    /// request, in order, stopping at the first error: the returned phases
    /// are those calls' results, each request is planned against the effect
    /// of the requests before it (so several phases of one record and
    /// records of several outboxes can share one call), and when a request
    /// fails the requests before it may have committed while it and those
    /// after it have not. Replaying a committed request is the same no-op as
    /// for the single-phase call, so a caller recovers from any error by
    /// replay. A backend may make the committed requests durable under one
    /// lock or transaction and one sync instead of one each; the default
    /// loops over [`Self::advance_outbox_owned`], so every implementation of
    /// the single-phase call already supports this one.
    ///
    /// # Errors
    ///
    /// The first error [`Self::advance_outbox_owned`] would return for the
    /// sequence, or a storage error while making the committed prefix
    /// durable.
    fn advance_outboxes_owned(
        &self,
        owner: FinalizationToken,
        requests: Vec<OutboxAdvanceRequest>,
        operation: OperationId,
    ) -> Result<Vec<OutboxPhase>> {
        requests
            .into_iter()
            .map(|request| self.advance_outbox_owned(owner, request, operation))
            .collect()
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

/// Reports that a [`TrialLifecycleStorage`] capability is not implemented by
/// this backend.
fn unsupported_capability<T>(capability: &'static str) -> Result<T> {
    Err(Error::Unsupported(capability.into()))
}

#[cfg(test)]
mod tests {
    use super::{
        AbandonRequest, ClaimRequest, Error, FailStaleRequest, FencedMutationRequest,
        FinalizationAcquireRequest, FinalizationIntent, FinalizationToken, LeaseObservation,
        OperationId, OutboxAdvanceRequest, OutboxKey, OutboxPhase, RenewRequest,
        ReservationOutcome, ReserveAndCreateRequest, Result, StudyId, TerminalRequest, TrialId,
        TrialLifecycleStorage, TrialOwnerToken,
    };
    use crate::id::WorkerId;
    use crate::storage::{FencedMutation, TerminalOutcome};

    struct DefaultLifecycle;

    impl TrialLifecycleStorage for DefaultLifecycle {
        fn reserve_and_create_if_budget(
            &self,
            _request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            Err(Error::Unsupported("stub".into()))
        }

        fn abandon(&self, _request: AbandonRequest) -> Result<bool> {
            Err(Error::Unsupported("stub".into()))
        }

        fn observe(&self, _trial: TrialId) -> Result<LeaseObservation> {
            Err(Error::Unsupported("stub".into()))
        }

        fn claim(&self, _request: ClaimRequest) -> Result<TrialOwnerToken> {
            Err(Error::Unsupported("stub".into()))
        }

        fn renew(&self, _request: RenewRequest) -> Result<LeaseObservation> {
            Err(Error::Unsupported("stub".into()))
        }

        fn fail_stale(&self, _request: FailStaleRequest) -> Result<bool> {
            Err(Error::Unsupported("stub".into()))
        }

        fn fenced_mutate(&self, _request: FencedMutationRequest) -> Result<()> {
            Err(Error::Unsupported("stub".into()))
        }

        fn terminal(&self, _request: TerminalRequest) -> Result<()> {
            Err(Error::Unsupported("stub".into()))
        }
    }

    #[test]
    fn default_capability_methods_report_unsupported_capability() {
        let storage = DefaultLifecycle;
        let study = StudyId::new(1);
        let trial = TrialId::new(2);
        let worker = WorkerId::new(3);
        let owner = FinalizationToken::new(study, 1);
        let trial_token = TrialOwnerToken::new(trial, worker, 1);
        let terminal_request =
            TerminalRequest::new(trial_token, TerminalOutcome::Complete(vec![1.0]));
        let mutate_request =
            FencedMutationRequest::new(trial_token, FencedMutation::WriteParams(Vec::new()));
        let advance_request =
            OutboxAdvanceRequest::new(OutboxKey::from_token(trial_token), OutboxPhase::Initial);

        assert!(matches!(
            storage.acquire_finalization(FinalizationAcquireRequest::new(study)),
            Err(Error::Unsupported(message))
                if message == "study finalization ownership acquisition capability"
        ));
        assert!(matches!(
            storage.terminal_with_intent(terminal_request.clone(), FinalizationIntent::new()),
            Err(Error::Unsupported(message))
                if message == "terminal finalization outbox capability"
        ));
        assert!(matches!(
            storage.terminal_with_intent_owned(
                owner,
                terminal_request,
                FinalizationIntent::new()
            ),
            Err(Error::Unsupported(message))
                if message == "owned terminal finalization outbox capability"
        ));
        assert!(matches!(
            storage.mutate_owned(owner, mutate_request),
            Err(Error::Unsupported(message))
                if message == "owned finalization mutation capability"
        ));
        assert!(matches!(
            storage.advance_outbox_owned(owner, advance_request, OperationId::NONE),
            Err(Error::Unsupported(message))
                if message == "owned finalization outbox advancement capability"
        ));
    }
}
