//! Lifecycle V1 calls over the control connection: stable operation ids, the
//! one reconnect replay, and the `TrialLifecycleStorage` forwarding with its
//! outbox list walks.

use super::RemoteStorage;
use crate::remote::wire::{
    ClientRole, LifecycleAttempt, LifecycleOperationId, LifecycleOutboxPageRequestRepr,
    LifecycleRequestEnvelope, LifecycleResponseEnvelope, LifecycleV1Request,
    LifecycleV1RequestEnvelope, LifecycleV1Response, Payload, Request,
};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest,
    FinalizationAcquireRequest, FinalizationIntent, FinalizationObservation, FinalizationToken,
    FinalizedStateRequest, LeaseObservation, OutboxAdvanceRequest, OutboxCursor,
    OutboxEffectCompletion, OutboxEffectKey, OutboxKey, OutboxPage, OutboxPageRequest, OutboxPhase,
    OutboxRecord, RenewRequest, ReplacementOutcome, ReservationOutcome, ReserveAndCreateRequest,
    StudyCatalog, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
};
use atune_core::telemetry;
use atune_core::telemetry::{Metric, OperationId, Outcome};
use std::net::SocketAddr;
use std::sync::MutexGuard;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Keeps one metric correlation id for every lifecycle attempt, including a
/// reconnect replay. Lifecycle callers that supplied their own operation id
/// keep it exactly; the lower-level helper assigns a stable per-request value
/// when no caller correlation exists.
fn lifecycle_metric_operation(request: &Request) -> OperationId {
    let Request::Lifecycle {
        envelope: LifecycleRequestEnvelope::LifecycleV1(envelope),
    } = request
    else {
        return OperationId::next();
    };
    if !envelope.correlation.is_none() {
        return envelope.correlation;
    }
    envelope.operation_id.telemetry_operation()
}

/// Marks a lifecycle frame as a replay without changing its operation id,
/// semantic request body, or caller correlation. The server uses the marker to
/// distinguish a safe retry from a fresh execution after its bounded ledger has
/// evicted the completed result.
fn mark_lifecycle_replay(request: &Request) -> Result<Request> {
    let mut replay = request.clone();
    let Request::Lifecycle {
        envelope: LifecycleRequestEnvelope::LifecycleV1(envelope),
    } = &mut replay
    else {
        return Err(Error::Storage(
            "remote: lifecycle replay requested for a non-lifecycle operation".to_owned(),
        ));
    };
    envelope.attempt = LifecycleAttempt::Replay;
    Ok(replay)
}

/// Converts a lost-response recovery failure into the public uncertainty type
/// only for mutations. Reads keep the recovery error that explains the failure.
fn lifecycle_lost_response_error(request: &Request, error: Error) -> Error {
    if !request.is_mutation() || matches!(&error, Error::OutcomeUncertain(_)) {
        return error;
    }
    Error::OutcomeUncertain(format!(
        "remote: lifecycle response was lost and the mutation may have committed: {error}"
    ))
}

fn record_lifecycle_queue_failure(queued: Instant, operation: OperationId) {
    telemetry::record(
        Metric::RemoteQueueTime,
        Outcome::Failed,
        super::micros(queued.elapsed()),
        operation,
    );
    telemetry::record(Metric::RemoteRequestLatency, Outcome::Failed, 0, operation);
}

fn first_lifecycle_call(
    conn: &mut super::Connection,
    request: &Request,
    started: Instant,
    operation: OperationId,
) -> Option<Result<Payload>> {
    match conn.call_tracked(request) {
        Ok(payload) => {
            record_lifecycle_latency(started, operation, Outcome::Ok);
            Some(Ok(payload))
        }
        Err(failure) if !failure.outcome_uncertain => {
            record_lifecycle_latency(started, operation, Outcome::Failed);
            Some(Err(failure.error))
        }
        Err(_) => None,
    }
}

fn record_lifecycle_latency(started: Instant, operation: OperationId, outcome: Outcome) {
    telemetry::record(
        Metric::RemoteRequestLatency,
        outcome,
        super::micros(started.elapsed()),
        operation,
    );
}

fn recover_lifecycle_call(
    storage: &RemoteStorage,
    control: &mut Option<super::Connection>,
    request: &Request,
    started: Instant,
    operation: OperationId,
) -> Result<Payload> {
    let Some(conn) = control.as_mut() else {
        return Err(Error::Storage(
            "remote: lifecycle control connection was not installed".to_owned(),
        ));
    };
    let address = conn.addr;
    let incarnation = conn.server_incarnation;
    let (replacement, refusal) = reconnect_lifecycle(address, incarnation, storage.role, request);
    let Some(mut replacement) = replacement else {
        record_lifecycle_latency(started, operation, Outcome::Failed);
        return Err(refusal.unwrap_or_else(|| {
            Error::Storage("remote: lifecycle control connection was not installed".to_owned())
        }));
    };
    if let Some(error) = refusal {
        *control = Some(replacement);
        record_lifecycle_latency(started, operation, Outcome::Failed);
        return Err(error);
    }
    let (result, outcome) = replay_lifecycle(&mut replacement, request);
    *control = Some(replacement);
    record_lifecycle_latency(started, operation, outcome);
    result
}

fn reconnect_lifecycle(
    address: SocketAddr,
    incarnation: u64,
    role: ClientRole,
    request: &Request,
) -> (Option<super::Connection>, Option<Error>) {
    let replacement = match RemoteStorage::dial_socket(address, role) {
        Ok(connection) => connection,
        Err(error) => {
            return (
                None,
                Some(lifecycle_lost_response_error(
                    request,
                    Error::Storage(format!(
                        "remote: lifecycle response lost and reconnect failed: {error}"
                    )),
                )),
            );
        }
    };
    // The server restarted, and its replay ledger with it. A mutation
    // may have committed before the restart, so nothing is resent.
    if replacement.server_incarnation != incarnation {
        let error = if request.is_mutation() {
            Error::OutcomeUncertain(
                "remote: lifecycle response lost and the server restarted before it could be \
                 replayed; the mutation may have committed"
                    .to_owned(),
            )
        } else {
            Error::Unsupported(
                "remote: lifecycle replay unavailable after server incarnation changed".to_owned(),
            )
        };
        return (Some(replacement), Some(error));
    }
    if !replacement.lifecycle_v1 {
        return (
            Some(replacement),
            Some(lifecycle_lost_response_error(
                request,
                Error::Unsupported(
                    "remote trial lifecycle capability was not negotiated after reconnect"
                        .to_owned(),
                ),
            )),
        );
    }
    (Some(replacement), None)
}

fn replay_lifecycle(
    replacement: &mut super::Connection,
    request: &Request,
) -> (Result<Payload>, Outcome) {
    let replay_request = match mark_lifecycle_replay(request) {
        Ok(request) => request,
        Err(error) => {
            return (
                Err(lifecycle_lost_response_error(request, error)),
                Outcome::Failed,
            );
        }
    };
    let replay = if request.is_mutation() {
        replacement
            .call_tracked(&replay_request)
            .map_err(|failure| {
                (
                    failure.error,
                    failure.outcome_uncertain,
                    failure.replay_unavailable,
                )
            })
    } else {
        replacement
            .call(&replay_request)
            .map_err(|error| (error, false, false))
    };
    let (result, outcome) = match replay {
        Ok(payload) => (Ok(payload), Outcome::Ok),
        Err((error, uncertain, unavailable)) => {
            let error = if request.is_mutation() && (uncertain || unavailable) {
                lifecycle_lost_response_error(request, error)
            } else {
                error
            };
            (Err(error), Outcome::Failed)
        }
    };
    (result, outcome)
}

impl RemoteStorage {
    fn lifecycle_control(
        &self,
        queued: Instant,
        operation: OperationId,
    ) -> Result<MutexGuard<'_, Option<super::Connection>>> {
        let Ok(mut control) = self.control.lock() else {
            record_lifecycle_queue_failure(queued, operation);
            return Err(super::poisoned_lock("lifecycle control"));
        };
        if control.is_none() {
            match Self::dial_socket(self.addr, self.role) {
                Ok(connection) => *control = Some(connection),
                Err(error) => {
                    record_lifecycle_queue_failure(queued, operation);
                    return Err(error);
                }
            }
        }
        if control.is_none() {
            record_lifecycle_queue_failure(queued, operation);
            return Err(Error::Storage(
                "remote: lifecycle control connection was not installed".to_owned(),
            ));
        }
        telemetry::record(
            Metric::RemoteQueueTime,
            Outcome::Ok,
            super::micros(queued.elapsed()),
            operation,
        );
        Ok(control)
    }

    /// Calls one lifecycle request while retaining the same operation id over
    /// a reconnect. The first call can commit on the server and then lose its
    /// response; retrying the exact envelope lets the server return its replay
    /// entry instead of executing the mutation again.
    ///
    /// A reconnect that reaches a restarted server (a new incarnation) has no
    /// ledger to replay against, so nothing is resent: a mutation fails with
    /// [`Error::OutcomeUncertain`], because it may have committed before the
    /// restart, and a read with [`Error::Unsupported`]. If reconnect or replay
    /// cannot establish the result, a mutation returns [`Error::OutcomeUncertain`].
    fn lifecycle_payload(&self, request: &Request) -> Result<Payload> {
        let queued = Instant::now();
        let operation = lifecycle_metric_operation(request);
        let mut control = self.lifecycle_control(queued, operation)?;
        let Some(conn) = control.as_mut() else {
            return Err(Error::Storage(
                "remote: lifecycle control connection was not installed".to_owned(),
            ));
        };
        let started = Instant::now();
        if let Some(result) = first_lifecycle_call(conn, request, started, operation) {
            return result;
        }
        recover_lifecycle_call(self, &mut control, request, started, operation)
    }

    /// Sends one version-one lifecycle operation only after its capability was
    /// negotiated. A missing capability is explicit `Unsupported`; no raw CRUD
    /// emulation is attempted. Legacy outbox/finalized-state calls use
    /// `OperationId::NONE`; their additive context methods can carry a real
    /// caller operation without changing the wire body.
    fn lifecycle_call(&self, request: LifecycleV1Request) -> Result<LifecycleV1Response> {
        self.lifecycle_call_for(request, OperationId::NONE)
    }

    /// A lifecycle call whose only successful answer is `Unit`; `method`
    /// names it in the unexpected-response error.
    fn lifecycle_unit_call(
        &self,
        request: LifecycleV1Request,
        correlation: OperationId,
        method: &'static str,
    ) -> Result<()> {
        match self.lifecycle_call_for(request, correlation)? {
            LifecycleV1Response::Unit => Ok(()),
            _ => Err(super::unexpected(method)),
        }
    }

    /// A lifecycle call whose only successful answer is `Bool`; `method`
    /// names it in the unexpected-response error.
    fn lifecycle_bool_call<R: Into<LifecycleV1Request>>(
        &self,
        request: R,
        correlation: OperationId,
        method: &'static str,
    ) -> Result<bool> {
        match self.lifecycle_call_for(request.into(), correlation)? {
            LifecycleV1Response::Bool(value) => Ok(value),
            _ => Err(super::unexpected(method)),
        }
    }

    /// [`lifecycle_call`](Self::lifecycle_call) carrying the caller's
    /// correlation id, so the server logs the same id the worker's own events
    /// carry and the two processes' records of one trial can be joined.
    fn lifecycle_call_for(
        &self,
        request: LifecycleV1Request,
        correlation: OperationId,
    ) -> Result<LifecycleV1Response> {
        let method = self.validate_lifecycle_call(&request)?;
        let sequence = next_lifecycle_operation(&self.next_operation)?;
        let request = Request::Lifecycle {
            envelope: LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
                operation_id: LifecycleOperationId::new(self.client_namespace, sequence),
                attempt: LifecycleAttempt::Initial,
                correlation,
                request,
            }),
        };
        match self.lifecycle_payload(&request)? {
            Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(response)) => Ok(response),
            _ => Err(super::unexpected(method)),
        }
    }

    fn validate_lifecycle_call(&self, request: &LifecycleV1Request) -> Result<&'static str> {
        if !self.lifecycle_v1 {
            return Err(Error::Unsupported(
                "remote trial lifecycle capability was not negotiated".to_owned(),
            ));
        }
        if matches!(request, LifecycleV1Request::ListOutboxPage { .. }) && !self.outbox_pages {
            return Err(Error::Unsupported(
                "remote bounded outbox pages capability was not negotiated".to_owned(),
            ));
        }
        if request.requires_finalization_ownership() && !self.finalization_ownership_v1 {
            return Err(Error::Unsupported(
                "remote finalization-ownership capability was not negotiated".to_owned(),
            ));
        }
        Ok(request.method())
    }
}

fn next_lifecycle_operation(next_operation: &AtomicU64) -> Result<u64> {
    // A checked increment returning the previous value. Spelled as a
    // compare-exchange loop because `fetch_update` is deprecated and its
    // replacement, `try_update`, is newer than the 1.92 MSRV.
    let mut sequence = next_operation.load(Ordering::Relaxed);
    loop {
        let next = sequence.checked_add(1).ok_or_else(|| {
            Error::Storage("remote: lifecycle operation sequence exhausted".to_owned())
        })?;
        match next_operation.compare_exchange_weak(
            sequence,
            next,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return Ok(sequence),
            Err(actual) => sequence = actual,
        }
    }
}

impl RemoteStorage {
    fn list_outbox_legacy(&self) -> Result<Vec<OutboxRecord>> {
        match self.lifecycle_call(LifecycleV1Request::ListOutbox)? {
            LifecycleV1Response::Outboxes(records) => {
                records.into_iter().map(TryInto::try_into).collect()
            }
            _ => Err(super::unexpected("lifecycle.list_outbox")),
        }
    }

    fn list_outbox_study_pages(&self, study: StudyId) -> Result<Vec<OutboxRecord>> {
        let mut records = Vec::new();
        let mut after = None;
        let mut horizon = None;
        loop {
            let request = OutboxPageRequest::new_with_defaults(study);
            let request = match after {
                Some(cursor) => request.with_after(cursor),
                None => request,
            };
            let page = self.list_outbox_page(request)?;
            validate_outbox_study_page(&page, study, &mut horizon)?;
            match append_outbox_study_page(page, &mut records, after)? {
                Some(next) => after = Some(next),
                None => break,
            }
        }
        Ok(records)
    }
}

fn validate_outbox_study_page(
    page: &OutboxPage,
    study: StudyId,
    horizon: &mut Option<u64>,
) -> Result<()> {
    if let Some(expected) = *horizon {
        if expected != page.horizon {
            return Err(Error::Conflict(
                "remote outbox page horizon changed during traversal".to_owned(),
            ));
        }
    } else {
        *horizon = Some(page.horizon);
    }
    for item in &page.items {
        if item.cursor.study() != study || item.cursor.key() != item.record.key {
            return Err(Error::Conflict(
                "remote outbox page item cursor does not match its record".to_owned(),
            ));
        }
        if item.cursor.horizon() != page.horizon {
            return Err(Error::Conflict(
                "remote outbox page item has a mismatched horizon".to_owned(),
            ));
        }
    }
    Ok(())
}

fn append_outbox_study_page(
    page: OutboxPage,
    records: &mut Vec<OutboxRecord>,
    after: Option<OutboxCursor>,
) -> Result<Option<OutboxCursor>> {
    records.extend(page.items.into_iter().map(|item| item.record));
    if !page.more {
        if page.next.is_some() {
            return Err(Error::Conflict(
                "remote complete outbox page carried a continuation".to_owned(),
            ));
        }
        return Ok(None);
    }
    let next = page.next.ok_or_else(|| {
        Error::Storage(
            "remote incomplete outbox page was missing its continuation cursor".to_owned(),
        )
    })?;
    let last = records.last().ok_or_else(|| {
        Error::Storage(
            "remote incomplete outbox page was empty and could not make progress".to_owned(),
        )
    })?;
    if next.key() != last.key {
        return Err(Error::Conflict(
            "remote outbox page continuation does not match its final item".to_owned(),
        ));
    }
    if after.is_some_and(|previous| next <= previous) {
        return Err(Error::Conflict(
            "remote outbox page continuation did not advance".to_owned(),
        ));
    }
    Ok(Some(next))
}

impl TrialLifecycleStorage for RemoteStorage {
    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        let correlation = request.operation;
        match self.lifecycle_call_for(request.into(), correlation)? {
            LifecycleV1Response::Reservation(outcome) => Ok(outcome.into()),
            _ => Err(super::unexpected("lifecycle.reserve_and_create")),
        }
    }

    fn abandon(&self, request: AbandonRequest) -> Result<bool> {
        let correlation = request.operation;
        self.lifecycle_bool_call(request, correlation, "lifecycle.abandon")
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        match self.lifecycle_call(LifecycleV1Request::Observe { trial: trial.get() })? {
            LifecycleV1Response::Observation(observation) => Ok(observation.into()),
            _ => Err(super::unexpected("lifecycle.observe")),
        }
    }

    fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
        match self.lifecycle_call(LifecycleV1Request::ObserveFinalization { study: study.get() })? {
            LifecycleV1Response::FinalizationObservation(observation) => Ok(observation.into()),
            _ => Err(super::unexpected("lifecycle.observe_finalization")),
        }
    }

    fn acquire_finalization(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<FinalizationToken> {
        match self.lifecycle_call(LifecycleV1Request::AcquireFinalization {
            request: request.into(),
        })? {
            LifecycleV1Response::FinalizationToken(token) => Ok(token.into()),
            _ => Err(super::unexpected("lifecycle.acquire_finalization")),
        }
    }

    fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
        match self.lifecycle_call(LifecycleV1Request::RenewFinalization {
            token: token.into(),
        })? {
            LifecycleV1Response::FinalizationObservation(observation) => Ok(observation.into()),
            _ => Err(super::unexpected("lifecycle.renew_finalization")),
        }
    }

    fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
        match self.lifecycle_call(LifecycleV1Request::ReleaseFinalization {
            token: token.into(),
        })? {
            LifecycleV1Response::Unit => Ok(()),
            _ => Err(super::unexpected("lifecycle.release_finalization")),
        }
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        let correlation = request.operation;
        match self.lifecycle_call_for(request.into(), correlation)? {
            LifecycleV1Response::OwnerToken(token) => Ok(token.into()),
            _ => Err(super::unexpected("lifecycle.claim")),
        }
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        let correlation = request.operation;
        match self.lifecycle_call_for(request.into(), correlation)? {
            LifecycleV1Response::Observation(observation) => Ok(observation.into()),
            _ => Err(super::unexpected("lifecycle.renew")),
        }
    }

    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
        let correlation = request.operation;
        self.lifecycle_bool_call(request, correlation, "lifecycle.fail_stale")
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        let correlation = request.operation;
        self.lifecycle_unit_call(request.try_into()?, correlation, "lifecycle.fenced_mutate")
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        let correlation = request.operation;
        self.lifecycle_unit_call(request.try_into()?, correlation, "lifecycle.terminal")
    }

    fn terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        let correlation = request.operation;
        match self.lifecycle_call_for((request, intent).try_into()?, correlation)? {
            LifecycleV1Response::OutboxKey(key) => Ok(key.into()),
            _ => Err(super::unexpected("lifecycle.terminal_with_intent")),
        }
    }

    fn terminal_with_intent_owned(
        &self,
        owner: FinalizationToken,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        let correlation = request.operation;
        match self.lifecycle_call_for(
            LifecycleV1Request::TerminalWithIntentOwned {
                owner: owner.into(),
                token: request.token.into(),
                outcome: request.outcome.try_into()?,
                intent: intent.into(),
            },
            correlation,
        )? {
            LifecycleV1Response::OutboxKey(key) => Ok(key.into()),
            _ => Err(super::unexpected("lifecycle.terminal_with_intent_owned")),
        }
    }

    fn mutate_owned(&self, owner: FinalizationToken, request: FencedMutationRequest) -> Result<()> {
        let correlation = request.operation;
        match self.lifecycle_call_for(
            LifecycleV1Request::MutateOwned {
                owner: owner.into(),
                token: request.token.into(),
                mutation: request.mutation.try_into()?,
            },
            correlation,
        )? {
            LifecycleV1Response::Unit => Ok(()),
            _ => Err(super::unexpected("lifecycle.mutate_owned")),
        }
    }

    fn advance_outbox_owned(
        &self,
        owner: FinalizationToken,
        request: OutboxAdvanceRequest,
        operation: OperationId,
    ) -> Result<OutboxPhase> {
        match self.lifecycle_call_for(
            LifecycleV1Request::AdvanceOutboxOwned {
                owner: owner.into(),
                request: request.into(),
            },
            operation,
        )? {
            LifecycleV1Response::OutboxPhase(phase) => Ok(phase.into()),
            _ => Err(super::unexpected("lifecycle.advance_outbox_owned")),
        }
    }

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        self.advance_outbox_with_operation(request, OperationId::NONE)
    }

    fn advance_outbox_with_operation(
        &self,
        request: OutboxAdvanceRequest,
        operation: OperationId,
    ) -> Result<OutboxPhase> {
        match self.lifecycle_call_for(request.into(), operation)? {
            LifecycleV1Response::OutboxPhase(phase) => Ok(phase.into()),
            _ => Err(super::unexpected("lifecycle.advance_outbox")),
        }
    }

    fn get_outbox(&self, key: OutboxKey) -> Result<Option<OutboxRecord>> {
        match self.lifecycle_call(key.into())? {
            LifecycleV1Response::Outbox(record) => record.map(TryInto::try_into).transpose(),
            _ => Err(super::unexpected("lifecycle.get_outbox")),
        }
    }

    fn list_outbox_page(&self, request: OutboxPageRequest) -> Result<OutboxPage> {
        let wire_request = LifecycleOutboxPageRequestRepr::from(request);
        match self.lifecycle_call(LifecycleV1Request::ListOutboxPage {
            request: wire_request,
        })? {
            LifecycleV1Response::OutboxPage(page) => page.try_into(),
            _ => Err(super::unexpected("lifecycle.list_outbox_page")),
        }
    }

    fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
        if !self.outbox_pages {
            return self.list_outbox_legacy();
        }
        let studies = match self.list_studies() {
            Ok(studies) => studies,
            // A backend may expose lifecycle without the optional catalog
            // seam. Preserve the legacy compatibility API in that case.
            Err(Error::Unsupported(_)) => return self.list_outbox_legacy(),
            Err(error) => return Err(error),
        };
        let mut records = Vec::new();
        for study in studies {
            match self.list_outbox_study_pages(study.id) {
                Ok(study_records) => records.extend(study_records),
                // A custom lifecycle backend may implement the legacy list
                // seam but retain the additive page method's default
                // `Unsupported`. The negotiated transport field cannot prove
                // an implementation override, so preserve the old convenience
                // path when the backend declines the new seam.
                // The full public list is intentionally unbounded. A finite
                // page can reject one large record while the legacy response
                // still fits the transport frame, so recover through that
                // source-compatible seam instead of surfacing the page bound.
                Err(Error::Unsupported(_) | Error::ResourceLimit { .. }) => {
                    return self.list_outbox_legacy();
                }
                Err(error) => return Err(error),
            }
        }
        // The legacy convenience API is key ordered, whereas bounded pages
        // are ordered by immutable terminal sequence. Restore the old public
        // order after assembling all study-scoped pages.
        records.sort_unstable_by_key(|record| record.key);
        Ok(records)
    }

    fn complete_outbox_effect(&self, request: OutboxEffectCompletion) -> Result<()> {
        self.complete_outbox_effect_with_operation(request, OperationId::NONE)
    }

    fn complete_outbox_effect_with_operation(
        &self,
        request: OutboxEffectCompletion,
        operation: OperationId,
    ) -> Result<()> {
        self.lifecycle_unit_call(
            request.into(),
            operation,
            "lifecycle.complete_outbox_effect",
        )
    }

    fn create_replacement(&self, effect: OutboxEffectKey) -> Result<ReplacementOutcome> {
        self.create_replacement_with_operation(effect, OperationId::NONE)
    }

    fn create_replacement_with_operation(
        &self,
        effect: OutboxEffectKey,
        operation: OperationId,
    ) -> Result<ReplacementOutcome> {
        match self.lifecycle_call_for(effect.into(), operation)? {
            LifecycleV1Response::Replacement(outcome) => Ok(outcome.into()),
            _ => Err(super::unexpected("lifecycle.create_replacement")),
        }
    }

    fn put_finalized_state(&self, request: FinalizedStateRequest) -> Result<()> {
        self.put_finalized_state_with_operation(request, OperationId::NONE)
    }

    fn put_finalized_state_with_operation(
        &self,
        request: FinalizedStateRequest,
        operation: OperationId,
    ) -> Result<()> {
        self.lifecycle_unit_call(request.into(), operation, "lifecycle.put_finalized_state")
    }
}

#[cfg(test)]
mod tests {
    use super::RemoteStorage;
    use crate::remote::server::tests::open_remote_event_gates;
    use crate::remote::wire::{
        self, ClientHello, LifecycleAttempt, LifecycleCapability, LifecycleRequestEnvelope,
        LifecycleResponseEnvelope, LifecycleV1Response, MAX_FRAME_BYTES, Payload, Request,
        RequestEnvelope, ResponseEnvelopeRef, ServerHello, WIRE_VERSION, WireError, WireResult,
    };
    use atune_core::error::Error;
    use atune_core::id::{StudyId, TrialId, WorkerId};
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, FinalizationIntent, OutboxCursor, OutboxKey, OutboxPage,
        OutboxPageItem, OutboxPhase, OutboxRecord, StudySummary, TerminalOutcome,
        TrialLifecycleStorage,
    };
    use atune_core::telemetry::METRICS_TARGET;
    use std::collections::{BTreeMap, VecDeque};
    use std::fmt::Debug;
    use std::io::BufReader;
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Metadata, Subscriber, subscriber};

    #[derive(Default)]
    struct MetricFields(BTreeMap<String, String>);

    impl Visit for MetricFields {
        fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
            self.0.insert(field.name().to_owned(), format!("{value:?}"));
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_owned(), value.to_owned());
        }

        fn record_u64(&mut self, field: &Field, value: u64) {
            self.0.insert(field.name().to_owned(), value.to_string());
        }
    }

    #[derive(Clone, Default)]
    struct MetricCapture(Arc<Mutex<Vec<BTreeMap<String, String>>>>);

    impl Subscriber for MetricCapture {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.target() == METRICS_TARGET
        }

        fn new_span(&self, _attributes: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }

        fn record(&self, _span: &Id, _values: &Record<'_>) {}

        fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

        fn event(&self, event: &Event<'_>) {
            let mut fields = MetricFields::default();
            event.record(&mut fields);
            self.0.lock().unwrap().push(fields.0);
        }

        fn enter(&self, _span: &Id) {}

        fn exit(&self, _span: &Id) {}
    }

    /// Negotiates the supported client capabilities on one accepted socket.
    fn accept_client_hello(reader: &mut BufReader<TcpStream>, stream: &mut TcpStream) {
        let bytes = wire::read_frame(reader, MAX_FRAME_BYTES).unwrap().unwrap();
        let hello: ClientHello = serde_json::from_slice(&bytes).unwrap();
        wire::write_frame(
            stream,
            &ServerHello {
                atune_wire: WIRE_VERSION,
                accepted: true,
                lifecycle: Some(LifecycleCapability::CURRENT),
                outbox_pages: Some(wire::OutboxPagesCapability::CURRENT),
                atomic_import: None,
                finalization_ownership: None,
                storage_error_escaping: None,
                error: None,
                server_incarnation: 7,
                role: hello.role,
                page_tokens: true,
            },
        )
        .unwrap();
    }

    /// Builds a public client while a peer completes its initial data handshake.
    fn remote_with_poisonable_control() -> (RemoteStorage, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            accept_client_hello(&mut reader, &mut stream);
        });
        (RemoteStorage::try_new(addr).unwrap(), peer)
    }

    /// Serves catalog and lifecycle-page requests on one negotiated connection.
    fn outbox_worker(
        mut reader: BufReader<TcpStream>,
        mut stream: TcpStream,
        pages: Arc<Mutex<VecDeque<OutboxPage>>>,
    ) -> JoinHandle<usize> {
        thread::spawn(move || {
            let mut answered = 0;
            while let Ok(Some(bytes)) = wire::read_frame(&mut reader, MAX_FRAME_BYTES) {
                let request: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
                let (result, finished) = match request.request {
                    Request::CatalogList => (
                        WireResult::Ok(Payload::StudySummaries(vec![StudySummary::new(
                            StudyId::new(1),
                            "outbox-test",
                        )])),
                        true,
                    ),
                    Request::Lifecycle {
                        envelope: LifecycleRequestEnvelope::LifecycleV1(_),
                    } => {
                        let page = pages.lock().unwrap().pop_front().unwrap();
                        (
                            WireResult::Ok(Payload::Lifecycle(
                                LifecycleResponseEnvelope::LifecycleV1(
                                    LifecycleV1Response::OutboxPage(page.into()),
                                ),
                            )),
                            false,
                        )
                    }
                    other => panic!("unexpected public list request: {other:?}"),
                };
                if wire::write_frame(
                    &mut stream,
                    &ResponseEnvelopeRef {
                        seq: request.seq,
                        request_id: request.request_id,
                        result: &result,
                    },
                )
                .is_err()
                {
                    break;
                }
                answered += 1;
                if finished {
                    break;
                }
            }
            answered
        })
    }

    /// Provides catalog and lifecycle-page replies to the public list API.
    fn outbox_peer(pages: Vec<OutboxPage>) -> (RemoteStorage, JoinHandle<usize>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let pages = Arc::new(Mutex::new(VecDeque::from(pages)));
        let peer_pages = Arc::clone(&pages);
        let peer = thread::spawn(move || {
            let (mut data, _) = listener.accept().unwrap();
            let mut data_reader = BufReader::new(data.try_clone().unwrap());
            accept_client_hello(&mut data_reader, &mut data);
            let data_worker = outbox_worker(data_reader, data, Arc::clone(&peer_pages));

            let (mut control, _) = listener.accept().unwrap();
            let mut control_reader = BufReader::new(control.try_clone().unwrap());
            accept_client_hello(&mut control_reader, &mut control);
            let control_worker = outbox_worker(control_reader, control, peer_pages);
            data_worker.join().unwrap() + control_worker.join().unwrap()
        });
        let remote = RemoteStorage::try_new(addr).unwrap();
        (remote, peer)
    }

    /// Makes a terminal record carrying the supplied outbox key.
    fn record(key: OutboxKey) -> OutboxRecord {
        OutboxRecord {
            key,
            terminal: TerminalOutcome::Complete(vec![1.0]),
            phase: OutboxPhase::Initial,
            intent: FinalizationIntent::default(),
            completed_effects: Vec::new(),
        }
    }

    /// Makes an item whose cursor and persisted record use the same key.
    fn item(study: StudyId, horizon: u64, position: u64, key: OutboxKey) -> OutboxPageItem {
        OutboxPageItem::new(
            OutboxCursor::new(study, horizon, position, key),
            record(key),
        )
    }

    /// Makes one page item and carries explicit continuation metadata.
    fn one_item_page(
        study: StudyId,
        horizon: u64,
        position: u64,
        key: OutboxKey,
        next: Option<OutboxCursor>,
        more: bool,
    ) -> OutboxPage {
        OutboxPage::new(
            vec![item(study, horizon, position, key)],
            next,
            horizon,
            more,
        )
    }

    /// Gives a trial a stable worker and attempt identity for page fixtures.
    fn key(trial: u64) -> OutboxKey {
        OutboxKey::new(TrialId::new(trial), WorkerId::new(1), 1)
    }

    #[test]
    /// Rejects inconsistent cursor metadata and accepts stable multi-page data.
    fn list_outbox_rejects_inconsistent_cursor_fields_and_horizons() {
        let study = StudyId::new(1);
        let other_study = StudyId::new(2);
        let first_key = key(1);
        let second_key = key(2);
        let first = OutboxCursor::new(study, 9, 1, first_key);

        for (bad_item, expected) in [
            (
                item(other_study, 9, 1, first_key),
                "remote outbox page item cursor does not match its record",
            ),
            (
                OutboxPageItem::new(
                    OutboxCursor::new(study, 9, 1, first_key),
                    record(second_key),
                ),
                "remote outbox page item cursor does not match its record",
            ),
            (
                item(study, 8, 1, first_key),
                "remote outbox page item has a mismatched horizon",
            ),
        ] {
            let (remote, peer) = outbox_peer(vec![OutboxPage::new(vec![bad_item], None, 9, false)]);
            let result = remote.list_outbox();
            assert!(
                matches!(
                    &result,
                    Err(Error::Conflict(message)) if message == expected
                ),
                "{result:?}"
            );
            drop(remote);
            assert_eq!(peer.join().unwrap(), 2);
        }

        let pages = vec![
            one_item_page(study, 9, 1, first_key, Some(first), true),
            one_item_page(study, 10, 2, second_key, None, false),
        ];
        let (remote, peer) = outbox_peer(pages);
        assert!(matches!(
            remote.list_outbox(),
            Err(Error::Conflict(message)) if message == "remote outbox page horizon changed during traversal"
        ));
        drop(remote);
        assert_eq!(peer.join().unwrap(), 3);

        let pages = vec![
            one_item_page(study, 9, 1, first_key, Some(first), true),
            one_item_page(study, 9, 2, second_key, None, false),
        ];
        let (remote, peer) = outbox_peer(pages);
        let records = remote.list_outbox().unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].key, first_key);
        assert_eq!(records[1].key, second_key);
        drop(remote);
        assert_eq!(peer.join().unwrap(), 3);
    }

    #[test]
    /// Requires continuation cursors to match the last row and advance strictly.
    fn list_outbox_requires_advancing_matching_continuations() {
        let study = StudyId::new(1);
        let first_key = key(1);
        let second_key = key(2);
        let bad_next = OutboxCursor::new(study, 9, 2, second_key);
        let page = one_item_page(study, 9, 1, first_key, Some(bad_next), true);
        let (remote, peer) = outbox_peer(vec![page]);
        assert!(matches!(
            remote.list_outbox(),
            Err(Error::Conflict(message)) if message == "remote outbox page continuation does not match its final item"
        ));
        drop(remote);
        assert_eq!(peer.join().unwrap(), 2);

        let cursor = OutboxCursor::new(study, 9, 1, first_key);
        let pages = vec![
            one_item_page(study, 9, 1, first_key, Some(cursor), true),
            one_item_page(study, 9, 1, first_key, Some(cursor), true),
            one_item_page(study, 9, 1, first_key, None, false),
        ];
        let (remote, peer) = outbox_peer(pages);
        assert!(matches!(
            remote.list_outbox(),
            Err(Error::Conflict(message)) if message == "remote outbox page continuation did not advance"
        ));
        drop(remote);
        assert_eq!(peer.join().unwrap(), 3, "catalog plus two lifecycle pages");
    }

    #[test]
    /// Rejects missing, empty, and unexpected page continuation shapes precisely.
    fn list_outbox_rejects_incomplete_and_complete_page_shape_errors() {
        let study = StudyId::new(1);
        let first_key = key(1);
        let cursor = OutboxCursor::new(study, 9, 1, first_key);
        let bad_pages = [
            (
                OutboxPage::new(vec![item(study, 9, 1, first_key)], Some(cursor), 9, false),
                false,
                "remote complete outbox page carried a continuation",
            ),
            (
                OutboxPage::new(vec![item(study, 9, 1, first_key)], None, 9, true),
                true,
                "remote incomplete outbox page was missing its continuation cursor",
            ),
            (
                OutboxPage::new(Vec::new(), Some(cursor), 9, true),
                true,
                "remote incomplete outbox page was empty and could not make progress",
            ),
        ];
        for (page, expected_storage_error, expected) in bad_pages {
            let (remote, peer) = outbox_peer(vec![page]);
            let result = remote.list_outbox();
            assert!(
                if expected_storage_error {
                    matches!(&result, Err(Error::Storage(message)) if message == expected)
                } else {
                    matches!(&result, Err(Error::Conflict(message)) if message == expected)
                },
                "{result:?}"
            );
            drop(remote);
            assert_eq!(peer.join().unwrap(), 2);
        }
    }

    #[test]
    /// Reports a failed lifecycle call with a zero request-latency measurement.
    fn poisoned_control_lock_reports_zero_latency_failure_metric() {
        let (remote, peer) = remote_with_poisonable_control();
        thread::scope(|scope| {
            let control = &remote.control;
            assert!(
                scope
                    .spawn(move || {
                        let _guard = control.lock().unwrap();
                        panic!("poison the lifecycle control lock");
                    })
                    .join()
                    .is_err()
            );
        });

        open_remote_event_gates();
        let capture = MetricCapture::default();
        let result = subscriber::with_default(capture.clone(), || {
            remote.claim(ClaimRequest::new(
                ClaimTarget::Paused(TrialId::new(1)),
                WorkerId::new(1),
                10,
            ))
        });
        assert!(matches!(result, Err(Error::Storage(_))));
        assert!(capture.0.lock().unwrap().iter().any(|fields| {
            fields
                .get("metric")
                .is_some_and(|metric| metric == "remote_request_latency")
                && fields.get("value").is_some_and(|value| value == "0")
                && fields
                    .get("outcome")
                    .is_some_and(|outcome| outcome == "failed")
        }));
        drop(remote);
        peer.join().unwrap();
    }

    #[test]
    /// Preserves a definitive typed refusal after replaying a lost read response.
    fn read_replay_keeps_the_definitive_server_error() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer = thread::spawn(move || {
            let (mut data, _) = listener.accept().unwrap();
            let mut data_reader = BufReader::new(data.try_clone().unwrap());
            accept_client_hello(&mut data_reader, &mut data);

            let (mut first, _) = listener.accept().unwrap();
            let mut first_reader = BufReader::new(first.try_clone().unwrap());
            accept_client_hello(&mut first_reader, &mut first);
            let bytes = wire::read_frame(&mut first_reader, MAX_FRAME_BYTES)
                .unwrap()
                .unwrap();
            let initial: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
            let Request::Lifecycle {
                envelope: LifecycleRequestEnvelope::LifecycleV1(envelope),
            } = &initial.request
            else {
                panic!("expected initial lifecycle read");
            };
            assert_eq!(envelope.attempt, LifecycleAttempt::Initial);
            drop(first_reader);
            drop(first);

            let (mut reconnect, _) = listener.accept().unwrap();
            let mut reconnect_reader = BufReader::new(reconnect.try_clone().unwrap());
            accept_client_hello(&mut reconnect_reader, &mut reconnect);
            let bytes = wire::read_frame(&mut reconnect_reader, MAX_FRAME_BYTES)
                .unwrap()
                .unwrap();
            let replay: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
            let Request::Lifecycle {
                envelope: LifecycleRequestEnvelope::LifecycleV1(envelope),
            } = replay.request
            else {
                panic!("expected replayed lifecycle read");
            };
            assert_eq!(envelope.attempt, LifecycleAttempt::Replay);
            let result = WireResult::Err(WireError::Conflict("read refused".to_owned()));
            wire::write_frame(
                &mut reconnect,
                &ResponseEnvelopeRef {
                    seq: replay.seq,
                    request_id: replay.request_id,
                    result: &result,
                },
            )
            .unwrap();
        });
        let remote = RemoteStorage::try_new(addr).unwrap();

        let result = remote.observe(TrialId::new(1));
        assert!(matches!(
            result,
            Err(Error::Conflict(message)) if message == "read refused"
        ));
        drop(remote);
        peer.join().unwrap();
    }
}
