//! Lifecycle V1 calls over the control connection: stable operation ids, the
//! one reconnect replay, and the `TrialLifecycleStorage` forwarding with its
//! outbox list walks.

use super::RemoteStorage;
use crate::remote::wire::{
    LifecycleAttempt, LifecycleOperationId, LifecycleOutboxPageRequestRepr,
    LifecycleRequestEnvelope, LifecycleResponseEnvelope, LifecycleV1Request,
    LifecycleV1RequestEnvelope, LifecycleV1Response, Payload, Request,
};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest,
    FinalizationAcquireRequest, FinalizationIntent, FinalizationObservation, FinalizationToken,
    FinalizedStateRequest, LeaseObservation, OutboxAdvanceRequest, OutboxEffectCompletion,
    OutboxEffectKey, OutboxKey, OutboxPage, OutboxPageRequest, OutboxPhase, OutboxRecord,
    RenewRequest, ReplacementOutcome, ReservationOutcome, ReserveAndCreateRequest, StudyCatalog,
    TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
};
use atune_core::telemetry::{Metric, OperationId, Outcome};
use std::sync::atomic::Ordering;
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

impl RemoteStorage {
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
    #[expect(
        clippy::too_many_lines,
        reason = "the control path keeps dial, incarnation, replay, and telemetry handling together"
    )]
    fn lifecycle_payload(&self, request: &Request) -> Result<Payload> {
        let queued = Instant::now();
        let operation = lifecycle_metric_operation(request);
        let Ok(mut control) = self.control.lock() else {
            atune_core::telemetry::record(
                Metric::RemoteQueueTime,
                Outcome::Failed,
                super::micros(queued.elapsed()),
                operation,
            );
            atune_core::telemetry::record(
                Metric::RemoteRequestLatency,
                Outcome::Failed,
                0,
                operation,
            );
            return Err(super::poisoned_lock("lifecycle control"));
        };
        if control.is_none() {
            match Self::dial_socket(self.addr, self.role) {
                Ok(connection) => *control = Some(connection),
                Err(error) => {
                    atune_core::telemetry::record(
                        Metric::RemoteQueueTime,
                        Outcome::Failed,
                        super::micros(queued.elapsed()),
                        operation,
                    );
                    atune_core::telemetry::record(
                        Metric::RemoteRequestLatency,
                        Outcome::Failed,
                        0,
                        operation,
                    );
                    return Err(error);
                }
            }
        }
        let Some(conn) = control.as_mut() else {
            atune_core::telemetry::record(
                Metric::RemoteQueueTime,
                Outcome::Failed,
                super::micros(queued.elapsed()),
                operation,
            );
            atune_core::telemetry::record(
                Metric::RemoteRequestLatency,
                Outcome::Failed,
                0,
                operation,
            );
            return Err(Error::Storage(
                "remote: lifecycle control connection was not installed".to_owned(),
            ));
        };
        atune_core::telemetry::record(
            Metric::RemoteQueueTime,
            Outcome::Ok,
            super::micros(queued.elapsed()),
            operation,
        );
        let started = Instant::now();
        match conn.call_tracked(request) {
            Ok(payload) => {
                atune_core::telemetry::record(
                    Metric::RemoteRequestLatency,
                    Outcome::Ok,
                    super::micros(started.elapsed()),
                    operation,
                );
                return Ok(payload);
            }
            Err(failure) if !failure.outcome_uncertain => {
                atune_core::telemetry::record(
                    Metric::RemoteRequestLatency,
                    Outcome::Failed,
                    super::micros(started.elapsed()),
                    operation,
                );
                return Err(failure.error);
            }
            Err(_) => {}
        }

        let address = conn.addr;
        let incarnation = conn.server_incarnation;
        let mut replacement = match Self::dial_socket(address, self.role) {
            Ok(connection) => connection,
            Err(error) => {
                atune_core::telemetry::record(
                    Metric::RemoteRequestLatency,
                    Outcome::Failed,
                    super::micros(started.elapsed()),
                    operation,
                );
                return Err(lifecycle_lost_response_error(
                    request,
                    Error::Storage(format!(
                        "remote: lifecycle response lost and reconnect failed: {error}"
                    )),
                ));
            }
        };
        if replacement.server_incarnation != incarnation {
            *control = Some(replacement);
            atune_core::telemetry::record(
                Metric::RemoteRequestLatency,
                Outcome::Failed,
                super::micros(started.elapsed()),
                operation,
            );
            // The server restarted, and its replay ledger with it. A mutation
            // may have committed before the restart, so nothing is resent.
            if request.is_mutation() {
                return Err(Error::OutcomeUncertain(
                    "remote: lifecycle response lost and the server restarted before it could be \
                     replayed; the mutation may have committed"
                        .to_owned(),
                ));
            }
            return Err(Error::Unsupported(
                "remote: lifecycle replay unavailable after server incarnation changed".to_owned(),
            ));
        }
        if !replacement.lifecycle_v1 {
            *conn = replacement;
            atune_core::telemetry::record(
                Metric::RemoteRequestLatency,
                Outcome::Failed,
                super::micros(started.elapsed()),
                operation,
            );
            return Err(lifecycle_lost_response_error(
                request,
                Error::Unsupported(
                    "remote trial lifecycle capability was not negotiated after reconnect"
                        .to_owned(),
                ),
            ));
        }
        let replay_request = match mark_lifecycle_replay(request) {
            Ok(request) => request,
            Err(error) => {
                *conn = replacement;
                atune_core::telemetry::record(
                    Metric::RemoteRequestLatency,
                    Outcome::Failed,
                    super::micros(started.elapsed()),
                    operation,
                );
                return Err(lifecycle_lost_response_error(request, error));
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
        *conn = replacement;
        let (result, outcome) = match replay {
            Ok(payload) => (Ok(payload), Outcome::Ok),
            Err((error, outcome_uncertain, replay_unavailable)) => {
                let uncertain = outcome_uncertain || replay_unavailable;
                let error = if request.is_mutation() && uncertain {
                    lifecycle_lost_response_error(request, error)
                } else {
                    error
                };
                (Err(error), Outcome::Failed)
            }
        };
        atune_core::telemetry::record(
            Metric::RemoteRequestLatency,
            outcome,
            super::micros(started.elapsed()),
            operation,
        );
        result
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

    /// [`lifecycle_call`](Self::lifecycle_call) carrying the caller's
    /// correlation id, so the server logs the same id the worker's own events
    /// carry and the two processes' records of one trial can be joined.
    fn lifecycle_call_for(
        &self,
        request: LifecycleV1Request,
        correlation: OperationId,
    ) -> Result<LifecycleV1Response> {
        if !self.lifecycle_v1 {
            return Err(Error::Unsupported(
                "remote trial lifecycle capability was not negotiated".to_owned(),
            ));
        }
        if matches!(&request, LifecycleV1Request::ListOutboxPage { .. }) && !self.outbox_pages {
            return Err(Error::Unsupported(
                "remote bounded outbox pages capability was not negotiated".to_owned(),
            ));
        }
        if request.requires_finalization_ownership() && !self.finalization_ownership_v1 {
            return Err(Error::Unsupported(
                "remote finalization-ownership capability was not negotiated".to_owned(),
            ));
        }
        let method = request.method();
        // A checked increment returning the previous value. Spelled as a
        // compare-exchange loop because `fetch_update` is deprecated and its
        // replacement, `try_update`, is newer than the 1.92 MSRV.
        let mut sequence = self.next_operation.load(Ordering::Relaxed);
        loop {
            let next = sequence.checked_add(1).ok_or_else(|| {
                Error::Storage("remote: lifecycle operation sequence exhausted".to_owned())
            })?;
            match self.next_operation.compare_exchange_weak(
                sequence,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => sequence = actual,
            }
        }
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
            if let Some(expected) = horizon {
                if expected != page.horizon {
                    return Err(Error::Conflict(
                        "remote outbox page horizon changed during traversal".to_owned(),
                    ));
                }
            } else {
                horizon = Some(page.horizon);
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
            records.extend(page.items.into_iter().map(|item| item.record));
            if !page.more {
                if page.next.is_some() {
                    return Err(Error::Conflict(
                        "remote complete outbox page carried a continuation".to_owned(),
                    ));
                }
                break;
            }
            let next = page.next.ok_or_else(|| {
                Error::Storage(
                    "remote incomplete outbox page was missing its continuation cursor".to_owned(),
                )
            })?;
            let last = records.last().ok_or_else(|| {
                Error::Storage(
                    "remote incomplete outbox page was empty and could not make progress"
                        .to_owned(),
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
            after = Some(next);
        }
        Ok(records)
    }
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
        match self.lifecycle_call_for(request.into(), correlation)? {
            LifecycleV1Response::Bool(value) => Ok(value),
            _ => Err(super::unexpected("lifecycle.abandon")),
        }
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
        match self.lifecycle_call_for(request.into(), correlation)? {
            LifecycleV1Response::Bool(value) => Ok(value),
            _ => Err(super::unexpected("lifecycle.fail_stale")),
        }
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
