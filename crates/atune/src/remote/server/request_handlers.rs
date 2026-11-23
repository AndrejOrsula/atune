//! request execution and lifecycle handling.

#[cfg(test)]
use super::ClientRole;
use super::{
    AbandonRequest, AtomicImportRequestEnvelope, AtomicImportResponseEnvelope,
    AtomicImportV1Request, AtomicImportV1Response, ClaimRequest, Error, FailStaleRequest,
    FencedMutationRequest, ImportSessionCache, LifecycleRequestEnvelope, LifecycleStateWriteRepr,
    LifecycleV1Request, LifecycleV1Response, NegotiatedCapabilities, PageSessionCache, Payload,
    RenewRequest, Request, ReserveAndCreateRequest, Result, Storage, TerminalRequest, WireF64,
    WorkerId, paging_handlers,
};
use crate::remote::wire;
use crate::remote::wire::LifecycleResponseEnvelope;
use atune_core::id::{StudyId, TrialId};
use atune_core::storage::{AtomicImportStorage, Cursor, TrialLifecycleStorage};
use atune_core::study::StudyConfig;
use atune_core::telemetry::OperationId;

fn execute_catalog_create(backend: &dyn Storage, cfg: StudyConfig) -> Result<Payload> {
    let catalog = backend.study_catalog().ok_or_else(|| {
        Error::Unsupported("remote backend has no study catalog capability".to_owned())
    })?;
    Ok(Payload::CatalogCreate(catalog.create_if_empty(cfg)?.into()))
}

fn execute_catalog_list(backend: &dyn Storage) -> Result<Payload> {
    let catalog = backend.study_catalog().ok_or_else(|| {
        Error::Unsupported("remote backend has no study catalog capability".to_owned())
    })?;
    Ok(Payload::StudySummaries(catalog.list_studies()?))
}

fn execute_catalog_find(backend: &dyn Storage, name: &str) -> Result<Payload> {
    let catalog = backend.study_catalog().ok_or_else(|| {
        Error::Unsupported("remote backend has no study catalog capability".to_owned())
    })?;
    Ok(Payload::CatalogLoad(catalog.find_by_name(name)?.into()))
}

fn page_sessions(sessions: Option<&PageSessionCache>) -> Result<&PageSessionCache> {
    sessions.ok_or_else(|| Error::Unsupported("remote page sessions are not available".to_owned()))
}

fn execute_sync(
    backend: &dyn Storage,
    sessions: Option<&PageSessionCache>,
    study: StudyId,
    cursor: Cursor,
    limit: wire::PageLimit,
    session: Option<wire::PageToken>,
) -> Result<Payload> {
    paging_handlers::page_sync(
        backend,
        page_sessions(sessions)?,
        study,
        cursor,
        limit,
        session,
    )
}

fn execute_get_trial(
    backend: &dyn Storage,
    sessions: Option<&PageSessionCache>,
    trial: TrialId,
    from: u64,
    limit: wire::PageLimit,
    session: Option<wire::PageToken>,
) -> Result<Payload> {
    paging_handlers::page_trial(
        backend,
        page_sessions(sessions)?,
        trial,
        from,
        limit,
        session,
    )
}

fn execute_snapshot(
    backend: &dyn Storage,
    sessions: Option<&PageSessionCache>,
    request: &wire::SnapshotRequestRepr,
    limit: wire::PageLimit,
    session: Option<wire::PageToken>,
) -> Result<Payload> {
    paging_handlers::page_snapshot(backend, page_sessions(sessions)?, request, limit, session)
}

fn execute_lifecycle_request(
    backend: &dyn Storage,
    capabilities: NegotiatedCapabilities,
    envelope: LifecycleRequestEnvelope,
) -> Result<Payload> {
    if !capabilities.lifecycle_v1 {
        return Err(Error::Unsupported(
            "remote trial lifecycle capability was not negotiated".to_owned(),
        ));
    }
    Ok(Payload::Lifecycle(execute_lifecycle_with_capabilities(
        backend,
        capabilities,
        envelope,
    )?))
}

/// Flat dispatch table maps each wire variant directly to an operation.
// KEEP: explicit exhaustive dispatch is the reviewable wire-operation map.
pub(super) fn execute_with_capabilities(
    backend: &dyn Storage,
    capabilities: NegotiatedCapabilities,
    page_sessions: Option<&PageSessionCache>,
    import_sessions: Option<&ImportSessionCache>,
    import_owner: u64,
    request: Request,
) -> Result<Payload> {
    match request {
        Request::CreateStudy { cfg } => backend.create_study(cfg).map(Payload::StudyId),
        Request::StudyConfig { study } => backend.study_config(study).map(Payload::StudyConfig),
        Request::StudyUserAttrs { study } => {
            backend.study_user_attrs(study).map(Payload::UserAttrs)
        }
        Request::SetStudyUserAttr { study, key, value } => {
            backend.set_study_user_attr(study, &key, value)?;
            Ok(Payload::Unit)
        }
        Request::CatalogCreateIfEmpty { cfg } => execute_catalog_create(backend, cfg),
        Request::CatalogList => execute_catalog_list(backend),
        Request::CatalogFindByName { name } => execute_catalog_find(backend, &name),
        Request::CreateTrial { study, template } => backend
            .create_trial(study, template.map(Into::into))
            .map(Payload::TrialRecord),
        Request::TryTransition { trial, from, to } => {
            backend.try_transition(trial, from, to).map(Payload::Bool)
        }
        Request::WriteParams { trial, batch } => {
            backend.write_params(trial, &wire::batch_from_repr(batch))?;
            Ok(Payload::Unit)
        }
        Request::Report {
            trial,
            step,
            values,
        } => {
            backend.report(trial, step, &WireF64::unwrap_all(&values))?;
            Ok(Payload::Unit)
        }
        Request::SetValues { trial, values } => {
            backend.set_values(trial, &WireF64::unwrap_all(&values))?;
            Ok(Payload::Unit)
        }
        Request::SetError { trial, message } => {
            backend.set_error(trial, &message)?;
            Ok(Payload::Unit)
        }
        Request::Heartbeat { trial, now_millis } => {
            backend.heartbeat(trial, now_millis)?;
            Ok(Payload::Unit)
        }
        Request::SetTrialUserAttr { trial, key, value } => {
            backend.set_trial_user_attr(trial, &key, value)?;
            Ok(Payload::Unit)
        }
        Request::PutState { scope, blob } => {
            backend.put_state(scope, blob)?;
            Ok(Payload::Unit)
        }
        Request::GetState { scope } => backend.get_state(&scope).map(Payload::State),
        Request::Sync {
            study,
            cursor,
            limit,
            session,
        } => execute_sync(backend, page_sessions, study, cursor, limit, session),
        Request::GetTrial {
            trial,
            from,
            limit,
            session,
        } => execute_get_trial(backend, page_sessions, trial, from, limit, session),
        Request::Snapshot {
            request,
            limit,
            session,
        } => execute_snapshot(backend, page_sessions, &request, limit, session),
        Request::AtomicImport { request } => execute_atomic_import(
            backend,
            capabilities.atomic_import_version,
            import_sessions,
            import_owner,
            request,
        ),
        Request::Lifecycle { envelope } => {
            execute_lifecycle_request(backend, capabilities, envelope)
        }
    }
}

/// Validate the negotiated grammar before touching even temporary staging.
fn execute_atomic_import(
    backend: &dyn Storage,
    version: u32,
    sessions: Option<&ImportSessionCache>,
    owner: u64,
    envelope: AtomicImportRequestEnvelope,
) -> Result<Payload> {
    if version == 0 || envelope.version() != version {
        return Err(Error::Unsupported(format!(
            "remote atomic-import V{} capability was not negotiated",
            envelope.version()
        )));
    }
    let atomic = backend.atomic_import().ok_or_else(|| {
        Error::Unsupported("remote backend has no atomic-import capability".to_owned())
    })?;
    let sessions = sessions.ok_or_else(|| {
        Error::Unsupported("remote atomic-import staging is not available".to_owned())
    })?;
    let request = envelope.into_request()?;
    let response = execute_atomic_import_request(atomic, sessions, owner, request)?;
    Ok(Payload::AtomicImport(AtomicImportResponseEnvelope::new(
        response, version,
    )))
}

fn execute_atomic_import_request(
    atomic: &dyn AtomicImportStorage,
    sessions: &ImportSessionCache,
    owner: u64,
    request: AtomicImportV1Request,
) -> Result<AtomicImportV1Response> {
    match request {
        AtomicImportV1Request::Begin { studies, trials } => sessions
            .begin_for_owner(owner, studies, trials)
            .map(AtomicImportV1Response::Session),
        AtomicImportV1Request::Chunk {
            session,
            studies,
            trials,
        } => sessions
            .append_for_owner(owner, session, studies, trials)
            .map(|()| AtomicImportV1Response::Unit),
        AtomicImportV1Request::Commit { session } => Ok(AtomicImportV1Response::Result(
            atomic.import_batch(&sessions.take_for_owner(owner, session)?)?,
        )),
        AtomicImportV1Request::Abort { session } => sessions
            .abort_for_owner(owner, session)
            .map(|()| AtomicImportV1Response::Unit),
    }
}

/// Executes one version-one lifecycle DTO only through the backend capability.
/// A raw `Storage` implementation can therefore never receive an emulated
/// sequence of CRUD calls.
#[cfg(test)]
pub(super) fn execute_lifecycle(
    backend: &dyn Storage,
    envelope: LifecycleRequestEnvelope,
) -> Result<LifecycleResponseEnvelope> {
    let capabilities = NegotiatedCapabilities {
        lifecycle_v1: true,
        outbox_pages: true,
        atomic_import_version: 1,
        finalization_ownership_v1: true,
        storage_error_escaping_v1: false,
        role: ClientRole::Writer,
    };
    execute_lifecycle_with_capabilities(backend, capabilities, envelope)
}

pub(super) fn execute_lifecycle_with_capabilities(
    backend: &dyn Storage,
    capabilities: NegotiatedCapabilities,
    envelope: LifecycleRequestEnvelope,
) -> Result<LifecycleResponseEnvelope> {
    let LifecycleRequestEnvelope::LifecycleV1(request) = &envelope;
    validate_lifecycle_capabilities(&request.request, capabilities)?;
    let lifecycle = backend.trial_lifecycle().ok_or_else(|| {
        Error::Unsupported("remote backend has no trial lifecycle capability".to_owned())
    })?;
    let LifecycleRequestEnvelope::LifecycleV1(request) = envelope;
    let correlation = request.correlation;
    // The server's half of the cross-process join. It is a *field*, not
    // a label: see the cardinality contract on `telemetry::record`.
    tracing::debug!(
        target: "atune::remote",
        method = request.request.method(),
        operation = correlation.get(),
        event = "lifecycle_received",
        "remote lifecycle request received"
    );
    let response = execute_lifecycle_operation(lifecycle, correlation, request.request)?;
    Ok(LifecycleResponseEnvelope::LifecycleV1(response))
}

fn validate_lifecycle_capabilities(
    request: &LifecycleV1Request,
    capabilities: NegotiatedCapabilities,
) -> Result<()> {
    if request.requires_finalization_ownership() && !capabilities.finalization_ownership_v1 {
        return Err(Error::Unsupported(
            "remote finalization-ownership capability was not negotiated".to_owned(),
        ));
    }
    if matches!(request, LifecycleV1Request::ListOutboxPage { .. }) && !capabilities.outbox_pages {
        return Err(Error::Unsupported(
            "remote bounded outbox pages capability was not negotiated".to_owned(),
        ));
    }
    Ok(())
}

// KEEP: exhaustive lifecycle dispatch keeps every versioned wire variant visible.
#[expect(
    clippy::too_many_lines,
    reason = "the exhaustive dispatch keeps every lifecycle operation fail closed"
)]
fn execute_lifecycle_operation(
    lifecycle: &dyn TrialLifecycleStorage,
    correlation: OperationId,
    request: LifecycleV1Request,
) -> Result<LifecycleV1Response> {
    match request {
        LifecycleV1Request::ReserveAndCreate {
            study,
            max_trials,
            template,
        } => lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest {
                study: StudyId::new(study),
                max_trials,
                template: template.map(Into::into),
                operation: correlation,
            })
            .map(|outcome| LifecycleV1Response::Reservation(outcome.into())),
        LifecycleV1Request::Abandon {
            reservation,
            reason,
        } => lifecycle
            .abandon(AbandonRequest::new(reservation.into(), reason).with_operation(correlation))
            .map(LifecycleV1Response::Bool),
        LifecycleV1Request::Observe { trial } => lifecycle
            .observe(TrialId::new(trial))
            .map(|observation| LifecycleV1Response::Observation(observation.into())),
        LifecycleV1Request::ObserveFinalization { study } => lifecycle
            .observe_finalization(StudyId::new(study))
            .map(|observation| LifecycleV1Response::FinalizationObservation(observation.into())),
        LifecycleV1Request::AcquireFinalization { request } => lifecycle
            .acquire_finalization(request.into())
            .map(|token| LifecycleV1Response::FinalizationToken(token.into())),
        LifecycleV1Request::RenewFinalization { token } => lifecycle
            .renew_finalization(token.into())
            .map(|observation| LifecycleV1Response::FinalizationObservation(observation.into())),
        LifecycleV1Request::ReleaseFinalization { token } => lifecycle
            .release_finalization(token.into())
            .map(|()| LifecycleV1Response::Unit),
        LifecycleV1Request::Claim {
            target,
            worker,
            heartbeat_millis,
            params,
            state,
        } => lifecycle
            .claim(ClaimRequest {
                state: state.map(LifecycleStateWriteRepr::into_core),
                target: target.into(),
                worker: WorkerId::new(worker),
                heartbeat_millis,
                params: wire::lifecycle_batch_from_repr(params)?,
                operation: correlation,
            })
            .map(|token| LifecycleV1Response::OwnerToken(token.into())),
        LifecycleV1Request::Renew {
            token,
            heartbeat_millis,
        } => lifecycle
            .renew(RenewRequest::new(token.into(), heartbeat_millis).with_operation(correlation))
            .map(|observation| LifecycleV1Response::Observation(observation.into())),
        LifecycleV1Request::FailStale {
            observation,
            now_millis,
            grace_millis,
            reason,
            intent,
        } => lifecycle
            .fail_stale(
                FailStaleRequest::new(observation.into(), now_millis, grace_millis, reason)
                    .with_intent(intent.try_into()?)
                    .with_operation(correlation),
            )
            .map(LifecycleV1Response::Bool),
        LifecycleV1Request::FencedMutate { token, mutation } => lifecycle
            .fenced_mutate(
                FencedMutationRequest::new(token.into(), mutation.try_into()?)
                    .with_operation(correlation),
            )
            .map(|()| LifecycleV1Response::Unit),
        LifecycleV1Request::Terminal { token, outcome } => lifecycle
            .terminal(
                TerminalRequest::new(token.into(), outcome.into()).with_operation(correlation),
            )
            .map(|()| LifecycleV1Response::Unit),
        LifecycleV1Request::TerminalWithIntent {
            token,
            outcome,
            intent,
        } => lifecycle
            .terminal_with_intent(
                TerminalRequest::new(token.into(), outcome.into()).with_operation(correlation),
                intent.try_into()?,
            )
            .map(|key| LifecycleV1Response::OutboxKey(key.into())),
        LifecycleV1Request::TerminalWithIntentOwned {
            owner,
            token,
            outcome,
            intent,
        } => lifecycle
            .terminal_with_intent_owned(
                owner.into(),
                TerminalRequest::new(token.into(), outcome.into()).with_operation(correlation),
                intent.try_into()?,
            )
            .map(|key| LifecycleV1Response::OutboxKey(key.into())),
        LifecycleV1Request::MutateOwned {
            owner,
            token,
            mutation,
        } => lifecycle
            .mutate_owned(
                owner.into(),
                FencedMutationRequest::new(token.into(), mutation.try_into()?)
                    .with_operation(correlation),
            )
            .map(|()| LifecycleV1Response::Unit),
        LifecycleV1Request::AdvanceOutboxOwned { owner, request } => lifecycle
            .advance_outbox_owned(owner.into(), request.try_into()?, correlation)
            .map(|phase| LifecycleV1Response::OutboxPhase(phase.into())),
        LifecycleV1Request::AdvanceOutbox { request } => lifecycle
            .advance_outbox_with_operation(request.try_into()?, correlation)
            .map(|phase| LifecycleV1Response::OutboxPhase(phase.into())),
        LifecycleV1Request::GetOutbox { key } => lifecycle
            .get_outbox(key.into())
            .map(|record| LifecycleV1Response::Outbox(record.map(Into::into))),
        LifecycleV1Request::ListOutbox => lifecycle.list_outbox().map(|records| {
            LifecycleV1Response::Outboxes(records.into_iter().map(Into::into).collect())
        }),
        LifecycleV1Request::ListOutboxPage { request } => lifecycle
            .list_outbox_page(request.try_into()?)
            .map(|page| LifecycleV1Response::OutboxPage(page.into())),
        LifecycleV1Request::CompleteOutboxEffect { request } => lifecycle
            .complete_outbox_effect_with_operation(request.into(), correlation)
            .map(|()| LifecycleV1Response::Unit),
        LifecycleV1Request::CreateReplacement { key } => Ok(LifecycleV1Response::Replacement(
            lifecycle
                .create_replacement_with_operation(key.into(), correlation)?
                .into(),
        )),
        LifecycleV1Request::PutFinalizedState { request } => lifecycle
            .put_finalized_state_with_operation(request.into(), correlation)
            .map(|()| LifecycleV1Response::Unit),
    }
}

#[cfg(test)]
mod lifecycle_operation_tests {
    use super::*;
    use crate::remote::RemoteStorage;
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest,
        FinalizationAcquireRequest, MemStorage, ReservationOutcome, ReserveAndCreateRequest,
    };
    use std::sync::Arc;

    #[test]
    fn renews_finalization_and_applies_an_owned_mutation() {
        let backend: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let remote = RemoteStorage::try_new_embedded(Arc::clone(&backend))
            .expect("the embedded server starts with lifecycle support");
        let study = remote
            .create_study(StudyConfig::new("lifecycle-handler-branches"))
            .expect("the study is created");
        let lifecycle = remote
            .trial_lifecycle()
            .expect("the server advertises lifecycle support");

        let finalization_owner = lifecycle
            .acquire_finalization(FinalizationAcquireRequest::new(study))
            .expect("the finalization claim is acquired");
        let renewed = lifecycle
            .renew_finalization(finalization_owner)
            .expect("the held finalization claim renews");
        assert!(renewed.held(), "the renewed claim remains held");

        let ReservationOutcome::Created(reservation) = lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
            .expect("one trial is reserved")
        else {
            panic!("the test budget admits one trial");
        };
        let trial_owner = lifecycle
            .claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                WorkerId::new(9),
                10,
            ))
            .expect("the reservation is claimed");
        lifecycle
            .mutate_owned(
                finalization_owner,
                FencedMutationRequest::new(
                    trial_owner,
                    FencedMutation::SetUserAttr {
                        key: "finalized".to_owned(),
                        value: serde_json::json!(true),
                    },
                ),
            )
            .expect("the owned mutation succeeds");

        let trial = backend
            .get_trial(trial_owner.trial_id())
            .expect("the mutated trial can be read");
        assert_eq!(
            trial.user_attrs.get("finalized"),
            Some(&serde_json::json!(true))
        );
    }
}

// =========================================================================
// the embedded server (owns its lifetime — for the conformance factory)
// =========================================================================
