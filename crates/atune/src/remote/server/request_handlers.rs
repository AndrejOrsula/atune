//! request execution and lifecycle handling.

#[cfg(test)]
use super::ClientRole;
use super::paging_handlers;
use super::{
    AbandonRequest, AtomicImportRequestEnvelope, AtomicImportResponseEnvelope,
    AtomicImportV1Request, AtomicImportV1Response, ClaimRequest, Error, FailStaleRequest,
    FencedMutationRequest, ImportSessionCache, LifecycleRequestEnvelope, LifecycleStateWriteRepr,
    LifecycleV1Request, LifecycleV1Response, NegotiatedCapabilities, PageSessionCache, Payload,
    RenewRequest, Request, ReserveAndCreateRequest, Result, Storage, StudyId, TerminalRequest,
    TrialId, WireF64, WorkerId,
};
use crate::remote::wire;

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive request dispatch keeps every wire operation fail closed"
)]
pub(super) fn execute_with_capabilities(
    backend: &dyn Storage,
    capabilities: NegotiatedCapabilities,
    page_sessions: Option<&PageSessionCache>,
    import_sessions: Option<&ImportSessionCache>,
    import_owner: u64,
    request: Request,
) -> Result<Payload> {
    Ok(match request {
        Request::CreateStudy { cfg } => Payload::StudyId(backend.create_study(cfg)?),
        Request::StudyConfig { study } => Payload::StudyConfig(backend.study_config(study)?),
        Request::StudyUserAttrs { study } => Payload::UserAttrs(backend.study_user_attrs(study)?),
        Request::SetStudyUserAttr { study, key, value } => {
            backend.set_study_user_attr(study, &key, value)?;
            Payload::Unit
        }
        Request::CatalogCreateIfEmpty { cfg } => {
            let catalog = backend.study_catalog().ok_or_else(|| {
                Error::Unsupported("remote backend has no study catalog capability".to_owned())
            })?;
            Payload::CatalogCreate(catalog.create_if_empty(cfg)?.into())
        }
        Request::CatalogList => {
            let catalog = backend.study_catalog().ok_or_else(|| {
                Error::Unsupported("remote backend has no study catalog capability".to_owned())
            })?;
            Payload::StudySummaries(catalog.list_studies()?)
        }
        Request::CatalogFindByName { name } => {
            let catalog = backend.study_catalog().ok_or_else(|| {
                Error::Unsupported("remote backend has no study catalog capability".to_owned())
            })?;
            Payload::CatalogLoad(catalog.find_by_name(&name)?.into())
        }
        Request::CreateTrial { study, template } => {
            Payload::TrialRecord(backend.create_trial(study, template.map(Into::into))?)
        }
        Request::TryTransition { trial, from, to } => {
            Payload::Bool(backend.try_transition(trial, from, to)?)
        }
        Request::WriteParams { trial, batch } => {
            backend.write_params(trial, &wire::batch_from_repr(batch))?;
            Payload::Unit
        }
        Request::Report {
            trial,
            step,
            values,
        } => {
            backend.report(trial, step, &WireF64::unwrap_all(&values))?;
            Payload::Unit
        }
        Request::SetValues { trial, values } => {
            backend.set_values(trial, &WireF64::unwrap_all(&values))?;
            Payload::Unit
        }
        Request::SetError { trial, message } => {
            backend.set_error(trial, &message)?;
            Payload::Unit
        }
        Request::Heartbeat { trial, now_millis } => {
            backend.heartbeat(trial, now_millis)?;
            Payload::Unit
        }
        Request::SetTrialUserAttr { trial, key, value } => {
            backend.set_trial_user_attr(trial, &key, value)?;
            Payload::Unit
        }
        Request::PutState { scope, blob } => {
            backend.put_state(scope, blob)?;
            Payload::Unit
        }
        Request::GetState { scope } => Payload::State(backend.get_state(scope)?),
        Request::Sync {
            study,
            cursor,
            limit,
            session,
        } => {
            let sessions = page_sessions.ok_or_else(|| {
                Error::Unsupported("remote page sessions are not available".to_owned())
            })?;
            paging_handlers::page_sync(backend, sessions, study, cursor, limit, session)?
        }
        Request::GetTrial {
            trial,
            from,
            limit,
            session,
        } => {
            let sessions = page_sessions.ok_or_else(|| {
                Error::Unsupported("remote page sessions are not available".to_owned())
            })?;
            paging_handlers::page_trial(backend, sessions, trial, from, limit, session)?
        }
        Request::Snapshot {
            request,
            limit,
            session,
        } => {
            let sessions = page_sessions.ok_or_else(|| {
                Error::Unsupported("remote page sessions are not available".to_owned())
            })?;
            paging_handlers::page_snapshot(backend, sessions, &request, limit, session)?
        }
        Request::AtomicImport { request } => {
            if !capabilities.atomic_import_v1 {
                return Err(Error::Unsupported(
                    "remote atomic-import capability was not negotiated".to_owned(),
                ));
            }
            let atomic = backend.atomic_import().ok_or_else(|| {
                Error::Unsupported("remote backend has no atomic-import capability".to_owned())
            })?;
            let sessions = import_sessions.ok_or_else(|| {
                Error::Unsupported("remote atomic-import staging is not available".to_owned())
            })?;
            let response = match request {
                AtomicImportRequestEnvelope::AtomicImportV1(request) => match request {
                    AtomicImportV1Request::Begin { studies, trials } => {
                        AtomicImportV1Response::Session(sessions.begin_for_owner(
                            import_owner,
                            studies,
                            trials,
                        )?)
                    }
                    AtomicImportV1Request::Chunk {
                        session,
                        studies,
                        trials,
                    } => {
                        sessions.append_for_owner(import_owner, session, studies, trials)?;
                        AtomicImportV1Response::Unit
                    }
                    AtomicImportV1Request::Commit { session } => {
                        let batch = sessions.take_for_owner(import_owner, session)?;
                        AtomicImportV1Response::Result(atomic.import_batch(&batch)?)
                    }
                    AtomicImportV1Request::Abort { session } => {
                        sessions.abort_for_owner(import_owner, session)?;
                        AtomicImportV1Response::Unit
                    }
                },
            };
            Payload::AtomicImport(AtomicImportResponseEnvelope::AtomicImportV1(response))
        }
        Request::Lifecycle { envelope } => {
            if !capabilities.lifecycle_v1 {
                return Err(Error::Unsupported(
                    "remote trial lifecycle capability was not negotiated".to_owned(),
                ));
            }
            Payload::Lifecycle(execute_lifecycle_with_capabilities(
                backend,
                capabilities,
                envelope,
            )?)
        }
    })
}

/// Executes one version-one lifecycle DTO only through the backend capability.
/// A raw `Storage` implementation can therefore never receive an emulated
/// sequence of CRUD calls.
#[cfg(test)]
pub(super) fn execute_lifecycle(
    backend: &dyn Storage,
    envelope: LifecycleRequestEnvelope,
) -> Result<wire::LifecycleResponseEnvelope> {
    let capabilities = NegotiatedCapabilities {
        lifecycle_v1: true,
        outbox_pages: true,
        atomic_import_v1: true,
        finalization_ownership_v1: true,
        storage_error_escaping_v1: false,
        role: ClientRole::Writer,
    };
    execute_lifecycle_with_capabilities(backend, capabilities, envelope)
}

#[expect(
    clippy::too_many_lines,
    reason = "one exhaustive versioned lifecycle dispatch preserves typed backend errors"
)]
pub(super) fn execute_lifecycle_with_capabilities(
    backend: &dyn Storage,
    capabilities: NegotiatedCapabilities,
    envelope: LifecycleRequestEnvelope,
) -> Result<wire::LifecycleResponseEnvelope> {
    let LifecycleRequestEnvelope::LifecycleV1(request) = &envelope;
    if request.request.requires_finalization_ownership() && !capabilities.finalization_ownership_v1
    {
        return Err(Error::Unsupported(
            "remote finalization-ownership capability was not negotiated".to_owned(),
        ));
    }
    if matches!(&request.request, LifecycleV1Request::ListOutboxPage { .. })
        && !capabilities.outbox_pages
    {
        return Err(Error::Unsupported(
            "remote bounded outbox pages capability was not negotiated".to_owned(),
        ));
    }
    let lifecycle = backend.trial_lifecycle().ok_or_else(|| {
        Error::Unsupported("remote backend has no trial lifecycle capability".to_owned())
    })?;
    let response = match envelope {
        LifecycleRequestEnvelope::LifecycleV1(envelope) => {
            let correlation = envelope.correlation;
            // The server's half of the cross-process join. It is a *field*, not
            // a label: see the cardinality contract on `telemetry::record`.
            tracing::debug!(
                target: "atune::remote",
                method = envelope.request.method(),
                operation = correlation.get(),
                event = "lifecycle_received",
                "remote lifecycle request received"
            );
            match envelope.request {
                LifecycleV1Request::ReserveAndCreate {
                    study,
                    max_trials,
                    template,
                } => {
                    let outcome =
                        lifecycle.reserve_and_create_if_budget(ReserveAndCreateRequest {
                            study: StudyId::new(study),
                            max_trials,
                            template: template.map(Into::into),
                            operation: correlation,
                        })?;
                    LifecycleV1Response::Reservation(outcome.into())
                }
                LifecycleV1Request::Abandon {
                    reservation,
                    reason,
                } => LifecycleV1Response::Bool(lifecycle.abandon(
                    AbandonRequest::new(reservation.into(), reason).with_operation(correlation),
                )?),
                LifecycleV1Request::Observe { trial } => {
                    LifecycleV1Response::Observation(lifecycle.observe(TrialId::new(trial))?.into())
                }
                LifecycleV1Request::ObserveFinalization { study } => {
                    LifecycleV1Response::FinalizationObservation(
                        lifecycle.observe_finalization(StudyId::new(study))?.into(),
                    )
                }
                LifecycleV1Request::AcquireFinalization { request } => {
                    LifecycleV1Response::FinalizationToken(
                        lifecycle.acquire_finalization(request.into())?.into(),
                    )
                }
                LifecycleV1Request::RenewFinalization { token } => {
                    LifecycleV1Response::FinalizationObservation(
                        lifecycle.renew_finalization(token.into())?.into(),
                    )
                }
                LifecycleV1Request::ReleaseFinalization { token } => {
                    lifecycle.release_finalization(token.into())?;
                    LifecycleV1Response::Unit
                }
                LifecycleV1Request::Claim {
                    target,
                    worker,
                    heartbeat_millis,
                    params,
                    state,
                } => {
                    let state = state.map(LifecycleStateWriteRepr::into_core);
                    let token = lifecycle.claim(ClaimRequest {
                        target: target.into(),
                        worker: WorkerId::new(worker),
                        heartbeat_millis,
                        params: wire::lifecycle_batch_from_repr(params)?,
                        state,
                        operation: correlation,
                    })?;
                    LifecycleV1Response::OwnerToken(token.into())
                }
                LifecycleV1Request::Renew {
                    token,
                    heartbeat_millis,
                } => LifecycleV1Response::Observation(
                    lifecycle
                        .renew(
                            RenewRequest::new(token.into(), heartbeat_millis)
                                .with_operation(correlation),
                        )?
                        .into(),
                ),
                LifecycleV1Request::FailStale {
                    observation,
                    now_millis,
                    grace_millis,
                    reason,
                    intent,
                } => LifecycleV1Response::Bool(
                    lifecycle.fail_stale(
                        FailStaleRequest::new(observation.into(), now_millis, grace_millis, reason)
                            .with_intent(intent.try_into()?)
                            .with_operation(correlation),
                    )?,
                ),
                LifecycleV1Request::FencedMutate { token, mutation } => {
                    lifecycle.fenced_mutate(
                        FencedMutationRequest::new(token.into(), mutation.try_into()?)
                            .with_operation(correlation),
                    )?;
                    LifecycleV1Response::Unit
                }
                LifecycleV1Request::Terminal { token, outcome } => {
                    lifecycle.terminal(
                        TerminalRequest::new(token.into(), outcome.into())
                            .with_operation(correlation),
                    )?;
                    LifecycleV1Response::Unit
                }
                LifecycleV1Request::TerminalWithIntent {
                    token,
                    outcome,
                    intent,
                } => LifecycleV1Response::OutboxKey(
                    lifecycle
                        .terminal_with_intent(
                            TerminalRequest::new(token.into(), outcome.into())
                                .with_operation(correlation),
                            intent.try_into()?,
                        )?
                        .into(),
                ),
                LifecycleV1Request::TerminalWithIntentOwned {
                    owner,
                    token,
                    outcome,
                    intent,
                } => LifecycleV1Response::OutboxKey(
                    lifecycle
                        .terminal_with_intent_owned(
                            owner.into(),
                            TerminalRequest::new(token.into(), outcome.into())
                                .with_operation(correlation),
                            intent.try_into()?,
                        )?
                        .into(),
                ),
                LifecycleV1Request::MutateOwned {
                    owner,
                    token,
                    mutation,
                } => {
                    lifecycle.mutate_owned(
                        owner.into(),
                        FencedMutationRequest::new(token.into(), mutation.try_into()?)
                            .with_operation(correlation),
                    )?;
                    LifecycleV1Response::Unit
                }
                LifecycleV1Request::AdvanceOutboxOwned { owner, request } => {
                    LifecycleV1Response::OutboxPhase(
                        lifecycle
                            .advance_outbox_owned(owner.into(), request.try_into()?, correlation)?
                            .into(),
                    )
                }
                LifecycleV1Request::AdvanceOutbox { request } => LifecycleV1Response::OutboxPhase(
                    lifecycle
                        .advance_outbox_with_operation(request.try_into()?, correlation)?
                        .into(),
                ),
                LifecycleV1Request::GetOutbox { key } => {
                    LifecycleV1Response::Outbox(lifecycle.get_outbox(key.into())?.map(Into::into))
                }
                LifecycleV1Request::ListOutbox => LifecycleV1Response::Outboxes(
                    lifecycle
                        .list_outbox()?
                        .into_iter()
                        .map(Into::into)
                        .collect(),
                ),
                LifecycleV1Request::ListOutboxPage { request } => LifecycleV1Response::OutboxPage(
                    lifecycle.list_outbox_page(request.try_into()?)?.into(),
                ),
                LifecycleV1Request::CompleteOutboxEffect { request } => {
                    lifecycle.complete_outbox_effect_with_operation(request.into(), correlation)?;
                    LifecycleV1Response::Unit
                }
                LifecycleV1Request::CreateReplacement { key } => LifecycleV1Response::Replacement(
                    lifecycle
                        .create_replacement_with_operation(key.into(), correlation)?
                        .into(),
                ),
                LifecycleV1Request::PutFinalizedState { request } => {
                    lifecycle.put_finalized_state_with_operation(request.into(), correlation)?;
                    LifecycleV1Response::Unit
                }
            }
        }
    };
    Ok(wire::LifecycleResponseEnvelope::LifecycleV1(response))
}

// =========================================================================
// the embedded server (owns its lifetime — for the conformance factory)
// =========================================================================
