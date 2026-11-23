//! The cross-process join: one trial lifecycle, correlated on both sides.
//!
//! This test needs a **global** subscriber, not the thread-local one the rest
//! of the telemetry tests use, because the half it is checking is emitted by
//! the server's own handler thread — which is exactly the point. A global
//! subscriber can be installed once per process, so this file is its own test
//! binary and holds one test.
#![cfg(feature = "remote")]

use atune::remote::RemoteStorage;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::objective::TrialCtx;
use atune_core::seed_protocol::SeedProtocol;
use atune_core::space::Scale;
use atune_core::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest, FencedMutationRequest,
    FinalizationIntent, FinalizedStateRequest, LeaseObservation, MemStorage, OutboxAdvanceRequest,
    OutboxEffectCompletion, OutboxEffectKey, OutboxKey, OutboxPhase, OutboxRecord, ParamWrite,
    RenewRequest, ReplacementOutcome, ReservationOutcome, ReserveAndCreateRequest, Scope,
    StateBlob, Storage, SyncPage, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
};
use atune_core::study::{Budget, Study, StudyConfig, StudyEvent};
use atune_core::telemetry::OperationId;
use atune_core::trial::{FrozenTrial, TrialRecord, TrialState, TrialTemplate};
use core::fmt::Debug;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Record};
use tracing::{Subscriber, span, subscriber};

/// One captured `atune::remote` event, reduced to its fields.
#[derive(Debug, Default, Clone)]
struct Event {
    fields: BTreeMap<String, String>,
}

impl Event {
    fn get(&self, name: &str) -> &str {
        self.fields.get(name).map_or("", String::as_str)
    }
}

impl Visit for Event {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        self.fields
            .insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.fields
            .insert(field.name().to_owned(), value.to_owned());
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }
}

fn unsupported<T>() -> Result<T> {
    Err(Error::Unsupported("correlation test backend".to_owned()))
}

/// A lifecycle-only backend used to observe the operation context at the
/// server/backend boundary. The request bodies intentionally stay the public
/// v4-compatible forms; only the additive context hooks carry these ids.
#[derive(Debug, Clone)]
struct CorrelationLifecycle {
    seen: Arc<Mutex<Vec<(&'static str, OperationId)>>>,
}

impl CorrelationLifecycle {
    fn record(&self, method: &'static str, operation: OperationId) -> Result<()> {
        self.seen
            .lock()
            .map_err(|_| Error::Storage("the correlation test capture mutex is poisoned".into()))?
            .push((method, operation));
        Ok(())
    }
}

impl TrialLifecycleStorage for CorrelationLifecycle {
    fn reserve_and_create_if_budget(
        &self,
        _request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        unsupported()
    }

    fn abandon(&self, _request: AbandonRequest) -> Result<bool> {
        unsupported()
    }

    fn observe(&self, _trial: TrialId) -> Result<LeaseObservation> {
        unsupported()
    }

    fn claim(&self, _request: ClaimRequest) -> Result<TrialOwnerToken> {
        unsupported()
    }

    fn renew(&self, _request: RenewRequest) -> Result<LeaseObservation> {
        unsupported()
    }

    fn fail_stale(&self, _request: FailStaleRequest) -> Result<bool> {
        unsupported()
    }

    fn fenced_mutate(&self, _request: FencedMutationRequest) -> Result<()> {
        unsupported()
    }

    fn terminal(&self, _request: TerminalRequest) -> Result<()> {
        unsupported()
    }

    fn terminal_with_intent(
        &self,
        _request: TerminalRequest,
        _intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        unsupported()
    }

    fn advance_outbox(&self, _request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        unsupported()
    }

    fn get_outbox(&self, _key: OutboxKey) -> Result<Option<OutboxRecord>> {
        unsupported()
    }

    fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
        unsupported()
    }

    fn complete_outbox_effect(&self, _request: OutboxEffectCompletion) -> Result<()> {
        unsupported()
    }

    fn create_replacement(&self, _effect: OutboxEffectKey) -> Result<ReplacementOutcome> {
        unsupported()
    }

    fn put_finalized_state(&self, _request: FinalizedStateRequest) -> Result<()> {
        unsupported()
    }

    fn advance_outbox_with_operation(
        &self,
        _request: OutboxAdvanceRequest,
        operation: OperationId,
    ) -> Result<OutboxPhase> {
        self.record("lifecycle.advance_outbox", operation)?;
        Ok(OutboxPhase::Initial)
    }

    fn complete_outbox_effect_with_operation(
        &self,
        _request: OutboxEffectCompletion,
        operation: OperationId,
    ) -> Result<()> {
        self.record("lifecycle.complete_outbox_effect", operation)?;
        Ok(())
    }

    fn create_replacement_with_operation(
        &self,
        _effect: OutboxEffectKey,
        operation: OperationId,
    ) -> Result<ReplacementOutcome> {
        self.record("lifecycle.create_replacement", operation)?;
        Ok(ReplacementOutcome::Exhausted)
    }

    fn put_finalized_state_with_operation(
        &self,
        _request: FinalizedStateRequest,
        operation: OperationId,
    ) -> Result<()> {
        self.record("lifecycle.put_finalized_state", operation)?;
        Ok(())
    }
}

#[derive(Debug)]
struct CorrelationStorage {
    lifecycle: CorrelationLifecycle,
}

impl CorrelationStorage {
    fn new(seen: Arc<Mutex<Vec<(&'static str, OperationId)>>>) -> Self {
        Self {
            lifecycle: CorrelationLifecycle { seen },
        }
    }
}

impl Storage for CorrelationStorage {
    fn create_study(&self, _cfg: StudyConfig) -> Result<StudyId> {
        unsupported()
    }

    fn study_config(&self, _study: StudyId) -> Result<StudyConfig> {
        unsupported()
    }

    fn create_trial(
        &self,
        _study: StudyId,
        _template: Option<TrialTemplate>,
    ) -> Result<TrialRecord> {
        unsupported()
    }

    fn try_transition(&self, _trial: TrialId, _from: TrialState, _to: TrialState) -> Result<bool> {
        unsupported()
    }

    fn write_params(&self, _trial: TrialId, _batch: &[ParamWrite]) -> Result<()> {
        unsupported()
    }

    fn report(&self, _trial: TrialId, _step: u64, _values: &[f64]) -> Result<()> {
        unsupported()
    }

    fn set_values(&self, _trial: TrialId, _values: &[f64]) -> Result<()> {
        unsupported()
    }

    fn set_error(&self, _trial: TrialId, _message: &str) -> Result<()> {
        unsupported()
    }

    fn heartbeat(&self, _trial: TrialId, _now_millis: u64) -> Result<()> {
        unsupported()
    }

    fn put_state(&self, _scope: Scope, _blob: StateBlob) -> Result<()> {
        unsupported()
    }

    fn get_state(&self, _scope: &Scope) -> Result<Option<StateBlob>> {
        unsupported()
    }

    fn sync(&self, _study: StudyId, _cursor: Cursor) -> Result<SyncPage> {
        unsupported()
    }

    fn get_trial(&self, _trial: TrialId) -> Result<FrozenTrial> {
        unsupported()
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(&self.lifecycle)
    }
}

/// Keeps every `atune::remote` event, from whichever thread emits it.
#[derive(Debug, Default, Clone)]
struct Capture {
    events: Arc<Mutex<Vec<Event>>>,
}

impl Subscriber for Capture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == "atune::remote"
    }

    fn new_span(&self, _span: &Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }

    fn record(&self, _span: &span::Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut captured = Event::default();
        event.record(&mut captured);
        let Ok(mut events) = self.events.lock() else {
            return;
        };
        events.push(captured);
    }

    fn enter(&self, _span: &span::Id) {}

    fn exit(&self, _span: &span::Id) {}
}

/// The id a study mints for one trial lifecycle is the id the storage server
/// logs for that lifecycle's requests.
///
/// This is the whole reason a correlation id sits on the wire next to the
/// replay key. The two sides share a process here — an embedded server — but
/// they are the same code paths a real deployment uses, and the id travels
/// through the serialized lifecycle envelope either way: the worker's observer
/// and the server's log can be joined on it afterwards.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one cross-process scenario checks every lifecycle correlation path"
)]
fn a_studys_operation_id_reaches_the_storage_server_that_serves_it() {
    let capture = Capture::default();
    let seen = capture.clone();
    subscriber::set_global_default(capture).expect("one subscriber, one test binary");

    let events: Arc<Mutex<Vec<StudyEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let collected = Arc::clone(&events);

    let remote = Arc::new(RemoteStorage::try_new_embedded(Arc::new(MemStorage::new())).unwrap());
    let study = Study::builder()
        .storage(remote)
        .observer(Arc::new(move |event: &StudyEvent| {
            collected
                .lock()
                .expect("the study event capture mutex is not poisoned")
                .push(*event);
        }))
        .budget(Budget::new_with_trials(2))
        .create(
            StudyConfig::new("correlated")
                .with_seed_protocol(SeedProtocol::new().with_tune_seeds(2)),
        )
        .unwrap();
    study
        .optimize(|ctx: &mut TrialCtx<'_>| {
            let value = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            ctx.set_user_attr("correlation", "seen")?;
            ctx.record_checkpoint(1, format!("checkpoint/{}", ctx.meta().id.get()))?;
            ctx.record_constraints(&[value - 0.5])?;
            ctx.report(1, &[value])?;
            Ok(value.into())
        })
        .unwrap();

    // RenewRequest supports an explicit caller operation. Verify both sides
    // of the contract: the default NONE remains honestly uncorrelated on the
    // server, while a supplied id crosses the wire unchanged. The client's
    // local queue/latency metrics may still use its private namespaced replay
    // identity when the caller supplied NONE; that is not presented as a
    // worker/server correlation.
    let low_level = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new())).unwrap();
    let low_study = low_level
        .create_study(StudyConfig::new("renew-correlation"))
        .unwrap();
    let low_lifecycle = low_level.trial_lifecycle().unwrap();
    let reservation = match low_lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(low_study, Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("one renewal trial fits"),
    };
    let token = low_lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(91),
            10,
        ))
        .unwrap();
    low_lifecycle.renew(RenewRequest::new(token, 20)).unwrap();
    let explicit = OperationId::new(70_001);
    low_lifecycle
        .renew(RenewRequest::new(token, 30).with_operation(explicit))
        .unwrap();

    // Keep the four legacy wire bodies source-compatible while carrying a
    // caller operation through the additive lifecycle context seam. These
    // deliberately miss at the backend; the server event still proves the
    // envelope field, and the red test requires each client method to exist.
    let missing = OutboxKey::new(TrialId::new(u64::MAX), WorkerId::new(92), u64::MAX);
    let correlated = [
        ("lifecycle.advance_outbox", OperationId::new(70_101)),
        ("lifecycle.complete_outbox_effect", OperationId::new(70_102)),
        ("lifecycle.create_replacement", OperationId::new(70_103)),
        ("lifecycle.put_finalized_state", OperationId::new(70_104)),
    ];
    let _ = low_lifecycle
        .advance_outbox_with_operation(
            OutboxAdvanceRequest::new(missing, OutboxPhase::Initial),
            correlated[0].1,
        )
        .expect_err("missing outbox must fail the initial advance");
    let _ = low_lifecycle
        .complete_outbox_effect_with_operation(
            OutboxEffectCompletion::new(OutboxEffectKey::new(missing, 0)),
            correlated[1].1,
        )
        .expect_err("missing outbox effect must fail completion");
    let _ = low_lifecycle
        .create_replacement_with_operation(OutboxEffectKey::new(missing, 0), correlated[2].1)
        .expect_err("missing outbox effect must fail replacement creation");
    let _ = low_lifecycle
        .put_finalized_state_with_operation(
            FinalizedStateRequest::new(
                missing.trial_id(),
                Scope::Trial(missing.trial_id()),
                StateBlob::new("test", 1, serde_json::Value::Null),
            ),
            correlated[3].1,
        )
        .expect_err("missing trial must fail finalized state publication");

    // Every id the worker's own trial events carried.
    let worker_ids = correlated_worker_ids(
        &events
            .lock()
            .expect("the study event capture mutex is not poisoned"),
    );

    // Every id the server logged for the lifecycle requests it served.
    let server_ids: Vec<_> = seen
        .events
        .lock()
        .expect("the server event capture mutex is not poisoned")
        .iter()
        .filter(|event| event.get("event") == "lifecycle_received")
        .filter_map(|event| event.get("operation").parse::<u64>().ok())
        .filter(|id| *id != OperationId::NONE.get())
        .collect();
    assert!(
        !server_ids.is_empty(),
        "the server logged no correlated lifecycle request; the id never crossed"
    );

    let server_events = seen
        .events
        .lock()
        .expect("the server event capture mutex is not poisoned");
    assert_correlations(
        &server_events,
        &worker_ids,
        &server_ids,
        explicit,
        &correlated,
    );
}

fn correlated_worker_ids(events: &[StudyEvent]) -> Vec<u64> {
    let worker_ids: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            StudyEvent::TrialStateChanged { operation, .. } => Some(operation.get()),
            _ => None,
        })
        .filter(|id| *id != OperationId::NONE.get())
        .collect();
    assert!(
        !worker_ids.is_empty(),
        "the trials must have carried a correlation id at all"
    );
    worker_ids
}

fn assert_correlations(
    server_events: &[Event],
    worker_ids: &[u64],
    server_ids: &[u64],
    explicit: OperationId,
    correlated: &[(&'static str, OperationId)],
) {
    assert!(
        server_events.iter().any(|event| {
            event.get("method") == "lifecycle.renew" && event.get("operation") == "0"
        }),
        "a renewal with OperationId::NONE must remain explicitly uncorrelated"
    );
    assert!(
        server_events.iter().any(|event| {
            event.get("method") == "lifecycle.renew"
                && event.get("operation") == explicit.get().to_string()
        }),
        "an explicit renewal operation must cross the lifecycle envelope"
    );
    for (method, operation) in correlated {
        assert!(
            server_events.iter().any(|event| {
                event.get("method") == *method
                    && event.get("operation") == operation.get().to_string()
            }),
            "{method} lost caller operation {operation:?}"
        );
    }

    for id in worker_ids {
        assert!(
            server_ids.contains(id),
            "operation {id} is in the worker's events but never reached the server: server saw \
             {server_ids:?}"
        );
        assert!(
            server_events.iter().any(|event| {
                event.get("event") == "lifecycle_received"
                    && event.get("method") == "lifecycle.fenced_mutate"
                    && event.get("operation") == id.to_string()
            }),
            "objective fenced mutations lost caller operation {id}"
        );
    }
}

#[test]
fn outbox_and_finalized_state_context_reaches_the_backend() {
    let seen: Arc<Mutex<Vec<(&'static str, OperationId)>>> = Arc::new(Mutex::new(Vec::new()));
    let backend = Arc::new(CorrelationStorage::new(Arc::clone(&seen)));
    let remote = RemoteStorage::try_new_embedded(backend).expect("the test server starts");
    let lifecycle = remote
        .trial_lifecycle()
        .expect("the lifecycle capability is negotiated");
    let key = OutboxKey::new(TrialId::new(11), WorkerId::new(12), 13);
    let requests = [
        ("lifecycle.advance_outbox", OperationId::new(80_101)),
        ("lifecycle.complete_outbox_effect", OperationId::new(80_102)),
        ("lifecycle.create_replacement", OperationId::new(80_103)),
        ("lifecycle.put_finalized_state", OperationId::new(80_104)),
    ];

    assert_eq!(
        lifecycle
            .advance_outbox_with_operation(
                OutboxAdvanceRequest::new(key, OutboxPhase::Initial),
                requests[0].1,
            )
            .expect("the capture backend returns a phase"),
        OutboxPhase::Initial
    );
    lifecycle
        .complete_outbox_effect_with_operation(
            OutboxEffectCompletion::new(OutboxEffectKey::new(key, 0)),
            requests[1].1,
        )
        .expect("the capture backend acknowledges the effect");
    assert!(matches!(
        lifecycle
            .create_replacement_with_operation(OutboxEffectKey::new(key, 0), requests[2].1)
            .expect("the capture backend returns an exhaustion result"),
        ReplacementOutcome::Exhausted
    ));
    lifecycle
        .put_finalized_state_with_operation(
            FinalizedStateRequest::new(
                key.trial_id(),
                Scope::Trial(key.trial_id()),
                StateBlob::new("test", 1, serde_json::Value::Null),
            ),
            requests[3].1,
        )
        .expect("the capture backend accepts finalized state");

    assert_eq!(
        *seen
            .lock()
            .expect("the operation capture mutex is not poisoned"),
        requests.into_iter().collect::<Vec<_>>(),
        "each nonzero caller operation must arrive at its backend method"
    );
}
