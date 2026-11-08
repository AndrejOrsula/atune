//! Remote server protocol tests.
use super::replay::{ReplayCache, ReplayEntry};
use super::{
    Admission, CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER, ClientRole, DEFAULT_MAX_CONNECTIONS,
    DEFAULT_MAX_REPLAY_ENTRIES, EmbeddedServer, ImportSessionCache, PageSessionCache,
    PageSessionData, Payload, REQUEST_ID_UNKNOWN, ReplayCoordinator, Request, SEQ_UNKNOWN,
    ServeConfig, SnapshotRequestRepr, WireError, decode_request, dispatch_with_replay,
    execute_lifecycle, handle_connection, page_snapshot, recover_request_id, recover_seq,
};
use super::{
    LifecycleRequestEnvelope, LifecycleV1Request, LifecycleV1Response, WireResult, dispatch,
};
use crate::remote::RemoteStorage;
use crate::remote::wire;
use crate::remote::wire::{
    ClientHello, LifecycleOutboxPhaseRepr, LifecycleResponseEnvelope, LifecycleV1RequestEnvelope,
    OutboxPagesCapability, PageLimit, ServerHello, WIRE_VERSION,
};
use crate::remote::wire::{LifecycleAttempt, LifecycleOperationId, RequestEnvelopeRef};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::space::{CatChoiceValue, CatChoices, Distribution, ParamSpec, SpaceSchema};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizationIntent, MemStorage, OutboxAdvanceRequest,
    OutboxEffectIntent, OutboxKey, OutboxPhase, RenewRequest, ReplacementSpec, ReservationOutcome,
    ReserveAndCreateRequest, Scope, StateBlob, Storage, TerminalOutcome, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken,
};
use atune_core::study::StudyConfig;
use atune_core::telemetry::{Metric, OperationId};
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::collections::BTreeMap;
use std::io::{BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

/// How long a test waits for a server thread to notice something.
const SETTLE: Duration = Duration::from_secs(10);

#[test]
fn a_trickled_handshake_hits_its_absolute_deadline() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("a loopback listener binds");
    let address = listener.local_addr().expect("the listener has an address");
    let (done, received) = mpsc::channel();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("the peer connects");
        let mut reader = BufReader::new(stream);
        let started = Instant::now();
        let accepted = super::handshake(&mut reader, true, 7).is_some();
        done.send((accepted, started.elapsed()))
            .expect("the test receiver remains live");
    });

    let mut peer = TcpStream::connect(address).expect("connect to the handshake server");
    // One byte makes the frame an active, incomplete trickle. The server
    // must stop at the absolute deadline instead of granting each future
    // byte a fresh idle timeout.
    peer.write_all(b"{").expect("send the first hello byte");
    let (accepted, elapsed) = received
        .recv_timeout(SETTLE)
        .expect("the absolute handshake deadline fires");
    assert!(!accepted, "an incomplete hello cannot negotiate");
    assert!(
        elapsed < super::HANDSHAKE_TIMEOUT + Duration::from_secs(2),
        "handshake exceeded its absolute deadline: {elapsed:?}"
    );
    drop(peer);
    server.join().expect("handshake thread joins");
}

#[test]
fn handshake_rejects_an_unknown_outbox_page_version() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("a loopback listener binds");
    let address = listener.local_addr().expect("the listener has an address");
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("the peer connects");
        let mut reader = BufReader::new(stream);
        assert!(
            super::handshake_with_capabilities(&mut reader, true, false, 7).is_none(),
            "an unknown optional version must fail closed"
        );
    });

    let mut peer = TcpStream::connect(address).expect("connect to the handshake server");
    wire::write_frame(
        &mut peer,
        &ClientHello {
            atune_wire: WIRE_VERSION,
            lifecycle: None,
            outbox_pages: Some(OutboxPagesCapability { version: u32::MAX }),
            atomic_import: None,
            finalization_ownership: None,
            storage_error_escaping: None,
            role: ClientRole::Writer,
        },
    )
    .expect("the hello writes");
    let mut response = BufReader::new(peer);
    let bytes = wire::read_frame(&mut response, wire::MAX_FRAME_BYTES)
        .expect("the typed handshake response reads")
        .expect("the server sends a handshake response");
    let hello: ServerHello = serde_json::from_slice(&bytes).expect("the response decodes");
    assert!(!hello.accepted);
    assert!(matches!(
        hello.error,
        Some(WireError::Incompatible { param, .. }) if param == "remote.outbox_pages"
    ));
    server.join().expect("the handshake server joins");
}

#[test]
fn old_client_does_not_negotiate_new_storage_error_escaping() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("a loopback listener binds");
    let address = listener.local_addr().expect("the listener has an address");
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("the peer connects");
        let mut reader = BufReader::new(stream);
        super::handshake_with_capabilities(&mut reader, true, false, 7)
            .expect("an old v5 client is accepted")
    });

    let mut peer = TcpStream::connect(address).expect("connect to the handshake server");
    wire::write_frame(
        &mut peer,
        &ClientHello {
            atune_wire: WIRE_VERSION,
            lifecycle: None,
            outbox_pages: None,
            atomic_import: None,
            finalization_ownership: None,
            storage_error_escaping: None,
            role: ClientRole::Writer,
        },
    )
    .expect("the old hello writes");
    let mut response = BufReader::new(peer);
    let bytes = wire::read_frame(&mut response, wire::MAX_FRAME_BYTES)
        .expect("the response reads")
        .expect("the server replies");
    let hello: ServerHello = serde_json::from_slice(&bytes).expect("the hello decodes");
    assert!(hello.accepted);
    assert_eq!(hello.storage_error_escaping, None);
    let capabilities = server.join().expect("handshake thread joins");
    assert!(!capabilities.storage_error_escaping_v1);
}

#[test]
fn handshake_rejects_an_unknown_storage_error_escaping_version() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("a loopback listener binds");
    let address = listener.local_addr().expect("the listener has the address");
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("the peer connects");
        let mut reader = BufReader::new(stream);
        assert!(super::handshake_with_capabilities(&mut reader, true, false, 7).is_none());
    });

    let mut peer = TcpStream::connect(address).expect("connect to the handshake server");
    wire::write_frame(
        &mut peer,
        &ClientHello {
            atune_wire: WIRE_VERSION,
            lifecycle: None,
            outbox_pages: None,
            atomic_import: None,
            finalization_ownership: None,
            storage_error_escaping: Some(wire::StorageErrorEscapingCapability {
                version: u32::MAX,
            }),
            role: ClientRole::Writer,
        },
    )
    .expect("the hello writes");
    let mut response = BufReader::new(peer);
    let bytes = wire::read_frame(&mut response, wire::MAX_FRAME_BYTES)
        .expect("the typed response reads")
        .expect("the server replies");
    let hello: ServerHello = serde_json::from_slice(&bytes).expect("the response decodes");
    assert!(!hello.accepted);
    assert!(matches!(
        hello.error,
        Some(WireError::Incompatible { param, .. }) if param == "remote.storage_error_escaping"
    ));
    server.join().expect("handshake thread joins");
}

#[test]
fn remote_full_outbox_list_falls_back_for_an_oversized_page_item() {
    let remote = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new()))
        .expect("the embedded remote starts");
    let study = remote
        .create_study(StudyConfig::new("oversized-remote-outbox"))
        .expect("the study is created");
    let lifecycle = remote
        .trial_lifecycle()
        .expect("the remote lifecycle is negotiated");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .expect("the reservation is created")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("the test budget admits one trial"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            atune_core::id::WorkerId::new(1),
            10,
        ))
        .expect("the reservation is claimed");
    lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed("oversized".to_owned())),
            FinalizationIntent::new().with_sampler_state(StateBlob::new(
                "oversized",
                1,
                serde_json::Value::String("x".repeat(5 * 1024 * 1024)),
            )),
        )
        .expect("the terminal outbox is stored");

    let records = lifecycle
        .list_outbox()
        .expect("the unbounded compatibility list falls back from page ResourceLimit");
    assert_eq!(records.len(), 1);
}

#[derive(Debug, Default)]
struct NoLifecycleStorage {
    create_study_error: Option<String>,
}

fn unsupported<T>() -> Result<T> {
    Err(Error::Unsupported(
        "test backend has no lifecycle".to_owned(),
    ))
}

impl Storage for NoLifecycleStorage {
    fn create_study(&self, _cfg: StudyConfig) -> Result<StudyId> {
        match &self.create_study_error {
            Some(message) => Err(Error::Storage(message.clone())),
            None => unsupported(),
        }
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

    fn write_params(
        &self,
        _trial: TrialId,
        _batch: &[(String, Distribution, atune_core::space::ParamValue)],
    ) -> Result<()> {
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

    fn get_state(&self, _scope: Scope) -> Result<Option<StateBlob>> {
        unsupported()
    }

    fn sync(&self, _study: StudyId, _cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        unsupported()
    }

    fn get_trial(&self, _trial: TrialId) -> Result<FrozenTrial> {
        unsupported()
    }
}

#[test]
fn newer_categorical_schema_is_incompatible_at_remote_request_decode() {
    let choices =
        CatChoices::try_new_with_typed_choices([("a", CatChoiceValue::String("a".to_owned()))])
            .unwrap();
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "choice",
        Distribution::new_with_categorical_choices(choices),
    )
    .unwrap()])
    .unwrap();
    let request = Request::CreateStudy {
        cfg: StudyConfig::new("categorical").with_space(space),
    };
    let cases = [
        (r#""version":1"#, r#""version":99"#),
        (r#""type":"string""#, r#""type":"future_scalar""#),
    ];
    for (old, newer) in cases {
        let envelope = RequestEnvelopeRef {
            seq: 12,
            request_id: 0x1_0000_0001,
            request: &request,
        };
        let json = serde_json::to_string(&envelope)
            .unwrap()
            .replace(old, newer);
        let error = decode_request(json.as_bytes()).unwrap_err();
        assert!(
            matches!(
                &error,
                WireError::Incompatible { param, reason }
                    if param == "<categorical>"
                        && reason.contains(CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER)
            ),
            "newer categorical schema must be typed: {error:?}"
        );
        // The body is what failed, not the envelope, so the refusal is
        // still answered as *that* call and the connection survives it.
        assert_eq!(
            recover_seq(json.as_bytes()),
            12,
            "a rejected body must not cost the connection its alignment"
        );
        assert_eq!(
            recover_request_id(json.as_bytes()),
            0x1_0000_0001,
            "a rejected body must preserve its v5 request identity"
        );
    }

    assert!(matches!(decode_request(b"{}"), Err(WireError::Storage(_))));
    assert_eq!(
        recover_seq(b"not json at all"),
        SEQ_UNKNOWN,
        "a frame with no readable number is answered as unknown"
    );
    assert_eq!(recover_request_id(b"not json at all"), REQUEST_ID_UNKNOWN);
}

#[test]
fn lifecycle_dispatch_without_backend_capability_is_typed_unsupported() {
    let request = Request::Lifecycle {
        envelope: LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
            correlation: OperationId::NONE,
            operation_id: LifecycleOperationId::new(1, 1),
            attempt: LifecycleAttempt::Initial,
            request: LifecycleV1Request::Observe { trial: 0 },
        }),
    };
    assert!(matches!(
        dispatch(&NoLifecycleStorage::default(), true, request),
        WireResult::Err(WireError::Unsupported(_))
    ));
}

#[test]
fn negotiated_storage_error_escaping_preserves_literal_backend_messages() {
    use crate::remote::wire::{
        BACKPRESSURE_PREFIX, OUTCOME_UNCERTAIN_PREFIX, STORAGE_ERROR_ESCAPING_VERSION,
    };

    assert_eq!(STORAGE_ERROR_ESCAPING_VERSION, 1);
    let messages = [
        format!("{BACKPRESSURE_PREFIX}backend quota namespace exhausted"),
        format!("{OUTCOME_UNCERTAIN_PREFIX}backend data is still readable"),
        format!("remote storage literal escape v1: {BACKPRESSURE_PREFIX}nested marker"),
        "\0atune-internal-storage-literal-v1\0 backend literal marker".to_owned(),
        "backend storage failed without a reserved prefix".to_owned(),
    ];
    for message in messages {
        let remote = RemoteStorage::try_new_embedded(Arc::new(NoLifecycleStorage {
            create_study_error: Some(message.clone()),
        }))
        .expect("the embedded server negotiates the v5 capability");
        let result = remote.create_study(StudyConfig::new("literal-storage-error"));
        assert!(
            matches!(result, Err(Error::Storage(ref received)) if received == &message),
            "literal storage text must round-trip exactly: {result:?}"
        );
    }

    let remote = RemoteStorage::try_new_embedded(Arc::new(NoLifecycleStorage::default()))
        .expect("the embedded server negotiates the v5 capability");
    assert!(matches!(
        remote.create_study(StudyConfig::new("typed-error")),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn replayed_literal_storage_keeps_its_origin_until_connection_encoding() {
    use crate::remote::wire::{BACKPRESSURE_PREFIX, LifecycleOperationId};

    let literal = format!("{BACKPRESSURE_PREFIX}cached literal backend error");
    let operation = LifecycleOperationId::new(77, 9);
    let response = WireResult::Err(WireError::from_error(&Error::Storage(literal.clone())));
    let entry = ReplayEntry::new(b"lifecycle request".to_vec(), response);
    let mut cache = ReplayCache::new_with_limits(1, 4096);
    cache.record(operation, entry);

    let mut legacy_replay = cache.lookup(&operation).unwrap().response();
    let WireResult::Err(legacy) = &mut legacy_replay else {
        panic!("expected the cached backend refusal");
    };
    legacy.encode_storage_literal_for_connection(false);
    assert!(matches!(
        legacy,
        WireError::Storage(message) if message == &literal
    ));

    let mut negotiated_replay = cache.lookup(&operation).unwrap().response();
    let WireResult::Err(negotiated) = &mut negotiated_replay else {
        panic!("expected the cached backend refusal");
    };
    negotiated.encode_storage_literal_for_connection(true);
    let encoded = serde_json::to_string(negotiated).unwrap();
    assert!(encoded.contains("remote storage literal escape v1: "));
    assert!(encoded.contains(&literal));

    // Encoding one connection's response must leave the replay entry unchanged.
    let mut second_legacy = cache.lookup(&operation).unwrap().response();
    let WireResult::Err(error) = &mut second_legacy else {
        panic!("expected the cached backend refusal");
    };
    error.encode_storage_literal_for_connection(false);
    assert!(matches!(error, WireError::Storage(message) if message == &literal));
}

/// A loopback server over a real backend, under the policy a test picks.
fn embedded(config: ServeConfig) -> EmbeddedServer {
    EmbeddedServer::spawn_with(Arc::new(MemStorage::new()), config)
        .expect("a loopback server binds")
}

/// A distinguishable ledger entry.
fn replay_entry(sequence: u64) -> ReplayEntry {
    ReplayEntry::new(
        format!("{{\"sequence\":{sequence}}}").into_bytes(),
        WireResult::Ok(Payload::Bool(true)),
    )
}

/// Captures only the remote target so the replay-eviction event's closed
/// fields can be tested without depending on a logging implementation.
#[derive(Debug, Default, Clone)]
struct RemoteEventCapture {
    events: Arc<Mutex<Vec<BTreeMap<String, String>>>>,
}

impl RemoteEventCapture {
    fn events(&self) -> Vec<BTreeMap<String, String>> {
        self.events
            .lock()
            .expect("the test event capture mutex is not poisoned")
            .clone()
    }
}

impl tracing::field::Visit for RemoteEventCapture {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn core::fmt::Debug) {
        self.events
            .lock()
            .expect("the test event capture mutex is not poisoned")
            .last_mut()
            .expect("an event must be installed before fields are visited")
            .insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.events
            .lock()
            .expect("the test event capture mutex is not poisoned")
            .last_mut()
            .expect("an event must be installed before fields are visited")
            .insert(field.name().to_owned(), value.to_owned());
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.events
            .lock()
            .expect("the test event capture mutex is not poisoned")
            .last_mut()
            .expect("an event must be installed before fields are visited")
            .insert(field.name().to_owned(), value.to_string());
    }
}

impl tracing::Subscriber for RemoteEventCapture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == "atune::remote"
            || metadata.target() == atune_core::telemetry::METRICS_TARGET
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        self.events
            .lock()
            .expect("the test event capture mutex is not poisoned")
            .push(BTreeMap::new());
        event.record(&mut self.clone());
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

fn open_remote_event_gates() {
    struct Permissive;
    impl tracing::Subscriber for Permissive {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, _event: &tracing::Event<'_>) {}

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = tracing::subscriber::set_global_default(Permissive);
    });
}

include!("tests/lifecycle.rs");

/// The handshake selects the atomic-import grammar the connection may use: a
/// client that advertised nothing gets none, a V1-only client keeps V1, and a
/// client offering the V1-to-V2 range gets V2, all from one server.
#[test]
fn handshake_selects_the_atomic_import_grammar_each_client_offered() {
    use crate::remote::wire::AtomicImportCapability;

    for (offered, selected) in [
        (None, 0),
        (Some(AtomicImportCapability::V1), 1),
        (
            Some(AtomicImportCapability::SUPPORTED),
            wire::ATOMIC_IMPORT_VERSION,
        ),
    ] {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("a loopback listener binds");
        let address = listener.local_addr().expect("the listener has an address");
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().expect("the peer connects");
            let mut reader = BufReader::new(stream);
            super::handshake_with_capabilities(&mut reader, true, true, 7)
                .expect("the client is accepted")
        });
        let mut peer = TcpStream::connect(address).expect("connect to the handshake server");
        wire::write_frame(
            &mut peer,
            &ClientHello {
                atune_wire: WIRE_VERSION,
                lifecycle: None,
                outbox_pages: None,
                atomic_import: offered,
                finalization_ownership: None,
                storage_error_escaping: None,
                role: ClientRole::Writer,
            },
        )
        .expect("the hello writes");
        let mut response = BufReader::new(peer);
        let bytes = wire::read_frame(&mut response, wire::MAX_FRAME_BYTES)
            .expect("the handshake response reads")
            .expect("the server sends a handshake response");
        let hello: ServerHello = serde_json::from_slice(&bytes).expect("the response decodes");
        let negotiated = server.join().expect("the handshake server joins");
        assert_eq!(negotiated.atomic_import_version, selected, "{offered:?}");
        assert_eq!(
            hello
                .atomic_import
                .map_or(0, |capability| capability.version),
            selected,
            "{offered:?}"
        );
    }
}
