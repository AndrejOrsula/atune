//! connection admission and dispatch.

#[cfg(test)]
use super::DEFAULT_PAGE_SESSION_TTL;
#[cfg(test)]
use super::config::{DEFAULT_MAX_IMPORT_STAGING_BYTES, DEFAULT_MAX_IMPORT_STAGING_ENTRIES};
use super::{
    Arc, AtomicImportCapability, BufReader, CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER, ClientHello,
    ClientRole, ConnectionSlot, FinalizationOwnershipCapability, FrameSeq, HANDSHAKE_TIMEOUT,
    ImportOwnerGuard, ImportSessionCache, Instant, LifecycleCapability, LifecycleRequestEnvelope,
    MAX_FRAME_BYTES, OutboxPagesCapability, PageSessionCache, REQUEST_ID_UNKNOWN,
    ReplayCoordinator, ReplayDecision, Request, RequestEnvelope, ResponseEnvelopeRef, SEQ_UNKNOWN,
    ServerHello, Storage, TcpStream, WIRE_VERSION, WireError, WireResult, request_handlers,
};
use crate::remote::wire::{
    self, LifecycleAttempt, LifecycleOperationId, StorageErrorEscapingCapability,
};
#[cfg(test)]
use std::net::TcpListener;
#[cfg(test)]
use std::sync::mpsc;
#[cfg(test)]
use std::thread;
#[cfg(test)]
use std::time::Duration;

/// Handshakes contain only version and capability metadata; keep unauthenticated
/// peers from making the server buffer a general request-sized frame. The
/// server drains a turned-away hello under the same cap.
pub(super) const MAX_HANDSHAKE_FRAME_BYTES: usize = 4 * 1024;

#[cfg(test)]
pub(super) fn handle_connection(
    stream: TcpStream,
    backend: &dyn Storage,
    replay: Arc<ReplayCoordinator>,
    page_sessions: Arc<PageSessionCache>,
    incarnation: u64,
    slot: ConnectionSlot,
) {
    let import_sessions = ImportSessionCache::new_with_limits(
        incarnation,
        DEFAULT_MAX_IMPORT_STAGING_ENTRIES,
        DEFAULT_MAX_IMPORT_STAGING_BYTES,
        DEFAULT_PAGE_SESSION_TTL,
    );
    handle_connection_with_import(
        stream,
        backend,
        replay,
        page_sessions,
        import_sessions,
        incarnation,
        slot,
    );
}

/// Runs one connection to completion: handshake, then a request/response loop
/// until the peer disconnects or the framing is compromised.
///
/// `_slot` is the admission guard. It is consumed here so that it is released
/// when this function ends — through any exit, panic included — and never one
/// statement earlier.
#[expect(
    clippy::needless_pass_by_value,
    reason = "the slot and shared cache handles are consumed by the connection task"
)]
pub(super) fn handle_connection_with_import(
    stream: TcpStream,
    backend: &dyn Storage,
    replay: Arc<ReplayCoordinator>,
    page_sessions: Arc<PageSessionCache>,
    import_sessions: Arc<ImportSessionCache>,
    incarnation: u64,
    _slot: ConnectionSlot,
) {
    let import_owner = super::new_import_owner();
    let _import_owner_guard = ImportOwnerGuard {
        cache: import_sessions.as_ref(),
        owner: import_owner,
    };
    let _ = stream.set_nodelay(true);
    // A partitioned or stalled peer must not pin this handler thread forever: a
    // read that times out returns an error below, the thread returns, and the
    // connection frees itself.
    wire::set_io_timeouts(&stream);
    let mut reader = BufReader::new(stream);
    let Some(capabilities) = handshake_with_capabilities(
        &mut reader,
        backend.trial_lifecycle().is_some(),
        backend.atomic_import().is_some(),
        incarnation,
    ) else {
        tracing::warn!(
            target: "atune::remote",
            event = "handshake_rejected",
            "remote handshake rejected"
        );
        return;
    };
    serve_connection_requests(
        &mut reader,
        backend,
        capabilities,
        &replay,
        &page_sessions,
        import_sessions.as_ref(),
        import_owner,
    );
}

fn serve_connection_requests(
    reader: &mut BufReader<TcpStream>,
    backend: &dyn Storage,
    capabilities: NegotiatedCapabilities,
    replay: &ReplayCoordinator,
    page_sessions: &PageSessionCache,
    import_sessions: &ImportSessionCache,
    import_owner: u64,
) {
    let context = DispatchContext {
        backend,
        capabilities,
        page_sessions,
        import_sessions: Some(import_sessions),
        import_owner,
    };
    while let Ok(Some(bytes)) = read_request_frame(reader) {
        if !dispatch_request_frame(reader, &bytes, context, replay) {
            break;
        }
    }
}

fn read_request_frame(reader: &mut BufReader<TcpStream>) -> Result<Option<Vec<u8>>, ()> {
    match wire::read_frame(reader, MAX_FRAME_BYTES) {
        // A clean EOF at a frame boundary: the peer is done.
        Ok(frame) => Ok(frame),
        Err(err) => {
            // A torn, oversized, or timed-out frame means the byte stream is no
            // longer trustworthy; report it once (best-effort) and close rather
            // than guess.
            tracing::warn!(
                target: "atune::remote",
                error = %err,
                event = "request_frame_rejected",
                "remote request frame rejected"
            );
            // The frame never parsed, so its number is unknown and the
            // answer says so. The connection closes on the next line
            // either way, and the client poisons on the unknown number —
            // the correct verdict for a stream this far gone — while
            // still reporting the reason this frame carries rather than
            // the number it does not.
            let response = WireResult::Err(WireError::Storage(format!("bad request frame: {err}")));
            let _ = wire::write_frame(
                reader.get_ref(),
                &ResponseEnvelopeRef {
                    seq: SEQ_UNKNOWN,
                    request_id: REQUEST_ID_UNKNOWN,
                    result: &response,
                },
            );
            Err(())
        }
    }
}

fn dispatch_request_frame(
    reader: &mut BufReader<TcpStream>,
    bytes: &[u8],
    context: DispatchContext<'_>,
    replay: &ReplayCoordinator,
) -> bool {
    // A malformed *body* (valid frame, bad JSON) is a clean error response;
    // the framing is intact, so the connection stays usable.
    let (seq, request_id, mut response, atomic_import_commit) = match decode_request(bytes) {
        Ok(RequestEnvelope {
            seq,
            request_id,
            request,
        }) => {
            let method = request.method();
            let atomic_import_commit = matches!(
                &request,
                Request::AtomicImport { request } if request.is_commit()
            );
            let started = Instant::now();
            let response = dispatch_with_replay_capabilities(
                context.backend,
                context.capabilities,
                request,
                replay,
                context.page_sessions,
                context.import_sessions,
                context.import_owner,
            );
            tracing::debug!(
                target: "atune::remote",
                method,
                request_bytes = bytes.len(),
                duration_ms = started.elapsed().as_millis(),
                succeeded = matches!(&response, WireResult::Ok(_)),
                event = "request_dispatched",
                "remote request dispatched"
            );
            (seq, request_id, response, atomic_import_commit)
        }
        // The envelope may still have parsed even though the request inside
        // it did not, so the number is recovered from the same bytes: this
        // call fails, the next one succeeds, and the stream stays aligned.
        Err(error) => (
            recover_seq(bytes),
            recover_request_id(bytes),
            WireResult::Err(error),
            false,
        ),
    };
    if let WireResult::Err(error) = &mut response {
        error.encode_storage_literal_for_connection(context.capabilities.storage_error_escaping_v1);
    }
    if let Err(err) =
        wire::trim_outbox_page_response(seq, request_id, &mut response, MAX_FRAME_BYTES)
    {
        tracing::warn!(
            target: "atune::remote",
            error = %err,
            event = "response_page_sizing_failed",
            "remote outbox page final sizing failed"
        );
    }
    // `write_response` caps the write: an over-cap `Sync`/`GetTrial` snapshot
    // is replaced by a small aligned error frame instead of a giant one that
    // would desync the client.
    let write_result = if atomic_import_commit {
        wire::write_response_atomic_import_commit(reader.get_ref(), seq, request_id, &response)
    } else {
        wire::write_response(reader.get_ref(), seq, request_id, &response)
    };
    if let Err(err) = write_result {
        tracing::warn!(
            target: "atune::remote",
            error = %err,
            event = "response_write_failed",
            "remote response write failed"
        );
        return false;
    }
    true
}

/// Decodes one framed request, preserving the one schema incompatibility that
/// serde otherwise turns into an untyped data error.
pub(super) fn decode_request(bytes: &[u8]) -> Result<RequestEnvelope, WireError> {
    serde_json::from_slice::<RequestEnvelope>(bytes).map_err(|err| {
        let detail = err.to_string();
        if detail.contains(CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER) {
            WireError::Incompatible {
                param: "<categorical>".to_owned(),
                reason: format!("remote request has a newer categorical schema: {detail}"),
            }
        } else {
            WireError::Storage(format!("malformed request: {detail}"))
        }
    })
}

/// The sequence number of a frame [`decode_request`] rejected.
///
/// Recovering it costs a second parse of a frame that has already failed once —
/// off every hot path by construction — and buys the property that a request
/// the server could not understand is still answered *as that request*, so one
/// bad call does not cost the connection.
pub(super) fn recover_seq(bytes: &[u8]) -> u64 {
    serde_json::from_slice::<FrameSeq>(bytes).map_or(SEQ_UNKNOWN, |frame| frame.seq)
}

/// Recovers the v5 request id from a frame whose body did not parse. Missing
/// ids are reported as unknown; the client then poisons the connection rather
/// than treating a pre-v5 or truncated envelope as an answer to a live call.
pub(super) fn recover_request_id(bytes: &[u8]) -> u64 {
    serde_json::from_slice::<FrameSeq>(bytes).map_or(REQUEST_ID_UNKNOWN, |frame| frame.request_id)
}

/// Exchanges the version handshake. Returns `true` if the client's version was
/// accepted and the request loop should proceed.
#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each optional protocol capability is negotiated independently"
)]
pub(super) struct NegotiatedCapabilities {
    pub(super) lifecycle_v1: bool,
    pub(super) outbox_pages: bool,
    pub(super) atomic_import_version: u32,
    pub(super) finalization_ownership_v1: bool,
    pub(super) storage_error_escaping_v1: bool,
    pub(super) role: ClientRole,
}

/// Exchanges the version handshake and negotiates the optional lifecycle
/// capability. Missing lifecycle fields are deliberately accepted for old
/// peers; an advertised unknown version fails closed with a typed error.
#[cfg(test)]
pub(super) fn handshake(
    reader: &mut BufReader<TcpStream>,
    backend_has_lifecycle: bool,
    incarnation: u64,
) -> Option<NegotiatedCapabilities> {
    handshake_with_capabilities(reader, backend_has_lifecycle, false, incarnation)
}

/// The first optional capability the client advertised at a version this
/// server cannot speak, as the error its rejected hello carries. Checks run in
/// the hello's field order; `atomic_import_ok` is the negotiated range result.
fn unsupported_capability(client: &ClientHello, atomic_import_ok: bool) -> Option<WireError> {
    let mismatch = |param: &str, name: &str, version: u32| WireError::Incompatible {
        param: format!("remote.{param}"),
        reason: format!("client advertised unsupported {name} version {version}"),
    };
    let checks = [
        client.lifecycle.map(|c| {
            (
                c.version == wire::LIFECYCLE_VERSION,
                "lifecycle",
                "lifecycle",
                c.version,
            )
        }),
        client.outbox_pages.map(|c| {
            (
                c.version == wire::OUTBOX_PAGES_VERSION,
                "outbox_pages",
                "outbox-pages",
                c.version,
            )
        }),
        client.atomic_import.map(|c| {
            (
                atomic_import_ok,
                "atomic_import",
                "atomic-import",
                c.version,
            )
        }),
        client.finalization_ownership.map(|c| {
            (
                c.version == wire::FINALIZATION_OWNERSHIP_VERSION,
                "finalization_ownership",
                "finalization-ownership",
                c.version,
            )
        }),
        client.storage_error_escaping.map(|c| {
            (
                c.version == wire::STORAGE_ERROR_ESCAPING_VERSION,
                "storage_error_escaping",
                "storage-error escaping",
                c.version,
            )
        }),
    ];
    checks
        .into_iter()
        .flatten()
        .find(|(supported, ..)| !supported)
        .map(|(_, param, name, version)| mismatch(param, name, version))
}

pub(super) fn handshake_with_capabilities(
    reader: &mut BufReader<TcpStream>,
    backend_has_lifecycle: bool,
    backend_has_atomic_import: bool,
    incarnation: u64,
) -> Option<NegotiatedCapabilities> {
    let deadline = Instant::now() + HANDSHAKE_TIMEOUT;
    let client = read_client_hello(reader, incarnation, deadline)?;
    if client.atune_wire != WIRE_VERSION {
        send_rejected_hello(reader, incarnation, None, deadline);
        return None;
    }
    let atomic_import = client
        .atomic_import
        .and_then(AtomicImportCapability::negotiate);
    if let Some(error) = unsupported_capability(&client, atomic_import.is_some()) {
        send_rejected_hello(reader, incarnation, Some(error), deadline);
        return None;
    }

    send_accepted_hello(
        reader,
        &client,
        atomic_import,
        backend_has_lifecycle,
        backend_has_atomic_import,
        incarnation,
        deadline,
    )
}

fn send_accepted_hello(
    reader: &mut BufReader<TcpStream>,
    client: &ClientHello,
    atomic_import: Option<AtomicImportCapability>,
    backend_has_lifecycle: bool,
    backend_has_atomic_import: bool,
    incarnation: u64,
    deadline: Instant,
) -> Option<NegotiatedCapabilities> {
    let lifecycle = backend_has_lifecycle.then_some(LifecycleCapability::CURRENT);
    let negotiated = lifecycle.is_some() && client.lifecycle.is_some();
    let hello = ServerHello {
        atune_wire: WIRE_VERSION,
        accepted: true,
        lifecycle,
        outbox_pages: (backend_has_lifecycle && client.outbox_pages.is_some())
            .then_some(OutboxPagesCapability::CURRENT),
        atomic_import: atomic_import.filter(|_| backend_has_atomic_import),
        finalization_ownership: (backend_has_lifecycle && client.finalization_ownership.is_some())
            .then_some(FinalizationOwnershipCapability::CURRENT),
        storage_error_escaping: client
            .storage_error_escaping
            .map(|_| StorageErrorEscapingCapability::CURRENT),
        error: None,
        server_incarnation: incarnation,
        role: client.role,
        page_tokens: true,
    };
    wire::set_io_deadline(reader.get_ref(), deadline);
    if wire::write_frame_with_deadline(reader.get_ref(), &hello, deadline).is_err() {
        return None;
    }
    wire::set_io_timeouts(reader.get_ref());
    Some(NegotiatedCapabilities {
        lifecycle_v1: negotiated,
        outbox_pages: backend_has_lifecycle && client.outbox_pages.is_some(),
        atomic_import_version: hello
            .atomic_import
            .map_or(0, |capability| capability.version),
        finalization_ownership_v1: backend_has_lifecycle && client.finalization_ownership.is_some(),
        storage_error_escaping_v1: client.storage_error_escaping.is_some(),
        role: client.role,
    })
}

fn read_client_hello(
    reader: &mut BufReader<TcpStream>,
    incarnation: u64,
    deadline: Instant,
) -> Option<ClientHello> {
    wire::set_io_deadline(reader.get_ref(), deadline);
    let Ok(Some(bytes)) =
        wire::read_frame_with_deadline(reader, MAX_HANDSHAKE_FRAME_BYTES, deadline)
    else {
        return None;
    };
    wire::set_io_deadline(reader.get_ref(), deadline);
    if let Ok(client) = serde_json::from_slice::<ClientHello>(&bytes) {
        Some(client)
    } else {
        send_rejected_hello(reader, incarnation, None, deadline);
        None
    }
}

fn send_rejected_hello(
    reader: &mut BufReader<TcpStream>,
    incarnation: u64,
    error: Option<WireError>,
    deadline: Instant,
) {
    let hello = rejected_hello(incarnation, error);
    wire::set_io_deadline(reader.get_ref(), deadline);
    let _ = wire::write_frame_with_deadline(reader.get_ref(), &hello, deadline);
}

#[cfg(test)]
#[test]
fn oversized_pre_auth_frame_is_rejected_before_the_handshake_deadline() {
    use std::io::Write as _;

    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("listener binds");
    let address = listener.local_addr().expect("listener has an address");
    let (done, received) = mpsc::channel();
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("peer connects");
        let mut reader = BufReader::new(stream);
        let started = Instant::now();
        let accepted = handshake_with_capabilities(&mut reader, true, false, 7).is_some();
        done.send((accepted, started.elapsed()))
            .expect("test receiver remains live");
    });

    let mut peer = TcpStream::connect(address).expect("connect to handshake server");
    peer.write_all(&vec![b'x'; MAX_HANDSHAKE_FRAME_BYTES + 1])
        .expect("send more than the pre-auth cap without a newline");
    let (accepted, elapsed) = received
        .recv_timeout(HANDSHAKE_TIMEOUT + Duration::from_secs(2))
        .expect("oversized pre-auth frame is rejected");
    assert!(!accepted, "an oversized hello cannot negotiate");
    assert!(
        elapsed < Duration::from_secs(1),
        "oversized hello was not rejected promptly: {elapsed:?}"
    );
    drop(peer);
    server.join().expect("handshake thread joins");
}

pub(super) fn rejected_hello(incarnation: u64, error: Option<WireError>) -> ServerHello {
    ServerHello {
        atune_wire: WIRE_VERSION,
        accepted: false,
        lifecycle: None,
        outbox_pages: None,
        atomic_import: None,
        finalization_ownership: None,
        storage_error_escaping: None,
        error,
        server_incarnation: incarnation,
        role: ClientRole::Writer,
        page_tokens: false,
    }
}

/// Dispatches one request to the backend and wraps the outcome for the wire.
#[cfg(test)]
pub(super) fn dispatch(backend: &dyn Storage, lifecycle_v1: bool, request: Request) -> WireResult {
    let capabilities = NegotiatedCapabilities {
        lifecycle_v1,
        outbox_pages: true,
        atomic_import_version: 1,
        finalization_ownership_v1: true,
        storage_error_escaping_v1: false,
        role: ClientRole::Writer,
    };
    match request_handlers::execute_with_capabilities(backend, capabilities, None, None, 0, request)
    {
        Ok(payload) => WireResult::Ok(payload),
        Err(err) => WireResult::Err(WireError::from_error(&err)),
    }
}

/// Dispatches one request with V1 replay protection. Metadata coordination is
/// short and backend work runs outside its lock, so unrelated operations can
/// progress while one operation is in flight.
#[cfg(test)]
pub(super) fn dispatch_with_replay(
    backend: &dyn Storage,
    lifecycle_v1: bool,
    request: Request,
    role: ClientRole,
    replay: &ReplayCoordinator,
    page_sessions: &PageSessionCache,
) -> WireResult {
    let capabilities = NegotiatedCapabilities {
        lifecycle_v1,
        outbox_pages: true,
        atomic_import_version: 1,
        finalization_ownership_v1: true,
        storage_error_escaping_v1: false,
        role,
    };
    dispatch_with_replay_capabilities(
        backend,
        capabilities,
        request,
        replay,
        page_sessions,
        None,
        0,
    )
}

/// Dispatches one request after the negotiated optional capabilities have been
/// applied. The compatibility wrapper above keeps focused server tests and
/// older in-module callers on their original helper signature.
pub(super) fn dispatch_with_replay_capabilities(
    backend: &dyn Storage,
    capabilities: NegotiatedCapabilities,
    request: Request,
    replay: &ReplayCoordinator,
    page_sessions: &PageSessionCache,
    import_sessions: Option<&ImportSessionCache>,
    import_owner: u64,
) -> WireResult {
    if !capabilities.role.allows_mutation() && request.is_mutation() {
        return WireResult::Err(WireError::ObserverReadOnly);
    }
    let context = DispatchContext {
        backend,
        capabilities,
        page_sessions,
        import_sessions,
        import_owner,
    };
    match request.lifecycle_operation() {
        Some(operation) => dispatch_lifecycle(context, replay, request, operation),
        None => execute_request(context, request),
    }
}

#[derive(Clone, Copy)]
struct DispatchContext<'a> {
    backend: &'a dyn Storage,
    capabilities: NegotiatedCapabilities,
    page_sessions: &'a PageSessionCache,
    import_sessions: Option<&'a ImportSessionCache>,
    import_owner: u64,
}

fn execute_request(context: DispatchContext<'_>, request: Request) -> WireResult {
    match request_handlers::execute_with_capabilities(
        context.backend,
        context.capabilities,
        Some(context.page_sessions),
        context.import_sessions,
        context.import_owner,
        request,
    ) {
        Ok(payload) => WireResult::Ok(payload),
        Err(err) => WireResult::Err(WireError::from_error(&err)),
    }
}

fn dispatch_lifecycle(
    context: DispatchContext<'_>,
    replay: &ReplayCoordinator,
    request: Request,
    lifecycle: (LifecycleOperationId, bool, LifecycleAttempt),
) -> WireResult {
    let (operation_id, is_mutation, attempt) = lifecycle;
    if let Some(error) = unsupported_lifecycle_version(operation_id) {
        return error;
    }
    if !is_mutation {
        return execute_request(context, request);
    }

    // The identity of a replayed operation is the *request*, not the frame that
    // carried it: a replay travels on a fresh connection, whose sequence numbers
    // restart, so the envelope differs byte for byte even when the operation is
    // identical. Re-encoding the decoded request drops the envelope and
    // canonicalizes formatting, which is what "the same request" has always
    // meant here. Serialization cannot fail for a value serde just built from
    // the wire; if it somehow did, treating it as unmatched is the safe verdict
    // — it refuses the replay rather than replaying the wrong outcome.
    let canonical_request = match lifecycle_digest(&request) {
        Ok(request) => request,
        Err(error) => return WireResult::Err(error),
    };
    match replay.decide(operation_id, canonical_request, attempt) {
        Err(error) => WireResult::Err(error),
        Ok(decision) => apply_replay_decision(context, request, decision),
    }
}

fn unsupported_lifecycle_version(operation_id: LifecycleOperationId) -> Option<WireResult> {
    (!operation_id.is_v1()).then(|| {
        WireResult::Err(WireError::Incompatible {
            param: "remote.lifecycle.operation".to_owned(),
            reason: format!(
                "operation-id version {} is not supported",
                operation_id.version
            ),
        })
    })
}

fn apply_replay_decision(
    context: DispatchContext<'_>,
    request: Request,
    decision: ReplayDecision,
) -> WireResult {
    match decision {
        ReplayDecision::Return(response) => *response,
        ReplayDecision::Wait {
            inflight,
            shutdown,
            permit,
        } => {
            let response = match inflight.wait_until(permit.deadline, &shutdown) {
                Ok(response) => response,
                Err(error) => WireResult::Err(error),
            };
            drop(permit);
            response
        }
        ReplayDecision::Execute(owner) => {
            let response = execute_request(context, request);
            ReplayCoordinator::finish(owner, response.clone());
            response
        }
    }
}

/// Canonical semantic request bytes used as the operation digest. The replay
/// attempt marker, transport sequence and envelope correlation are metadata;
/// the lifecycle request body is the identity whose reuse must be rejected.
pub(super) fn lifecycle_digest(request: &Request) -> Result<Vec<u8>, WireError> {
    match request {
        Request::Lifecycle {
            envelope: LifecycleRequestEnvelope::LifecycleV1(envelope),
        } => serde_json::to_vec(&envelope.request).map_err(|error| {
            WireError::ReplayUnavailable(format!(
                "lifecycle request could not be canonicalized safely: {error}"
            ))
        }),
        _ => Ok(Vec::new()),
    }
}

#[cfg(test)]
#[test]
fn malformed_large_request_uses_the_regular_capped_response() {
    use crate::remote::wire::{MAX_FRAME_BYTES, ResponseEnvelope};
    use atune_core::storage::MemStorage;
    use std::io::Write as _;
    use std::iter::repeat_n;

    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("listener binds");
    let address = listener.local_addr().expect("listener has an address");
    let (mut peer, accepted) = thread::scope(|scope| {
        let accept = scope.spawn(|| {
            let (stream, _) = listener.accept().expect("peer connects");
            stream
        });
        let peer = TcpStream::connect(address).expect("connect to request handler");
        (peer, accept.join().expect("server accepts peer"))
    });
    let mut reader = BufReader::new(accepted);
    let replay = ReplayCoordinator::new_with_limits(1, 1024);
    let page_sessions = PageSessionCache::new_with_limits(1, 1, 1, Duration::from_secs(1));
    let backend = MemStorage::new();
    let context = DispatchContext {
        backend: &backend,
        capabilities: NegotiatedCapabilities {
            lifecycle_v1: false,
            outbox_pages: false,
            atomic_import_version: 0,
            finalization_ownership_v1: false,
            storage_error_escaping_v1: false,
            role: ClientRole::Writer,
        },
        page_sessions: &page_sessions,
        import_sessions: None,
        import_owner: 0,
    };

    // serde's unknown-variant diagnostic includes the variant name. A valid
    // request frame can therefore fail decoding into an error response that
    // itself crosses the frame cap, exercising the non-commit substitution.
    let name_len = MAX_FRAME_BYTES - 256;
    let mut bytes = Vec::with_capacity(name_len + 48);
    write!(bytes, "{{\"seq\":1,\"request_id\":2,\"request\":{{\"").expect("write request prefix");
    bytes.extend(repeat_n(b'x', name_len));
    bytes.extend_from_slice(b"\":null}}");
    assert!(
        bytes.len() <= MAX_FRAME_BYTES,
        "request stays within frame cap"
    );

    assert!(dispatch_request_frame(
        &mut reader,
        &bytes,
        context,
        &replay
    ));
    let response_bytes = wire::read_frame(&mut BufReader::new(&mut peer), MAX_FRAME_BYTES)
        .expect("response frame reads")
        .expect("response frame exists");
    let response: ResponseEnvelope =
        serde_json::from_slice(&response_bytes).expect("response decodes");
    assert_eq!(response.seq, 1);
    assert_eq!(response.request_id, 2);
    assert!(matches!(
        response.result,
        WireResult::Err(WireError::Storage(message))
            if message.contains("retry with a smaller page limit")
                && !message.starts_with(wire::ATOMIC_IMPORT_UNKNOWN_PREFIX)
    ));
}

#[cfg(test)]
#[test]
fn failed_response_write_stops_request_dispatch() {
    use atune_core::storage::MemStorage;
    use std::net::Shutdown;

    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("listener binds");
    let address = listener.local_addr().expect("listener has an address");
    let (peer, accepted) = thread::scope(|scope| {
        let accept = scope.spawn(|| {
            let (stream, _) = listener.accept().expect("peer connects");
            stream
        });
        let peer = TcpStream::connect(address).expect("connect to request handler");
        (peer, accept.join().expect("server accepts peer"))
    });
    let mut reader = BufReader::new(accepted);
    reader
        .get_ref()
        .shutdown(Shutdown::Write)
        .expect("server write half closes");
    let replay = ReplayCoordinator::new_with_limits(1, 1024);
    let page_sessions = PageSessionCache::new_with_limits(1, 1, 1, Duration::from_secs(1));
    let backend = MemStorage::new();
    let context = DispatchContext {
        backend: &backend,
        capabilities: NegotiatedCapabilities {
            lifecycle_v1: false,
            outbox_pages: false,
            atomic_import_version: 0,
            finalization_ownership_v1: false,
            storage_error_escaping_v1: false,
            role: ClientRole::Writer,
        },
        page_sessions: &page_sessions,
        import_sessions: None,
        import_owner: 0,
    };

    assert!(!dispatch_request_frame(
        &mut reader,
        b"{}",
        context,
        &replay
    ));
    drop(peer);
}
