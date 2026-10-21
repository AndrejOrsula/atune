//! The client side: [`RemoteStorage`], a [`Storage`] that forwards every call
//! to an `atune serve` process over TCP.
//!
//! Data requests use one connection behind a [`Mutex`], so requests on the
//! shared handle are serialized onto that socket. Lifecycle/lease requests use
//! a second lazy connection, keeping control traffic independent of a blocked
//! data page. The real race resolution (contiguous numbering, the lost-race
//! boolean) happens server-side in the wrapped backend, not here. Two
//! *workers* that must race each other open two `RemoteStorage`s.

use crate::remote::server::EmbeddedServer;
use crate::remote::server::MAX_PAGE_RESTARTS;
use crate::remote::wire::{
    ATOMIC_IMPORT_UNKNOWN_PREFIX, AtomicImportCapability, AtomicImportRequestEnvelope,
    AtomicImportToken, AtomicImportV1Request, AtomicImportV1Response, CONNECT_TIMEOUT, ClientHello,
    ClientRole, FinalizationOwnershipCapability, HANDSHAKE_TIMEOUT, LifecycleAttempt,
    LifecycleCapability, LifecycleOperationId, LifecycleOutboxPageRequestRepr,
    LifecycleRequestEnvelope, LifecycleResponseEnvelope, LifecycleV1Request,
    LifecycleV1RequestEnvelope, LifecycleV1Response, MAX_FRAME_BYTES, OutboxPagesCapability,
    PageLimit, PageToken, Payload, REQUEST_ID_FIRST, REQUEST_ID_UNKNOWN, Request,
    RequestEnvelopeRef, ResponseEnvelope, SEQ_UNKNOWN, ServerHello, SnapshotRequestRepr,
    TrialChunkRepr, WIRE_VERSION, WireF64, WireResult, batch_to_repr, encode_frame, encoded_len,
    read_frame, read_frame_with_deadline, set_io_deadline, set_io_timeouts, write_bytes,
    write_frame_with_deadline,
};
use atune_core::attrs::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{
    AbandonRequest, AtomicImportStorage, ClaimRequest, Cursor, FailStaleRequest,
    FencedMutationRequest, FinalizationAcquireRequest, FinalizationIntent, FinalizationObservation,
    FinalizationToken, FinalizedStateRequest, ImportBatch, ImportBatchResult, LeaseObservation,
    OutboxAdvanceRequest, OutboxEffectCompletion, OutboxEffectKey, OutboxKey, OutboxPage,
    OutboxPageRequest, OutboxPhase, OutboxRecord, RenewRequest, ReplacementOutcome,
    ReservationOutcome, ReserveAndCreateRequest, Scope, SnapshotConsistency, SnapshotRequest,
    StateBlob, Storage, StorageSnapshot, StudyCatalog, StudyCreateOutcome, StudyLoadOutcome,
    StudySummary, SyncPage, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
};
use atune_core::study::StudyConfig;
use atune_core::telemetry::{Metric, OperationId, Outcome, record};
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::collections::{BTreeMap, BTreeSet};
use std::io::BufReader;
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// A handle may have several callers walking different cursors, but retaining
/// unbounded server tokens would simply move the resource leak to the client.
const MAX_CLIENT_PAGE_SESSIONS: usize = 256;

/// A duration as whole microseconds, saturating.
///
/// Milliseconds are too coarse for a loopback round trip — the case an
/// operator most needs to see is the one that is fast until it is not — and
/// `u128` is not a metric value.
fn micros(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX)
}

static NEXT_CLIENT_NAMESPACE: AtomicU64 = AtomicU64::new(1);

fn new_client_namespace() -> u64 {
    let ordinal = NEXT_CLIENT_NAMESPACE.fetch_add(1, Ordering::Relaxed);
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            duration.as_secs().rotate_left(29) ^ u64::from(duration.subsec_nanos())
        });
    let process = u64::from(std::process::id());
    (timestamp ^ process.rotate_left(32) ^ ordinal.rotate_left(17)).max(1)
}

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

/// Whether an error says that the immutable page session is gone. A caller
/// may restart the complete read once; it must never silently continue with a
/// fresh backend read at the middle of an old walk.
fn is_page_restart(error: &Error) -> bool {
    matches!(error, Error::Storage(message) if message.contains("page session restart required"))
}

/// Emits one bounded, identifier-free page restart event. The operation id is
/// a value for joining logs, never a label, and the reason stays in the typed
/// error returned to the caller rather than becoming unbounded telemetry.
fn record_page_restart() {
    let operation = OperationId::next();
    record(Metric::RemotePageRestart, Outcome::Ok, 1, operation);
    tracing::debug!(
        target: "atune::remote",
        event = "page_session_restart",
        reason = "server_session_unavailable",
        operation = operation.get(),
        "remote page session restarted"
    );
}

/// A network [`Storage`] that talks to an `atune serve` process.
///
/// Open one with [`connect`](RemoteStorage::connect) (or via
/// [`open_storage`](crate::open_storage) with an `atune://host:port` spec). Every
/// ordinary [`Storage`] call becomes one request/response round trip, except
/// `sync` and `read_snapshot`, which page through large studies. Lifecycle
/// V1 calls carry a private operation id and may reconnect once to replay a
/// committed mutation whose response was lost; typed errors (`NotFound`,
/// `Conflict`, `Incompatible { param }`) and non-finite floats are preserved
/// across the wire.
///
/// **Threat model** ([add workers](https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/)):
/// the protocol has no authentication, TLS, or encryption. Loopback is the safe
/// default. A non-loopback deployment needs a private VPN plus firewall,
/// cloud/network ACLs, or an mTLS proxy; network reachability is not identity.
#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the public handle keeps independent negotiated capability bits for compatibility"
)]
pub struct RemoteStorage {
    // Declared before `_server` so that, on drop, the client disconnects first
    // (letting the server's handler thread see EOF) *then* the embedded server
    // shuts down and joins — no thread is left blocked.
    conn: Mutex<Connection>,
    /// Lifecycle/lease traffic gets its own lazily opened connection so a
    /// blocked data page cannot hold its mutex.
    control: Mutex<Option<Connection>>,
    /// Tokens for the public `sync_limited` cursor walk. The wire token is
    /// deliberately hidden from the trait surface, but retaining it by the
    /// returned cursor lets callers keep using the existing two-argument API
    /// without ever mixing pages from different materialized revisions.
    page_sessions: Mutex<BTreeMap<PageWalkKey, PageToken>>,
    /// Public `sync_limited` has no token argument, so a cursor is the only
    /// continuation handle available to the caller. Rejecting a second walk
    /// for the same cursor while the first is in flight prevents two callers
    /// from consuming one server session and then attributing its pages to
    /// different walks.
    active_page_walks: Mutex<BTreeSet<PageWalkKey>>,
    addr: SocketAddr,
    role: ClientRole,
    lifecycle_v1: bool,
    outbox_pages: bool,
    atomic_import_v1: bool,
    finalization_ownership_v1: bool,
    client_namespace: u64,
    next_operation: AtomicU64,
    _server: Option<EmbeddedServer>,
}

/// One buffered TCP connection. Reads and writes share the underlying stream;
/// the enclosing [`Mutex`] serializes access.
#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the connection stores independent optional protocol capabilities"
)]
struct Connection {
    reader: BufReader<TcpStream>,
    addr: SocketAddr,
    lifecycle_v1: bool,
    outbox_pages: bool,
    atomic_import_v1: bool,
    finalization_ownership_v1: bool,
    server_incarnation: u64,
    /// Set the moment any framing or IO read/write error is seen (a torn frame,
    /// an EOF mid-frame, a socket timeout). A broken byte stream can never be
    /// realigned, so once poisoned every later call fails fast *without touching
    /// the socket* — it can never do a misaligned read that returns another
    /// call's response as this call's `Ok`. A clean per-call cap error does
    /// **not** poison: nothing was transmitted, so the stream is still aligned.
    ///
    /// Also set when a response arrives bearing the wrong sequence number. That
    /// stream is not broken in any way a read can report — every frame on it is
    /// well-formed — it is merely *offset*, which is the same unusable.
    poisoned: bool,
    /// The number the next request will carry, starting at 1 so it can never be
    /// [`SEQ_UNKNOWN`]. The server echoes it, and a response bearing any other
    /// number means this connection's stream is offset — see [`RequestEnvelope`].
    next_seq: u64,
    /// The second v5 identity echoed by the server. It starts in a range
    /// disjoint from `seq`, so captures cannot mistake one field for the other.
    next_request_id: u64,
}

impl Connection {
    /// Sends one request and reads its response off the same socket.
    fn call(&mut self, request: &Request) -> Result<Payload> {
        let method = request.method();
        if self.poisoned {
            tracing::warn!(
                target: "atune::remote",
                method,
                event = "request_rejected",
                reason = "connection_poisoned",
                "remote request rejected"
            );
            return Err(Error::Storage("remote connection is broken".to_owned()));
        }
        // The number is claimed before the frame is built and is never reused,
        // so a call that fails at any point below still consumes it: a request
        // the peer may or may not have seen can never be confused with the next
        // one, whatever the socket did. Zero is the exhausted sentinel as well
        // as the wire's unknown-sequence value; it is never sent by a client.
        if self.next_seq == SEQ_UNKNOWN {
            return Err(Error::Storage(
                "remote: request sequence space exhausted".to_owned(),
            ));
        }
        if self.next_request_id == REQUEST_ID_UNKNOWN {
            return Err(Error::Storage(
                "remote: request id space exhausted".to_owned(),
            ));
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.checked_add(1).unwrap_or(SEQ_UNKNOWN);
        let request_id = self.next_request_id;
        self.next_request_id = self
            .next_request_id
            .checked_add(1)
            .unwrap_or(REQUEST_ID_UNKNOWN);
        let envelope = RequestEnvelopeRef {
            seq,
            request_id,
            request,
        };
        // Pre-check the request size. An over-cap request would be rejected
        // mid-stream by the server's capped reader — desyncing the connection —
        // so a single oversized op (a huge `put_state` blob, a giant `report`
        // batch) is a clean per-call error sent nowhere; the connection is
        // untouched and stays usable (FIX D).
        let frame = match encode_frame(&envelope, MAX_FRAME_BYTES) {
            Ok(Some(frame)) => frame,
            Ok(None) => {
                return Err(Error::Storage(format!(
                    "request exceeds the {MAX_FRAME_BYTES}-byte frame limit"
                )));
            }
            // A serialization failure means no byte ever left: not a wire fault,
            // so it does not poison the connection.
            Err(err) => {
                return Err(Error::Storage(format!(
                    "remote: cannot encode request: {err}"
                )));
            }
        };
        let request_bytes = frame.len();
        let started = Instant::now();
        let result = self.exchange(seq, request_id, &frame);
        tracing::debug!(
            target: "atune::remote",
            method,
            request_bytes,
            duration_ms = started.elapsed().as_millis(),
            succeeded = result.is_ok(),
            connection_poisoned = self.poisoned,
            event = "request_finished",
            "remote request finished"
        );
        result
    }

    /// Writes a pre-encoded, within-cap request frame and reads the response
    /// that carries both `seq` and the v5 `request_id`.
    ///
    /// Any framing or IO failure here poisons the connection: a torn or timed-out
    /// stream must never be reused, or a later call could read a stale, offset
    /// frame. A well-formed frame carrying a malformed *body* leaves the stream
    /// aligned, so that stays a clean per-call error.
    ///
    /// A well-formed frame carrying the *wrong number* is the third case, and it
    /// is the one the framing rules alone cannot catch: the stream is neither
    /// torn nor malformed, only offset by a surplus frame somebody put on it.
    /// That poisons too — an offset stream is exactly as unusable as a broken
    /// one, and every later read on it would be another call's answer.
    fn exchange(&mut self, seq: u64, request_id: u64, frame: &[u8]) -> Result<Payload> {
        if let Err(err) = write_bytes(self.reader.get_ref(), frame) {
            self.poisoned = true;
            return Err(Error::Storage(format!("remote: send failed: {err}")));
        }
        let bytes = match read_frame(&mut self.reader, MAX_FRAME_BYTES) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => {
                self.poisoned = true;
                return Err(Error::Storage(
                    "remote: server closed the connection".to_owned(),
                ));
            }
            Err(err) => {
                self.poisoned = true;
                return Err(Error::Storage(format!("remote: receive failed: {err}")));
            }
        };
        let envelope: ResponseEnvelope = match serde_json::from_slice(&bytes) {
            Ok(envelope) => envelope,
            Err(err) => {
                // Without a complete envelope neither transport identity can
                // be checked. The frame boundary alone is not enough: keeping
                // this stream would let a later response be attributed to
                // this call or vice versa.
                self.poisoned = true;
                return Err(Error::Storage(format!("remote: malformed response: {err}")));
            }
        };
        if envelope.seq != seq {
            self.poisoned = true;
            tracing::warn!(
                target: "atune::remote",
                expected_seq = seq,
                received_seq = envelope.seq,
                expected_request_id = request_id,
                received_request_id = envelope.request_id,
                event = "response_out_of_sequence",
                "remote response answered a different request"
            );
            // A peer that could not read the request frame *at all* has no
            // number to echo and says so with `SEQ_UNKNOWN`, on a frame that
            // still carries the real reason ("bad request frame: ..."). That
            // reason is the useful one, so it is surfaced instead of a number
            // complaint; the verdict is unchanged either way, because such a
            // peer closes the stream immediately after writing it.
            return Err(match envelope.result {
                WireResult::Err(wire)
                    if envelope.seq == SEQ_UNKNOWN && envelope.request_id == REQUEST_ID_UNKNOWN =>
                {
                    wire.into_error()
                }
                _ => Error::Storage(format!(
                    "remote: response is out of sequence (expected {seq}, got {}); request id expected {request_id}, got {}",
                    envelope.seq, envelope.request_id
                )),
            });
        }
        if envelope.request_id != request_id {
            self.poisoned = true;
            tracing::warn!(
                target: "atune::remote",
                expected = request_id,
                received = envelope.request_id,
                event = "response_request_id_mismatch",
                "remote response carried a different request identity"
            );
            return Err(Error::Storage(format!(
                "remote: response identity mismatch (expected request id {request_id}, got {})",
                envelope.request_id
            )));
        }
        match envelope.result {
            WireResult::Ok(payload) => Ok(payload),
            WireResult::Err(wire) => Err(wire.into_error()),
        }
    }
}

/// Full identity of one public paged sync walk.
///
/// `sync_limited` exposes only `(study, cursor, max_trials)` to callers, so
/// those request fields are the complete identity available at the client
/// seam. Keeping the limit in the key prevents a caller changing its page
/// shape at a shared cursor from consuming another walk's token. The server
/// token remains the authority for the materialized revision; this key only
/// prevents the client-side convenience map from aliasing walks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct PageWalkKey {
    study: StudyId,
    cursor: Cursor,
    limit: PageLimit,
}

impl PageWalkKey {
    fn new(study: StudyId, cursor: Cursor, limit: PageLimit) -> Self {
        Self {
            study,
            cursor,
            limit,
        }
    }
}

/// Exclusive ownership of one public cursor walk for the duration of its
/// request. The token itself stays in `page_sessions` between calls; this
/// guard only prevents concurrent calls from consuming that token out of
/// order.
struct ActivePageWalk<'a> {
    active: &'a Mutex<BTreeSet<PageWalkKey>>,
    key: PageWalkKey,
}

impl Drop for ActivePageWalk<'_> {
    fn drop(&mut self) {
        self.active
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.key);
    }
}

impl RemoteStorage {
    /// Connects to an `atune serve` process and performs the version handshake.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the connection cannot be opened, the handshake
    /// fails, or the server speaks a different wire version.
    pub fn connect(addr: impl ToSocketAddrs) -> Result<Self> {
        Self::connect_with_role(addr, ClientRole::Writer)
    }

    /// Connects as an observer. The server enforces the role for every
    /// mutating request; this is not merely a client-side convenience.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Storage`] when the connection or handshake fails, or
    /// [`Error::Unsupported`] when observer negotiation is unavailable.
    pub fn connect_observer(addr: impl ToSocketAddrs) -> Result<Self> {
        Self::connect_with_role(addr, ClientRole::Observer)
    }

    /// Alias for [`connect_observer`](Self::connect_observer) used by
    /// read-only facade callers.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::connect_observer`].
    pub fn connect_read_only(addr: impl ToSocketAddrs) -> Result<Self> {
        Self::connect_observer(addr)
    }

    fn connect_with_role(addr: impl ToSocketAddrs, role: ClientRole) -> Result<Self> {
        let connection = Self::dial(addr, role)?;
        let lifecycle_v1 = connection.lifecycle_v1;
        let outbox_pages = connection.outbox_pages;
        let atomic_import_v1 = connection.atomic_import_v1;
        let finalization_ownership_v1 = connection.finalization_ownership_v1;
        let resolved = connection.addr;
        Ok(Self {
            conn: Mutex::new(connection),
            control: Mutex::new(None),
            page_sessions: Mutex::new(BTreeMap::new()),
            active_page_walks: Mutex::new(BTreeSet::new()),
            addr: resolved,
            role,
            lifecycle_v1,
            outbox_pages,
            atomic_import_v1,
            finalization_ownership_v1,
            client_namespace: new_client_namespace(),
            next_operation: AtomicU64::new(1),
            _server: None,
        })
    }

    /// Spins up an in-process server over `backend` on an ephemeral loopback
    /// port, connects a client to it, and returns a [`RemoteStorage`] that
    /// **owns** the server — shutting it down and joining its threads on drop.
    ///
    /// This is what lets the shared [`Storage`] conformance suite run over the
    /// wire from a plain `Fn() -> Box<dyn Storage>` factory, with the suite
    /// itself untouched.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the loopback server cannot be bound or the client
    /// cannot connect to it.
    pub fn serve_embedded(backend: Arc<dyn Storage>) -> Result<Self> {
        let server = EmbeddedServer::spawn(backend)
            .map_err(|err| Error::Storage(format!("remote: embedded server failed: {err}")))?;
        let conn = Self::dial(server.addr(), ClientRole::Writer)?;
        let lifecycle_v1 = conn.lifecycle_v1;
        let outbox_pages = conn.outbox_pages;
        let atomic_import_v1 = conn.atomic_import_v1;
        let finalization_ownership_v1 = conn.finalization_ownership_v1;
        let addr = conn.addr;
        Ok(Self {
            conn: Mutex::new(conn),
            control: Mutex::new(None),
            page_sessions: Mutex::new(BTreeMap::new()),
            active_page_walks: Mutex::new(BTreeSet::new()),
            addr,
            role: ClientRole::Writer,
            lifecycle_v1,
            outbox_pages,
            atomic_import_v1,
            finalization_ownership_v1,
            client_namespace: new_client_namespace(),
            next_operation: AtomicU64::new(1),
            _server: Some(server),
        })
    }

    /// Opens a connection and completes the version handshake.
    fn dial(addr: impl ToSocketAddrs, role: ClientRole) -> Result<Connection> {
        // Start the budget before address resolution. The standard library's
        // `ToSocketAddrs` resolver has no cancellation or timeout hook, so a
        // hostname lookup can still block outside this budget; once it yields,
        // every resolved TCP attempt and the handshake share the remaining
        // connection budget. Callers needing a strict resolver deadline can
        // pass an already-resolved `SocketAddr`.
        let deadline = Instant::now() + CONNECT_TIMEOUT;
        let addresses = addr
            .to_socket_addrs()
            .map_err(|err| Error::Storage(format!("remote: resolve failed: {err}")))?;
        let mut last_error = None;
        for peer in addresses {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            match TcpStream::connect_timeout(&peer, remaining) {
                Ok(stream) => return Self::handshake(stream, peer, role),
                Err(err) => last_error = Some((peer, err)),
            }
        }
        match last_error {
            Some((peer, err)) => Err(Error::Storage(format!(
                "remote: connect to {peer} failed: {err}"
            ))),
            None => Err(Error::Storage(
                "remote: address resolved to no endpoints".to_owned(),
            )),
        }
    }

    /// Opens one already-resolved connection and completes the handshake.
    fn dial_socket(addr: SocketAddr, role: ClientRole) -> Result<Connection> {
        let stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)
            .map_err(|err| Error::Storage(format!("remote: connect to {addr} failed: {err}")))?;
        Self::handshake(stream, addr, role)
    }

    /// Completes the handshake on an already-connected stream.
    #[expect(
        clippy::too_many_lines,
        reason = "handshake validation keeps all optional capability checks in one fail-closed path"
    )]
    fn handshake(stream: TcpStream, addr: SocketAddr, role: ClientRole) -> Result<Connection> {
        let _ = stream.set_nodelay(true);
        // A silent partition must fail a call, not wedge the shared handle
        // forever (FIX C). The handshake gets an absolute deadline; ordinary
        // frames switch back to the longer idle timeout after negotiation.
        let mut reader = BufReader::new(stream);
        let deadline = Instant::now() + HANDSHAKE_TIMEOUT;
        set_io_deadline(reader.get_ref(), deadline);

        write_frame_with_deadline(
            reader.get_ref(),
            &ClientHello {
                atune_wire: WIRE_VERSION,
                lifecycle: Some(LifecycleCapability::CURRENT),
                outbox_pages: Some(OutboxPagesCapability::CURRENT),
                atomic_import: Some(AtomicImportCapability::CURRENT),
                finalization_ownership: Some(FinalizationOwnershipCapability::CURRENT),
                role,
            },
            deadline,
        )
        .map_err(|err| Error::Storage(format!("remote: handshake send failed: {err}")))?;

        set_io_deadline(reader.get_ref(), deadline);
        let bytes = read_frame_with_deadline(&mut reader, MAX_FRAME_BYTES, deadline)
            .map_err(|err| Error::Storage(format!("remote: handshake receive failed: {err}")))?
            .ok_or_else(|| {
                Error::Storage("remote: server closed during the handshake".to_owned())
            })?;
        let hello: ServerHello = serde_json::from_slice(&bytes)
            .map_err(|err| Error::Storage(format!("remote: bad handshake response: {err}")))?;
        set_io_deadline(reader.get_ref(), deadline);
        if let Some(error) = hello.error {
            return Err(error.into_error());
        }
        if !hello.accepted || hello.atune_wire != WIRE_VERSION {
            return Err(Error::Storage(format!(
                "remote: wire version mismatch (client speaks v{WIRE_VERSION}, server v{})",
                hello.atune_wire
            )));
        }

        let lifecycle_v1 = match hello.lifecycle {
            None => false,
            Some(capability) if capability.version == crate::remote::wire::LIFECYCLE_VERSION => {
                true
            }
            Some(capability) => {
                return Err(Error::Incompatible {
                    param: "remote.lifecycle".to_owned(),
                    reason: format!(
                        "server advertised unsupported lifecycle version {}",
                        capability.version
                    ),
                });
            }
        };

        let outbox_pages = match hello.outbox_pages {
            None => false,
            Some(capability) if capability.version == crate::remote::wire::OUTBOX_PAGES_VERSION => {
                true
            }
            Some(capability) => {
                return Err(Error::Incompatible {
                    param: "remote.outbox_pages".to_owned(),
                    reason: format!(
                        "server advertised unsupported outbox-pages version {}",
                        capability.version
                    ),
                });
            }
        };

        let atomic_import_v1 = match hello.atomic_import {
            None => false,
            Some(capability)
                if capability.version == crate::remote::wire::ATOMIC_IMPORT_VERSION =>
            {
                true
            }
            Some(capability) => {
                return Err(Error::Incompatible {
                    param: "remote.atomic_import".to_owned(),
                    reason: format!(
                        "server advertised unsupported atomic-import version {}",
                        capability.version
                    ),
                });
            }
        };

        let finalization_ownership_v1 = match hello.finalization_ownership {
            None => false,
            Some(capability)
                if capability.version == crate::remote::wire::FINALIZATION_OWNERSHIP_VERSION =>
            {
                true
            }
            Some(capability) => {
                return Err(Error::Incompatible {
                    param: "remote.finalization_ownership".to_owned(),
                    reason: format!(
                        "server advertised unsupported finalization-ownership version {}",
                        capability.version
                    ),
                });
            }
        };

        if hello.role != role {
            return Err(Error::Storage(
                "remote: server negotiated a different client role".to_owned(),
            ));
        }
        if !hello.page_tokens {
            return Err(Error::Unsupported(
                "remote: server does not support pinned page sessions".to_owned(),
            ));
        }

        // A successful handshake restores the normal per-frame idle deadline.
        set_io_timeouts(reader.get_ref());

        Ok(Connection {
            reader,
            addr,
            lifecycle_v1,
            outbox_pages,
            atomic_import_v1,
            finalization_ownership_v1,
            server_incarnation: hello.server_incarnation,
            poisoned: false,
            next_seq: 1,
            next_request_id: REQUEST_ID_FIRST,
        })
    }

    /// Locks the connection and runs one call. A poisoned mutex is recovered
    /// (there are no panics on library paths that could leave it inconsistent).
    ///
    /// The two measurements are separate on purpose. One handle serializes
    /// every call onto one socket, so *waiting for the mutex* and *waiting for
    /// the server* are different problems with different fixes — a second
    /// handle versus a faster backend — and a single "how long did the call
    /// take" number cannot tell an operator which one they have. Both events
    /// carry the same operation id, so they join back into one call.
    fn call(&self, request: &Request) -> Result<Payload> {
        let operation = OperationId::next();
        let queued = Instant::now();
        let mut conn = self.conn.lock().unwrap_or_else(PoisonError::into_inner);
        record(
            Metric::RemoteQueueTime,
            Outcome::Ok,
            micros(queued.elapsed()),
            operation,
        );

        let started = Instant::now();
        let result = conn.call(request);
        record(
            Metric::RemoteRequestLatency,
            if result.is_ok() {
                Outcome::Ok
            } else {
                Outcome::Failed
            },
            micros(started.elapsed()),
            operation,
        );
        result
    }

    /// Calls one lifecycle request while retaining the same operation id over
    /// a reconnect. The first call can commit on the server and then lose its
    /// response; retrying the exact envelope lets the server return its replay
    /// entry instead of executing the mutation again.
    #[expect(
        clippy::too_many_lines,
        reason = "the control path keeps dial, incarnation, replay, and telemetry handling together"
    )]
    fn lifecycle_payload(&self, request: &Request) -> Result<Payload> {
        let queued = Instant::now();
        let operation = lifecycle_metric_operation(request);
        let mut control = self.control.lock().unwrap_or_else(PoisonError::into_inner);
        if control.is_none() {
            match Self::dial_socket(self.addr, self.role) {
                Ok(connection) => *control = Some(connection),
                Err(error) => {
                    record(
                        Metric::RemoteQueueTime,
                        Outcome::Failed,
                        micros(queued.elapsed()),
                        operation,
                    );
                    record(Metric::RemoteRequestLatency, Outcome::Failed, 0, operation);
                    return Err(error);
                }
            }
        }
        let Some(conn) = control.as_mut() else {
            record(
                Metric::RemoteQueueTime,
                Outcome::Failed,
                micros(queued.elapsed()),
                operation,
            );
            record(Metric::RemoteRequestLatency, Outcome::Failed, 0, operation);
            return Err(Error::Storage(
                "remote: lifecycle control connection was not installed".to_owned(),
            ));
        };
        record(
            Metric::RemoteQueueTime,
            Outcome::Ok,
            micros(queued.elapsed()),
            operation,
        );
        let started = Instant::now();
        let first = conn.call(request);
        if first.is_ok() || !conn.poisoned {
            record(
                Metric::RemoteRequestLatency,
                if first.is_ok() {
                    Outcome::Ok
                } else {
                    Outcome::Failed
                },
                micros(started.elapsed()),
                operation,
            );
            return first;
        }

        let address = conn.addr;
        let incarnation = conn.server_incarnation;
        let mut replacement = match Self::dial_socket(address, self.role) {
            Ok(connection) => connection,
            Err(error) => {
                record(
                    Metric::RemoteRequestLatency,
                    Outcome::Failed,
                    micros(started.elapsed()),
                    operation,
                );
                return Err(Error::Storage(format!(
                    "remote: lifecycle response lost and reconnect failed: {error}"
                )));
            }
        };
        if replacement.server_incarnation != incarnation {
            *control = Some(replacement);
            record(
                Metric::RemoteRequestLatency,
                Outcome::Failed,
                micros(started.elapsed()),
                operation,
            );
            return Err(Error::Unsupported(
                "remote: lifecycle replay unavailable after server incarnation changed".to_owned(),
            ));
        }
        if !replacement.lifecycle_v1 {
            *conn = replacement;
            record(
                Metric::RemoteRequestLatency,
                Outcome::Unsupported,
                micros(started.elapsed()),
                operation,
            );
            return Err(Error::Unsupported(
                "remote trial lifecycle capability was not negotiated after reconnect".to_owned(),
            ));
        }
        let replay_request = mark_lifecycle_replay(request)?;
        let replay = replacement.call(&replay_request);
        *conn = replacement;
        record(
            Metric::RemoteRequestLatency,
            if replay.is_ok() {
                Outcome::Ok
            } else {
                Outcome::Failed
            },
            micros(started.elapsed()),
            operation,
        );
        replay
    }

    /// Sends one version-one lifecycle operation only after its capability was
    /// negotiated. A missing capability is explicit `Unsupported`; no raw CRUD
    /// emulation is attempted. Legacy outbox/finalized-state calls use
    /// `OperationId::NONE`; their additive context methods can carry a real
    /// caller operation without changing the wire body.
    fn lifecycle_call(&self, request: LifecycleV1Request) -> Result<LifecycleV1Response> {
        self.lifecycle_call_for(request, OperationId::NONE)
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
                operation_id: LifecycleOperationId::v1(self.client_namespace, sequence),
                attempt: LifecycleAttempt::Initial,
                correlation,
                request,
            }),
        };
        match self.lifecycle_payload(&request)? {
            Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(response)) => Ok(response),
            _ => Err(unexpected(method)),
        }
    }

    /// Sends one atomic-import control request without replaying it. Begin and
    /// chunk requests only touch server staging; commit consumes its session
    /// before invoking the backend, so a lost commit response is intentionally
    /// returned as ambiguity rather than retried.
    fn atomic_import_call(&self, request: AtomicImportV1Request) -> Result<AtomicImportV1Response> {
        if !self.atomic_import_v1 {
            return Err(Error::Unsupported(
                "remote atomic-import capability was not negotiated".to_owned(),
            ));
        }
        let method = request.method();
        let commit = matches!(&request, AtomicImportV1Request::Commit { .. });
        let payload = match self.call(&Request::AtomicImport {
            request: AtomicImportRequestEnvelope::AtomicImportV1(request),
        }) {
            Ok(payload) => payload,
            Err(error) if commit => {
                let poisoned = self
                    .conn
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .poisoned;
                let explicit_unknown = matches!(
                    &error,
                    Error::Storage(message)
                        if message.starts_with(ATOMIC_IMPORT_UNKNOWN_PREFIX)
                );
                if poisoned || explicit_unknown {
                    if explicit_unknown {
                        return Err(error);
                    }
                    return Err(Error::Storage(format!(
                        "{ATOMIC_IMPORT_UNKNOWN_PREFIX}{error}"
                    )));
                }
                return Err(error);
            }
            Err(error) => return Err(error),
        };
        match payload {
            Payload::AtomicImport(
                crate::remote::wire::AtomicImportResponseEnvelope::AtomicImportV1(response),
            ) if !commit || matches!(&response, AtomicImportV1Response::Result(_)) => Ok(response),
            _ if commit => Err(unknown_atomic_import_commit(method)),
            _ => Err(unexpected(method)),
        }
    }

    /// Abandons a staged session on deterministic client-side staging failure.
    /// A transport failure may have left the session on the server, but abort
    /// is best effort and expiry still releases its bounded staging budget.
    fn abort_import_session(&self, session: AtomicImportToken) {
        let _ = self.atomic_import_call(AtomicImportV1Request::Abort { session });
    }
}

#[derive(Debug)]
struct SnapshotPage {
    deltas: Vec<TrialDelta>,
    cursor: Cursor,
    states: BTreeMap<Scope, StateBlob>,
    outboxes: Vec<OutboxRecord>,
    consistency: SnapshotConsistency,
    more: bool,
    session: Option<PageToken>,
}

/// Paged reads, reassembled so the public
/// [`Storage`](atune_core::storage::Storage) surface never leaks the wire's
/// windows.
impl RemoteStorage {
    /// Asks for one `sync` page and completes every trial it truncated. The
    /// returned token is the server-pinned session for the next page, if any.
    fn sync_page(
        &self,
        study: StudyId,
        cursor: Cursor,
        limit: PageLimit,
        session: Option<PageToken>,
    ) -> Result<(SyncPage, Option<PageToken>)> {
        let Payload::Sync {
            deltas: chunks,
            cursor,
            more,
            session,
        } = self.call(&Request::Sync {
            study,
            cursor,
            limit,
            session,
        })?
        else {
            return Err(unexpected("sync"));
        };

        if more && session.is_none() {
            return Err(Error::Storage(
                "remote: sync page was incomplete without a page token".to_owned(),
            ));
        }
        if !more && session.is_some() {
            return Err(Error::Storage(
                "remote: complete sync page carried an unexpected page token".to_owned(),
            ));
        }

        let mut deltas = Vec::with_capacity(chunks.len());
        for delta in chunks {
            deltas.push(TrialDelta::new(
                delta.seq,
                self.complete_trial(delta.chunk, limit)?,
            ));
        }
        Ok((
            SyncPage {
                deltas,
                cursor,
                more,
            },
            session,
        ))
    }

    /// Asks for one canonical storage-snapshot page and completes every trial
    /// chunk it truncated. The page token remains private to this walk.
    fn snapshot_page(
        &self,
        request: SnapshotRequestRepr,
        limit: PageLimit,
        session: Option<PageToken>,
    ) -> Result<SnapshotPage> {
        let Payload::Snapshot(page) = self.call(&Request::Snapshot {
            request,
            limit,
            session,
        })?
        else {
            return Err(unexpected("read_snapshot"));
        };
        if page.more && page.session.is_none() {
            return Err(Error::Storage(
                "remote: snapshot page was incomplete without a page token".to_owned(),
            ));
        }
        if !page.more && page.session.is_some() {
            return Err(Error::Storage(
                "remote: complete snapshot page carried an unexpected page token".to_owned(),
            ));
        }
        let mut deltas = Vec::with_capacity(page.deltas.len());
        for delta in page.deltas {
            deltas.push(TrialDelta::new(
                delta.seq,
                self.complete_trial(delta.chunk, limit)?,
            ));
        }
        let outboxes = page
            .outboxes
            .into_iter()
            .map(TryInto::try_into)
            .collect::<Result<Vec<_>>>()?;
        Ok(SnapshotPage {
            deltas,
            cursor: page.cursor,
            states: page.states.into_iter().collect(),
            outboxes,
            consistency: page.consistency.into(),
            more: page.more,
            session: page.session,
        })
    }

    /// Fills in a chunk's missing intermediates, one bounded frame at a time.
    ///
    /// The head is pinned from the first frame received, and every continuation
    /// must carry the same immutable metadata and total length. A trial being
    /// written while it is read therefore cannot produce a mixed head or a
    /// mixed intermediate prefix.
    fn complete_trial(&self, chunk: TrialChunkRepr, limit: PageLimit) -> Result<FrozenTrial> {
        if chunk.is_complete() {
            if chunk.session.is_some() {
                return Err(Error::Storage(
                    "remote: complete trial chunk carried an unexpected page token".to_owned(),
                ));
            }
            return Ok(chunk.trial.into());
        }
        let trial = chunk.trial_id();
        if chunk.from != 0 {
            return Err(Error::Storage(format!(
                "remote: trial {trial} walk started at intermediate {}",
                chunk.from
            )));
        }
        let token = chunk.session.ok_or_else(|| {
            Error::Storage(format!(
                "remote: trial {trial} chunk was incomplete without a page token"
            ))
        })?;
        let total = chunk.total;
        let (head, mut intermediates) = chunk.split();
        // `head` has no intermediates after `split`; retain the immutable
        // metadata separately so every follow-up chunk is checked against the
        // same server-materialized revision.
        let expected_head = head;

        loop {
            let from = intermediates.len() as u64;
            let Payload::Trial(next) = self.call(&Request::GetTrial {
                trial,
                from,
                limit,
                session: Some(token),
            })?
            else {
                return Err(unexpected("get_trial"));
            };
            if next.from != from {
                return Err(Error::Storage(format!(
                    "remote: trial {trial} chunk resumed at {} instead of {from}",
                    next.from
                )));
            }
            if next.total != total {
                return Err(Error::Storage(format!(
                    "remote: trial {trial} immutable length changed from {total} to {}",
                    next.total
                )));
            }
            if !next.trial.same_head(&expected_head) {
                return Err(Error::Storage(format!(
                    "remote: trial {trial} page chunks belong to different revisions"
                )));
            }
            if next.is_empty() && !next.is_complete() {
                // Refuse to spin: a server that cannot advance must say so.
                return Err(Error::Storage(format!(
                    "remote: trial {trial} stalled at intermediate {from} of {}",
                    next.total
                )));
            }
            let complete = next.is_complete();
            if !complete && next.session != Some(token) {
                return Err(Error::Storage(format!(
                    "remote: trial {trial} continuation changed page session"
                )));
            }
            if next.next_from() > next.total {
                return Err(Error::Storage(format!(
                    "remote: trial {trial} chunk advanced past immutable length"
                )));
            }
            let (_head, window) = next.split();
            intermediates.extend(window);
            if complete {
                let mut whole = FrozenTrial::from(expected_head);
                whole.intermediates = intermediates
                    .into_iter()
                    .map(|(step, values)| (step, WireF64::unwrap_all(&values)))
                    .collect();
                return Ok(whole);
            }
        }
    }
}

/// The error for a response whose payload is not the shape the call expected.
fn unexpected(method: &str) -> Error {
    Error::Storage(format!(
        "remote: unexpected response payload for `{method}`"
    ))
}

/// A commit consumes the server's staging session before its response is
/// written. Any well-formed but semantically wrong success payload therefore
/// leaves publication unknown and must never be retried as an ordinary shape
/// error.
fn unknown_atomic_import_commit(method: &str) -> Error {
    Error::Storage(format!(
        "{ATOMIC_IMPORT_UNKNOWN_PREFIX}{}",
        unexpected(method)
    ))
}

impl RemoteStorage {
    /// Looks up a continuation only when its complete public walk identity
    /// matches. A token for the same study/cursor but a different page shape
    /// belongs to another walk and is therefore a typed conflict, not a best
    /// effort guess.
    fn page_session_for(&self, key: PageWalkKey) -> Result<Option<PageToken>> {
        let sessions = self
            .page_sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(token) = sessions.get(&key).copied() {
            return Ok(Some(token));
        }
        if sessions
            .keys()
            .any(|candidate| candidate.study == key.study && candidate.cursor == key.cursor)
        {
            return Err(Error::Conflict(
                "remote sync page cursor is already owned by a walk with a different page limit"
                    .to_owned(),
            ));
        }
        Ok(None)
    }

    /// Retains one continuation token without aliasing a different walk.
    ///
    /// The map is intentionally bounded by refusing a new continuation when
    /// full. Evicting a token would make the next two-argument call
    /// indistinguishable from a fresh walk and could make a caller append a
    /// new revision to already collected pages. Existing tokens remain usable;
    /// the caller that hit the bound can discard its partial result and retry
    /// from its original cursor after one walk finishes.
    fn retain_page_session(&self, key: PageWalkKey, token: PageToken) -> Result<()> {
        let mut sessions = self
            .page_sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if sessions
            .keys()
            .any(|candidate| candidate.study == key.study && candidate.cursor == key.cursor)
        {
            tracing::debug!(
                target: "atune::remote",
                event = "client_page_session_ambiguity",
                operation = OperationId::next().get(),
                "remote page continuation cursor belongs to another walk"
            );
            return Err(Error::Conflict(
                "remote sync page cursor would alias another walk; restart from the original cursor"
                    .to_owned(),
            ));
        }
        if sessions.len() >= MAX_CLIENT_PAGE_SESSIONS {
            tracing::debug!(
                target: "atune::remote",
                event = "client_page_session_bound",
                operation = OperationId::next().get(),
                "remote client page-session bound reached"
            );
            return Err(Error::Storage(
                "remote client page-session bound reached; finish an existing walk before starting another"
                    .to_owned(),
            ));
        }
        sessions.insert(key, token);
        Ok(())
    }
}

impl Storage for RemoteStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        // Validate locally first. A config the wrapped backend would reject —
        // notably a non-finite risk-aversion λ, which JSON serializes to `null`
        // and cannot deserialize — must fail with the *same* typed error the
        // in-process backends return (a faithful proxy) rather than a wire-level
        // "malformed request", and the undeserializable value must never reach
        // the socket.
        cfg.validate()?;
        match self.call(&Request::CreateStudy { cfg })? {
            Payload::StudyId(id) => Ok(id),
            _ => Err(unexpected("create_study")),
        }
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        match self.call(&Request::StudyConfig { study })? {
            Payload::StudyConfig(cfg) => Ok(cfg),
            _ => Err(unexpected("study_config")),
        }
    }

    fn study_user_attrs(&self, study: StudyId) -> Result<UserAttrs> {
        match self.call(&Request::StudyUserAttrs { study })? {
            Payload::UserAttrs(attrs) => Ok(attrs),
            _ => Err(unexpected("study_user_attrs")),
        }
    }

    fn set_study_user_attr(
        &self,
        study: StudyId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        match self.call(&Request::SetStudyUserAttr {
            study,
            key: key.to_owned(),
            value,
        })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("set_study_user_attr")),
        }
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        match self.call(&Request::CreateTrial {
            study,
            template: template.map(Into::into),
        })? {
            Payload::TrialRecord(record) => Ok(record),
            _ => Err(unexpected("create_trial")),
        }
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        match self.call(&Request::TryTransition { trial, from, to })? {
            Payload::Bool(won) => Ok(won),
            _ => Err(unexpected("try_transition")),
        }
    }

    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        match self.call(&Request::WriteParams {
            trial,
            batch: batch_to_repr(batch),
        })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("write_params")),
        }
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        match self.call(&Request::Report {
            trial,
            step,
            values: WireF64::wrap_all(values),
        })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("report")),
        }
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        match self.call(&Request::SetValues {
            trial,
            values: WireF64::wrap_all(values),
        })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("set_values")),
        }
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        match self.call(&Request::SetError {
            trial,
            message: message.to_owned(),
        })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("set_error")),
        }
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        match self.call(&Request::Heartbeat { trial, now_millis })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("heartbeat")),
        }
    }

    fn set_trial_user_attr(
        &self,
        trial: TrialId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        match self.call(&Request::SetTrialUserAttr {
            trial,
            key: key.to_owned(),
            value,
        })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("set_trial_user_attr")),
        }
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        match self.call(&Request::PutState { scope, blob })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("put_state")),
        }
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        match self.call(&Request::GetState { scope })? {
            Payload::State(blob) => Ok(blob),
            _ => Err(unexpected("get_state")),
        }
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        self.lifecycle_v1
            .then_some(self as &dyn TrialLifecycleStorage)
    }

    fn atomic_import(&self) -> Option<&dyn AtomicImportStorage> {
        self.atomic_import_v1
            .then_some(self as &dyn AtomicImportStorage)
    }

    fn study_catalog(&self) -> Option<&dyn StudyCatalog> {
        Some(self)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        let limit = PageLimit::default();
        for restart in 0..=MAX_PAGE_RESTARTS {
            let mut deltas: Vec<TrialDelta> = Vec::new();
            let mut at = cursor;
            let mut session = None;
            let walk = loop {
                match self.sync_page(study, at, limit, session) {
                    Ok((page, next_session)) => {
                        at = page.cursor;
                        session = next_session;
                        deltas.extend(page.deltas);
                        if !page.more {
                            break Ok((deltas, at));
                        }
                    }
                    Err(error) if is_page_restart(&error) && restart < MAX_PAGE_RESTARTS => {
                        record_page_restart();
                        break Err(error);
                    }
                    Err(error) => break Err(error),
                }
            };
            let (mut deltas, at) = match walk {
                Ok(result) => result,
                Err(error) if is_page_restart(&error) && restart < MAX_PAGE_RESTARTS => {
                    continue;
                }
                Err(error) => return Err(error),
            };

            // Pages are read one after another from one immutable server
            // session, so a trial cannot be mixed with a later revision. A
            // backend is still allowed to return duplicate sequence entries;
            // preserve the existing latest-entry-wins behavior for that case.
            deltas.sort_unstable_by_key(|delta| delta.seq);
            let mut latest: BTreeMap<TrialId, usize> = BTreeMap::new();
            for (index, delta) in deltas.iter().enumerate() {
                latest.insert(delta.trial.id, index);
            }
            if latest.len() != deltas.len() {
                let mut keep: BTreeSet<usize> = latest.into_values().collect();
                let mut index = 0;
                deltas.retain(|_| {
                    let included = keep.remove(&index);
                    index += 1;
                    included
                });
            }
            return Ok((deltas, at));
        }
        Err(Error::Storage(
            "remote: page session restart budget exhausted".to_owned(),
        ))
    }

    fn sync_limited(&self, study: StudyId, cursor: Cursor, max_trials: usize) -> Result<SyncPage> {
        let limit = PageLimit {
            max_trials: u32::try_from(max_trials).unwrap_or(u32::MAX),
            ..PageLimit::default()
        };
        let key = PageWalkKey::new(study, cursor, limit);
        let mut active = self
            .active_page_walks
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !active.insert(key) {
            return Err(Error::Conflict(
                "remote sync page walk is already in flight for this study and cursor".to_owned(),
            ));
        }
        if active.len() > MAX_CLIENT_PAGE_SESSIONS {
            active.remove(&key);
            return Err(Error::Storage(
                "remote client page-walk limit reached; finish an existing walk first".to_owned(),
            ));
        }
        drop(active);
        let _active = ActivePageWalk {
            active: &self.active_page_walks,
            key,
        };

        let session = self.page_session_for(key)?;
        match self.sync_page(study, cursor, limit, session) {
            Ok((page, next_session)) => {
                let mut sessions = self
                    .page_sessions
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                // The caller has advanced this walk. Drop the old cursor key
                // before retaining the continuation so one walk owns one
                // client-side token even when it spans thousands of pages.
                sessions.remove(&key);
                drop(sessions);
                if page.more
                    && let Some(token) = next_session
                {
                    self.retain_page_session(PageWalkKey::new(study, page.cursor, limit), token)?;
                }
                Ok(page)
            }
            Err(error) if is_page_restart(&error) => {
                record_page_restart();
                self.page_sessions
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .remove(&key);
                Err(Error::Storage(format!(
                    "remote: sync_limited page session restart required; discard partial pages and restart from the original cursor: {error}"
                )))
            }
            Err(error) => Err(error),
        }
    }

    fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
        let limit = PageLimit::default();
        let wire_request = SnapshotRequestRepr::from(request);
        for restart in 0..=MAX_PAGE_RESTARTS {
            let mut session = None;
            let mut deltas = Vec::new();
            let mut states = BTreeMap::new();
            let mut outboxes = Vec::new();
            let mut cursor = request.cursor();
            let mut consistency = None;
            let result = loop {
                match self.snapshot_page(wire_request.clone(), limit, session) {
                    Ok(page) => {
                        if let Some(expected) = consistency
                            && expected != page.consistency
                        {
                            break Err(Error::Storage(
                                "remote: snapshot consistency changed between pages".to_owned(),
                            ));
                        }
                        consistency = Some(page.consistency);
                        cursor = page.cursor;
                        deltas.extend(page.deltas);
                        states.extend(page.states);
                        outboxes.extend(page.outboxes);
                        session = page.session;
                        if !page.more {
                            break Ok(());
                        }
                    }
                    Err(error) => break Err(error),
                }
            };
            match result {
                Ok(()) => {
                    return Ok(StorageSnapshot::new(
                        deltas,
                        cursor,
                        states,
                        outboxes,
                        consistency.unwrap_or(SnapshotConsistency::Atomic),
                    ));
                }
                Err(error) if is_page_restart(&error) && restart < MAX_PAGE_RESTARTS => {
                    record_page_restart();
                }
                Err(error) => return Err(error),
            }
        }
        Err(Error::Storage(
            "remote: page session restart budget exhausted".to_owned(),
        ))
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        let limit = PageLimit::default();
        for restart in 0..=MAX_PAGE_RESTARTS {
            let result = match self.call(&Request::GetTrial {
                trial,
                from: 0,
                limit,
                session: None,
            })? {
                Payload::Trial(chunk) => self.complete_trial(chunk, limit),
                _ => Err(unexpected("get_trial")),
            };
            match result {
                Ok(trial) => return Ok(trial),
                Err(error) if is_page_restart(&error) && restart < MAX_PAGE_RESTARTS => {
                    record_page_restart();
                }
                Err(error) => return Err(error),
            }
        }
        Err(Error::Storage(
            "remote: page session restart budget exhausted".to_owned(),
        ))
    }
}

impl AtomicImportStorage for RemoteStorage {
    fn import_batch(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
        let studies = u64::try_from(batch.studies.len()).map_err(|_| Error::ResourceLimit {
            resource: "atomic import study count".to_owned(),
            limit: usize::MAX,
        })?;
        let trials = u64::try_from(batch.trials.len()).map_err(|_| Error::ResourceLimit {
            resource: "atomic import trial count".to_owned(),
            limit: usize::MAX,
        })?;
        let AtomicImportV1Response::Session(session) =
            self.atomic_import_call(AtomicImportV1Request::Begin { studies, trials })?
        else {
            return Err(unexpected("atomic_import.begin"));
        };

        // Plan every chunk before sending one, so a single source item larger
        // than the budget fails before any chunk request is sent.
        let chunks = match plan_import_chunks(
            session,
            batch,
            crate::remote::wire::DEFAULT_IMPORT_CHUNK_BYTES,
        ) {
            Ok(chunks) => chunks,
            Err(error) => {
                self.abort_import_session(session);
                return Err(error);
            }
        };
        for chunk in &chunks {
            if let Err(error) = self.atomic_import_call(chunk.request(session, batch)) {
                self.abort_import_session(session);
                return Err(error);
            }
        }

        match self.atomic_import_call(AtomicImportV1Request::Commit { session })? {
            AtomicImportV1Response::Result(result) => Ok(result),
            _ => Err(unknown_atomic_import_commit("atomic_import.commit")),
        }
    }
}

/// One planned atomic-import staging chunk: a contiguous source-order range of
/// the batch's studies and one of its trials, plus the exact encoded size of
/// the chunk request that carries them.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ImportChunkPlan {
    studies: std::ops::Range<usize>,
    trials: std::ops::Range<usize>,
    bytes: usize,
}

impl ImportChunkPlan {
    fn is_empty(&self) -> bool {
        self.studies.is_empty() && self.trials.is_empty()
    }

    /// The wire request for this chunk. The ranges come from
    /// [`plan_import_chunks`] over the same batch, so both slices exist.
    fn request(&self, session: AtomicImportToken, batch: &ImportBatch) -> AtomicImportV1Request {
        AtomicImportV1Request::Chunk {
            session,
            studies: batch
                .studies
                .get(self.studies.clone())
                .unwrap_or_default()
                .to_vec(),
            trials: batch
                .trials
                .get(self.trials.clone())
                .unwrap_or_default()
                .to_vec(),
        }
    }
}

/// Which source-order list of an [`ImportBatch`] an item belongs to.
#[derive(Debug, Clone, Copy)]
enum ImportLane {
    Studies,
    Trials,
}

/// The encoded size of one chunk request, measured as the frame encodes it
/// with the widest sequence and request identities, so a chunk planned to fit
/// still fits whichever identities the connection later stamps on it.
fn import_chunk_request_len(request: AtomicImportV1Request) -> Result<usize> {
    let request = Request::AtomicImport {
        request: AtomicImportRequestEnvelope::AtomicImportV1(request),
    };
    encoded_len(&RequestEnvelopeRef {
        seq: u64::MAX,
        request_id: u64::MAX,
        request: &request,
    })
    .map_err(|error| import_chunk_sizing_error(&error))
}

fn import_chunk_sizing_error(error: &std::io::Error) -> Error {
    Error::Storage(format!(
        "remote: atomic-import chunk sizing failed: {error}"
    ))
}

/// Packs a batch's source-order studies, then its trials, into as few chunk
/// requests as a `budget` of encoded bytes allows.
///
/// The working budget is deliberately smaller than the transport frame cap.
/// Each item is encoded once: a compact JSON array grows by the item plus one
/// comma after its first element, so a chunk's size is the empty chunk
/// request plus its items and separators, exactly. A chunk may end with
/// studies and continue with trials; the server appends each list in order,
/// so the staged batch equals the source batch. A single item that cannot fit
/// even alone is a [`Error::ResourceLimit`] before any chunk is sent.
fn plan_import_chunks(
    session: AtomicImportToken,
    batch: &ImportBatch,
    budget: usize,
) -> Result<Vec<ImportChunkPlan>> {
    let empty = import_chunk_request_len(AtomicImportV1Request::Chunk {
        session,
        studies: Vec::new(),
        trials: Vec::new(),
    })?;
    let mut plans = Vec::new();
    let mut current = ImportChunkPlan {
        studies: 0..0,
        trials: 0..0,
        bytes: empty,
    };
    let items = batch
        .studies
        .iter()
        .enumerate()
        .map(|(index, study)| (ImportLane::Studies, index, encoded_len(study)))
        .chain(
            batch
                .trials
                .iter()
                .enumerate()
                .map(|(index, trial)| (ImportLane::Trials, index, encoded_len(trial))),
        );
    for (lane, index, item) in items {
        let item = item.map_err(|error| import_chunk_sizing_error(&error))?;
        if let Some(next) = pack_import_item(&mut current, lane, index, item, empty, budget)? {
            plans.push(std::mem::replace(&mut current, next));
        }
    }
    if !current.is_empty() {
        plans.push(current);
    }
    Ok(plans)
}

/// Adds one item to `current` if the chunk stays within `budget`; otherwise
/// returns the chunk the item starts. An empty `current` never needs a new
/// chunk, so no empty chunk is ever planned.
fn pack_import_item(
    current: &mut ImportChunkPlan,
    lane: ImportLane,
    index: usize,
    item: usize,
    empty: usize,
    budget: usize,
) -> Result<Option<ImportChunkPlan>> {
    let range = match lane {
        ImportLane::Studies => &mut current.studies,
        ImportLane::Trials => &mut current.trials,
    };
    let grown = current
        .bytes
        .saturating_add(usize::from(!std::ops::Range::is_empty(range)))
        .saturating_add(item);
    if grown <= budget {
        range.end = index + 1;
        current.bytes = grown;
        return Ok(None);
    }
    let alone = empty.saturating_add(item);
    if alone > budget {
        return Err(Error::ResourceLimit {
            resource: "atomic import chunk bytes".to_owned(),
            limit: budget,
        });
    }
    let (studies, trials) = match lane {
        ImportLane::Studies => (index..index + 1, current.trials.end..current.trials.end),
        ImportLane::Trials => (current.studies.end..current.studies.end, index..index + 1),
    };
    Ok(Some(ImportChunkPlan {
        studies,
        trials,
        bytes: alone,
    }))
}

#[cfg(test)]
impl RemoteStorage {
    pub(super) fn atomic_import_test_call(
        &self,
        request: AtomicImportV1Request,
    ) -> Result<AtomicImportV1Response> {
        self.atomic_import_call(request)
    }
}

impl StudyCatalog for RemoteStorage {
    fn create_if_empty(&self, cfg: StudyConfig) -> Result<StudyCreateOutcome> {
        cfg.validate()?;
        match self.call(&Request::CatalogCreateIfEmpty { cfg })? {
            Payload::CatalogCreate(outcome) => Ok(outcome.into()),
            _ => Err(unexpected("catalog_create_if_empty")),
        }
    }

    fn list_studies(&self) -> Result<Vec<StudySummary>> {
        match self.call(&Request::CatalogList)? {
            Payload::StudySummaries(studies) => Ok(studies),
            _ => Err(unexpected("catalog_list")),
        }
    }

    fn find_by_name(&self, name: &str) -> Result<StudyLoadOutcome> {
        match self.call(&Request::CatalogFindByName {
            name: name.to_owned(),
        })? {
            Payload::CatalogLoad(outcome) => Ok(outcome.into()),
            _ => Err(unexpected("catalog_find_by_name")),
        }
    }
}

impl RemoteStorage {
    fn list_outbox_legacy(&self) -> Result<Vec<OutboxRecord>> {
        match self.lifecycle_call(LifecycleV1Request::ListOutbox)? {
            LifecycleV1Response::Outboxes(records) => {
                records.into_iter().map(TryInto::try_into).collect()
            }
            _ => Err(unexpected("lifecycle.list_outbox")),
        }
    }

    fn list_outbox_study_pages(&self, study: StudyId) -> Result<Vec<OutboxRecord>> {
        let mut records = Vec::new();
        let mut after = None;
        let mut horizon = None;
        loop {
            let request = OutboxPageRequest::defaults(study);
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
            _ => Err(unexpected("lifecycle.reserve_and_create")),
        }
    }

    fn abandon(&self, request: AbandonRequest) -> Result<bool> {
        let correlation = request.operation;
        match self.lifecycle_call_for(request.into(), correlation)? {
            LifecycleV1Response::Bool(value) => Ok(value),
            _ => Err(unexpected("lifecycle.abandon")),
        }
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        match self.lifecycle_call(LifecycleV1Request::Observe { trial: trial.get() })? {
            LifecycleV1Response::Observation(observation) => Ok(observation.into()),
            _ => Err(unexpected("lifecycle.observe")),
        }
    }

    fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
        match self.lifecycle_call(LifecycleV1Request::ObserveFinalization { study: study.get() })? {
            LifecycleV1Response::FinalizationObservation(observation) => Ok(observation.into()),
            _ => Err(unexpected("lifecycle.observe_finalization")),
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
            _ => Err(unexpected("lifecycle.acquire_finalization")),
        }
    }

    fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
        match self.lifecycle_call(LifecycleV1Request::RenewFinalization {
            token: token.into(),
        })? {
            LifecycleV1Response::FinalizationObservation(observation) => Ok(observation.into()),
            _ => Err(unexpected("lifecycle.renew_finalization")),
        }
    }

    fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
        match self.lifecycle_call(LifecycleV1Request::ReleaseFinalization {
            token: token.into(),
        })? {
            LifecycleV1Response::Unit => Ok(()),
            _ => Err(unexpected("lifecycle.release_finalization")),
        }
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        let correlation = request.operation;
        match self.lifecycle_call_for(request.into(), correlation)? {
            LifecycleV1Response::OwnerToken(token) => Ok(token.into()),
            _ => Err(unexpected("lifecycle.claim")),
        }
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        let correlation = request.operation;
        match self.lifecycle_call_for(request.into(), correlation)? {
            LifecycleV1Response::Observation(observation) => Ok(observation.into()),
            _ => Err(unexpected("lifecycle.renew")),
        }
    }

    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
        let correlation = request.operation;
        match self.lifecycle_call_for(request.into(), correlation)? {
            LifecycleV1Response::Bool(value) => Ok(value),
            _ => Err(unexpected("lifecycle.fail_stale")),
        }
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        let correlation = request.operation;
        match self.lifecycle_call_for(request.into(), correlation)? {
            LifecycleV1Response::Unit => Ok(()),
            _ => Err(unexpected("lifecycle.fenced_mutate")),
        }
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        let correlation = request.operation;
        match self.lifecycle_call_for(request.into(), correlation)? {
            LifecycleV1Response::Unit => Ok(()),
            _ => Err(unexpected("lifecycle.terminal")),
        }
    }

    fn terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        let correlation = request.operation;
        match self.lifecycle_call_for((request, intent).into(), correlation)? {
            LifecycleV1Response::OutboxKey(key) => Ok(key.into()),
            _ => Err(unexpected("lifecycle.terminal_with_intent")),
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
                outcome: request.outcome.into(),
                intent: intent.into(),
            },
            correlation,
        )? {
            LifecycleV1Response::OutboxKey(key) => Ok(key.into()),
            _ => Err(unexpected("lifecycle.terminal_with_intent_owned")),
        }
    }

    fn mutate_owned(&self, owner: FinalizationToken, request: FencedMutationRequest) -> Result<()> {
        let correlation = request.operation;
        match self.lifecycle_call_for(
            LifecycleV1Request::MutateOwned {
                owner: owner.into(),
                token: request.token.into(),
                mutation: request.mutation.into(),
            },
            correlation,
        )? {
            LifecycleV1Response::Unit => Ok(()),
            _ => Err(unexpected("lifecycle.mutate_owned")),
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
            _ => Err(unexpected("lifecycle.advance_outbox_owned")),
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
            _ => Err(unexpected("lifecycle.advance_outbox")),
        }
    }

    fn get_outbox(&self, key: OutboxKey) -> Result<Option<OutboxRecord>> {
        match self.lifecycle_call(key.into())? {
            LifecycleV1Response::Outbox(record) => record.map(TryInto::try_into).transpose(),
            _ => Err(unexpected("lifecycle.get_outbox")),
        }
    }

    fn list_outbox_page(&self, request: OutboxPageRequest) -> Result<OutboxPage> {
        let wire_request = LifecycleOutboxPageRequestRepr::from(request);
        match self.lifecycle_call(LifecycleV1Request::ListOutboxPage {
            request: wire_request,
        })? {
            LifecycleV1Response::OutboxPage(page) => page.try_into(),
            _ => Err(unexpected("lifecycle.list_outbox_page")),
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
        match self.lifecycle_call_for(request.into(), operation)? {
            LifecycleV1Response::Unit => Ok(()),
            _ => Err(unexpected("lifecycle.complete_outbox_effect")),
        }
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
            _ => Err(unexpected("lifecycle.create_replacement")),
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
        match self.lifecycle_call_for(request.into(), operation)? {
            LifecycleV1Response::Unit => Ok(()),
            _ => Err(unexpected("lifecycle.put_finalized_state")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Connection, RemoteStorage, import_chunk_request_len, plan_import_chunks};
    use crate::remote::wire::{
        ATOMIC_IMPORT_UNKNOWN_PREFIX, AtomicImportRequestEnvelope, AtomicImportResponseEnvelope,
        AtomicImportToken, AtomicImportV1Request, AtomicImportV1Response, ClientRole,
        DEFAULT_IMPORT_CHUNK_BYTES, MAX_FRAME_BYTES, Payload, REQUEST_ID_FIRST, Request,
        RequestEnvelope, ResponseEnvelopeRef, WireResult, encoded_len, read_frame, write_frame,
    };
    use atune_core::error::Error;
    use atune_core::storage::{ImportBatch, ImportOutcome, ImportStudy, ImportTrial};
    use atune_core::study::StudyConfig;
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::BufReader;
    use std::net::{TcpListener, TcpStream};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;
    use std::thread;

    #[test]
    fn semantic_commit_mismatch_is_unknown_without_poisoning_connection() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            for result in [
                WireResult::Ok(Payload::Unit),
                WireResult::Ok(Payload::AtomicImport(
                    AtomicImportResponseEnvelope::AtomicImportV1(AtomicImportV1Response::Unit),
                )),
            ] {
                let bytes = read_frame(&mut reader, MAX_FRAME_BYTES).unwrap().unwrap();
                let request: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
                assert!(matches!(
                    &request.request,
                    Request::AtomicImport {
                        request: AtomicImportRequestEnvelope::AtomicImportV1(
                            AtomicImportV1Request::Commit { .. }
                        )
                    }
                ));
                write_frame(
                    &mut stream,
                    &ResponseEnvelopeRef {
                        seq: request.seq,
                        request_id: request.request_id,
                        result: &result,
                    },
                )
                .unwrap();
            }
        });

        let stream = TcpStream::connect(addr).unwrap();
        let remote = RemoteStorage {
            conn: Mutex::new(Connection {
                reader: BufReader::new(stream),
                addr,
                lifecycle_v1: false,
                outbox_pages: false,
                atomic_import_v1: true,
                finalization_ownership_v1: false,
                server_incarnation: 7,
                poisoned: false,
                next_seq: 1,
                next_request_id: REQUEST_ID_FIRST,
            }),
            control: Mutex::new(None),
            page_sessions: Mutex::new(BTreeMap::new()),
            active_page_walks: Mutex::new(BTreeSet::new()),
            addr,
            role: ClientRole::Writer,
            lifecycle_v1: false,
            outbox_pages: false,
            atomic_import_v1: true,
            finalization_ownership_v1: false,
            client_namespace: 1,
            next_operation: AtomicU64::new(1),
            _server: None,
        };

        for sequence in 1..=2 {
            assert!(matches!(
                remote.atomic_import_call(AtomicImportV1Request::Commit {
                    session: AtomicImportToken::new(7, sequence),
                }),
                Err(Error::Storage(message))
                    if message.starts_with(ATOMIC_IMPORT_UNKNOWN_PREFIX)
            ));
        }
        assert!(!remote.conn.lock().unwrap().poisoned);
        peer.join().unwrap();
    }

    fn packing_batch() -> ImportBatch {
        let study = |name: &str| ImportStudy {
            config: StudyConfig::new(name),
            user_attrs: BTreeMap::new(),
        };
        let trial = |index: u8| ImportTrial {
            study: usize::from(index % 3),
            params: Vec::new(),
            intermediates: vec![(0, vec![f64::from(index)])],
            user_attrs: BTreeMap::from([(
                "payload".to_owned(),
                serde_json::Value::String("x".repeat(64 * (1 + usize::from(index)))),
            )]),
            constraints: None,
            outcome: ImportOutcome::Complete(vec![f64::from(index) / 8.0]),
        };
        ImportBatch {
            studies: vec![study("pack-a"), study("pack-b"), study("pack-c")],
            trials: (0..7).map(trial).collect(),
        }
    }

    #[test]
    fn packed_import_chunks_are_exact_ordered_and_within_budget() {
        let session = AtomicImportToken::new(3, 41);
        let batch = packing_batch();
        let items = batch.studies.len() + batch.trials.len();

        let whole = plan_import_chunks(session, &batch, DEFAULT_IMPORT_CHUNK_BYTES).unwrap();
        assert_eq!(
            whole.len(),
            1,
            "a small batch fits one default-budget chunk"
        );

        let budget = whole[0].bytes / 3;
        let plans = plan_import_chunks(session, &batch, budget).unwrap();
        assert!(
            plans.len() > 1 && plans.len() < items,
            "packing must need several chunks yet fewer than one per item: {}",
            plans.len()
        );
        assert!(
            plans
                .iter()
                .any(|plan| !plan.studies.is_empty() && !plan.trials.is_empty()),
            "a chunk may end the studies and start the trials: {plans:?}"
        );
        let (mut studies, mut trials) = (Vec::new(), Vec::new());
        for (index, plan) in plans.iter().enumerate() {
            let request = plan.request(session, &batch);
            assert_eq!(
                import_chunk_request_len(request.clone()).unwrap(),
                plan.bytes,
                "chunk {index}'s planned size is its exact encoded size"
            );
            assert!(plan.bytes <= budget, "chunk {index} exceeds the budget");
            if let Some(next) = plans.get(index + 1) {
                // Greedy packing: the next chunk's first item did not fit here.
                let (same_lane_open, first_next) = if next.studies.is_empty() {
                    (
                        !plan.trials.is_empty(),
                        encoded_len(&batch.trials[next.trials.start]).unwrap(),
                    )
                } else {
                    (
                        !plan.studies.is_empty(),
                        encoded_len(&batch.studies[next.studies.start]).unwrap(),
                    )
                };
                assert!(
                    plan.bytes + usize::from(same_lane_open) + first_next > budget,
                    "chunk {index} closed while the next item still fit"
                );
            }
            let AtomicImportV1Request::Chunk {
                studies: chunk_studies,
                trials: chunk_trials,
                ..
            } = request
            else {
                panic!("a plan always builds a chunk request");
            };
            assert!(!chunk_studies.is_empty() || !chunk_trials.is_empty());
            studies.extend(chunk_studies);
            trials.extend(chunk_trials);
        }
        assert_eq!(
            ImportBatch { studies, trials },
            batch,
            "the chunks concatenate to the source batch in order"
        );

        assert!(matches!(
            plan_import_chunks(session, &batch, whole[0].bytes / 50),
            Err(Error::ResourceLimit { resource, .. }) if resource == "atomic import chunk bytes"
        ));
        assert_eq!(
            plan_import_chunks(
                session,
                &ImportBatch {
                    studies: Vec::new(),
                    trials: Vec::new(),
                },
                budget
            )
            .unwrap(),
            Vec::new(),
            "an empty batch stages no chunk"
        );
    }
}
