//! The client side: [`RemoteStorage`], a [`Storage`] that forwards every call
//! to an `atune serve` process over TCP.
//!
//! It holds one connection behind a [`Mutex`], so requests on the shared handle
//! are serialized onto the single socket — which is correct, because the real
//! race resolution (contiguous numbering, the lost-race boolean) happens
//! server-side in the wrapped backend, not here. Two *workers* that must race
//! each other open two `RemoteStorage`s (two connections, two server threads).

use crate::remote::server::EmbeddedServer;
use crate::remote::wire::{
    ClientHello, LifecycleCapability, LifecycleOperationId, LifecycleRequestEnvelope,
    LifecycleResponseEnvelope, LifecycleV1Request, LifecycleV1RequestEnvelope, LifecycleV1Response,
    MAX_FRAME_BYTES, PageLimit, Payload, Request, ServerHello, TrialChunkRepr, WIRE_VERSION,
    WireF64, WireResult, batch_to_repr, encode_frame, read_frame, set_io_timeouts, write_bytes,
    write_frame,
};
use atune_core::attrs::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, Cursor, FailStaleRequest, FencedMutationRequest,
    FinalizationIntent, FinalizedStateRequest, LeaseObservation, OutboxAdvanceRequest,
    OutboxEffectCompletion, OutboxEffectKey, OutboxKey, OutboxPhase, OutboxRecord, RenewRequest,
    ReplacementOutcome, ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob, Storage,
    StudyCatalog, StudyCreateOutcome, StudyLoadOutcome, StudySummary, SyncPage, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken,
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

/// A network [`Storage`] that talks to an `atune serve` process.
///
/// Open one with [`connect`](RemoteStorage::connect) (or via
/// [`open_storage`](crate::open_storage) with an `atune://host:port` spec). Every
/// ordinary [`Storage`] call becomes one request/response round trip. Lifecycle
/// V1 calls carry a private operation id and may reconnect once to replay a
/// committed mutation whose response was lost; typed errors (`NotFound`,
/// `Conflict`, `Incompatible { param }`) and non-finite floats are preserved
/// across the wire.
///
/// **Threat model** ([add workers](https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/)):
/// the protocol has no
/// authentication and no encryption. Transport identity comes from the network
/// (tailscale, a VPN, a trusted LAN), which is why `atune serve` binds loopback
/// by default and a non-loopback bind is an explicit, warned opt-in.
#[derive(Debug)]
pub struct RemoteStorage {
    // Declared before `_server` so that, on drop, the client disconnects first
    // (letting the server's handler thread see EOF) *then* the embedded server
    // shuts down and joins — no thread is left blocked.
    conn: Mutex<Connection>,
    lifecycle_v1: bool,
    client_namespace: u64,
    next_operation: AtomicU64,
    _server: Option<EmbeddedServer>,
}

/// One buffered TCP connection. Reads and writes share the underlying stream;
/// the enclosing [`Mutex`] serializes access.
#[derive(Debug)]
struct Connection {
    reader: BufReader<TcpStream>,
    addr: SocketAddr,
    lifecycle_v1: bool,
    /// Set the moment any framing or IO read/write error is seen (a torn frame,
    /// an EOF mid-frame, a socket timeout). A broken byte stream can never be
    /// realigned, so once poisoned every later call fails fast *without touching
    /// the socket* — it can never do a misaligned read that returns another
    /// call's response as this call's `Ok`. A clean per-call cap error does
    /// **not** poison: nothing was transmitted, so the stream is still aligned.
    poisoned: bool,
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
        // Pre-check the request size. An over-cap request would be rejected
        // mid-stream by the server's capped reader — desyncing the connection —
        // so a single oversized op (a huge `put_state` blob, a giant `report`
        // batch) is a clean per-call error sent nowhere; the connection is
        // untouched and stays usable (FIX D).
        let frame = match encode_frame(request, MAX_FRAME_BYTES) {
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
        let result = self.exchange(&frame);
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

    /// Writes a pre-encoded, within-cap request frame and reads its response.
    ///
    /// Any framing or IO failure here poisons the connection: a torn or timed-out
    /// stream must never be reused, or a later call could read a stale, offset
    /// frame. A well-formed frame carrying a malformed *body* leaves the stream
    /// aligned, so that stays a clean per-call error.
    fn exchange(&mut self, frame: &[u8]) -> Result<Payload> {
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
        let result: WireResult = serde_json::from_slice(&bytes)
            .map_err(|err| Error::Storage(format!("remote: malformed response: {err}")))?;
        match result {
            WireResult::Ok(payload) => Ok(payload),
            WireResult::Err(wire) => Err(wire.into_error()),
        }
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
        let connection = Self::dial(addr)?;
        let lifecycle_v1 = connection.lifecycle_v1;
        Ok(Self {
            conn: Mutex::new(connection),
            lifecycle_v1,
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
        let conn = Self::dial(server.addr())?;
        let lifecycle_v1 = conn.lifecycle_v1;
        Ok(Self {
            conn: Mutex::new(conn),
            lifecycle_v1,
            client_namespace: new_client_namespace(),
            next_operation: AtomicU64::new(1),
            _server: Some(server),
        })
    }

    /// Opens a connection and completes the version handshake.
    fn dial(addr: impl ToSocketAddrs) -> Result<Connection> {
        let stream = TcpStream::connect(addr)
            .map_err(|err| Error::Storage(format!("remote: connect failed: {err}")))?;
        let peer = stream
            .peer_addr()
            .map_err(|err| Error::Storage(format!("remote: peer address failed: {err}")))?;
        Self::handshake(stream, peer)
    }

    /// Opens one already-resolved connection and completes the handshake.
    fn dial_socket(addr: SocketAddr) -> Result<Connection> {
        let stream = TcpStream::connect(addr)
            .map_err(|err| Error::Storage(format!("remote: connect failed: {err}")))?;
        Self::handshake(stream, addr)
    }

    /// Completes the handshake on an already-connected stream.
    fn handshake(stream: TcpStream, addr: SocketAddr) -> Result<Connection> {
        let _ = stream.set_nodelay(true);
        // A silent partition must fail a call, not wedge the shared handle
        // forever (FIX C).
        set_io_timeouts(&stream);
        let mut reader = BufReader::new(stream);

        write_frame(
            reader.get_ref(),
            &ClientHello {
                atune_wire: WIRE_VERSION,
                lifecycle: Some(LifecycleCapability::V2),
            },
        )
        .map_err(|err| Error::Storage(format!("remote: handshake send failed: {err}")))?;

        let bytes = read_frame(&mut reader, MAX_FRAME_BYTES)
            .map_err(|err| Error::Storage(format!("remote: handshake receive failed: {err}")))?
            .ok_or_else(|| {
                Error::Storage("remote: server closed during the handshake".to_owned())
            })?;
        let hello: ServerHello = serde_json::from_slice(&bytes)
            .map_err(|err| Error::Storage(format!("remote: bad handshake response: {err}")))?;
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

        Ok(Connection {
            reader,
            addr,
            lifecycle_v1,
            poisoned: false,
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
    fn lifecycle_payload(&self, request: &Request) -> Result<Payload> {
        let mut conn = self.conn.lock().unwrap_or_else(PoisonError::into_inner);
        let first = conn.call(request);
        if first.is_ok() || !conn.poisoned {
            return first;
        }

        let address = conn.addr;
        let mut replacement = match Self::dial_socket(address) {
            Ok(connection) => connection,
            Err(error) => {
                return Err(Error::Storage(format!(
                    "remote: lifecycle response lost and reconnect failed: {error}"
                )));
            }
        };
        if !replacement.lifecycle_v1 {
            *conn = replacement;
            return Err(Error::Unsupported(
                "remote trial lifecycle capability was not negotiated after reconnect".to_owned(),
            ));
        }
        let replay = replacement.call(request);
        *conn = replacement;
        replay
    }

    /// Sends one version-one lifecycle operation only after its capability was
    /// negotiated. A missing capability is explicit `Unsupported`; no raw CRUD
    /// emulation is attempted.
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
        let method = request.method();
        let sequence = self.next_operation.fetch_add(1, Ordering::Relaxed);
        let request = Request::Lifecycle {
            envelope: LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
                operation_id: LifecycleOperationId::v1(self.client_namespace, sequence),
                correlation,
                request,
            }),
        };
        match self.lifecycle_payload(&request)? {
            Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(response)) => Ok(response),
            _ => Err(unexpected(method)),
        }
    }
}

/// Paged reads, reassembled so the public
/// [`Storage`](atune_core::storage::Storage) surface never leaks the wire's
/// windows.
impl RemoteStorage {
    /// Asks for one `sync` page and completes every trial it truncated.
    fn sync_page(&self, study: StudyId, cursor: Cursor, limit: PageLimit) -> Result<SyncPage> {
        let Payload::Sync {
            deltas: chunks,
            cursor,
            more,
        } = self.call(&Request::Sync {
            study,
            cursor,
            limit,
        })?
        else {
            return Err(unexpected("sync"));
        };

        let mut deltas = Vec::with_capacity(chunks.len());
        for delta in chunks {
            deltas.push(TrialDelta::new(
                delta.seq,
                self.complete_trial(delta.chunk, limit)?,
            ));
        }
        Ok(SyncPage {
            deltas,
            cursor,
            more,
        })
    }

    /// Fills in a chunk's missing intermediates, one bounded frame at a time.
    ///
    /// The head is taken from the *last* frame received, so a trial being
    /// written while it is read comes back as a snapshot at least as new as the
    /// one that started the walk, with its append-only report prefix — which is
    /// exactly the latest-state feed `sync` already promises, never a torn mix
    /// of two heads.
    fn complete_trial(&self, chunk: TrialChunkRepr, limit: PageLimit) -> Result<FrozenTrial> {
        if chunk.is_complete() {
            return Ok(chunk.trial.into());
        }
        let trial = chunk.trial_id();
        debug_assert_eq!(chunk.from, 0, "a walk always starts at the first report");
        let (_, mut intermediates) = chunk.split();

        loop {
            let from = intermediates.len() as u64;
            let Payload::Trial(next) = self.call(&Request::GetTrial { trial, from, limit })? else {
                return Err(unexpected("get_trial"));
            };
            if next.from != from {
                return Err(Error::Storage(format!(
                    "remote: trial {trial} chunk resumed at {} instead of {from}",
                    next.from
                )));
            }
            if next.len() == 0 && !next.is_complete() {
                // Refuse to spin: a server that cannot advance must say so.
                return Err(Error::Storage(format!(
                    "remote: trial {trial} stalled at intermediate {from} of {}",
                    next.total
                )));
            }
            let complete = next.is_complete();
            let (head, window) = next.split();
            intermediates.extend(window);
            if complete {
                let mut whole = FrozenTrial::from(head);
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

    fn study_catalog(&self) -> Option<&dyn StudyCatalog> {
        Some(self)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        let limit = PageLimit::default();
        let mut deltas: Vec<TrialDelta> = Vec::new();
        let mut at = cursor;
        loop {
            let page = self.sync_page(study, at, limit)?;
            at = page.cursor;
            deltas.extend(page.deltas);
            if !page.more {
                break;
            }
        }

        // Pages are read one after another, so a trial mutated between two of
        // them can appear twice. The contract is one latest snapshot per
        // changed trial, so the later sighting wins and the order stays by
        // sequence — a full re-read and this walk agree.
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
        Ok((deltas, at))
    }

    fn sync_limited(&self, study: StudyId, cursor: Cursor, max_trials: usize) -> Result<SyncPage> {
        self.sync_page(
            study,
            cursor,
            PageLimit {
                max_trials: u32::try_from(max_trials).unwrap_or(u32::MAX),
                ..PageLimit::default()
            },
        )
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        let limit = PageLimit::default();
        match self.call(&Request::GetTrial {
            trial,
            from: 0,
            limit,
        })? {
            Payload::Trial(chunk) => self.complete_trial(chunk, limit),
            _ => Err(unexpected("get_trial")),
        }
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

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        match self.lifecycle_call(request.into())? {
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

    fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
        match self.lifecycle_call(LifecycleV1Request::ListOutbox)? {
            LifecycleV1Response::Outboxes(records) => {
                records.into_iter().map(TryInto::try_into).collect()
            }
            _ => Err(unexpected("lifecycle.list_outbox")),
        }
    }

    fn complete_outbox_effect(&self, request: OutboxEffectCompletion) -> Result<()> {
        match self.lifecycle_call(request.into())? {
            LifecycleV1Response::Unit => Ok(()),
            _ => Err(unexpected("lifecycle.complete_outbox_effect")),
        }
    }

    fn create_replacement(&self, effect: OutboxEffectKey) -> Result<ReplacementOutcome> {
        match self.lifecycle_call(effect.into())? {
            LifecycleV1Response::Replacement(outcome) => Ok(outcome.into()),
            _ => Err(unexpected("lifecycle.create_replacement")),
        }
    }

    fn put_finalized_state(&self, request: FinalizedStateRequest) -> Result<()> {
        match self.lifecycle_call(request.into())? {
            LifecycleV1Response::Unit => Ok(()),
            _ => Err(unexpected("lifecycle.put_finalized_state")),
        }
    }
}
