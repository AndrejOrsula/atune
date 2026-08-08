//! The serve side: an accept loop, one thread per *admitted* connection,
//! dispatching each request to the wrapped [`Storage`].
//!
//! There is no shared state between connections beyond the one `Arc<dyn
//! Storage>` they all hold — the backend itself resolves every race
//! (`try_transition`, contiguous numbering), exactly as it does for in-process
//! workers. A connection is a strict read-request → dispatch → write-response
//! loop over newline-delimited JSON, opened by a version handshake.
//!
//! Two things a peer could otherwise grow without bound are capped here, both
//! through [`ServeConfig`]: the number of live connections (and therefore
//! threads, and therefore in-flight response buffers), and the ledger of
//! completed lifecycle mutations kept for replay. Over the connection cap the
//! server refuses *loudly* — one small typed frame the client surfaces as an
//! ordinary [`Error`] — rather than queueing the peer somewhere it cannot see.

use crate::remote::wire::{
    ClientHello, LifecycleCapability, LifecycleOperationId, LifecycleRequestEnvelope,
    LifecycleStateWriteRepr, LifecycleV1Request, LifecycleV1Response, MAX_FRAME_BYTES, Payload,
    Request, ServerHello, WIRE_VERSION, WireError, WireF64, WireResult, batch_from_repr,
    chunk_sync_page, chunk_trial, lifecycle_batch_from_repr, read_frame, set_io_timeouts,
    write_frame, write_response,
};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest, RenewRequest,
    ReserveAndCreateRequest, Storage, TerminalRequest,
};
use atune_core::telemetry::{Metric, OperationId, Outcome, record};
use std::collections::{HashMap, VecDeque};
use std::io::{self, BufReader};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// How long an accept loop sleeps after an `accept()` error before retrying.
///
/// Under fd exhaustion (`EMFILE`) `accept()` fails immediately and repeatedly;
/// without a pause the loop would spin at 100% CPU and flood diagnostics. A
/// short backoff lets descriptors free and caps the error rate without
/// meaningfully delaying a healthy accept.
const ACCEPT_BACKOFF: Duration = Duration::from_millis(50);

/// How many connections one server serves at once unless configured otherwise.
///
/// An admitted connection costs a handler thread plus, while it is serializing
/// an answer, up to one page budget (4 MiB) of response — so the number is a
/// memory statement as much as a concurrency one. 128 is far above the shape
/// this protocol targets (tens of workers sharing one study; the widest
/// existing coverage drives six) and far below the point where accepts turn
/// into threads until the process dies.
pub const DEFAULT_MAX_CONNECTIONS: usize = 128;

/// How many completed lifecycle mutations one server remembers for replay
/// unless configured otherwise. Reaching it evicts the oldest entry, whose
/// operation would then re-execute instead of replaying — see
/// [`ServeConfig::max_replay_entries`] for the trade that bound makes.
pub const DEFAULT_MAX_REPLAY_ENTRIES: usize = 4096;

/// How long the refusal desk will wait on a peer it is turning away.
///
/// Deliberately a small fraction of the per-connection
/// [`IO_TIMEOUT`](crate::remote::wire::IO_TIMEOUT): a connection that is not
/// going to be served is not worth minutes of anything.
const REFUSAL_TIMEOUT: Duration = Duration::from_secs(1);

/// The largest hello a refused peer may make the server buffer. Far below
/// [`MAX_FRAME_BYTES`] on purpose — the frame is read only to be discarded.
const REFUSAL_FRAME_BYTES: usize = 64 * 1024;

/// How many refusals may be waiting on the desk at once.
///
/// Small and lossy at the bound by design: see [`RefusalDesk`].
const REFUSAL_QUEUE: usize = 64;

// serde erases custom error types at the crate boundary. This is the private
// marker emitted by CatChoices for an unknown newer schema/tag; only that
// marker is promoted to the typed wire error below.
const CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER: &str = "ATUNE_CATEGORICAL_SCHEMA_INCOMPATIBLE";

/// What one [`serve_with`] loop is allowed to hold open.
///
/// Every field bounds something a peer would otherwise size. The defaults are
/// exactly what [`serve`] applies, and they are chosen for the posture this
/// protocol is documented for — a farm of workers on a network that supplies
/// the identity atune does not — rather than for a hostile internet.
///
/// # Invariants
///
/// Both bounds are at least `1`: a value of `0` would describe a server that
/// admits nobody or a ledger that remembers nothing, and silently running as
/// one of those is worse than the caller's typo. Zero is therefore raised to
/// one at construction rather than rejected, so a configuration mistake cannot
/// stop a daemon that would otherwise have started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServeConfig {
    max_connections: usize,
    max_replay_entries: usize,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            max_connections: DEFAULT_MAX_CONNECTIONS,
            max_replay_entries: DEFAULT_MAX_REPLAY_ENTRIES,
        }
    }
}

impl ServeConfig {
    /// The default policy: [`DEFAULT_MAX_CONNECTIONS`] connections and
    /// [`DEFAULT_MAX_REPLAY_ENTRIES`] remembered lifecycle mutations.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Caps how many connections the server serves at once.
    ///
    /// Over the cap a peer is refused with a typed error, immediately, rather
    /// than queued or left to time out.
    #[must_use]
    pub fn with_max_connections(mut self, max_connections: usize) -> Self {
        self.max_connections = max_connections.max(1);
        self
    }

    /// Caps how many completed lifecycle mutations stay replayable.
    #[must_use]
    pub fn with_max_replay_entries(mut self, max_replay_entries: usize) -> Self {
        self.max_replay_entries = max_replay_entries.max(1);
        self
    }

    /// How many connections this policy serves at once.
    #[must_use]
    pub fn max_connections(self) -> usize {
        self.max_connections
    }

    /// How many completed lifecycle mutations this policy keeps replayable.
    #[must_use]
    pub fn max_replay_entries(self) -> usize {
        self.max_replay_entries
    }
}

// =========================================================================
// admission
// =========================================================================

/// One entry of the admission table.
#[derive(Debug, Default)]
enum Slot {
    /// Nobody holds it; the next accept may.
    #[default]
    Free,
    /// Held by a live connection, carrying the socket handle shutdown uses to
    /// wake it. The handle is absent when `try_clone` failed — best-effort,
    /// like [`TcpStream::set_nodelay`]: the slot bounds concurrency either way,
    /// it simply cannot cut the read short at shutdown.
    Taken(Option<TcpStream>),
}

/// The fixed-size admission table: one slot per permitted connection.
///
/// The table *is* the concurrency limit — a connection exists exactly as long
/// as it holds a slot — and it doubles as the registry of live sockets, which
/// is why shutdown can reach the peers still being served instead of waiting
/// out their 300-second read timeout. Two problems, one structure, because
/// they have the same lifetime.
#[derive(Debug)]
struct Admission {
    slots: Mutex<Vec<Slot>>,
}

impl Admission {
    /// A table with `capacity` slots, all free.
    fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Mutex::new((0..capacity.max(1)).map(|_| Slot::Free).collect()),
        }
    }

    /// Takes a slot for `stream`, or `None` when every slot is held.
    ///
    /// The linear scan is deliberate: the table is a few hundred entries at
    /// most and this runs once per accept, so the cost is nothing next to the
    /// thread the caller is about to spawn.
    fn admit(self: &Arc<Self>, stream: &TcpStream) -> Option<ConnectionSlot> {
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        let free = slots.iter().position(|slot| matches!(slot, Slot::Free));
        // Emitted for both outcomes, and always as the *occupancy after the
        // decision*: a gauge that is only written when the answer is yes shows
        // a server at its ceiling as a server that has stopped receiving
        // traffic, which is the one reading an operator must not be given.
        let taken = slots
            .iter()
            .filter(|slot| matches!(slot, Slot::Taken(_)))
            .count();
        let Some(index) = free else {
            record(
                Metric::RemoteConnections,
                Outcome::Contended,
                taken as u64,
                OperationId::NONE,
            );
            return None;
        };
        slots[index] = Slot::Taken(stream.try_clone().ok());
        record(
            Metric::RemoteConnections,
            Outcome::Ok,
            taken as u64 + 1,
            OperationId::NONE,
        );
        Some(ConnectionSlot {
            admission: Arc::clone(self),
            index,
        })
    }

    /// Cuts every live connection's socket, so a handler blocked on a peer
    /// returns now instead of at its read timeout.
    ///
    /// Slots are left held: releasing them is the owning guard's job, and a
    /// slot freed here would let a connection in while the server is stopping.
    fn close_all(&self) {
        let slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        for slot in slots.iter() {
            if let Slot::Taken(Some(stream)) = slot {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
    }

    /// How many connections are admitted right now. Nothing in the server needs
    /// to ask — capacity is only ever taken and given back — but a test that
    /// checks the giving back does.
    #[cfg(test)]
    fn in_use(&self) -> usize {
        let slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        slots
            .iter()
            .filter(|slot| matches!(slot, Slot::Taken(_)))
            .count()
    }
}

/// The right to serve one connection, given back on drop.
///
/// A guard rather than a release at the end of the handler: the handler leaves
/// through a rejected handshake, a torn frame, a failed write, a clean EOF or a
/// panic, and only `Drop` covers all five. A leaked slot is permanent — it
/// shrinks the server's capacity for the life of the process — so the release
/// must not depend on which exit was taken.
#[derive(Debug)]
struct ConnectionSlot {
    admission: Arc<Admission>,
    index: usize,
}

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        let mut slots = self
            .admission
            .slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(slot) = slots.get_mut(self.index) {
            *slot = Slot::Free;
        }
    }
}

/// The single thread that answers the connections the cap turned away.
///
/// A refusal is small but not instantaneous. To hand the peer a real error
/// rather than a bare close, the server must first read the hello already
/// sitting in the socket: closing a connection that still holds unread bytes
/// sends an RST, and an RST *discards* the frame just written, turning the
/// loud refusal back into the silent close it exists to replace. That read is
/// bounded but blocking, so it happens here rather than on the accept loop,
/// which must stay free to accept.
///
/// The queue is small and lossy at its bound on purpose. Under a flood the
/// alternatives are queueing without bound or blocking the loop, and both are
/// worse than degrading to the plain close a refused peer would otherwise have
/// got anyway.
#[derive(Debug)]
struct RefusalDesk {
    queue: SyncSender<TcpStream>,
}

impl RefusalDesk {
    /// Spawns the desk thread for a server whose cap is `limit`.
    ///
    /// # Errors
    ///
    /// An [`io::Error`] if the thread cannot be spawned.
    fn spawn(limit: usize) -> io::Result<Self> {
        let (queue, inbox) = mpsc::sync_channel(REFUSAL_QUEUE);
        // The loop ends when the accept loop drops the sender, so the desk
        // cannot outlive the server it refuses for by more than one refusal.
        thread::Builder::new()
            .name("atune-serve-refuse".to_owned())
            .spawn(move || {
                for stream in inbox {
                    refuse(&stream, limit);
                }
            })?;
        Ok(Self { queue })
    }

    /// Hands one refused connection over without ever blocking the caller.
    fn refuse(&self, stream: TcpStream) {
        // A full desk means the server is being flooded; the peer gets the
        // close it would have got before this frame existed.
        let _ = self.queue.try_send(stream);
    }
}

/// Tells one peer, in the frame its handshake is already waiting for, that the
/// server is full.
///
/// [`ServerHello::error`] is the one field a client turns straight back into a
/// typed [`Error`], so a refusal arrives as an ordinary failed call rather than
/// as a connection that hangs or vanishes.
fn refuse(stream: &TcpStream, limit: usize) {
    let _ = stream.set_read_timeout(Some(REFUSAL_TIMEOUT));
    let _ = stream.set_write_timeout(Some(REFUSAL_TIMEOUT));
    // Drain the hello before answering it — see `RefusalDesk` for why the
    // refusal is lost without this.
    let _ = read_frame(&mut BufReader::new(stream), REFUSAL_FRAME_BYTES);
    let hello = ServerHello {
        atune_wire: WIRE_VERSION,
        accepted: false,
        lifecycle: None,
        error: Some(WireError::Storage(format!(
            "remote: server is at its connection limit ({limit}); retry once a worker disconnects"
        ))),
    };
    let _ = write_frame(stream, &hello);
}

/// Completed V1 lifecycle mutations, shared by every connection a server
/// accepts: a client that lost a response reconnects and replays the exact
/// request, and gets the recorded answer instead of a second reservation.
///
/// # Invariants
///
/// The ledger holds at most `capacity` entries; recording the next one evicts
/// the oldest recorded. Eviction is not free and must not be read as a cache
/// miss: a replay whose entry was evicted **re-executes** against the backend,
/// which for `reserve_and_create` or `claim` means a second reservation rather
/// than the recorded first. The bound is therefore sized against the live
/// replay window, not against memory. That window is tiny — a client replays
/// only its most recently lost operation, on the reconnect immediately after
/// losing it, and it serializes its calls through one connection, so at most
/// one entry per connected client is ever replayable. A capacity orders of
/// magnitude above the connection cap (4096 against 128 by default) puts
/// eviction thousands of completed operations behind the newest entry any
/// client could still replay.
#[derive(Debug)]
struct ReplayCache {
    entries: HashMap<LifecycleOperationId, ReplayEntry>,
    /// Record order, oldest first — the eviction order above.
    order: VecDeque<LifecycleOperationId>,
    capacity: usize,
}

#[derive(Debug, Clone)]
struct ReplayEntry {
    request: Vec<u8>,
    response: WireResult,
}

impl ReplayCache {
    /// An empty ledger holding at most `capacity` completed mutations.
    fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            capacity: capacity.max(1),
        }
    }

    /// The recorded outcome of `operation`, if it is still remembered.
    fn lookup(&self, operation: &LifecycleOperationId) -> Option<&ReplayEntry> {
        self.entries.get(operation)
    }

    /// Records a completed mutation, evicting the oldest if the ledger is full.
    ///
    /// Only ever called for a key [`lookup`](Self::lookup) has just missed, so
    /// the record order carries no duplicates and eviction removes exactly the
    /// entry it names.
    fn record(&mut self, operation: LifecycleOperationId, entry: ReplayEntry) {
        if self.entries.insert(operation, entry).is_none() {
            self.order.push_back(operation);
        }
        while self.order.len() > self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            }
        }
    }

    /// How many completed mutations are remembered — the quantity the capacity
    /// bounds, asked for by the test that holds it to it.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Serves `storage` on `listener` forever under the default [`ServeConfig`].
///
/// This never returns — it is the body of `atune serve`. See [`serve_with`] for
/// what the loop does, what it bounds, and what shutdown means for a server
/// that has no owner to hand a stop signal to.
#[allow(
    clippy::needless_pass_by_value,
    reason = "serve owns the storage and listener for the whole life of the process; it never \
              returns, so by-value is the correct signature"
)]
pub fn serve(storage: Arc<dyn Storage>, listener: TcpListener) -> ! {
    serve_with(storage, listener, ServeConfig::default())
}

/// Serves `storage` on `listener` forever under `config`: accept, admit or
/// refuse, spawn a handler, repeat.
///
/// Per-accept errors are emitted through `tracing` and the loop continues; a
/// fatal listener state would simply keep erroring, which is the honest
/// behaviour for a daemon with no owner to return an error to. A connection
/// arriving while [`ServeConfig::max_connections`] are already open is answered
/// with one small typed error frame and closed, so the peer fails a call rather
/// than waiting on a server that will never read it.
///
/// # Shutdown
///
/// There is none to ask for on this path, deliberately: `atune serve` is a
/// daemon whose stop signal is the process exiting, and the OS reclaims the
/// listener, every handler thread and every socket with it. Nothing is lost
/// that was not already in flight — the wrapped [`Storage`] commits each
/// request before its response is written, so a request the peer sees fail may
/// still have been applied, exactly as when a connection drops. The stoppable
/// variant of this loop is the one the embedded server owns, and it guarantees
/// only that no handler is left waiting on the *network*: a call already inside
/// the backend runs to completion rather than being cancelled halfway.
#[allow(
    clippy::needless_pass_by_value,
    reason = "serve owns the storage and listener for the whole life of the process; it never \
              returns, so by-value is the correct signature"
)]
pub fn serve_with(storage: Arc<dyn Storage>, listener: TcpListener, config: ServeConfig) -> ! {
    let replay_cache = Arc::new(Mutex::new(ReplayCache::with_capacity(
        config.max_replay_entries,
    )));
    let shutdown = AtomicBool::new(false);
    // Nothing outside this frame can reach the flag, so the loop below cannot
    // return; this is how that reaches the type system, not a retry.
    loop {
        accept_loop(&listener, &storage, config, &shutdown, &replay_cache);
    }
}

/// Runs one connection to completion: handshake, then a request/response loop
/// until the peer disconnects or the framing is compromised.
///
/// `_slot` is the admission guard. It is consumed here so that it is released
/// when this function ends — through any exit, panic included — and never one
/// statement earlier.
#[allow(
    clippy::needless_pass_by_value,
    reason = "each handler owns a cache reference and its admission slot for the complete \
              connection lifetime"
)]
fn handle_connection(
    stream: TcpStream,
    backend: &dyn Storage,
    replay_cache: Arc<Mutex<ReplayCache>>,
    _slot: ConnectionSlot,
) {
    let _ = stream.set_nodelay(true);
    // A partitioned or stalled peer must not pin this handler thread forever: a
    // read that times out returns an error below, the thread returns, and the
    // connection frees itself (FIX C).
    set_io_timeouts(&stream);
    let mut reader = BufReader::new(stream);
    let Some(capabilities) = handshake(&mut reader, backend.trial_lifecycle().is_some()) else {
        tracing::warn!(
            target: "atune::remote",
            event = "handshake_rejected",
            "remote handshake rejected"
        );
        return;
    };
    loop {
        let bytes = match read_frame(&mut reader, MAX_FRAME_BYTES) {
            Ok(Some(bytes)) => bytes,
            // A clean EOF at a frame boundary: the peer is done.
            Ok(None) => break,
            // A torn, oversized, or timed-out frame means the byte stream is no
            // longer trustworthy; report it once (best-effort) and close rather
            // than guess.
            Err(err) => {
                tracing::warn!(
                    target: "atune::remote",
                    error = %err,
                    event = "request_frame_rejected",
                    "remote request frame rejected"
                );
                let response =
                    WireResult::Err(WireError::Storage(format!("bad request frame: {err}")));
                let _ = write_frame(reader.get_ref(), &response);
                break;
            }
        };
        // A malformed *body* (valid frame, bad JSON) is a clean error response;
        // the framing is intact, so the connection stays usable.
        let response = match decode_request(&bytes) {
            Ok(request) => {
                let method = request.method();
                let started = Instant::now();
                let response = dispatch_with_replay(
                    backend,
                    capabilities.lifecycle_v1,
                    &bytes,
                    request,
                    &replay_cache,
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
                response
            }
            Err(error) => WireResult::Err(error),
        };
        // `write_response` caps the write: an over-cap `Sync`/`GetTrial` snapshot
        // is replaced by a small aligned error frame instead of a giant one that
        // would desync the client (FIX A).
        if let Err(err) = write_response(reader.get_ref(), &response) {
            tracing::warn!(
                target: "atune::remote",
                error = %err,
                event = "response_write_failed",
                "remote response write failed"
            );
            break;
        }
    }
}

/// Decodes one framed request, preserving the one schema incompatibility that
/// serde otherwise turns into an untyped data error.
fn decode_request(bytes: &[u8]) -> core::result::Result<Request, WireError> {
    serde_json::from_slice::<Request>(bytes).map_err(|err| {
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

/// Exchanges the version handshake. Returns `true` if the client's version was
/// accepted and the request loop should proceed.
#[derive(Debug, Clone, Copy)]
struct NegotiatedCapabilities {
    lifecycle_v1: bool,
}

/// Exchanges the version handshake and negotiates the optional lifecycle
/// capability. Missing lifecycle fields are deliberately accepted for old
/// peers; an advertised unknown version fails closed with a typed error.
fn handshake(
    reader: &mut BufReader<TcpStream>,
    backend_has_lifecycle: bool,
) -> Option<NegotiatedCapabilities> {
    let Ok(Some(bytes)) = read_frame(reader, MAX_FRAME_BYTES) else {
        return None;
    };
    let Ok(client) = serde_json::from_slice::<ClientHello>(&bytes) else {
        let hello = ServerHello {
            atune_wire: WIRE_VERSION,
            accepted: false,
            lifecycle: None,
            error: None,
        };
        let _ = write_frame(reader.get_ref(), &hello);
        return None;
    };
    if client.atune_wire != WIRE_VERSION {
        let hello = ServerHello {
            atune_wire: WIRE_VERSION,
            accepted: false,
            lifecycle: None,
            error: None,
        };
        if write_frame(reader.get_ref(), &hello).is_err() {
            return None;
        }
        return None;
    }
    if let Some(capability) = client.lifecycle
        && capability.version != crate::remote::wire::LIFECYCLE_VERSION
    {
        let hello = ServerHello {
            atune_wire: WIRE_VERSION,
            accepted: false,
            lifecycle: None,
            error: Some(WireError::Incompatible {
                param: "remote.lifecycle".to_owned(),
                reason: format!(
                    "client advertised unsupported lifecycle version {}",
                    capability.version
                ),
            }),
        };
        if write_frame(reader.get_ref(), &hello).is_err() {
            return None;
        }
        return None;
    }

    let lifecycle = backend_has_lifecycle.then_some(LifecycleCapability::V2);
    let negotiated = lifecycle.is_some() && client.lifecycle.is_some();
    let hello = ServerHello {
        atune_wire: WIRE_VERSION,
        accepted: true,
        lifecycle,
        error: None,
    };
    if write_frame(reader.get_ref(), &hello).is_err() {
        return None;
    }
    Some(NegotiatedCapabilities {
        lifecycle_v1: negotiated,
    })
}

/// Dispatches one request to the backend and wraps the outcome for the wire.
fn dispatch(backend: &dyn Storage, lifecycle_v1: bool, request: Request) -> WireResult {
    match execute(backend, lifecycle_v1, request) {
        Ok(payload) => WireResult::Ok(payload),
        Err(err) => WireResult::Err(WireError::from_error(&err)),
    }
}

/// Dispatches one request with V1 replay protection. The cache lock spans the
/// backend mutation as well as insertion, so two connections replaying the
/// same operation concurrently cannot both reach the backend.
fn dispatch_with_replay(
    backend: &dyn Storage,
    lifecycle_v1: bool,
    raw_request: &[u8],
    request: Request,
    replay_cache: &Mutex<ReplayCache>,
) -> WireResult {
    let Some((operation_id, is_mutation)) = request.lifecycle_operation() else {
        return dispatch(backend, lifecycle_v1, request);
    };
    if !operation_id.is_v1() {
        return WireResult::Err(WireError::Incompatible {
            param: "remote.lifecycle.operation".to_owned(),
            reason: format!(
                "operation-id version {} is not supported",
                operation_id.version
            ),
        });
    }
    if !is_mutation {
        return dispatch(backend, lifecycle_v1, request);
    }

    let mut cache = replay_cache.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(entry) = cache.lookup(&operation_id) {
        if entry.request == raw_request {
            tracing::debug!(
                target: "atune::remote",
                method = request.method(),
                event = "lifecycle_replay_hit",
                "replayed completed lifecycle response"
            );
            return entry.response.clone();
        }
        return WireResult::Err(WireError::Conflict(
            "lifecycle operation id was reused with a different request".to_owned(),
        ));
    }

    let response = dispatch(backend, lifecycle_v1, request);
    cache.record(
        operation_id,
        ReplayEntry {
            request: raw_request.to_vec(),
            response: response.clone(),
        },
    );
    response
}

/// Runs one request against the backend, returning its typed payload or error.
fn execute(backend: &dyn Storage, lifecycle_v1: bool, request: Request) -> Result<Payload> {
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
            backend.write_params(trial, &batch_from_repr(batch))?;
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
        } => {
            // Bounded twice, on purpose: the backend bounds how much history it
            // reads, and `chunk_sync_page` bounds how much of it fits one frame.
            let page = backend.sync_limited(study, cursor, limit.trials())?;
            chunk_sync_page(page, limit).map_err(|err| Error::Storage(err.to_string()))?
        }
        Request::GetTrial { trial, from, limit } => {
            let (chunk, _) = chunk_trial(backend.get_trial(trial)?, from, limit, limit.budget())
                .map_err(|err| Error::Storage(err.to_string()))?;
            Payload::Trial(chunk)
        }
        Request::Lifecycle { envelope } => {
            if !lifecycle_v1 {
                return Err(Error::Unsupported(
                    "remote trial lifecycle capability was not negotiated".to_owned(),
                ));
            }
            Payload::Lifecycle(execute_lifecycle(backend, envelope)?)
        }
    })
}

/// Executes one version-one lifecycle DTO only through the backend capability.
/// A raw `Storage` implementation can therefore never receive an emulated
/// sequence of CRUD calls.
#[allow(
    clippy::too_many_lines,
    reason = "one exhaustive versioned DTO dispatch keeps every lifecycle operation fail closed"
)]
fn execute_lifecycle(
    backend: &dyn Storage,
    envelope: LifecycleRequestEnvelope,
) -> Result<crate::remote::wire::LifecycleResponseEnvelope> {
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
                        params: lifecycle_batch_from_repr(params)?,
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
                        .renew(RenewRequest::new(token.into(), heartbeat_millis))?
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
                            .with_intent(intent.try_into()?),
                    )?,
                ),
                LifecycleV1Request::FencedMutate { token, mutation } => {
                    lifecycle.fenced_mutate(FencedMutationRequest::new(
                        token.into(),
                        mutation.into_core()?,
                    ))?;
                    LifecycleV1Response::Unit
                }
                LifecycleV1Request::Terminal { token, outcome } => {
                    lifecycle.terminal(TerminalRequest::new(token.into(), outcome.into()))?;
                    LifecycleV1Response::Unit
                }
                LifecycleV1Request::TerminalWithIntent {
                    token,
                    outcome,
                    intent,
                } => LifecycleV1Response::OutboxKey(
                    lifecycle
                        .terminal_with_intent(
                            TerminalRequest::new(token.into(), outcome.into()),
                            intent.try_into()?,
                        )?
                        .into(),
                ),
                LifecycleV1Request::AdvanceOutbox { request } => LifecycleV1Response::OutboxPhase(
                    lifecycle.advance_outbox(request.try_into()?)?.into(),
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
                LifecycleV1Request::CompleteOutboxEffect { request } => {
                    lifecycle.complete_outbox_effect(request.into())?;
                    LifecycleV1Response::Unit
                }
                LifecycleV1Request::CreateReplacement { key } => LifecycleV1Response::Replacement(
                    lifecycle.create_replacement(key.into())?.into(),
                ),
                LifecycleV1Request::PutFinalizedState { request } => {
                    lifecycle.put_finalized_state(request.into())?;
                    LifecycleV1Response::Unit
                }
            }
        }
    };
    Ok(crate::remote::wire::LifecycleResponseEnvelope::LifecycleV1(
        response,
    ))
}

// =========================================================================
// the embedded server (owns its lifetime — for the conformance factory)
// =========================================================================

/// A server bound to an ephemeral loopback port and owned by a client.
///
/// The conformance factory returns a `Box<dyn Storage>` with nowhere to park a
/// separate guard, so [`RemoteStorage`](crate::remote::RemoteStorage) keeps this
/// alive inside itself and shuts it down on `Drop` — which is what lets the
/// shared conformance suite run over the wire with `conformance.rs` untouched.
#[derive(Debug)]
pub(crate) struct EmbeddedServer {
    shutdown: Arc<AtomicBool>,
    addr: SocketAddr,
    handle: Option<JoinHandle<()>>,
}

impl EmbeddedServer {
    /// Binds `127.0.0.1:0`, spawns the accept loop over `backend` under the
    /// default policy, and returns a handle carrying the bound address.
    ///
    /// # Errors
    ///
    /// An [`io::Error`] if the loopback socket cannot be bound or the accept
    /// thread cannot be spawned.
    pub(crate) fn spawn(backend: Arc<dyn Storage>) -> io::Result<Self> {
        Self::spawn_with(backend, ServeConfig::default())
    }

    /// [`spawn`](Self::spawn) under an explicit policy, so a caller can serve a
    /// study — or a test can reach the connection cap — without waiting for
    /// [`DEFAULT_MAX_CONNECTIONS`] peers.
    ///
    /// # Errors
    ///
    /// An [`io::Error`] if the loopback socket cannot be bound or the accept
    /// thread cannot be spawned.
    pub(crate) fn spawn_with(backend: Arc<dyn Storage>, config: ServeConfig) -> io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let addr = listener.local_addr()?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&shutdown);
        let replay_cache = Arc::new(Mutex::new(ReplayCache::with_capacity(
            config.max_replay_entries,
        )));
        let handle = thread::Builder::new()
            .name("atune-embedded-serve".to_owned())
            .spawn(move || accept_loop(&listener, &backend, config, &flag, &replay_cache))?;
        Ok(Self {
            shutdown,
            addr,
            handle: Some(handle),
        })
    }

    /// The address the server is listening on.
    pub(crate) fn addr(&self) -> SocketAddr {
        self.addr
    }
}

impl Drop for EmbeddedServer {
    /// Stops the loop and waits for its handlers.
    ///
    /// What this guarantees: no handler is still *waiting on the network* when
    /// it returns, because the accept loop cuts every admitted socket on the
    /// way out instead of letting a stalled peer hold a thread for the full
    /// 300-second read timeout. What it does not: cancellation. A request
    /// already inside the wrapped [`Storage`] runs to completion — a backend
    /// interrupted mid-write is a corrupt study, which is far worse than a
    /// shutdown that waits for one call.
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        // Unblock the blocking `accept()` with one throwaway connection, then
        // join the accept thread (which cuts and joins its own workers).
        let _ = TcpStream::connect(self.addr);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// The accept loop both entry points share: admit or refuse, spawn a handler,
/// repeat until `shutdown` is set.
///
/// [`serve_with`] holds a flag nothing can set, so for it this is the forever
/// loop it has always been; the embedded server sets the flag and gets a stop
/// that neither leaks a thread nor waits on a peer that stopped answering.
fn accept_loop(
    listener: &TcpListener,
    backend: &Arc<dyn Storage>,
    config: ServeConfig,
    shutdown: &AtomicBool,
    replay_cache: &Arc<Mutex<ReplayCache>>,
) {
    let admission = Arc::new(Admission::with_capacity(config.max_connections));
    let mut desk: Option<RefusalDesk> = None;
    let mut workers: Vec<JoinHandle<()>> = Vec::new();
    loop {
        let (stream, peer) = match listener.accept() {
            Ok(accepted) => accepted,
            Err(_) if shutdown.load(Ordering::SeqCst) => break,
            // Shutdown-flag checked first (above); otherwise back off so an
            // `accept()` error (fd exhaustion) cannot spin the loop at 100% CPU.
            Err(err) => {
                tracing::error!(
                    target: "atune::remote",
                    error = %err,
                    event = "accept_failed",
                    "remote accept failed"
                );
                thread::sleep(ACCEPT_BACKOFF);
                continue;
            }
        };
        // The wake-up connection from `Drop`: stop before handling it.
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        // A finished handler's join handle is reaped here rather than kept for
        // the life of the process; live handlers are already bounded by the
        // admission table, but their handles would not be.
        workers.retain(|worker| !worker.is_finished());

        let Some(slot) = admission.admit(&stream) else {
            tracing::warn!(
                target: "atune::remote",
                peer = %peer,
                limit = config.max_connections,
                event = "connection_refused",
                "remote connection refused at the connection limit"
            );
            refuse_off_the_accept_loop(&mut desk, config.max_connections, stream);
            continue;
        };
        tracing::debug!(
            target: "atune::remote",
            peer = %peer,
            event = "connection_accepted",
            "remote connection accepted"
        );
        let backend = Arc::clone(backend);
        let replay_cache = Arc::clone(replay_cache);
        match thread::Builder::new()
            .name("atune-serve-conn".to_owned())
            .spawn(move || handle_connection(stream, backend.as_ref(), replay_cache, slot))
        {
            Ok(handle) => workers.push(handle),
            // `slot` moved into the closure that was never run, so the failed
            // spawn drops it and the capacity comes straight back.
            Err(err) => tracing::error!(
                target: "atune::remote",
                error = %err,
                event = "handler_spawn_failed",
                "cannot spawn remote handler thread"
            ),
        }
    }
    // Cut first, then join: a handler parked on a silent peer would otherwise
    // hold this thread for the full per-connection read timeout.
    admission.close_all();
    for worker in workers {
        let _ = worker.join();
    }
}

/// Refuses `stream` through the desk, spawning the desk on first use.
///
/// Lazily, because a server that never fills up should never pay for the
/// thread; if even that spawn fails the peer gets the plain close it would have
/// got before refusals existed, which is the same degradation as a full desk.
fn refuse_off_the_accept_loop(desk: &mut Option<RefusalDesk>, limit: usize, stream: TcpStream) {
    if desk.is_none() {
        match RefusalDesk::spawn(limit) {
            Ok(spawned) => *desk = Some(spawned),
            Err(err) => {
                tracing::error!(
                    target: "atune::remote",
                    error = %err,
                    event = "refusal_desk_spawn_failed",
                    "cannot spawn the remote refusal thread"
                );
                return;
            }
        }
    }
    if let Some(desk) = desk.as_ref() {
        desk.refuse(stream);
    }
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "focused remote decode and admission tests use direct assertions, and one of them \
              panics on purpose to prove the admission guard unwinds"
)]
mod tests {
    use super::{
        Admission, CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER, DEFAULT_MAX_CONNECTIONS,
        DEFAULT_MAX_REPLAY_ENTRIES, EmbeddedServer, LifecycleOperationId, Payload, ReplayCache,
        ReplayEntry, Request, ServeConfig, WireError, decode_request,
    };
    use super::{LifecycleRequestEnvelope, LifecycleV1Request, WireResult, dispatch};
    use crate::remote::RemoteStorage;
    use crate::remote::wire::LifecycleV1RequestEnvelope;
    use atune_core::error::{Error, Result};
    use atune_core::id::{StudyId, TrialId};
    use atune_core::space::{CatChoiceValue, CatChoices, Distribution, ParamSpec, SpaceSchema};
    use atune_core::storage::{Cursor, MemStorage, Scope, StateBlob, Storage};
    use atune_core::study::StudyConfig;
    use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
    use std::net::{TcpListener, TcpStream};
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    /// How long a test waits for a server thread to notice something.
    const SETTLE: Duration = Duration::from_secs(10);

    #[derive(Debug, Default)]
    struct NoLifecycleStorage;

    fn unsupported<T>() -> Result<T> {
        Err(Error::Unsupported(
            "test backend has no lifecycle".to_owned(),
        ))
    }

    impl Storage for NoLifecycleStorage {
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

        fn try_transition(
            &self,
            _trial: TrialId,
            _from: TrialState,
            _to: TrialState,
        ) -> Result<bool> {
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
            CatChoices::from_typed([("a", CatChoiceValue::String("a".to_owned()))]).unwrap();
        let space =
            SpaceSchema::new([ParamSpec::new("choice", Distribution::cat(choices)).unwrap()])
                .unwrap();
        let request = Request::CreateStudy {
            cfg: StudyConfig::new("categorical").with_space(space),
        };
        let cases = [
            (r#""version":1"#, r#""version":99"#),
            (r#""type":"string""#, r#""type":"future_scalar""#),
        ];
        for (old, newer) in cases {
            let json = serde_json::to_string(&request).unwrap().replace(old, newer);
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
        }

        assert!(matches!(decode_request(b"{}"), Err(WireError::Storage(_))));
    }

    #[test]
    fn lifecycle_dispatch_without_backend_capability_is_typed_unsupported() {
        let request = Request::Lifecycle {
            envelope: LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
                correlation: atune_core::telemetry::OperationId::NONE,
                operation_id: LifecycleOperationId::v1(1, 1),
                request: LifecycleV1Request::Observe { trial: 0 },
            }),
        };
        assert!(matches!(
            dispatch(&NoLifecycleStorage, true, request),
            WireResult::Err(WireError::Unsupported(_))
        ));
    }

    /// A loopback server over a real backend, under the policy a test picks.
    fn embedded(config: ServeConfig) -> EmbeddedServer {
        EmbeddedServer::spawn_with(Arc::new(MemStorage::new()), config)
            .expect("a loopback server binds")
    }

    /// A distinguishable ledger entry.
    fn replay_entry(sequence: u64) -> ReplayEntry {
        ReplayEntry {
            request: format!("{{\"sequence\":{sequence}}}").into_bytes(),
            response: WireResult::Ok(Payload::Bool(true)),
        }
    }

    #[test]
    fn a_client_over_the_connection_cap_is_refused_not_hung() {
        let server = embedded(ServeConfig::new().with_max_connections(1));
        let _admitted =
            RemoteStorage::connect(server.addr()).expect("the first client is admitted");

        let refused =
            RemoteStorage::connect(server.addr()).expect_err("the second is over the cap");

        // Not merely an error: the *typed* refusal, rather than the "server
        // closed during the handshake" a silent close would produce.
        assert!(
            matches!(&refused, Error::Storage(message) if message.contains("connection limit")),
            "a refused client must be told why: {refused:?}"
        );
    }

    #[test]
    fn an_admission_slot_is_released_when_its_connection_ends() {
        let server = embedded(ServeConfig::new().with_max_connections(1));
        let admitted = RemoteStorage::connect(server.addr()).expect("the first client is admitted");
        RemoteStorage::connect(server.addr()).expect_err("the cap is one");

        drop(admitted);

        // The handler learns of the closed socket on its own thread, so the
        // capacity comes back promptly rather than instantly.
        let deadline = Instant::now() + SETTLE;
        let readmitted = loop {
            match RemoteStorage::connect(server.addr()) {
                Ok(client) => break client,
                Err(err) => {
                    assert!(
                        Instant::now() < deadline,
                        "the freed slot was never re-admitted: {err}"
                    );
                    thread::sleep(Duration::from_millis(10));
                }
            }
        };
        drop(readmitted);
    }

    #[test]
    fn an_admission_slot_is_released_by_a_handler_that_panics() {
        let admission = Arc::new(Admission::with_capacity(1));
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("a loopback listener binds");
        let stream =
            TcpStream::connect(listener.local_addr().unwrap()).expect("the loopback dial succeeds");

        let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
            let _slot = admission.admit(&stream).expect("the only slot is free");
            assert_eq!(admission.in_use(), 1);
            panic!("a handler dies mid-request");
        }));

        assert!(outcome.is_err(), "the panic must have unwound");
        assert_eq!(
            admission.in_use(),
            0,
            "a handler that panics must not take its capacity with it"
        );
    }

    #[test]
    fn the_replay_ledger_evicts_its_oldest_entry_rather_than_growing_without_bound() {
        let mut cache = ReplayCache::with_capacity(2);
        for sequence in 1..=3 {
            cache.record(
                LifecycleOperationId::v1(7, sequence),
                replay_entry(sequence),
            );
        }

        assert_eq!(cache.len(), 2, "the ledger must honour its capacity");
        assert!(
            cache.lookup(&LifecycleOperationId::v1(7, 1)).is_none(),
            "the oldest record is the one eviction may afford to lose"
        );
        for sequence in 2..=3 {
            assert!(
                cache
                    .lookup(&LifecycleOperationId::v1(7, sequence))
                    .is_some(),
                "a recent record stays replayable"
            );
        }
    }

    #[test]
    fn a_zero_bound_is_raised_to_one_rather_than_serving_nobody() {
        let config = ServeConfig::new()
            .with_max_connections(0)
            .with_max_replay_entries(0);
        assert_eq!(config.max_connections(), 1);
        assert_eq!(config.max_replay_entries(), 1);
    }

    #[test]
    fn the_default_policy_serves_every_client_the_uncapped_loop_did() {
        let config = ServeConfig::default();
        assert_eq!(config.max_connections(), DEFAULT_MAX_CONNECTIONS);
        assert_eq!(config.max_replay_entries(), DEFAULT_MAX_REPLAY_ENTRIES);

        // The widest coverage this protocol has ever had drives six concurrent
        // clients; under the default policy none of them may learn that a cap
        // exists at all.
        let server = embedded(config);
        let clients: Vec<RemoteStorage> = (0..8)
            .map(|_| {
                RemoteStorage::connect(server.addr()).expect("a client under the cap connects")
            })
            .collect();
        for client in &clients {
            client
                .create_study(StudyConfig::new("default-policy"))
                .expect("an admitted client is served");
        }
    }
}
