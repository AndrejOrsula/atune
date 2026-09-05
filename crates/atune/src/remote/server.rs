//! The serve side: an accept loop, one thread per *admitted* connection,
//! dispatching each request to the wrapped [`Storage`].
//!
//! Connections share only the wrapped `Arc<dyn Storage>` plus replay and
//! immutable page-session metadata whose encoded-size accounting is bounded.
//! The backend itself resolves every race
//! (`try_transition`, contiguous numbering), exactly as it does for in-process
//! workers. A connection is a strict read-request → dispatch → write-response
//! loop over newline-delimited JSON, opened by a version handshake.
//!
//! Three things a peer could otherwise grow without bound are capped here,
//! all through [`ServeConfig`]: the number of live connections (and therefore
//! threads, and therefore in-flight response buffers), the ledger of completed
//! lifecycle mutations kept for replay, and the immutable page sessions held
//! while reads are walked. The byte limits account for encoded payloads; map,
//! vector, allocator, framing, and backend/materialization overhead remains
//! outside those accounting fields. Over the connection cap the server refuses
//! *loudly*
//! — one small typed frame the client surfaces as an ordinary [`Error`] —
//! rather than queueing the peer somewhere it cannot see.

use crate::remote::wire::{
    ClientHello, ClientRole, FrameSeq, HANDSHAKE_TIMEOUT, LifecycleAttempt, LifecycleCapability,
    LifecycleOperationId, LifecycleRequestEnvelope, LifecycleStateWriteRepr, LifecycleV1Request,
    LifecycleV1Response, MAX_FRAME_BYTES, PAGE_ITEM_TOO_LARGE_PREFIX, PageToken, Payload,
    REQUEST_ID_UNKNOWN, Request, RequestEnvelope, ResponseEnvelopeRef, SEQ_UNKNOWN, ServerHello,
    SnapshotPageRepr, SnapshotRequestRepr, WIRE_VERSION, WireError, WireF64, WireResult,
    batch_from_repr, chunk_trial, encoded_len, is_page_item_too_large, lifecycle_batch_from_repr,
    read_frame, read_frame_with_deadline, set_io_deadline, set_io_timeouts, write_frame,
    write_frame_with_deadline, write_response,
};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest, RenewRequest,
    ReserveAndCreateRequest, SnapshotRequest, Storage, StorageSnapshot, TerminalRequest,
};
use atune_core::telemetry::{Metric, OperationId, Outcome, record};
use std::collections::{HashMap, VecDeque};
use std::io::{self, BufReader};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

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
/// an answer, up to one encoded page budget (4 MiB) plus framing and container
/// overhead — so the number is a concurrency policy with an encoded-buffer
/// accounting implication, not a total process-memory bound. 128 is far above
/// the shape this protocol targets (tens of workers sharing one study; the
/// widest existing coverage drives six) and far below the point where accepts
/// turn into threads until the process dies.
pub const DEFAULT_MAX_CONNECTIONS: usize = 128;

/// How many completed lifecycle mutations one server remembers for replay
/// unless configured otherwise. Reaching it evicts the oldest entry; a later
/// replay of that operation fails closed instead of re-executing it.
pub const DEFAULT_MAX_REPLAY_ENTRIES: usize = 4096;

/// How many encoded request/response bytes of completed lifecycle replay
/// entries are accounted for by default. A response larger than this cap is
/// never cached, so a replay after response loss fails closed instead of
/// growing the replay ledger without an encoded-size bound. Container and
/// allocator overhead is not included in this accounting value.
pub const DEFAULT_MAX_REPLAY_BYTES: usize = 16 * 1024 * 1024;

/// How many encoded bytes of immutable read sessions a server accounts for by
/// default. Container and allocator overhead is not included in this value.
///
/// A trial larger than this encoded accounting bound is refused as an oversize
/// snapshot. The value is intentionally above the transport frame cap so the
/// existing large-trial paging contract remains usable while still making the
/// server's accounted-for read state finite and inspectable.
pub const DEFAULT_MAX_PAGE_SESSION_BYTES: usize = 128 * 1024 * 1024;

/// How many immutable read sessions a server retains by default.
pub const DEFAULT_MAX_PAGE_SESSION_ENTRIES: usize = 256;

/// How long an idle immutable read session remains available.
pub const DEFAULT_PAGE_SESSION_TTL: Duration = Duration::from_secs(300);

/// A bounded number of whole-read restarts the client may perform after page
/// eviction or expiry.
pub(crate) const MAX_PAGE_RESTARTS: usize = 1;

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

static NEXT_SERVER_INCARNATION: AtomicU64 = AtomicU64::new(1);

fn new_server_incarnation() -> u64 {
    let ordinal = NEXT_SERVER_INCARNATION.fetch_add(1, Ordering::Relaxed);
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            duration.as_secs().rotate_left(23) ^ u64::from(duration.subsec_nanos())
        });
    (timestamp ^ ordinal.rotate_left(41) ^ u64::from(std::process::id())).max(1)
}

/// What one [`serve_with`] loop is allowed to hold open.
///
/// Every field bounds something a peer would otherwise size. The defaults are
/// exactly what [`serve`] applies. They are resource policy, not
/// authentication; deploy non-loopback listeners only behind a private VPN
/// plus firewall/cloud/network ACL, or behind an mTLS proxy.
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
    max_replay_bytes: usize,
    max_page_session_entries: usize,
    max_page_session_bytes: usize,
    page_session_ttl: Duration,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            max_connections: DEFAULT_MAX_CONNECTIONS,
            max_replay_entries: DEFAULT_MAX_REPLAY_ENTRIES,
            max_replay_bytes: DEFAULT_MAX_REPLAY_BYTES,
            max_page_session_entries: DEFAULT_MAX_PAGE_SESSION_ENTRIES,
            max_page_session_bytes: DEFAULT_MAX_PAGE_SESSION_BYTES,
            page_session_ttl: DEFAULT_PAGE_SESSION_TTL,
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

    /// Caps encoded request/response bytes accounted for by completed
    /// lifecycle replay entries. Ledger/container overhead is separate.
    #[must_use]
    pub fn with_max_replay_bytes(mut self, max_replay_bytes: usize) -> Self {
        self.max_replay_bytes = max_replay_bytes.max(1);
        self
    }

    /// Caps the number of immutable trial/sync page sessions retained.
    #[must_use]
    pub fn with_max_page_session_entries(mut self, entries: usize) -> Self {
        self.max_page_session_entries = entries.max(1);
        self
    }

    /// Caps encoded bytes accounted for by immutable trial/sync page sessions.
    /// Session/container overhead and the backend's materialized result are
    /// separate allocations.
    #[must_use]
    pub fn with_max_page_session_bytes(mut self, bytes: usize) -> Self {
        self.max_page_session_bytes = bytes.max(1);
        self
    }

    /// Sets the idle lifetime of an immutable page session.
    #[must_use]
    pub fn with_page_session_ttl(mut self, ttl: Duration) -> Self {
        self.page_session_ttl = ttl;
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

    /// How many encoded request/response bytes of completed lifecycle results
    /// this policy accounts for. Container overhead is separate.
    #[must_use]
    pub fn max_replay_bytes(self) -> usize {
        self.max_replay_bytes
    }

    /// How many immutable page sessions this policy retains.
    #[must_use]
    pub fn max_page_session_entries(self) -> usize {
        self.max_page_session_entries
    }

    /// How many encoded bytes of page sessions this policy accounts for.
    /// Container overhead is separate.
    #[must_use]
    pub fn max_page_session_bytes(self) -> usize {
        self.max_page_session_bytes
    }

    /// How long an idle page session remains available.
    #[must_use]
    pub fn page_session_ttl(self) -> Duration {
        self.page_session_ttl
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
        server_incarnation: 0,
        role: ClientRole::Writer,
        page_tokens: false,
    };
    let _ = write_frame(stream, &hello);
}

/// Completed V1 lifecycle mutations, shared by every connection a server
/// accepts: a client that lost a response reconnects and replays the exact
/// request, and gets the recorded answer instead of a second reservation.
///
/// # Invariants
///
/// The ledger holds at most `capacity` entries and accounts for at most
/// `byte_capacity` encoded request/response bytes; recording the next one
/// evicts oldest entries until both policy bounds hold. Map, allocator, and
/// response-container overhead is separate. An evicted operation is not a
/// cache miss: a replay is refused with a typed unavailable result rather than
/// re-executing a mutation. Durable receipts are intentionally deferred, so
/// restart-safe replay is not promised.
#[derive(Debug, Clone)]
struct ReplayEntry {
    request: Vec<u8>,
    response: WireResult,
    /// Encoded request/response bytes counted against the replay policy;
    /// container and allocator overhead is not represented here.
    bytes: usize,
}

impl ReplayEntry {
    /// Builds one ledger entry and measures it before the coordinator lock is
    /// acquired. Response serialization can be large, so keeping it outside
    /// metadata coordination preserves progress for unrelated operations.
    fn new(request: Vec<u8>, response: WireResult) -> Self {
        let bytes = request
            .len()
            .saturating_add(encoded_len(&response).unwrap_or(usize::MAX));
        Self {
            request,
            response,
            bytes,
        }
    }
}

#[derive(Debug)]
struct ReplayCache {
    entries: HashMap<LifecycleOperationId, ReplayEntry>,
    /// Record order, oldest first — the eviction order above.
    order: VecDeque<LifecycleOperationId>,
    capacity: usize,
    byte_capacity: usize,
    bytes: usize,
}

impl ReplayCache {
    /// An empty ledger holding at most `capacity` completed mutations and
    /// accounting for `byte_capacity` encoded request/response bytes.
    fn with_limits(capacity: usize, byte_capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            capacity: capacity.max(1),
            byte_capacity: byte_capacity.max(1),
            bytes: 0,
        }
    }

    /// The recorded outcome of `operation`, if it is still remembered.
    fn lookup(&self, operation: &LifecycleOperationId) -> Option<&ReplayEntry> {
        self.entries.get(operation)
    }

    /// Records a completed mutation, evicting oldest entries until both caps
    /// hold. An entry larger than the byte cap is deliberately not retained;
    /// a later replay is safely unavailable rather than silently re-executed.
    fn record(&mut self, operation: LifecycleOperationId, entry: ReplayEntry) {
        if entry.bytes > self.byte_capacity {
            return;
        }
        if let Some(previous) = self.entries.remove(&operation) {
            self.bytes = self.bytes.saturating_sub(previous.bytes);
            self.order.retain(|key| key != &operation);
        }
        self.bytes = self.bytes.saturating_add(entry.bytes);
        self.entries.insert(operation, entry);
        self.order.push_back(operation);
        while self.order.len() > self.capacity || self.bytes > self.byte_capacity {
            let Some(evicted) = self.order.pop_front() else {
                break;
            };
            if let Some(entry) = self.entries.remove(&evicted) {
                self.bytes = self.bytes.saturating_sub(entry.bytes);
                record(
                    Metric::RemoteReplayEviction,
                    Outcome::Ok,
                    1,
                    evicted.telemetry_operation(),
                );
                tracing::debug!(
                    target: "atune::remote",
                    event = "replay_eviction",
                    reason = "completed_ledger_bound",
                    operation = evicted.telemetry_operation().get(),
                    entries = self.entries.len() as u64,
                    bytes = self.bytes as u64,
                    "remote lifecycle replay entry evicted"
                );
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn bytes(&self) -> usize {
        self.bytes
    }
}

#[derive(Debug)]
struct InFlight {
    request: Vec<u8>,
    result: Mutex<Option<WireResult>>,
    ready: Condvar,
}

impl InFlight {
    fn new(request: Vec<u8>) -> Self {
        Self {
            request,
            result: Mutex::new(None),
            ready: Condvar::new(),
        }
    }

    fn wait(&self) -> WireResult {
        let mut result = self.result.lock().unwrap_or_else(PoisonError::into_inner);
        while result.is_none() {
            result = self
                .ready
                .wait(result)
                .unwrap_or_else(PoisonError::into_inner);
        }
        result.as_ref().cloned().unwrap_or_else(|| {
            WireResult::Err(WireError::Storage(
                "remote lifecycle waiter was notified without a result".to_owned(),
            ))
        })
    }

    fn finish(&self, response: WireResult) {
        let mut result = self.result.lock().unwrap_or_else(PoisonError::into_inner);
        *result = Some(response);
        self.ready.notify_all();
    }
}

#[derive(Debug)]
struct ReplayCoordinator {
    state: Mutex<ReplayState>,
}

#[derive(Debug)]
struct ReplayState {
    completed: ReplayCache,
    inflight: HashMap<LifecycleOperationId, Arc<InFlight>>,
}

#[derive(Debug)]
enum ReplayDecision {
    Return(Box<WireResult>),
    Wait(Arc<InFlight>),
    Execute(Arc<InFlight>),
}

impl ReplayCoordinator {
    fn with_limits(entries: usize, bytes: usize) -> Self {
        Self {
            state: Mutex::new(ReplayState {
                completed: ReplayCache::with_limits(entries, bytes),
                inflight: HashMap::new(),
            }),
        }
    }

    fn decide(
        &self,
        operation: LifecycleOperationId,
        request: Vec<u8>,
        attempt: LifecycleAttempt,
    ) -> ReplayDecision {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = state.completed.lookup(&operation) {
            if entry.request == request {
                return ReplayDecision::Return(Box::new(entry.response.clone()));
            }
            return ReplayDecision::Return(Box::new(WireResult::Err(WireError::Conflict(
                "lifecycle operation id was reused with a different request".to_owned(),
            ))));
        }
        if let Some(inflight) = state.inflight.get(&operation) {
            if inflight.request == request {
                return ReplayDecision::Wait(Arc::clone(inflight));
            }
            return ReplayDecision::Return(Box::new(WireResult::Err(WireError::Conflict(
                "lifecycle operation id was reused with a different request".to_owned(),
            ))));
        }
        if matches!(attempt, LifecycleAttempt::Replay) {
            return ReplayDecision::Return(Box::new(WireResult::Err(WireError::ReplayUnavailable(
                "operation result was evicted, expired, or belongs to another server incarnation"
                    .to_owned(),
            ))));
        }
        let inflight = Arc::new(InFlight::new(request));
        state.inflight.insert(operation, Arc::clone(&inflight));
        ReplayDecision::Execute(inflight)
    }

    fn finish(
        &self,
        operation: LifecycleOperationId,
        inflight: &Arc<InFlight>,
        request: Vec<u8>,
        response: WireResult,
    ) {
        let entry = ReplayEntry::new(request, response.clone());
        // Replay-cache diagnostics are tracing callbacks and therefore
        // application code. Finish the metadata update under a panic guard,
        // wake the waiter unconditionally, then preserve the callback's panic
        // policy by resuming it after the in-flight result is visible.
        let recording = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.inflight.remove(&operation);
            state.completed.record(operation, entry);
        }));
        inflight.finish(response);
        if let Err(payload) = recording {
            std::panic::resume_unwind(payload);
        }
    }

    #[cfg(test)]
    fn cache_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .completed
            .len()
    }
}

/// One immutable read snapshot retained while a client walks its pages.
#[derive(Debug)]
enum PageSessionData {
    /// A trial read, including all intermediate reports.
    Trial {
        trial: atune_core::trial::FrozenTrial,
        limit: crate::remote::wire::PageLimit,
    },
    /// A sync feed materialized at one backend read epoch. `active` identifies
    /// a trial whose intermediate window is currently being completed through
    /// the same token; this avoids duplicating the trial in a second cache
    /// entry.
    Sync {
        study: StudyId,
        start_cursor: atune_core::storage::Cursor,
        limit: crate::remote::wire::PageLimit,
        deltas: Vec<atune_core::trial::TrialDelta>,
        cursor: atune_core::storage::Cursor,
        resume_cursor: atune_core::storage::Cursor,
        next: usize,
        active: Option<usize>,
    },
    /// A canonical storage snapshot. `active` identifies a trial delta whose
    /// intermediate reports are being completed through `GetTrial` before the
    /// next snapshot page can advance.
    Snapshot {
        snapshot: StorageSnapshot,
        start_cursor: atune_core::storage::Cursor,
        request: SnapshotRequestRepr,
        limit: crate::remote::wire::PageLimit,
        /// Stable key index for side-state paging. Looking up each key in the
        /// retained B-tree is logarithmic; repeatedly calling `nth` on the
        /// map would make a multi-page walk quadratic in the number of slots.
        state_scopes: Vec<atune_core::storage::Scope>,
        next_delta: usize,
        active: Option<usize>,
        next_state: usize,
        next_outbox: usize,
    },
}

#[derive(Debug)]
struct PageSession {
    data: PageSessionData,
    /// Encoded session bytes counted against the page-session policy;
    /// container and allocator overhead is not represented here.
    bytes: usize,
    touched: Instant,
}

/// Bounded, expiring page-session cache.
#[derive(Debug)]
struct PageSessionCache {
    sessions: HashMap<PageToken, PageSession>,
    order: VecDeque<PageToken>,
    bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    ttl: Duration,
    incarnation: u64,
    next_sequence: u64,
}

impl PageSessionCache {
    fn with_limits(incarnation: u64, max_entries: usize, max_bytes: usize, ttl: Duration) -> Self {
        Self {
            sessions: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            ttl,
            incarnation,
            next_sequence: 1,
        }
    }

    fn insert(&mut self, data: PageSessionData, bytes: usize) -> Result<PageToken> {
        if bytes > self.max_bytes {
            return Err(Error::Storage(format!(
                "remote page session exceeds the {}-byte encoded accounting bound",
                self.max_bytes
            )));
        }
        self.expire();
        let sequence = self.next_sequence;
        self.next_sequence = sequence.checked_add(1).ok_or_else(|| {
            Error::Storage("remote page session token space is exhausted".to_owned())
        })?;
        let token = PageToken::new(self.incarnation, sequence);
        self.bytes = self.bytes.saturating_add(bytes);
        self.sessions.insert(
            token,
            PageSession {
                data,
                bytes,
                touched: Instant::now(),
            },
        );
        self.order.push_back(token);
        while self.order.len() > self.max_entries || self.bytes > self.max_bytes {
            let Some(evicted) = self.order.pop_front() else {
                break;
            };
            if let Some(session) = self.sessions.remove(&evicted) {
                self.bytes = self.bytes.saturating_sub(session.bytes);
            }
        }
        Ok(token)
    }

    fn expire(&mut self) {
        let now = Instant::now();
        let ttl = self.ttl;
        let expired: Vec<PageToken> = self
            .sessions
            .iter()
            .filter_map(|(token, session)| {
                (now.saturating_duration_since(session.touched) >= ttl).then_some(*token)
            })
            .collect();
        for token in expired {
            self.remove(token);
        }
    }

    fn remove(&mut self, token: PageToken) -> Option<PageSession> {
        self.order.retain(|candidate| candidate != &token);
        let session = self.sessions.remove(&token);
        if let Some(session) = &session {
            self.bytes = self.bytes.saturating_sub(session.bytes);
        }
        session
    }

    fn get_mut(&mut self, token: PageToken) -> Result<&mut PageSession> {
        if token.server_incarnation != self.incarnation {
            return Err(Error::Storage(
                "remote page session belongs to another server incarnation".to_owned(),
            ));
        }
        self.expire();
        let session = self.sessions.get_mut(&token).ok_or_else(|| {
            Error::Storage(
                "remote page session expired or was evicted; restart the read".to_owned(),
            )
        })?;
        session.touched = Instant::now();
        Ok(session)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.sessions.len()
    }

    #[cfg(test)]
    fn bytes(&self) -> usize {
        self.bytes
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
    let replay = Arc::new(ReplayCoordinator::with_limits(
        config.max_replay_entries,
        config.max_replay_bytes,
    ));
    let incarnation = new_server_incarnation();
    let page_sessions = Arc::new(Mutex::new(PageSessionCache::with_limits(
        incarnation,
        config.max_page_session_entries,
        config.max_page_session_bytes,
        config.page_session_ttl,
    )));
    let shutdown = AtomicBool::new(false);
    // Nothing outside this frame can reach the flag, so the loop below cannot
    // return; this is how that reaches the type system, not a retry.
    loop {
        accept_loop(
            &listener,
            &storage,
            config,
            &shutdown,
            &replay,
            &page_sessions,
            incarnation,
        );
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
    replay: Arc<ReplayCoordinator>,
    page_sessions: Arc<Mutex<PageSessionCache>>,
    incarnation: u64,
    _slot: ConnectionSlot,
) {
    let _ = stream.set_nodelay(true);
    // A partitioned or stalled peer must not pin this handler thread forever: a
    // read that times out returns an error below, the thread returns, and the
    // connection frees itself (FIX C).
    set_io_timeouts(&stream);
    let mut reader = BufReader::new(stream);
    let Some(capabilities) = handshake(
        &mut reader,
        backend.trial_lifecycle().is_some(),
        incarnation,
    ) else {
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
                // The frame never parsed, so its number is unknown and the
                // answer says so. The connection closes on the next line
                // either way, and the client poisons on the unknown number —
                // the correct verdict for a stream this far gone — while
                // still reporting the reason this frame carries rather than
                // the number it does not.
                let response =
                    WireResult::Err(WireError::Storage(format!("bad request frame: {err}")));
                let _ = write_frame(
                    reader.get_ref(),
                    &ResponseEnvelopeRef {
                        seq: SEQ_UNKNOWN,
                        request_id: REQUEST_ID_UNKNOWN,
                        result: &response,
                    },
                );
                break;
            }
        };
        // A malformed *body* (valid frame, bad JSON) is a clean error response;
        // the framing is intact, so the connection stays usable.
        let (seq, request_id, response) = match decode_request(&bytes) {
            Ok(RequestEnvelope {
                seq,
                request_id,
                request,
            }) => {
                let method = request.method();
                let started = Instant::now();
                let response = dispatch_with_replay(
                    backend,
                    capabilities.lifecycle_v1,
                    request,
                    capabilities.role,
                    &replay,
                    &page_sessions,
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
                (seq, request_id, response)
            }
            // The envelope may still have parsed even though the request inside
            // it did not, so the number is recovered from the same bytes: this
            // call fails, the next one succeeds, and the stream stays aligned.
            Err(error) => (
                recover_seq(&bytes),
                recover_request_id(&bytes),
                WireResult::Err(error),
            ),
        };
        // `write_response` caps the write: an over-cap `Sync`/`GetTrial` snapshot
        // is replaced by a small aligned error frame instead of a giant one that
        // would desync the client (FIX A).
        if let Err(err) = write_response(reader.get_ref(), seq, request_id, &response) {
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
fn decode_request(bytes: &[u8]) -> core::result::Result<RequestEnvelope, WireError> {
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
fn recover_seq(bytes: &[u8]) -> u64 {
    serde_json::from_slice::<FrameSeq>(bytes).map_or(SEQ_UNKNOWN, |frame| frame.seq)
}

/// Recovers the v5 request id from a frame whose body did not parse. Missing
/// ids are reported as unknown; the client then poisons the connection rather
/// than treating a pre-v5 or truncated envelope as an answer to a live call.
fn recover_request_id(bytes: &[u8]) -> u64 {
    serde_json::from_slice::<FrameSeq>(bytes).map_or(REQUEST_ID_UNKNOWN, |frame| frame.request_id)
}

/// Exchanges the version handshake. Returns `true` if the client's version was
/// accepted and the request loop should proceed.
#[derive(Debug, Clone, Copy)]
struct NegotiatedCapabilities {
    lifecycle_v1: bool,
    role: ClientRole,
}

/// Exchanges the version handshake and negotiates the optional lifecycle
/// capability. Missing lifecycle fields are deliberately accepted for old
/// peers; an advertised unknown version fails closed with a typed error.
fn handshake(
    reader: &mut BufReader<TcpStream>,
    backend_has_lifecycle: bool,
    incarnation: u64,
) -> Option<NegotiatedCapabilities> {
    let deadline = Instant::now() + HANDSHAKE_TIMEOUT;
    set_io_deadline(reader.get_ref(), deadline);
    let Ok(Some(bytes)) = read_frame_with_deadline(reader, MAX_FRAME_BYTES, deadline) else {
        return None;
    };
    set_io_deadline(reader.get_ref(), deadline);
    let Ok(client) = serde_json::from_slice::<ClientHello>(&bytes) else {
        let hello = ServerHello {
            atune_wire: WIRE_VERSION,
            accepted: false,
            lifecycle: None,
            error: None,
            server_incarnation: incarnation,
            role: ClientRole::Writer,
            page_tokens: false,
        };
        set_io_deadline(reader.get_ref(), deadline);
        let _ = write_frame_with_deadline(reader.get_ref(), &hello, deadline);
        return None;
    };
    if client.atune_wire != WIRE_VERSION {
        let hello = ServerHello {
            atune_wire: WIRE_VERSION,
            accepted: false,
            lifecycle: None,
            error: None,
            server_incarnation: incarnation,
            role: ClientRole::Writer,
            page_tokens: false,
        };
        set_io_deadline(reader.get_ref(), deadline);
        if write_frame_with_deadline(reader.get_ref(), &hello, deadline).is_err() {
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
            server_incarnation: incarnation,
            role: ClientRole::Writer,
            page_tokens: false,
        };
        set_io_deadline(reader.get_ref(), deadline);
        if write_frame_with_deadline(reader.get_ref(), &hello, deadline).is_err() {
            return None;
        }
        return None;
    }

    let lifecycle = backend_has_lifecycle.then_some(LifecycleCapability::CURRENT);
    let negotiated = lifecycle.is_some() && client.lifecycle.is_some();
    let hello = ServerHello {
        atune_wire: WIRE_VERSION,
        accepted: true,
        lifecycle,
        error: None,
        server_incarnation: incarnation,
        role: client.role,
        page_tokens: true,
    };
    set_io_deadline(reader.get_ref(), deadline);
    if write_frame_with_deadline(reader.get_ref(), &hello, deadline).is_err() {
        return None;
    }
    set_io_timeouts(reader.get_ref());
    Some(NegotiatedCapabilities {
        lifecycle_v1: negotiated,
        role: client.role,
    })
}

/// Dispatches one request to the backend and wraps the outcome for the wire.
#[cfg_attr(not(test), allow(dead_code))]
fn dispatch(backend: &dyn Storage, lifecycle_v1: bool, request: Request) -> WireResult {
    match execute(backend, lifecycle_v1, ClientRole::Writer, None, request) {
        Ok(payload) => WireResult::Ok(payload),
        Err(err) => WireResult::Err(WireError::from_error(&err)),
    }
}

/// Dispatches one request with V1 replay protection. Metadata coordination is
/// short and backend work runs outside its lock, so unrelated operations can
/// progress while one operation is in flight.
fn dispatch_with_replay(
    backend: &dyn Storage,
    lifecycle_v1: bool,
    request: Request,
    role: ClientRole,
    replay: &ReplayCoordinator,
    page_sessions: &Mutex<PageSessionCache>,
) -> WireResult {
    if !role.allows_mutation() && request.is_mutation() {
        return WireResult::Err(WireError::ObserverReadOnly);
    }
    let Some((operation_id, is_mutation, attempt)) = request.lifecycle_operation() else {
        return match execute(backend, lifecycle_v1, role, Some(page_sessions), request) {
            Ok(payload) => WireResult::Ok(payload),
            Err(err) => WireResult::Err(WireError::from_error(&err)),
        };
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
        return match execute(backend, lifecycle_v1, role, Some(page_sessions), request) {
            Ok(payload) => WireResult::Ok(payload),
            Err(err) => WireResult::Err(WireError::from_error(&err)),
        };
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
    match replay.decide(operation_id, canonical_request.clone(), attempt) {
        ReplayDecision::Return(response) => *response,
        ReplayDecision::Wait(inflight) => inflight.wait(),
        ReplayDecision::Execute(inflight) => {
            // A backend is outside this module's panic policy. Keep the
            // unwind at the replay boundary so the in-flight ledger entry is
            // always completed and same-operation waiters cannot deadlock.
            // The panic hook still observes the original panic; this catch
            // only turns the network-facing operation into a typed failure.
            let response = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                execute(backend, lifecycle_v1, role, Some(page_sessions), request)
            })) {
                Ok(Ok(payload)) => WireResult::Ok(payload),
                Ok(Err(err)) => WireResult::Err(WireError::from_error(&err)),
                Err(_) => {
                    let response = WireResult::Err(WireError::Storage(
                        "remote lifecycle backend panicked during the operation".to_owned(),
                    ));
                    // Complete the replay entry before reporting the panic.
                    // A subscriber is application code and may itself panic;
                    // it must never strand same-operation waiters while trying
                    // to render this diagnostic.
                    replay.finish(
                        operation_id,
                        &inflight,
                        canonical_request.clone(),
                        response.clone(),
                    );
                    tracing::error!(
                        target: "atune::remote",
                        event = "lifecycle_backend_panic",
                        "remote lifecycle backend panicked"
                    );
                    return response;
                }
            };
            replay.finish(operation_id, &inflight, canonical_request, response.clone());
            response
        }
    }
}

/// Canonical semantic request bytes used as the operation digest. The replay
/// attempt marker, transport sequence and envelope correlation are metadata;
/// the lifecycle request body is the identity whose reuse must be rejected.
fn lifecycle_digest(request: &Request) -> core::result::Result<Vec<u8>, WireError> {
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

/// Keeps an item-size refusal typed all the way to the client. Other sizing
/// failures retain the broader diagnostic context used by the server.
fn page_sizing_error(error: &io::Error) -> Error {
    if is_page_item_too_large(error) {
        Error::Storage(error.to_string())
    } else {
        Error::Storage(format!("remote page sizing failed: {error}"))
    }
}

fn page_item_error(kind: &str, item_bytes: usize, budget: usize) -> Error {
    Error::Storage(format!(
        "{PAGE_ITEM_TOO_LARGE_PREFIX}: {kind} is {item_bytes} encoded bytes, page budget is {budget}"
    ))
}

/// Measures every component retained by one canonical snapshot session. The
/// backend has already materialized the revision; this second pass controls
/// how much of that revision the server is willing to retain for a paged
/// client, without allocating one encoded monolith just to measure it.
fn snapshot_session_bytes(snapshot: &StorageSnapshot) -> Result<usize> {
    let mut bytes = encoded_len(&snapshot.cursor())
        .map_err(|err| Error::Storage(format!("remote page session sizing failed: {err}")))?;
    for delta in snapshot.deltas() {
        let repr = crate::remote::wire::TrialDeltaRepr::from(delta.clone());
        bytes = bytes.saturating_add(
            encoded_len(&repr)
                .map_err(|err| Error::Storage(format!("remote page session sizing failed: {err}")))?
                .saturating_add(1),
        );
    }
    for (scope, blob) in snapshot.states() {
        bytes = bytes.saturating_add(
            encoded_len(&(scope, blob))
                .map_err(|err| Error::Storage(format!("remote page session sizing failed: {err}")))?
                .saturating_add(1),
        );
    }
    for outbox in snapshot.outboxes() {
        let repr = crate::remote::wire::LifecycleOutboxRecordRepr::from(outbox.clone());
        bytes = bytes.saturating_add(
            encoded_len(&repr)
                .map_err(|err| Error::Storage(format!("remote page session sizing failed: {err}")))?
                .saturating_add(1),
        );
    }
    Ok(bytes)
}

/// Materializes and serves one page of a canonical storage snapshot. All
/// deltas, requested state, and outbox records come from the one backend
/// `read_snapshot` call retained in the page session. A follow-up `GetTrial`
/// uses the same token while a delta's report history is split.
#[allow(
    clippy::too_many_lines,
    reason = "the page builder keeps one bounded accounting path for deltas, state, and outbox"
)]
fn page_snapshot(
    backend: &dyn Storage,
    sessions: &Mutex<PageSessionCache>,
    request: &SnapshotRequestRepr,
    limit: crate::remote::wire::PageLimit,
    token: Option<PageToken>,
) -> Result<Payload> {
    let request_repr = request.clone();
    let token = if let Some(token) = token {
        token
    } else {
        let request: SnapshotRequest = request_repr.clone().into();
        let start_cursor = request.cursor();
        let snapshot = backend.read_snapshot(&request)?;
        let state_scopes = snapshot.states().keys().cloned().collect();
        let bytes = snapshot_session_bytes(&snapshot)?;
        if snapshot.deltas().is_empty()
            && snapshot.states().is_empty()
            && snapshot.outboxes().is_empty()
        {
            return Ok(Payload::Snapshot(SnapshotPageRepr {
                deltas: Vec::new(),
                cursor: snapshot.cursor(),
                states: Vec::new(),
                outboxes: Vec::new(),
                consistency: snapshot.consistency().into(),
                more: false,
                session: None,
            }));
        }
        sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                PageSessionData::Snapshot {
                    snapshot,
                    start_cursor,
                    request: request_repr.clone(),
                    limit,
                    state_scopes,
                    next_delta: 0,
                    active: None,
                    next_state: 0,
                    next_outbox: 0,
                },
                bytes,
            )?
    };

    let mut sessions = sessions.lock().unwrap_or_else(PoisonError::into_inner);
    let session = sessions.get_mut(token)?;
    let PageSessionData::Snapshot {
        snapshot,
        start_cursor,
        request: session_request,
        limit: session_limit,
        state_scopes,
        next_delta,
        active,
        next_state,
        next_outbox,
    } = &mut session.data
    else {
        return Err(Error::Conflict(
            "remote page token is not for a storage snapshot".to_owned(),
        ));
    };
    if *session_request != request_repr || *session_limit != limit {
        return Err(Error::Conflict(
            "remote snapshot page token was used with a different request or page limit".to_owned(),
        ));
    }
    if active.is_some() {
        return Err(Error::Conflict(
            "remote snapshot page has an incomplete trial; finish its chunk first".to_owned(),
        ));
    }

    let budget = limit.budget();
    let max_trials = limit.trials();
    let mut used = 0_usize;
    let mut deltas = Vec::new();
    let mut last_seq = None;
    while *next_delta < snapshot.deltas().len() && (max_trials == 0 || deltas.len() < max_trials) {
        if !deltas.is_empty() && used >= budget {
            break;
        }
        let delta = &snapshot.deltas()[*next_delta];
        let (mut chunk, measured) = match chunk_trial(delta.trial.clone(), 0, limit, budget) {
            Ok(result) => result,
            Err(error) if !deltas.is_empty() && is_page_item_too_large(&error) => break,
            Err(error) => return Err(page_sizing_error(&error)),
        };
        if !deltas.is_empty() && used.saturating_add(measured) > budget {
            break;
        }
        let incomplete = !chunk.is_complete();
        if incomplete {
            chunk.session = Some(token);
            *active = Some(*next_delta);
        }
        used = used.saturating_add(measured);
        last_seq = Some(delta.seq);
        deltas.push(crate::remote::wire::TrialDeltaChunkRepr {
            seq: delta.seq,
            chunk,
        });
        *next_delta += 1;
        if incomplete {
            break;
        }
    }

    // Side state is finite in the backend contract, but a study can request
    // many named slots. Include it in the same byte budget and continue it on
    // later pages so one response never grows with the selector set.
    let state_start = *next_state;
    let outbox_start = *next_outbox;
    if active.is_none() && (max_trials == 0 || deltas.len() < max_trials) {
        while *next_state < state_scopes.len() {
            let scope = &state_scopes[*next_state];
            let Some(blob) = snapshot.states().get(scope) else {
                break;
            };
            let entry_bytes = encoded_len(&(scope, blob))
                .map_err(|err| Error::Storage(format!("remote page sizing failed: {err}")))?
                .saturating_add(1);
            let page_has_item =
                !deltas.is_empty() || *next_state > state_start || *next_outbox > outbox_start;
            if entry_bytes > budget {
                if page_has_item {
                    break;
                }
                return Err(page_item_error("snapshot state", entry_bytes, budget));
            }
            if page_has_item && used.saturating_add(entry_bytes) > budget {
                break;
            }
            used = used.saturating_add(entry_bytes);
            *next_state += 1;
        }
        let outboxes = snapshot.outboxes();
        while *next_outbox < outboxes.len() {
            let entry = &outboxes[*next_outbox];
            let repr = crate::remote::wire::LifecycleOutboxRecordRepr::from(entry.clone());
            let entry_bytes = encoded_len(&repr)
                .map_err(|err| Error::Storage(format!("remote page sizing failed: {err}")))?
                .saturating_add(1);
            let page_has_item =
                !deltas.is_empty() || *next_state > state_start || *next_outbox > outbox_start;
            if entry_bytes > budget {
                if page_has_item {
                    break;
                }
                return Err(page_item_error("snapshot outbox", entry_bytes, budget));
            }
            if page_has_item && used.saturating_add(entry_bytes) > budget {
                break;
            }
            used = used.saturating_add(entry_bytes);
            *next_outbox += 1;
        }
    }

    let more = active.is_some()
        || *next_delta < snapshot.deltas().len()
        || *next_state < state_scopes.len()
        || *next_outbox < snapshot.outboxes().len();
    let response_cursor = if more {
        last_seq.map_or(*start_cursor, atune_core::storage::Cursor::new)
    } else {
        snapshot.cursor()
    };
    let page = SnapshotPageRepr {
        deltas,
        cursor: response_cursor,
        states: state_scopes[state_start..*next_state]
            .iter()
            .filter_map(|scope| {
                snapshot
                    .states()
                    .get(scope)
                    .map(|blob| (scope.clone(), blob.clone()))
            })
            .collect(),
        outboxes: snapshot.outboxes()[outbox_start..*next_outbox]
            .iter()
            .cloned()
            .map(crate::remote::wire::LifecycleOutboxRecordRepr::from)
            .collect(),
        consistency: snapshot.consistency().into(),
        more,
        session: more.then_some(token),
    };
    if !more {
        sessions.remove(token);
    }
    Ok(Payload::Snapshot(page))
}

/// Materializes and serves one immutable sync page session.
#[allow(
    clippy::too_many_lines,
    reason = "the page builder keeps one bounded accounting path for an immutable feed"
)]
fn page_sync(
    backend: &dyn Storage,
    sessions: &Mutex<PageSessionCache>,
    study: StudyId,
    cursor: atune_core::storage::Cursor,
    limit: crate::remote::wire::PageLimit,
    token: Option<PageToken>,
) -> Result<Payload> {
    let token = if let Some(token) = token {
        token
    } else {
        let (deltas, end_cursor) = backend.sync(study, cursor)?;
        if deltas.is_empty() {
            return Ok(Payload::Sync {
                deltas: Vec::new(),
                cursor: end_cursor,
                more: false,
                session: None,
            });
        }
        let repr: Vec<_> = deltas
            .clone()
            .into_iter()
            .map(crate::remote::wire::TrialDeltaRepr::from)
            .collect();
        let bytes = encoded_len(&repr)
            .map_err(|err| Error::Storage(format!("remote page session sizing failed: {err}")))?;
        sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                PageSessionData::Sync {
                    study,
                    start_cursor: cursor,
                    limit,
                    deltas,
                    cursor: end_cursor,
                    resume_cursor: cursor,
                    next: 0,
                    active: None,
                },
                bytes,
            )?
    };

    let mut sessions = sessions.lock().unwrap_or_else(PoisonError::into_inner);
    let session = sessions.get_mut(token)?;
    let PageSessionData::Sync {
        study: session_study,
        start_cursor: _session_start_cursor,
        limit: session_limit,
        deltas,
        cursor: end_cursor,
        resume_cursor,
        next,
        active,
    } = &mut session.data
    else {
        return Err(Error::Conflict(
            "remote page token is for a trial, not a sync feed".to_owned(),
        ));
    };
    if *session_study != study || *session_limit != limit || *resume_cursor != cursor {
        return Err(Error::Conflict(
            "remote sync page token was used with a different cursor, study, or page limit"
                .to_owned(),
        ));
    }
    if active.is_some() {
        return Err(Error::Conflict(
            "remote sync page has an incomplete trial; finish its chunk first".to_owned(),
        ));
    }

    let budget = limit.budget();
    let max_trials = limit.trials();
    let mut used = 0_usize;
    let mut chunks = Vec::new();
    let mut last_seq = None;
    while *next < deltas.len() && (max_trials == 0 || chunks.len() < max_trials) {
        if !chunks.is_empty() && used >= budget {
            break;
        }
        let delta = &deltas[*next];
        let (mut chunk, measured) = match chunk_trial(delta.trial.clone(), 0, limit, budget) {
            Ok(result) => result,
            Err(error) if !chunks.is_empty() && is_page_item_too_large(&error) => break,
            Err(error) => return Err(page_sizing_error(&error)),
        };
        if !chunks.is_empty() && used.saturating_add(measured) > budget {
            break;
        }
        let incomplete = !chunk.is_complete();
        if incomplete {
            chunk.session = Some(token);
            *active = Some(*next);
        }
        used = used.saturating_add(measured);
        last_seq = Some(delta.seq);
        chunks.push(crate::remote::wire::TrialDeltaChunkRepr {
            seq: delta.seq,
            chunk,
        });
        *next += 1;
        if incomplete {
            break;
        }
    }

    let more = active.is_some() || *next < deltas.len();
    let response_cursor = if more {
        last_seq.map_or(cursor, atune_core::storage::Cursor::new)
    } else {
        *end_cursor
    };
    if more {
        *resume_cursor = response_cursor;
    }
    if !more {
        sessions.remove(token);
    }
    Ok(Payload::Sync {
        deltas: chunks,
        cursor: response_cursor,
        more,
        session: more.then_some(token),
    })
}

/// Materializes and serves one immutable trial page session.
#[allow(
    clippy::too_many_lines,
    reason = "the page builder keeps one bounded accounting path for a trial"
)]
fn page_trial(
    backend: &dyn Storage,
    sessions: &Mutex<PageSessionCache>,
    trial: TrialId,
    from: u64,
    limit: crate::remote::wire::PageLimit,
    token: Option<PageToken>,
) -> Result<Payload> {
    let Some(token) = token else {
        let snapshot = backend.get_trial(trial)?;
        let repr = crate::remote::wire::FrozenTrialRepr::from(snapshot.clone());
        let bytes = encoded_len(&repr)
            .map_err(|err| Error::Storage(format!("remote page session sizing failed: {err}")))?;
        let mut sessions = sessions.lock().unwrap_or_else(PoisonError::into_inner);
        let (chunk, _) = chunk_trial(snapshot.clone(), from, limit, limit.budget())
            .map_err(|error| page_sizing_error(&error))?;
        if chunk.is_complete() {
            return Ok(Payload::Trial(chunk));
        }
        let token = sessions.insert(
            PageSessionData::Trial {
                trial: snapshot,
                limit,
            },
            bytes,
        )?;
        let mut chunk = chunk;
        chunk.session = Some(token);
        return Ok(Payload::Trial(chunk));
    };

    let mut sessions = sessions.lock().unwrap_or_else(PoisonError::into_inner);
    let session = sessions.get_mut(token)?;
    let (snapshot, active_kind) = match &session.data {
        PageSessionData::Trial {
            trial: snapshot,
            limit: session_limit,
        } => {
            if snapshot.id != trial {
                return Err(Error::Conflict(
                    "remote trial page token names a different trial".to_owned(),
                ));
            }
            if *session_limit != limit {
                return Err(Error::Conflict(
                    "remote trial page token was used with a different page limit".to_owned(),
                ));
            }
            (snapshot.clone(), None)
        }
        PageSessionData::Sync {
            deltas,
            active,
            limit: session_limit,
            ..
        } => {
            if *session_limit != limit {
                return Err(Error::Conflict(
                    "remote sync trial page token was used with a different page limit".to_owned(),
                ));
            }
            let index = active.ok_or_else(|| {
                Error::Conflict("remote sync page has no active trial chunk".to_owned())
            })?;
            let snapshot = deltas[index].trial.clone();
            if snapshot.id != trial {
                return Err(Error::Conflict(
                    "remote sync page token names a different trial".to_owned(),
                ));
            }
            (snapshot, Some((false, index)))
        }
        PageSessionData::Snapshot {
            snapshot,
            active,
            limit: session_limit,
            ..
        } => {
            if *session_limit != limit {
                return Err(Error::Conflict(
                    "remote snapshot trial page token was used with a different page limit"
                        .to_owned(),
                ));
            }
            let index = active.ok_or_else(|| {
                Error::Conflict("remote snapshot page has no active trial chunk".to_owned())
            })?;
            let snapshot = snapshot
                .deltas()
                .get(index)
                .ok_or_else(|| Error::Conflict("remote snapshot page index is invalid".to_owned()))?
                .trial
                .clone();
            if snapshot.id != trial {
                return Err(Error::Conflict(
                    "remote snapshot page token names a different trial".to_owned(),
                ));
            }
            (snapshot, Some((true, index)))
        }
    };
    if from > snapshot.intermediates.len() as u64 {
        return Err(Error::Conflict(format!(
            "remote trial page resumes past its immutable length at {from}"
        )));
    }
    let (chunk, _) = chunk_trial(snapshot, from, limit, limit.budget())
        .map_err(|error| page_sizing_error(&error))?;
    let complete = chunk.is_complete();
    let mut chunk = chunk;
    if !complete {
        chunk.session = Some(token);
    }
    if complete {
        if let Some((snapshot_kind, index)) = active_kind {
            match &mut session.data {
                PageSessionData::Sync { active, .. } if !snapshot_kind => {
                    if *active == Some(index) {
                        *active = None;
                    }
                }
                PageSessionData::Snapshot { active, .. }
                    if snapshot_kind && *active == Some(index) =>
                {
                    *active = None;
                }
                _ => {}
            }
        } else {
            sessions.remove(token);
        }
    }
    Ok(Payload::Trial(chunk))
}

/// Runs one request against the backend, returning its typed payload or error.
#[allow(
    clippy::too_many_lines,
    reason = "this match is the single wire-to-storage dispatch table"
)]
fn execute(
    backend: &dyn Storage,
    lifecycle_v1: bool,
    _role: ClientRole,
    page_sessions: Option<&Mutex<PageSessionCache>>,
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
            session,
        } => {
            let sessions = page_sessions.ok_or_else(|| {
                Error::Unsupported("remote page sessions are not available".to_owned())
            })?;
            page_sync(backend, sessions, study, cursor, limit, session)?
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
            page_trial(backend, sessions, trial, from, limit, session)?
        }
        Request::Snapshot {
            request,
            limit,
            session,
        } => {
            let sessions = page_sessions.ok_or_else(|| {
                Error::Unsupported("remote page sessions are not available".to_owned())
            })?;
            page_snapshot(backend, sessions, &request, limit, session)?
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
                        FencedMutationRequest::new(token.into(), mutation.into_core()?)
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
        let incarnation = new_server_incarnation();
        let replay = Arc::new(ReplayCoordinator::with_limits(
            config.max_replay_entries,
            config.max_replay_bytes,
        ));
        let page_sessions = Arc::new(Mutex::new(PageSessionCache::with_limits(
            incarnation,
            config.max_page_session_entries,
            config.max_page_session_bytes,
            config.page_session_ttl,
        )));
        let handle = thread::Builder::new()
            .name("atune-embedded-serve".to_owned())
            .spawn(move || {
                accept_loop(
                    &listener,
                    &backend,
                    config,
                    &flag,
                    &replay,
                    &page_sessions,
                    incarnation,
                );
            })?;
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
    replay: &Arc<ReplayCoordinator>,
    page_sessions: &Arc<Mutex<PageSessionCache>>,
    incarnation: u64,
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
        let replay = Arc::clone(replay);
        let page_sessions = Arc::clone(page_sessions);
        match thread::Builder::new()
            .name("atune-serve-conn".to_owned())
            .spawn(move || {
                handle_connection(
                    stream,
                    backend.as_ref(),
                    replay,
                    page_sessions,
                    incarnation,
                    slot,
                );
            }) {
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
        Admission, CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER, ClientRole, DEFAULT_MAX_CONNECTIONS,
        DEFAULT_MAX_REPLAY_ENTRIES, EmbeddedServer, LifecycleAttempt, LifecycleOperationId,
        PageSessionCache, PageSessionData, Payload, REQUEST_ID_UNKNOWN, ReplayCache,
        ReplayCoordinator, ReplayEntry, Request, SEQ_UNKNOWN, ServeConfig, SnapshotRequestRepr,
        WireError, decode_request, dispatch_with_replay, execute_lifecycle, handle_connection,
        page_snapshot, recover_request_id, recover_seq,
    };
    use super::{
        LifecycleRequestEnvelope, LifecycleV1Request, LifecycleV1Response, WireResult, dispatch,
    };
    use crate::remote::RemoteStorage;
    use crate::remote::wire::RequestEnvelopeRef;
    use crate::remote::wire::{
        LifecycleOutboxPhaseRepr, LifecycleResponseEnvelope, LifecycleV1RequestEnvelope, PageLimit,
    };
    use atune_core::error::{Error, Result};
    use atune_core::id::{StudyId, TrialId};
    use atune_core::space::{CatChoiceValue, CatChoices, Distribution, ParamSpec, SpaceSchema};
    use atune_core::storage::{
        AbandonRequest, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest, FencedMutation,
        FencedMutationRequest, FinalizationIntent, MemStorage, OutboxAdvanceRequest,
        OutboxEffectIntent, OutboxKey, OutboxPhase, RenewRequest, ReplacementSpec,
        ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob, Storage, TerminalOutcome,
        TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
    };
    use atune_core::study::StudyConfig;
    use atune_core::telemetry::{Metric, OperationId};
    use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
    use std::io::{BufReader, Write};
    use std::net::{TcpListener, TcpStream};
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::{Arc, Mutex, PoisonError, mpsc};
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
                operation_id: LifecycleOperationId::v1(1, 1),
                attempt: LifecycleAttempt::Initial,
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
        ReplayEntry::new(
            format!("{{\"sequence\":{sequence}}}").into_bytes(),
            WireResult::Ok(Payload::Bool(true)),
        )
    }

    /// Captures only the remote target so the replay-eviction event's closed
    /// fields can be tested without depending on a logging implementation.
    #[derive(Debug, Default, Clone)]
    struct RemoteEventCapture {
        events: Arc<Mutex<Vec<std::collections::BTreeMap<String, String>>>>,
    }

    impl RemoteEventCapture {
        fn events(&self) -> Vec<std::collections::BTreeMap<String, String>> {
            self.events
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        }
    }

    impl tracing::field::Visit for RemoteEventCapture {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn core::fmt::Debug) {
            self.events
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .last_mut()
                .expect("an event must be installed before fields are visited")
                .insert(field.name().to_owned(), format!("{value:?}"));
        }

        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            self.events
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .last_mut()
                .expect("an event must be installed before fields are visited")
                .insert(field.name().to_owned(), value.to_owned());
        }

        fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
            self.events
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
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
                .unwrap_or_else(PoisonError::into_inner)
                .push(std::collections::BTreeMap::new());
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

            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }

            fn event(&self, _event: &tracing::Event<'_>) {}

            fn enter(&self, _span: &tracing::span::Id) {}

            fn exit(&self, _span: &tracing::span::Id) {}
        }

        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let _ = tracing::subscriber::set_global_default(Permissive);
        });
    }

    #[test]
    fn replay_eviction_emits_a_closed_bounded_event() {
        open_remote_event_gates();
        let capture = RemoteEventCapture::default();
        let seen = capture.clone();
        tracing::subscriber::with_default(capture, || {
            let mut cache = ReplayCache::with_limits(1, usize::MAX);
            cache.record(LifecycleOperationId::v1(1, 1), replay_entry(1));
            cache.record(LifecycleOperationId::v1(2, 1), replay_entry(2));
            cache.record(LifecycleOperationId::v1(3, 1), replay_entry(3));
        });
        let events = seen.events();
        let evictions: Vec<_> = events
            .iter()
            .filter(|event| event.get("event").map(String::as_str) == Some("replay_eviction"))
            .collect();
        assert_eq!(evictions.len(), 2);
        let eviction = evictions[0];
        assert_eq!(
            eviction.get("reason").map(String::as_str),
            Some("completed_ledger_bound")
        );
        assert!(eviction.contains_key("operation"));
        assert!(eviction.contains_key("entries"));
        assert!(eviction.contains_key("bytes"));
        assert!(eviction.contains_key("message"));
        assert_eq!(
            eviction.keys().map(String::as_str).collect::<Vec<_>>(),
            vec![
                "bytes",
                "entries",
                "event",
                "message",
                "operation",
                "reason"
            ]
        );
        let metric = events
            .iter()
            .find(|event| {
                event.get("metric").map(String::as_str) == Some(Metric::RemoteReplayEviction.name())
            })
            .expect("the replay eviction has a closed metric");
        assert_eq!(metric.get("outcome").map(String::as_str), Some("ok"));
        assert_eq!(metric.get("value").map(String::as_str), Some("1"));
        assert_eq!(
            metric.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["metric", "operation", "outcome", "value"]
        );
        let metric_operations: Vec<_> = events
            .iter()
            .filter(|event| {
                event.get("metric").map(String::as_str) == Some(Metric::RemoteReplayEviction.name())
            })
            .filter_map(|event| {
                event
                    .get("operation")
                    .and_then(|value| value.parse::<u64>().ok())
            })
            .collect();
        assert_eq!(metric_operations.len(), 2);
        assert_ne!(
            metric_operations[0], metric_operations[1],
            "same sequence in different client namespaces must not share telemetry"
        );
    }

    #[test]
    fn socket_handlers_emit_replay_eviction_after_the_second_lifecycle_call() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("a loopback listener binds");
        let address = listener.local_addr().expect("the listener has an address");
        let backend = Arc::new(MemStorage::new());
        let replay = Arc::new(ReplayCoordinator::with_limits(1, usize::MAX));
        let page_sessions = Arc::new(Mutex::new(PageSessionCache::with_limits(
            51,
            1,
            1024 * 1024,
            Duration::from_secs(60),
        )));
        let admission = Arc::new(Admission::with_capacity(2));
        let capture = RemoteEventCapture::default();
        let server_capture = capture.clone();
        let server_backend = Arc::clone(&backend);
        let server_replay = Arc::clone(&replay);
        let server_pages = Arc::clone(&page_sessions);
        let server_admission = Arc::clone(&admission);
        let handlers = thread::spawn(move || {
            let mut handlers = Vec::new();
            for _ in 0..2 {
                let (stream, _) = listener
                    .accept()
                    .expect("the client connection is accepted");
                let slot = server_admission
                    .admit(&stream)
                    .expect("the test admits data and control connections");
                let handler_capture = server_capture.clone();
                let handler_backend = Arc::clone(&server_backend);
                let handler_replay = Arc::clone(&server_replay);
                let handler_pages = Arc::clone(&server_pages);
                handlers.push(thread::spawn(move || {
                    tracing::subscriber::with_default(handler_capture, || {
                        handle_connection(
                            stream,
                            handler_backend.as_ref(),
                            handler_replay,
                            handler_pages,
                            51,
                            slot,
                        );
                    });
                }));
            }
            handlers
        });

        let remote = RemoteStorage::connect(address).expect("the data connection handshakes");
        let study = remote
            .create_study(StudyConfig::new("socket-replay-eviction"))
            .expect("the study is created");
        let lifecycle = remote
            .trial_lifecycle()
            .expect("the control capability is negotiated");
        for _ in 0..2 {
            assert!(matches!(
                lifecycle
                    .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(4)))
                    .expect("the lifecycle call succeeds"),
                ReservationOutcome::Created(_)
            ));
        }
        drop(remote);
        for handler in handlers.join().expect("the accept thread joins") {
            handler.join().expect("the socket handler joins");
        }

        let events = capture.events();
        let evictions: Vec<_> = events
            .iter()
            .filter(|event| event.get("event").map(String::as_str) == Some("replay_eviction"))
            .collect();
        assert_eq!(
            evictions.len(),
            1,
            "the second lifecycle handler call must evict the first replay entry"
        );
        let metrics: Vec<_> = events
            .iter()
            .filter(|event| {
                event.get("metric").map(String::as_str) == Some(Metric::RemoteReplayEviction.name())
            })
            .collect();
        assert_eq!(metrics.len(), 1);
        assert_eq!(metrics[0].get("outcome").map(String::as_str), Some("ok"));
        assert_eq!(metrics[0].get("value").map(String::as_str), Some("1"));
        assert_eq!(
            metrics[0].get("operation"),
            evictions[0].get("operation"),
            "the handler event and closed metric must share the namespaced operation"
        );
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
        let mut cache = ReplayCache::with_limits(2, usize::MAX);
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

    /// The ledger decides two things, and wire 4 changed the key it decides
    /// them with. It used to compare the raw request frame; a replay arrives on
    /// a *fresh* connection, whose sequence numbering restarts, so that frame is
    /// no longer reproducible and the key is the re-encoded request instead.
    /// Both halves of the decision are pinned here, because getting either
    /// wrong is silent: a false match returns a stale outcome, and a false
    /// mismatch re-runs a mutation that already committed.
    #[test]
    fn a_replayed_lifecycle_mutation_answers_from_the_ledger_and_a_reused_id_is_refused() {
        let backend = MemStorage::new();
        let study = backend
            .create_study(StudyConfig::new("replay"))
            .expect("a fresh study is creatable");
        let replay = ReplayCoordinator::with_limits(4, usize::MAX);
        let page_sessions = Mutex::new(PageSessionCache::with_limits(
            1,
            4,
            usize::MAX,
            Duration::from_secs(300),
        ));
        let reserve = |max_trials| Request::Lifecycle {
            envelope: LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
                correlation: OperationId::NONE,
                operation_id: LifecycleOperationId::v1(1, 1),
                attempt: LifecycleAttempt::Initial,
                request: LifecycleV1Request::ReserveAndCreate {
                    study: study.get(),
                    max_trials: Some(max_trials),
                    template: None,
                },
            }),
        };
        let encoded =
            |result: &WireResult| serde_json::to_string(result).expect("a wire result encodes");

        // The budget is one trial, so a genuine *second execution* could not
        // answer the way the first did — an identical answer is therefore proof
        // the ledger answered rather than the backend.
        let first = dispatch_with_replay(
            &backend,
            true,
            reserve(1),
            ClientRole::Writer,
            &replay,
            &page_sessions,
        );
        let replayed = dispatch_with_replay(
            &backend,
            true,
            reserve(1),
            ClientRole::Writer,
            &replay,
            &page_sessions,
        );
        assert_eq!(
            encoded(&first),
            encoded(&replayed),
            "one operation id and one request must replay a single outcome, not run twice"
        );

        // Same id, different request: the ledger must refuse rather than pick
        // one of the two meanings.
        let reused = dispatch_with_replay(
            &backend,
            true,
            reserve(2),
            ClientRole::Writer,
            &replay,
            &page_sessions,
        );
        assert!(
            matches!(reused, WireResult::Err(WireError::Conflict(_))),
            "a reused operation id carrying a different request must be refused, got {reused:?}"
        );
    }

    #[test]
    fn same_operation_waits_once_while_a_different_operation_executes() {
        let coordinator = Arc::new(ReplayCoordinator::with_limits(8, 8 * 1024));
        let first = LifecycleOperationId::v1(9, 1);
        let second = LifecycleOperationId::v1(9, 2);
        let request = b"same-request".to_vec();
        let owner = match coordinator.decide(first, request.clone(), LifecycleAttempt::Initial) {
            super::ReplayDecision::Execute(inflight) => inflight,
            other => panic!("first operation must execute, got {other:?}"),
        };
        // Take the waiter branch before completing the owner. The returned
        // handle then blocks independently while an unrelated operation runs.
        let super::ReplayDecision::Wait(waiting) =
            coordinator.decide(first, b"same-request".to_vec(), LifecycleAttempt::Replay)
        else {
            panic!("same operation must wait for the owner");
        };
        let waiter = thread::spawn(move || waiting.wait());

        let other = match coordinator.decide(
            second,
            b"different-request".to_vec(),
            LifecycleAttempt::Initial,
        ) {
            super::ReplayDecision::Execute(inflight) => inflight,
            decision => panic!("different operation must not wait, got {decision:?}"),
        };
        let response = WireResult::Ok(Payload::Bool(true));
        coordinator.finish(
            second,
            &other,
            b"different-request".to_vec(),
            response.clone(),
        );
        coordinator.finish(first, &owner, request, response.clone());
        assert!(matches!(
            waiter.join().expect("waiter joined"),
            WireResult::Ok(_)
        ));
        assert_eq!(coordinator.cache_len(), 2);
    }

    #[derive(Debug)]
    struct PanicLifecycle {
        entered: Mutex<Option<mpsc::Sender<()>>>,
        release: Mutex<mpsc::Receiver<()>>,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl PanicLifecycle {
        fn new(entered: mpsc::Sender<()>, release: mpsc::Receiver<()>) -> Self {
            Self {
                entered: Mutex::new(Some(entered)),
                release: Mutex::new(release),
                calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }
    }

    impl TrialLifecycleStorage for PanicLifecycle {
        fn reserve_and_create_if_budget(
            &self,
            _request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if call == 0 {
                if let Some(sender) = self
                    .entered
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take()
                {
                    sender.send(()).expect("panic backend barrier remains live");
                }
                self.release
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .recv()
                    .expect("panic backend release remains live");
                panic!("the lifecycle backend panicked after entering the operation");
            }
            Ok(ReservationOutcome::Exhausted)
        }

        fn abandon(&self, _request: AbandonRequest) -> Result<bool> {
            Err(Error::Unsupported("panic test lifecycle".to_owned()))
        }

        fn observe(&self, _trial: TrialId) -> Result<atune_core::storage::LeaseObservation> {
            Err(Error::Unsupported("panic test lifecycle".to_owned()))
        }

        fn claim(&self, _request: ClaimRequest) -> Result<TrialOwnerToken> {
            Err(Error::Unsupported("panic test lifecycle".to_owned()))
        }

        fn renew(&self, _request: RenewRequest) -> Result<atune_core::storage::LeaseObservation> {
            Err(Error::Unsupported("panic test lifecycle".to_owned()))
        }

        fn fail_stale(&self, _request: FailStaleRequest) -> Result<bool> {
            Err(Error::Unsupported("panic test lifecycle".to_owned()))
        }

        fn fenced_mutate(&self, _request: FencedMutationRequest) -> Result<()> {
            Err(Error::Unsupported("panic test lifecycle".to_owned()))
        }

        fn terminal(&self, _request: TerminalRequest) -> Result<()> {
            Err(Error::Unsupported("panic test lifecycle".to_owned()))
        }
    }

    #[derive(Debug)]
    struct PanicStorage {
        inner: MemStorage,
        lifecycle: PanicLifecycle,
    }

    impl PanicStorage {
        fn new(entered: mpsc::Sender<()>, release: mpsc::Receiver<()>) -> Self {
            Self {
                inner: MemStorage::new(),
                lifecycle: PanicLifecycle::new(entered, release),
            }
        }
    }

    impl Storage for PanicStorage {
        fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
            self.inner.create_study(cfg)
        }

        fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
            self.inner.study_config(study)
        }

        fn create_trial(
            &self,
            study: StudyId,
            template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            self.inner.create_trial(study, template)
        }

        fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
            self.inner.try_transition(trial, from, to)
        }

        fn write_params(
            &self,
            trial: TrialId,
            batch: &[(String, Distribution, atune_core::space::ParamValue)],
        ) -> Result<()> {
            self.inner.write_params(trial, batch)
        }

        fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
            self.inner.report(trial, step, values)
        }

        fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
            self.inner.set_values(trial, values)
        }

        fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
            self.inner.set_error(trial, message)
        }

        fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
            self.inner.heartbeat(trial, now_millis)
        }

        fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
            self.inner.put_state(scope, blob)
        }

        fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
            self.inner.get_state(scope)
        }

        fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
            self.inner.sync(study, cursor)
        }

        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            self.inner.get_trial(trial)
        }

        fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
            Some(&self.lifecycle)
        }
    }

    /// A subscriber is application code too. This test subscriber panics on
    /// the backend-panic diagnostic, proving replay completion happened before
    /// that callback and therefore cannot strand the waiter.
    #[derive(Debug)]
    struct PanicOnError;

    impl tracing::Subscriber for PanicOnError {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            assert_ne!(
                *event.metadata().level(),
                tracing::Level::ERROR,
                "the panic diagnostic subscriber intentionally panics"
            );
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn a_panicking_lifecycle_wakes_waiters_without_reexecuting_or_deadlocking() {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let backend = Arc::new(PanicStorage::new(entered_tx, release_rx));
        let coordinator = Arc::new(ReplayCoordinator::with_limits(8, 8 * 1024));
        let page_sessions = Arc::new(Mutex::new(PageSessionCache::with_limits(
            1,
            8,
            8 * 1024,
            Duration::from_secs(300),
        )));
        let request = |sequence| Request::Lifecycle {
            envelope: LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
                correlation: OperationId::NONE,
                operation_id: LifecycleOperationId::v1(7, sequence),
                attempt: LifecycleAttempt::Initial,
                request: LifecycleV1Request::ReserveAndCreate {
                    study: 1,
                    max_trials: Some(1),
                    template: None,
                },
            }),
        };

        let owner_backend = Arc::clone(&backend);
        let owner_coordinator = Arc::clone(&coordinator);
        let owner_pages = Arc::clone(&page_sessions);
        let owner = thread::spawn(move || {
            panic::catch_unwind(AssertUnwindSafe(|| {
                tracing::subscriber::with_default(PanicOnError, || {
                    dispatch_with_replay(
                        owner_backend.as_ref(),
                        true,
                        request(1),
                        ClientRole::Writer,
                        owner_coordinator.as_ref(),
                        owner_pages.as_ref(),
                    )
                })
            }))
        });
        entered_rx
            .recv_timeout(SETTLE)
            .expect("the owner must reach the panicking backend barrier");

        let waiter_backend = Arc::clone(&backend);
        let waiter_coordinator = Arc::clone(&coordinator);
        let waiter_pages = Arc::clone(&page_sessions);
        let waiter = thread::spawn(move || {
            let mut retry = request(1);
            if let Request::Lifecycle { envelope } = &mut retry {
                let LifecycleRequestEnvelope::LifecycleV1(envelope) = envelope;
                envelope.attempt = LifecycleAttempt::Replay;
            }
            dispatch_with_replay(
                waiter_backend.as_ref(),
                true,
                retry,
                ClientRole::Writer,
                waiter_coordinator.as_ref(),
                waiter_pages.as_ref(),
            )
        });

        let different_backend = Arc::clone(&backend);
        let different_coordinator = Arc::clone(&coordinator);
        let different_pages = Arc::clone(&page_sessions);
        let different = thread::spawn(move || {
            dispatch_with_replay(
                different_backend.as_ref(),
                true,
                request(2),
                ClientRole::Writer,
                different_coordinator.as_ref(),
                different_pages.as_ref(),
            )
        });
        let different_result = different
            .join()
            .expect("a different operation must not inherit the panic");
        assert!(matches!(
            different_result,
            WireResult::Ok(Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(
                LifecycleV1Response::Reservation(
                    crate::remote::wire::LifecycleReservationOutcomeRepr::Exhausted
                )
            )))
        ));

        release_tx.send(()).expect("the owner remains blocked");
        let owner_result = owner
            .join()
            .expect("the owner thread must contain the subscriber panic");
        let waiter_result = waiter
            .join()
            .expect("the same-operation waiter must be woken");
        assert!(
            owner_result.is_err(),
            "the subscriber must panic after replay completion"
        );

        let replay = dispatch_with_replay(
            backend.as_ref(),
            true,
            request(1),
            ClientRole::Writer,
            coordinator.as_ref(),
            page_sessions.as_ref(),
        );
        assert_eq!(
            serde_json::to_string(&replay).expect("replay result encodes"),
            serde_json::to_string(&waiter_result).expect("waiter result encodes")
        );
        assert_eq!(
            backend
                .lifecycle
                .calls
                .load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the replay and waiter must not execute the backend again"
        );
    }

    #[test]
    fn a_single_snapshot_state_over_page_budget_is_typed_before_response_write() {
        let backend = MemStorage::new();
        let study = backend
            .create_study(StudyConfig::new("oversized-snapshot-state"))
            .expect("the study is created");
        backend
            .put_state(
                Scope::Study(study),
                StateBlob::new("test", 1, serde_json::Value::String("x".repeat(64 * 1024))),
            )
            .expect("the state is stored");
        let sessions = Mutex::new(PageSessionCache::with_limits(
            1,
            8,
            16 * 1024 * 1024,
            Duration::from_secs(300),
        ));
        let request = SnapshotRequestRepr {
            study,
            cursor: Cursor::BEGIN,
            scopes: vec![Scope::Study(study)],
            trial_state_kinds: Vec::new(),
            named_prefixes: Vec::new(),
            include_trial_scopes: false,
            include_outbox: false,
        };
        let error = page_snapshot(
            &backend,
            &sessions,
            &request,
            PageLimit {
                max_bytes: 64 * 1024,
                ..PageLimit::default()
            },
            None,
        )
        .expect_err("an oversized first state entry must fail before framing");
        assert!(
            matches!(&error, Error::Storage(message) if message.contains("page budget")),
            "expected a typed page-budget error, got {error:?}"
        );
    }

    #[test]
    fn a_single_snapshot_outbox_over_page_budget_is_typed_on_its_first_page() {
        let backend = MemStorage::new();
        let study = backend
            .create_study(StudyConfig::new("oversized-snapshot-outbox"))
            .expect("the study is created");
        let lifecycle = backend
            .trial_lifecycle()
            .expect("the memory backend has lifecycle support");
        let reservation = match lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
            .expect("the reservation is created")
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => panic!("the test budget must admit one trial"),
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
                TerminalRequest::new(token, TerminalOutcome::Failed("test".to_owned())),
                FinalizationIntent::new().with_sampler_state(StateBlob::new(
                    "test",
                    1,
                    serde_json::Value::String("x".repeat(64 * 1024)),
                )),
            )
            .expect("the terminal outbox is stored");

        let sessions = Mutex::new(PageSessionCache::with_limits(
            1,
            8,
            16 * 1024 * 1024,
            Duration::from_secs(300),
        ));
        let request = SnapshotRequestRepr {
            study,
            cursor: Cursor::BEGIN,
            scopes: Vec::new(),
            trial_state_kinds: Vec::new(),
            named_prefixes: Vec::new(),
            include_trial_scopes: false,
            include_outbox: true,
        };
        let limit = PageLimit {
            max_bytes: 64 * 1024,
            ..PageLimit::default()
        };
        let first = page_snapshot(&backend, &sessions, &request, limit, None)
            .expect("the first page can carry the small trial delta");
        let token = match first {
            Payload::Snapshot(page) => page
                .session
                .expect("the oversized outbox remains for a following page"),
            other => panic!("expected snapshot page, got {other:?}"),
        };
        let error = page_snapshot(&backend, &sessions, &request, limit, Some(token))
            .expect_err("the outbox must be rejected when it is first in a page");
        assert!(
            matches!(&error, Error::Storage(message) if message.contains("page budget")),
            "expected a typed page-budget error, got {error:?}"
        );
    }

    #[test]
    fn terminal_and_stale_intents_preserve_duplicate_ids_for_core_conflict() {
        let backend = MemStorage::new();
        let study = backend
            .create_study(StudyConfig::new("duplicate-intent"))
            .expect("the study is created");
        let lifecycle = backend
            .trial_lifecycle()
            .expect("the memory backend has lifecycle support");
        let reserve = |worker| {
            let reservation = match lifecycle
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(8)))
                .expect("the reservation is created")
            {
                ReservationOutcome::Created(reservation) => reservation,
                ReservationOutcome::Exhausted => panic!("the test budget must admit a trial"),
            };
            lifecycle
                .claim(ClaimRequest::new(
                    ClaimTarget::Reservation(reservation),
                    atune_core::id::WorkerId::new(worker),
                    10,
                ))
                .expect("the reservation is claimed")
        };
        let source = reserve(1);
        let target = reserve(2);
        lifecycle
            .fenced_mutate(FencedMutationRequest::new(target, FencedMutation::Pause))
            .expect("the effect target is paused");
        let duplicate_intent = || {
            FinalizationIntent::new()
                .with_effect(OutboxEffectIntent::resume(7, target.trial_id()))
                .with_effect(OutboxEffectIntent::resume(7, target.trial_id()))
        };

        let terminal_request = LifecycleV1Request::from((
            TerminalRequest::new(source, TerminalOutcome::Failed("duplicate".to_owned())),
            duplicate_intent(),
        ));
        let terminal_error = execute_lifecycle(
            &backend,
            LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
                operation_id: LifecycleOperationId::v1(88, 1),
                attempt: LifecycleAttempt::Initial,
                correlation: OperationId::NONE,
                request: terminal_request,
            }),
        )
        .expect_err("the core planner must reject duplicate terminal effects");
        assert!(matches!(
            &terminal_error,
            Error::Conflict(message) if message == "outbox effect id 7 is duplicated"
        ));

        let observation = lifecycle
            .observe(source.trial_id())
            .expect("the owner is observed");
        let stale_request = LifecycleV1Request::from(
            FailStaleRequest::new(observation, u64::MAX, 0, "duplicate")
                .with_intent(duplicate_intent()),
        );
        let stale_error = execute_lifecycle(
            &backend,
            LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
                operation_id: LifecycleOperationId::v1(88, 2),
                attempt: LifecycleAttempt::Initial,
                correlation: OperationId::NONE,
                request: stale_request,
            }),
        )
        .expect_err("the core planner must reject duplicate stale effects");
        assert!(matches!(
            &stale_error,
            Error::Conflict(message) if message == "outbox effect id 7 is duplicated"
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn passed_and_done_advance_payloads_keep_planner_noop_semantics() {
        let backend = MemStorage::new();
        let study = backend
            .create_study(StudyConfig::new("advance-noop"))
            .expect("the study is created");
        let lifecycle = backend
            .trial_lifecycle()
            .expect("the memory backend has lifecycle support");
        let reservation = match lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
            .expect("the reservation is created")
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => panic!("the test budget must admit a trial"),
        };
        let token = lifecycle
            .claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                atune_core::id::WorkerId::new(1),
                10,
            ))
            .expect("the reservation is claimed");
        let key = OutboxKey::from_token(token);
        lifecycle
            .terminal_with_intent(
                TerminalRequest::new(token, TerminalOutcome::Failed("done".to_owned())),
                FinalizationIntent::new(),
            )
            .expect("the terminal outbox is stored");
        assert_eq!(
            lifecycle
                .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Initial))
                .expect("the sampler phase advances"),
            OutboxPhase::Sampler
        );

        let execute = |request: LifecycleV1Request| {
            let response = execute_lifecycle(
                &backend,
                LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
                    operation_id: LifecycleOperationId::v1(89, 1),
                    attempt: LifecycleAttempt::Initial,
                    correlation: OperationId::NONE,
                    request,
                }),
            )
            .expect("a passed phase must be a no-op");
            let LifecycleResponseEnvelope::LifecycleV1(LifecycleV1Response::OutboxPhase(phase)) =
                response
            else {
                panic!("expected an outbox phase response");
            };
            phase
        };
        let duplicate = OutboxAdvanceRequest::new(key, OutboxPhase::Initial).with_effects([
            OutboxEffectIntent::resume(7, TrialId::new(9_999)),
            OutboxEffectIntent::resume(7, TrialId::new(9_999)),
        ]);
        let duplicate_phase = execute(duplicate.into());
        assert_eq!(
            duplicate_phase,
            LifecycleOutboxPhaseRepr::Sampler,
            "passed phases ignore duplicate payloads before validation"
        );
        let conflicting = OutboxAdvanceRequest::new(key, OutboxPhase::Initial).with_effects([
            OutboxEffectIntent::resume(7, TrialId::new(9_999)),
            OutboxEffectIntent::replacement(
                7,
                ReplacementSpec::new(TrialTemplate::default(), 0, None),
            ),
        ]);
        let conflicting_phase = execute(conflicting.into());
        assert_eq!(
            conflicting_phase,
            LifecycleOutboxPhaseRepr::Sampler,
            "passed phases ignore conflicting payloads before validation"
        );

        for phase in [
            OutboxPhase::Sampler,
            OutboxPhase::Scheduler,
            OutboxPhase::Resume,
            OutboxPhase::Effects,
        ] {
            lifecycle
                .advance_outbox(OutboxAdvanceRequest::new(key, phase))
                .expect("the empty outbox reaches done");
        }
        let duplicate_done = OutboxAdvanceRequest::new(key, OutboxPhase::Done).with_effects([
            OutboxEffectIntent::resume(8, TrialId::new(9_998)),
            OutboxEffectIntent::resume(8, TrialId::new(9_998)),
        ]);
        assert_eq!(
            execute(duplicate_done.into()),
            LifecycleOutboxPhaseRepr::Done,
            "done phases ignore duplicate payloads before validation"
        );
        let conflicting_done = OutboxAdvanceRequest::new(key, OutboxPhase::Done).with_effects([
            OutboxEffectIntent::resume(8, TrialId::new(9_998)),
            OutboxEffectIntent::replacement(
                8,
                ReplacementSpec::new(TrialTemplate::default(), 0, None),
            ),
        ]);
        assert_eq!(
            execute(conflicting_done.into()),
            LifecycleOutboxPhaseRepr::Done,
            "done phases ignore conflicting payloads before validation"
        );
    }

    #[test]
    fn replay_cache_bytes_and_page_sessions_stay_bounded_and_expire() {
        let mut cache = ReplayCache::with_limits(2, 128);
        cache.record(
            LifecycleOperationId::v1(1, 1),
            ReplayEntry::new(b"one".to_vec(), WireResult::Ok(Payload::Unit)),
        );
        cache.record(
            LifecycleOperationId::v1(1, 2),
            ReplayEntry::new(b"two".to_vec(), WireResult::Ok(Payload::Unit)),
        );
        assert!(cache.bytes() <= 128);
        assert_eq!(cache.len(), 2);
        cache.record(
            LifecycleOperationId::v1(1, 3),
            ReplayEntry::new(vec![b'x'; 256], WireResult::Ok(Payload::Unit)),
        );
        assert_eq!(
            cache.len(),
            2,
            "an oversize result must not enter the ledger"
        );

        let trial = FrozenTrial::new(
            TrialId::new(1),
            atune_core::id::TrialNumber::new(1),
            StudyId::new(1),
            0,
        );
        let mut sessions = PageSessionCache::with_limits(42, 1, 64, Duration::from_secs(60));
        let first = sessions
            .insert(
                PageSessionData::Trial {
                    trial: trial.clone(),
                    limit: PageLimit::default(),
                },
                32,
            )
            .expect("first session fits");
        let second = sessions
            .insert(
                PageSessionData::Trial {
                    trial,
                    limit: PageLimit::default(),
                },
                32,
            )
            .expect("second session fits");
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions.bytes(), 32);
        assert!(matches!(
            sessions.get_mut(first),
            Err(Error::Storage(message)) if message.contains("expired or was evicted")
        ));
        assert!(matches!(
            sessions.get_mut(super::PageToken::new(43, second.sequence)),
            Err(Error::Storage(message)) if message.contains("another server incarnation")
        ));
        assert!(sessions.get_mut(second).is_ok());

        let mut expiring = PageSessionCache::with_limits(42, 1, 64, Duration::ZERO);
        let token = expiring
            .insert(
                PageSessionData::Trial {
                    trial: FrozenTrial::new(
                        TrialId::new(2),
                        atune_core::id::TrialNumber::new(2),
                        StudyId::new(1),
                        0,
                    ),
                    limit: PageLimit::default(),
                },
                16,
            )
            .expect("expiring session fits");
        assert!(matches!(
            expiring.get_mut(token),
            Err(Error::Storage(message)) if message.contains("expired or was evicted")
        ));
        assert!(matches!(
            expiring.insert(
                PageSessionData::Trial {
                    trial: FrozenTrial::new(
                        TrialId::new(3),
                        atune_core::id::TrialNumber::new(3),
                        StudyId::new(1),
                        0,
                    ),
                    limit: PageLimit::default(),
                },
                65,
            ),
            Err(Error::Storage(message)) if message.contains("exceeds")
        ));
    }

    #[test]
    fn a_replay_miss_is_unavailable_and_never_becomes_a_new_execution() {
        let coordinator = ReplayCoordinator::with_limits(1, 128);
        let operation = LifecycleOperationId::v1(17, 1);
        let request = b"first".to_vec();
        let owner = match coordinator.decide(operation, request.clone(), LifecycleAttempt::Initial)
        {
            super::ReplayDecision::Execute(inflight) => inflight,
            other => panic!("initial operation must execute, got {other:?}"),
        };
        coordinator.finish(
            operation,
            &owner,
            request.clone(),
            WireResult::Ok(Payload::Unit),
        );

        // Force the completed result out of the bounded ledger. A replay is
        // explicitly marked as such and must fail closed rather than invoke
        // the backend a second time.
        let other_operation = LifecycleOperationId::v1(17, 2);
        let other_request = b"second".to_vec();
        let other_owner = match coordinator.decide(
            other_operation,
            other_request.clone(),
            LifecycleAttempt::Initial,
        ) {
            super::ReplayDecision::Execute(inflight) => inflight,
            other => panic!("second operation must execute, got {other:?}"),
        };
        coordinator.finish(
            other_operation,
            &other_owner,
            other_request,
            WireResult::Ok(Payload::Unit),
        );

        let replay = coordinator.decide(operation, request, LifecycleAttempt::Replay);
        assert!(matches!(
            replay,
            super::ReplayDecision::Return(response)
                if matches!(response.as_ref(), WireResult::Err(WireError::ReplayUnavailable(_)))
        ));
    }

    #[test]
    fn an_evicted_replay_does_not_reexecute_the_lifecycle_backend() {
        let backend = MemStorage::new();
        let study = backend
            .create_study(StudyConfig::new("evicted-replay"))
            .expect("a fresh study is creatable");
        let coordinator = ReplayCoordinator::with_limits(1, usize::MAX);
        let page_sessions = Mutex::new(PageSessionCache::with_limits(
            1,
            4,
            usize::MAX,
            Duration::from_secs(300),
        ));
        let request = |operation_id, attempt, max_trials| Request::Lifecycle {
            envelope: LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
                correlation: OperationId::NONE,
                operation_id,
                attempt,
                request: LifecycleV1Request::ReserveAndCreate {
                    study: study.get(),
                    max_trials: Some(max_trials),
                    template: None,
                },
            }),
        };

        let first_operation = LifecycleOperationId::v1(22, 1);
        let first = dispatch_with_replay(
            &backend,
            true,
            request(first_operation, LifecycleAttempt::Initial, 1),
            ClientRole::Writer,
            &coordinator,
            &page_sessions,
        );
        assert!(matches!(first, WireResult::Ok(_)));

        // A second completed operation evicts the first from the bounded
        // ledger. It is exhausted by the first reservation, so no trial can
        // appear later merely because the replay was mishandled.
        let second = dispatch_with_replay(
            &backend,
            true,
            request(
                LifecycleOperationId::v1(22, 2),
                LifecycleAttempt::Initial,
                1,
            ),
            ClientRole::Writer,
            &coordinator,
            &page_sessions,
        );
        assert!(matches!(second, WireResult::Ok(_)));

        let replay = dispatch_with_replay(
            &backend,
            true,
            request(first_operation, LifecycleAttempt::Replay, 1),
            ClientRole::Writer,
            &coordinator,
            &page_sessions,
        );
        assert!(matches!(
            replay,
            WireResult::Err(WireError::ReplayUnavailable(_))
        ));
        let (deltas, _) = backend
            .sync(study, Cursor::BEGIN)
            .expect("the backend remains readable");
        assert_eq!(
            deltas.len(),
            1,
            "a replay miss must never create a duplicate"
        );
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
