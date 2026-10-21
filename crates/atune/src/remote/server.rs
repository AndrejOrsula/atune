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
    AtomicImportCapability, AtomicImportRequestEnvelope, AtomicImportResponseEnvelope,
    AtomicImportV1Request, AtomicImportV1Response, ChunkWork, ClientHello, ClientRole,
    FinalizationOwnershipCapability, FrameSeq, HANDSHAKE_TIMEOUT, LifecycleCapability,
    LifecycleRequestEnvelope, LifecycleStateWriteRepr, LifecycleV1Request, LifecycleV1Response,
    MAX_FRAME_BYTES, OutboxPagesCapability, PAGE_ITEM_TOO_LARGE_PREFIX, PageToken, Payload,
    REQUEST_ID_UNKNOWN, Request, RequestEnvelope, ResponseEnvelopeRef, SEQ_UNKNOWN, ServerHello,
    SnapshotPageRepr, SnapshotRequestRepr, WIRE_VERSION, WireError, WireF64, WireResult,
    batch_from_repr, chunk_trial_with_work, encoded_len, encoded_len_frozen_trial,
    encoded_len_trial_delta, encoded_len_trial_deltas, is_page_item_too_large,
    lifecycle_batch_from_repr, read_frame, read_frame_with_deadline, set_io_deadline,
    set_io_timeouts, trim_outbox_page_response, write_frame, write_frame_with_deadline,
    write_response, write_response_atomic_import_commit,
};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest, RenewRequest,
    ReserveAndCreateRequest, SnapshotRequest, Storage, StorageSnapshot, TerminalRequest,
};
use atune_core::telemetry::{Metric, OperationId, Outcome, record};
use serde::Serialize;
use std::io::{self, BufReader};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

mod import_session;
mod page_session;
mod replay;

use import_session::{ImportOwnerGuard, ImportSessionCache};
use page_session::{ActiveTrialProgress, PageSessionCache, PageSessionData, PageSessionProgress};
use replay::{ReplayCoordinator, ReplayDecision};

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
/// unless configured otherwise.
///
/// Reaching it evicts the oldest entry; a later replay of that operation fails
/// closed instead of re-executing it.
pub const DEFAULT_MAX_REPLAY_ENTRIES: usize = 4096;

/// How many encoded request/response bytes of completed lifecycle replay
/// entries are accounted for by default.
///
/// A response larger than this cap is never cached, so a replay after response
/// loss fails closed instead of growing the replay ledger without an
/// encoded-size bound. Container and allocator overhead is not included in this
/// accounting value.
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
pub const DEFAULT_PAGE_SESSION_TTL: Duration = Duration::from_mins(5);

/// How many lifecycle owners may execute concurrently by default.
pub const DEFAULT_MAX_LIFECYCLE_OWNERS: usize = 64;

/// How many duplicate lifecycle waiters may wait concurrently by default.
pub const DEFAULT_MAX_LIFECYCLE_WAITERS: usize = 62;

/// How long a duplicate lifecycle waiter waits for its owner by default.
pub const DEFAULT_LIFECYCLE_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

/// How many staged atomic-import sessions one server retains by default.
pub const DEFAULT_MAX_IMPORT_STAGING_ENTRIES: usize = DEFAULT_MAX_PAGE_SESSION_ENTRIES;

/// How many encoded bytes of staged atomic-import chunks one server accounts
/// for by default. The account excludes allocator/container overhead.
pub const DEFAULT_MAX_IMPORT_STAGING_BYTES: usize = DEFAULT_MAX_PAGE_SESSION_BYTES;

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
static NEXT_IMPORT_OWNER: AtomicU64 = AtomicU64::new(1);

fn new_server_incarnation() -> u64 {
    let ordinal = NEXT_SERVER_INCARNATION.fetch_add(1, Ordering::Relaxed);
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            duration.as_secs().rotate_left(23) ^ u64::from(duration.subsec_nanos())
        });
    (timestamp ^ ordinal.rotate_left(41) ^ u64::from(std::process::id())).max(1)
}

fn new_import_owner() -> u64 {
    NEXT_IMPORT_OWNER.fetch_add(1, Ordering::Relaxed).max(1)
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
    max_lifecycle_owners: usize,
    max_lifecycle_waiters: usize,
    lifecycle_wait_timeout: Duration,
    max_import_staging_entries: usize,
    max_import_staging_bytes: usize,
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
            max_lifecycle_owners: DEFAULT_MAX_LIFECYCLE_OWNERS,
            max_lifecycle_waiters: DEFAULT_MAX_LIFECYCLE_WAITERS,
            lifecycle_wait_timeout: DEFAULT_LIFECYCLE_WAIT_TIMEOUT,
            max_import_staging_entries: DEFAULT_MAX_IMPORT_STAGING_ENTRIES,
            max_import_staging_bytes: DEFAULT_MAX_IMPORT_STAGING_BYTES,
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

    /// Caps lifecycle operations that may own backend execution at once.
    #[must_use]
    pub fn with_max_lifecycle_owners(mut self, owners: usize) -> Self {
        self.max_lifecycle_owners = owners.max(1);
        self
    }

    /// Caps duplicate lifecycle requests that may wait concurrently.
    #[must_use]
    pub fn with_max_lifecycle_waiters(mut self, waiters: usize) -> Self {
        self.max_lifecycle_waiters = waiters.max(1);
        self
    }

    /// Bounds how long a duplicate lifecycle request waits for its owner. A
    /// timeout too large to represent as an `Instant` waits without a bound.
    #[must_use]
    pub fn with_lifecycle_wait_timeout(mut self, timeout: Duration) -> Self {
        self.lifecycle_wait_timeout = timeout;
        self
    }

    /// Caps the number of staged atomic-import sessions retained at once.
    #[must_use]
    pub fn with_max_import_staging_entries(mut self, entries: usize) -> Self {
        self.max_import_staging_entries = entries.max(1);
        self
    }

    /// Caps encoded bytes retained by staged atomic-import sessions.
    #[must_use]
    pub fn with_max_import_staging_bytes(mut self, bytes: usize) -> Self {
        self.max_import_staging_bytes = bytes.max(1);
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

    /// How many lifecycle owners this policy permits before backpressure.
    #[must_use]
    pub fn max_lifecycle_owners(self) -> usize {
        self.max_lifecycle_owners
    }

    /// How many duplicate lifecycle waiters this policy permits.
    #[must_use]
    pub fn max_lifecycle_waiters(self) -> usize {
        self.max_lifecycle_waiters
    }

    /// How long duplicate lifecycle requests wait for their owner.
    #[must_use]
    pub fn lifecycle_wait_timeout(self) -> Duration {
        self.lifecycle_wait_timeout
    }

    /// How many staged atomic-import sessions this policy retains.
    #[must_use]
    pub fn max_import_staging_entries(self) -> usize {
        self.max_import_staging_entries
    }

    /// How many encoded bytes this policy retains for staged atomic imports.
    #[must_use]
    pub fn max_import_staging_bytes(self) -> usize {
        self.max_import_staging_bytes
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
    let hello = connection_handlers::rejected_hello(
        0,
        Some(WireError::Storage(format!(
            "remote: server is at its connection limit ({limit}); retry once a worker disconnects"
        ))),
    );
    let _ = write_frame(stream, &hello);
}

/// Serves `storage` on `listener` forever under the default [`ServeConfig`].
///
/// This never returns — it is the body of `atune serve`. See [`serve_with`] for
/// what the loop does, what it bounds, and what shutdown means for a server
/// that has no owner to hand a stop signal to.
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
#[expect(
    clippy::needless_pass_by_value,
    reason = "serve owns the storage and listener for the whole life of the process; it never \
              returns, so by-value is the correct signature"
)]
pub fn serve_with(storage: Arc<dyn Storage>, listener: TcpListener, config: ServeConfig) -> ! {
    let replay = Arc::new(ReplayCoordinator::with_all_limits(
        config.max_replay_entries,
        config.max_replay_bytes,
        config.max_lifecycle_owners,
        config.max_lifecycle_waiters,
        config.max_connections,
        config.lifecycle_wait_timeout,
    ));
    let incarnation = new_server_incarnation();
    let page_sessions = PageSessionCache::with_limits(
        incarnation,
        config.max_page_session_entries,
        config.max_page_session_bytes,
        config.page_session_ttl,
    );
    let import_sessions = ImportSessionCache::with_limits(
        incarnation,
        config.max_import_staging_entries,
        config.max_import_staging_bytes,
        config.page_session_ttl,
    );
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
            &import_sessions,
            incarnation,
        );
    }
}

mod connection_handlers;
mod paging_handlers;
mod request_handlers;
use connection_handlers::{NegotiatedCapabilities, handle_connection_with_import};
#[cfg(test)]
use connection_handlers::{
    decode_request, dispatch, dispatch_with_replay, handle_connection, handshake,
    handshake_with_capabilities, recover_request_id, recover_seq,
};
use paging_handlers::{page_snapshot, page_sync, page_trial};
#[cfg(test)]
use request_handlers::execute_lifecycle;
use request_handlers::execute_with_capabilities;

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
        let replay = Arc::new(ReplayCoordinator::with_all_limits(
            config.max_replay_entries,
            config.max_replay_bytes,
            config.max_lifecycle_owners,
            config.max_lifecycle_waiters,
            config.max_connections,
            config.lifecycle_wait_timeout,
        ));
        let page_sessions = PageSessionCache::with_limits(
            incarnation,
            config.max_page_session_entries,
            config.max_page_session_bytes,
            config.page_session_ttl,
        );
        let import_sessions = ImportSessionCache::with_limits(
            incarnation,
            config.max_import_staging_entries,
            config.max_import_staging_bytes,
            config.page_session_ttl,
        );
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
                    &import_sessions,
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
#[expect(
    clippy::too_many_arguments,
    reason = "the accept loop receives independent shared lifetimes and policy controls"
)]
fn accept_loop(
    listener: &TcpListener,
    backend: &Arc<dyn Storage>,
    config: ServeConfig,
    shutdown: &AtomicBool,
    replay: &Arc<ReplayCoordinator>,
    page_sessions: &Arc<PageSessionCache>,
    import_sessions: &Arc<ImportSessionCache>,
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
        let import_sessions = Arc::clone(import_sessions);
        match thread::Builder::new()
            .name("atune-serve-conn".to_owned())
            .spawn(move || {
                handle_connection_with_import(
                    stream,
                    backend.as_ref(),
                    replay,
                    page_sessions,
                    import_sessions,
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
    replay.shutdown();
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
mod tests;
