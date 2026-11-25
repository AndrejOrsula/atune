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
};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest, RenewRequest,
    ReserveAndCreateRequest, SnapshotRequest, Storage, StorageSnapshot, TerminalRequest,
};
use serde::Serialize;
use std::io::{self, BufReader};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

mod import_session;
mod page_session;
mod replay;

use import_session::{ImportOwnerGuard, ImportSessionCache};
use page_session::{ActiveTrialProgress, PageSessionCache, PageSessionData, PageSessionProgress};
use replay::{ReplayCoordinator, ReplayDecision};

mod admission;
mod config;
mod lifecycle;

pub use config::{
    DEFAULT_LIFECYCLE_WAIT_TIMEOUT, DEFAULT_MAX_CONNECTIONS, DEFAULT_MAX_LIFECYCLE_OWNERS,
    DEFAULT_MAX_LIFECYCLE_WAITERS, DEFAULT_MAX_PAGE_SESSION_BYTES,
    DEFAULT_MAX_PAGE_SESSION_ENTRIES, DEFAULT_MAX_REPLAY_BYTES, DEFAULT_MAX_REPLAY_ENTRIES,
    DEFAULT_PAGE_SESSION_TTL, ServeConfig,
};
/// A bounded number of whole-read restarts the client may perform after page
/// eviction or expiry.
pub(crate) const MAX_PAGE_RESTARTS: usize = 1;

// serde erases custom error types at the crate boundary. This is the private
// marker emitted by CatChoices for an unknown newer schema/tag; only that
// marker is promoted to the typed wire error below.
const CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER: &str = "ATUNE_CATEGORICAL_SCHEMA_INCOMPATIBLE";
#[cfg(test)]
use admission::Admission;
use admission::{ConnectionSlot, RefusalDesk};
pub(crate) use lifecycle::EmbeddedServer;
pub use lifecycle::{serve, serve_with};

static NEXT_SERVER_INCARNATION: AtomicU64 = AtomicU64::new(1);
static NEXT_IMPORT_OWNER: AtomicU64 = AtomicU64::new(1);

fn new_server_incarnation() -> u64 {
    let ordinal = NEXT_SERVER_INCARNATION.fetch_add(1, Ordering::Relaxed);
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            duration.as_secs().rotate_left(23) ^ u64::from(duration.subsec_nanos())
        });
    (timestamp ^ ordinal.rotate_left(41) ^ u64::from(process::id())).max(1)
}

fn new_import_owner() -> u64 {
    NEXT_IMPORT_OWNER.fetch_add(1, Ordering::Relaxed).max(1)
}

mod connection_handlers;
mod paging_handlers;
mod request_handlers;
use connection_handlers::NegotiatedCapabilities;
#[cfg(test)]
use connection_handlers::{
    decode_request, dispatch, dispatch_with_replay, handle_connection, handshake,
    handshake_with_capabilities, recover_request_id, recover_seq,
};
#[cfg(test)]
use paging_handlers::page_snapshot;
#[cfg(test)]
use request_handlers::execute_lifecycle;
use std::process;

#[cfg(test)]
pub(super) mod tests;
