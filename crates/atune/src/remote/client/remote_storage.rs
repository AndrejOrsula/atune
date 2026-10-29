//! The public handle type and shared client state helpers.

use crate::remote::server::EmbeddedServer;
use crate::remote::wire::{ClientRole, PageToken};
use atune_core::error::Error;
use atune_core::telemetry::{Metric, OperationId, Outcome};
use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::connection::Connection;
use super::paging::PageWalkKey;

/// A duration as whole microseconds, saturating.
///
/// Milliseconds are too coarse for a loopback round trip — the case an
/// operator most needs to see is the one that is fast until it is not — and
/// `u128` is not a metric value.
pub(super) fn micros(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX)
}

static NEXT_CLIENT_NAMESPACE: AtomicU64 = AtomicU64::new(1);

pub(super) fn new_client_namespace() -> u64 {
    let ordinal = NEXT_CLIENT_NAMESPACE.fetch_add(1, Ordering::Relaxed);
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            duration.as_secs().rotate_left(29) ^ u64::from(duration.subsec_nanos())
        });
    let process = u64::from(std::process::id());
    (timestamp ^ process.rotate_left(32) ^ ordinal.rotate_left(17)).max(1)
}

/// Whether an error says that the immutable page session is gone. A caller
/// may restart the complete read once; it must never silently continue with a
/// fresh backend read at the middle of an old walk.
pub(super) fn is_page_restart(error: &Error) -> bool {
    matches!(error, Error::Storage(message) if message.contains("page session restart required"))
}

/// Emits one bounded, identifier-free page restart event. The operation id is
/// a value for joining logs, never a label, and the reason stays in the typed
/// error returned to the caller rather than becoming unbounded telemetry.
pub(super) fn record_page_restart() {
    let operation = OperationId::next();
    atune_core::telemetry::record(Metric::RemotePageRestart, Outcome::Ok, 1, operation);
    tracing::debug!(
        target: "atune::remote",
        event = "page_session_restart",
        reason = "server_session_unavailable",
        operation = operation.get(),
        "remote page session restarted"
    );
}

/// The error for a response whose payload is not the shape the call expected.
pub(super) fn unexpected(method: &str) -> Error {
    Error::Storage(format!(
        "remote: unexpected response payload for `{method}`"
    ))
}

/// Reports an essential client mutex whose contents cannot be trusted.
pub(super) fn poisoned_lock(name: &str) -> Error {
    Error::Storage(format!("remote: {name} mutex is poisoned"))
}

/// A network [`atune_core::storage::Storage`] that talks to an `atune serve` process.
///
/// Open one with [`try_new`](RemoteStorage::try_new) (or via
/// [`open_storage`](crate::open_storage) with an `atune://host:port` spec). Every
/// ordinary [`atune_core::storage::Storage`] call becomes one request/response round trip, except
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
    pub(super) conn: Mutex<Connection>,
    /// Lifecycle/lease traffic gets its own lazily opened connection so a
    /// blocked data page cannot hold its mutex.
    pub(super) control: Mutex<Option<Connection>>,
    /// Tokens for the public `sync_limited` cursor walk. The wire token is
    /// deliberately hidden from the trait surface, but retaining it by the
    /// returned cursor lets callers keep using the existing two-argument API
    /// without ever mixing pages from different materialized revisions.
    pub(super) page_sessions: Mutex<BTreeMap<PageWalkKey, PageToken>>,
    /// Public `sync_limited` has no token argument, so a cursor is the only
    /// continuation handle available to the caller. Rejecting a second walk
    /// for the same cursor while the first is in flight prevents two callers
    /// from consuming one server session and then attributing its pages to
    /// different walks.
    pub(super) active_page_walks: Mutex<BTreeSet<PageWalkKey>>,
    pub(super) addr: SocketAddr,
    pub(super) role: ClientRole,
    pub(super) lifecycle_v1: bool,
    pub(super) outbox_pages: bool,
    pub(super) atomic_import_v1: bool,
    pub(super) finalization_ownership_v1: bool,
    pub(super) client_namespace: u64,
    pub(super) next_operation: AtomicU64,
    pub(super) _server: Option<EmbeddedServer>,
}
