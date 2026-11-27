//! Serve policy and resource limits.

use std::time::Duration;

/// How many connections one server serves at once unless configured otherwise.
///
/// Each admitted connection uses a handler thread and may hold an encoded page
/// buffer while sending a response. This limit bounds concurrent connections,
/// not total process memory; framing and container overhead are additional.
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

/// Resource limits for one [`super::serve_with`] loop.
///
/// The defaults are what [`super::serve`] applies. These limits control resource
/// use and do not provide authentication. Deploy non-loopback listeners only
/// behind a private VPN plus firewall/cloud/network ACL, or behind an mTLS proxy.
///
/// # Invariants
///
/// Limits that must be positive are raised to `1` during construction. A zero
/// limit therefore does not disable connections or replay storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServeConfig {
    pub(super) max_connections: usize,
    pub(super) max_replay_entries: usize,
    pub(super) max_replay_bytes: usize,
    pub(super) max_page_session_entries: usize,
    pub(super) max_page_session_bytes: usize,
    pub(super) page_session_ttl: Duration,
    pub(super) max_lifecycle_owners: usize,
    pub(super) max_lifecycle_waiters: usize,
    pub(super) lifecycle_wait_timeout: Duration,
    pub(super) max_import_staging_entries: usize,
    pub(super) max_import_staging_bytes: usize,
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
