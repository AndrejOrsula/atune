use serde::{Deserialize, Serialize};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use super::WireError;

/// The wire protocol version this build speaks.
///
/// Bumping it is a breaking change to the protocol; a peer announcing a
/// different version is refused at the handshake (`ServerHello::accepted`).
pub(crate) const WIRE_VERSION: u32 = 5;

/// Version of the optional atomic trial-lifecycle capability carried inside
/// the stable transport protocol. Version 2 adds the worker to outbox keys;
/// version 3 adds ownership-fenced trial user attributes; version 4 carries
/// the caller's correlation id alongside the replay key.
pub(crate) const LIFECYCLE_VERSION: u32 = 4;

/// Version of the private operation-id/idempotency envelope inside lifecycle
/// V1. This is separate from the transport and lifecycle DTO versions so a
/// future replay protocol can fail closed without changing CRUD framing.
pub(crate) const LIFECYCLE_OPERATION_VERSION: u32 = 1;

/// Version of the optional bounded outbox-page capability inside lifecycle V1.
/// It is negotiated independently so old peers keep the existing unbounded
/// `ListOutbox` grammar and newer peers only send page DTOs after an exact
/// match.
pub(crate) const OUTBOX_PAGES_VERSION: u32 = 1;

/// Latest whole-import grammar. V2 keeps pruned objective vectors; V1 remains
/// supported within wire v5 through an overlapping handshake range.
pub(crate) const ATOMIC_IMPORT_VERSION: u32 = 2;

/// Version of the optional study-wide finalization ownership capability.
pub(crate) const FINALIZATION_OWNERSHIP_VERSION: u32 = 1;

/// Version of the optional literal-storage error escaping capability.
pub(crate) const STORAGE_ERROR_ESCAPING_VERSION: u32 = 1;

/// The largest single frame either side will read, in bytes (64 MiB).
///
/// A frame longer than this is rejected *before* its bytes are accumulated, so
/// a hostile peer cannot make the reader allocate without bound. Since wire 3
/// no read is *sized* by this number — every unbounded read is paged (see
/// [`super::PageLimit`]) — so it is the hard backstop, not the working budget.
pub(crate) const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// The encoded-payload accounting budget for one paged response body, in
/// bytes. The response envelope, framing, and container overhead are covered
/// by separate slack and are not included in this field.
///
/// Small enough to keep encoded response buffers predictable per in-flight
/// response even at the connection cap, large enough that an ordinary study
/// syncs in one round trip. This is not a total allocation bound.
pub(crate) const DEFAULT_PAGE_BYTES: u32 = 4 * 1024 * 1024;

/// Working encoded request budget for one atomic-import staging chunk. The
/// complete staged batch may span many chunks, while one request remains well
/// below the transport frame cap and leaves room for its envelope.
pub(crate) const DEFAULT_IMPORT_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// The largest number of trials one `sync` page carries.
pub(crate) const DEFAULT_PAGE_TRIALS: u32 = 512;

/// The largest number of intermediate reports one trial chunk carries.
pub(crate) const DEFAULT_PAGE_INTERMEDIATES: u32 = 16_384;

/// The largest record count a remote outbox page may request. Local trusted
/// callers can choose larger finite core limits; a network peer gets the
/// finite server policy used by the default remote page walk.
pub(crate) const MAX_OUTBOX_PAGE_RECORDS: usize = DEFAULT_PAGE_TRIALS as usize;

/// The largest encoded record budget a remote outbox page may request. The
/// final response still gets checked against the transport cap before write.
pub(crate) const MAX_OUTBOX_PAGE_BYTES: usize = DEFAULT_PAGE_BYTES as usize;

/// Stable prefix for an item that cannot fit even as the first item of a page.
/// Server-side mapping promotes this storage text to
/// [`super::WireError::PageTooLarge`]
/// before response framing, so the client never has to learn through an
/// over-cap replacement frame.
pub(crate) const PAGE_ITEM_TOO_LARGE_PREFIX: &str = "remote page item exceeds page budget";

/// Prefix carried in the existing `WireError::Storage` arm for a typed core
/// backpressure refusal. Keeping the wire arm unchanged preserves v5 grammar
/// while the client still rebuilds `Error::Backpressure`.
pub(crate) const BACKPRESSURE_PREFIX: &str = "remote backpressure: ";

/// Prefix carried in the existing `WireError::Storage` arm for a typed core
/// [`atune_core::error::Error::OutcomeUncertain`], as
/// [`BACKPRESSURE_PREFIX`] is for
/// backpressure. Keeping the wire arm unchanged preserves v5 grammar: a peer
/// built before the variant decodes the frame as
/// `atune_core::error::Error::Storage` text that
/// still says the outcome is uncertain, instead of failing on an unknown arm
/// and poisoning its connection, while a current peer rebuilds the variant.
pub(crate) const OUTCOME_UNCERTAIN_PREFIX: &str =
    "remote outcome uncertain; it may have committed, so do not retry blindly: ";

/// Stable marker for a committed atomic import whose result could not be
/// acknowledged. The marker stays in the existing `Storage` wire arm so v5
/// peers do not need a new grammar variant to fail closed.
pub(crate) const ATOMIC_IMPORT_UNKNOWN_PREFIX: &str =
    "remote atomic-import commit outcome is unknown; do not retry: ";

/// The default address `atune serve` binds when `--bind` is omitted: loopback
/// only, so the store is not exposed off the machine unless asked ([add
/// workers](https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/)).
pub const DEFAULT_BIND: &str = "127.0.0.1:7878";

/// The read/write timeout applied to every remote socket, on both the client
/// side and each accepted server connection.
///
/// The transport this protocol targets — loopback or a private VPN — can
/// partition *silently* (no FIN, no RST), which would otherwise block a reader
/// forever while it holds the shared connection `Mutex`, wedging every thread on
/// the handle. A finite timeout turns that into a failed call: the read returns
/// a `WouldBlock`/`TimedOut` error, the client poisons the connection and
/// releases the lock, and a stalled server handler thread returns and frees
/// itself. It is deliberately generous — a legitimate large `sync` on a LAN
/// completes in well under this — while still detecting a partition in minutes.
pub(crate) const IO_TIMEOUT: Duration = Duration::from_mins(5);

/// The maximum time allowed to establish one TCP connection.
pub(crate) const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// The absolute budget for exchanging one version handshake.
///
/// Unlike [`IO_TIMEOUT`], this deadline is not refreshed for each byte. A
/// peer that trickles a never-ending hello therefore cannot keep a handler or
/// client dial alive indefinitely.
pub(crate) const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

/// The role requested by a client during the v5 handshake.
///
/// An observer is deliberately a transport role rather than a client-side
/// convention. The server checks it before dispatching every mutating request,
/// including lifecycle requests, so a stale or buggy reader cannot turn a
/// read-only handle into a writer by bypassing the facade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub(crate) enum ClientRole {
    /// The client may issue read and write requests.
    #[default]
    Writer,
    /// The client may issue reads only.
    Observer,
}

impl ClientRole {
    /// Whether this role permits a request that changes durable state.
    pub(crate) const fn allows_mutation(self) -> bool {
        matches!(self, Self::Writer)
    }
}

/// Distinguishes an initial lifecycle execution from a reconnect replay.
///
/// The distinction is part of v5's safety contract. A replay whose completed
/// result has fallen out of the bounded server ledger must be refused rather
/// than guessed to be a new execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub(crate) enum LifecycleAttempt {
    /// The caller is asking the server to execute this operation if needed.
    #[default]
    Initial,
    /// The caller is retrying after losing a response.
    Replay,
}

/// A server-pinned read session token.
///
/// The incarnation prevents a token from one server process being accepted by
/// a later process that happens to reuse a session counter. The sequence is
/// opaque to clients and only meaningful to the serving process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct PageToken {
    /// The server incarnation that minted this token.
    pub(crate) server_incarnation: u64,
    /// The process-local session number.
    pub(crate) sequence: u64,
}

impl PageToken {
    /// Builds a token for one server incarnation.
    pub(crate) const fn new(server_incarnation: u64, sequence: u64) -> Self {
        Self {
            server_incarnation,
            sequence,
        }
    }
}

/// Applies [`IO_TIMEOUT`] to both directions of `stream`.
///
/// Best-effort, like [`TcpStream::set_nodelay`]: if the platform refuses a
/// timeout the socket still works, merely without the partition guard.
pub(crate) fn set_io_timeouts(stream: &TcpStream) {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
}

/// Applies the remaining portion of an absolute deadline to both directions
/// of `stream`. Socket timeouts are per system call, so callers must invoke
/// this immediately before each handshake read/write; ordinary frames use the
/// longer idle timeout from [`set_io_timeouts`].
pub(crate) fn set_io_deadline(stream: &TcpStream, deadline: Instant) {
    let remaining = deadline.saturating_duration_since(Instant::now());
    // `Duration::ZERO` is rejected by some platforms as an invalid socket
    // timeout. One nanosecond makes an expired deadline fail on the next
    // syscall without turning it into an unbounded blocking call.
    let timeout = if remaining.is_zero() {
        Duration::from_nanos(1)
    } else {
        remaining
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
}

// =========================================================================
// handshake
// =========================================================================

/// An optional capability advertised during the transport handshake.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleCapability {
    /// The private lifecycle DTO grammar version.
    #[serde(default)]
    pub(crate) version: u32,
}

impl LifecycleCapability {
    pub(crate) const CURRENT: Self = Self {
        version: LIFECYCLE_VERSION,
    };
}

/// Optional capability for study-scoped bounded outbox history pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct OutboxPagesCapability {
    /// The private bounded-page DTO version.
    #[serde(default)]
    pub(crate) version: u32,
}

impl OutboxPagesCapability {
    pub(crate) const CURRENT: Self = Self {
        version: OUTBOX_PAGES_VERSION,
    };
}

/// Optional capability for all-or-none import publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct AtomicImportCapability {
    /// Minimum supported request grammar in a client hello; selected grammar
    /// in a server hello. V1-only peers require this to remain 1.
    #[serde(default)]
    pub(crate) version: u32,
    /// Inclusive client maximum. Absent means an exact version, as in V1.
    /// Old servers ignore this additive field and select V1 unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) max_version: Option<u32>,
}

impl AtomicImportCapability {
    /// Byte-identical V1 advertisement for legacy peers and fixtures.
    pub(crate) const V1: Self = Self {
        version: 1,
        max_version: None,
    };

    /// Overlapping client advertisement, accepted by V1-only servers.
    pub(crate) const SUPPORTED: Self = Self {
        version: Self::V1.version,
        max_version: Some(ATOMIC_IMPORT_VERSION),
    };

    /// Select the newest mutually supported grammar, or reject invalid and
    /// disjoint ranges. Server replies always select one exact version.
    pub(crate) fn negotiate(self) -> Option<Self> {
        let max = self.max_version.unwrap_or(self.version);
        let selected = max.min(ATOMIC_IMPORT_VERSION);
        (self.version >= 1 && self.version <= selected).then_some(Self {
            version: selected,
            max_version: None,
        })
    }
}

/// Optional capability for study-wide fenced finalization ownership.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FinalizationOwnershipCapability {
    /// The private guarded-lifecycle DTO version.
    #[serde(default)]
    pub(crate) version: u32,
}

/// Optional reversible escaping for colliding literal storage messages.
///
/// When both peers negotiate this capability, literal `Storage` text beginning
/// with a typed-error sentinel or this capability's escape marker is escaped
/// inside the existing v5 `Storage(String)` arm. If it is absent, both peers
/// keep the legacy encoding. A new client cannot distinguish a colliding
/// literal from a typed sentinel sent by an old server: those cases have
/// identical v5 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct StorageErrorEscapingCapability {
    /// The escaping grammar version.
    #[serde(default)]
    pub(crate) version: u32,
}

impl StorageErrorEscapingCapability {
    pub(crate) const CURRENT: Self = Self {
        version: STORAGE_ERROR_ESCAPING_VERSION,
    };
}

impl FinalizationOwnershipCapability {
    pub(crate) const CURRENT: Self = Self {
        version: FINALIZATION_OWNERSHIP_VERSION,
    };
}

/// The first line a client sends: the version it speaks and its optional
/// lifecycle capability.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct ClientHello {
    /// The client's [`WIRE_VERSION`].
    pub(crate) atune_wire: u32,
    /// Optional for compatibility with peers that predate lifecycle support.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) lifecycle: Option<LifecycleCapability>,
    /// Optional bounded outbox-page capability. Missing on older peers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) outbox_pages: Option<OutboxPagesCapability>,
    /// Optional whole-import capability. Missing on older peers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) atomic_import: Option<AtomicImportCapability>,
    /// Optional finalization-ownership capability. Missing on older peers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) finalization_ownership: Option<FinalizationOwnershipCapability>,
    /// Optional literal-storage escaping capability. Missing on older peers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) storage_error_escaping: Option<StorageErrorEscapingCapability>,
    /// The requested transport role. Missing on a pre-v5 hello means writer.
    #[serde(default)]
    pub(crate) role: ClientRole,
}

/// The server's reply to a [`ClientHello`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ServerHello {
    /// The server's [`WIRE_VERSION`].
    pub(crate) atune_wire: u32,
    /// Whether the server accepted the client's announced version. On `false`
    /// the server closes the connection immediately after this reply.
    pub(crate) accepted: bool,
    /// Optional for compatibility with old peers and backends without the
    /// capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) lifecycle: Option<LifecycleCapability>,
    /// Optional bounded outbox-page capability. Missing on older peers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) outbox_pages: Option<OutboxPagesCapability>,
    /// Optional whole-import capability. Missing on older peers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) atomic_import: Option<AtomicImportCapability>,
    /// Optional finalization-ownership capability. Missing on older peers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) finalization_ownership: Option<FinalizationOwnershipCapability>,
    /// Optional literal-storage escaping capability. Missing on older peers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) storage_error_escaping: Option<StorageErrorEscapingCapability>,
    /// A typed handshake failure, when the advertised optional capability is
    /// not understood. Old peers ignore this unknown field and still fail
    /// closed because `accepted` is false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<WireError>,
    /// The serving process incarnation. Tokens and replay retries never cross
    /// this boundary.
    #[serde(default)]
    pub(crate) server_incarnation: u64,
    /// The role accepted for this connection.
    #[serde(default)]
    pub(crate) role: ClientRole,
    /// Whether this server supports pinned read page sessions.
    #[serde(default)]
    pub(crate) page_tokens: bool,
}
