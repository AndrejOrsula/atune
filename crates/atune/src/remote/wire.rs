//! The wire protocol: framing, the version handshake, the request/response
//! grammar, and the non-finite-float encoding the whole thing rests on.
//!
//! # Framing
//!
//! One compact JSON object per line. `serde_json`'s compact output contains no
//! literal newline bytes (a `'\n'` inside a string is escaped as `\n`), so a
//! bare `'\n'` is an unambiguous frame terminator. Every read is
//! **length-capped** at [`MAX_FRAME_BYTES`] before it can grow an allocation —
//! the network is untrusted input, so a peer must never be
//! able to size a buffer.
//!
//! # Why the floats are special
//!
//! This inherits the journal's float lesson wholesale
//! (`storage/journal/record.rs`). `serde_json` is configured workspace-wide with
//! `float_roundtrip`, so a finite `f64` parses back bit-for-bit. But JSON has no
//! `NaN`/`±inf` literal and `serde_json` writes `null` for them, which then
//! fails to deserialize — and the conformance suite *requires*
//! `report(&[NAN, INF, -INF])` to round-trip verbatim. So every `f64` on the
//! wire goes through [`WireF64`], which encodes the three non-finite values as
//! the strings `"NaN"`, `"Infinity"` and `"-Infinity"` and everything else as a
//! plain JSON number. The `*Repr` types below apply it to every float-bearing
//! payload; [`StateBlob`] ships as-is because its `serde_json::Value` already
//! carries non-finite values as strings (its producer encoded them).

use atune_core::attrs::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::scheduler::RestartMode;
use atune_core::seed_protocol::ReplicateResult;
use atune_core::space::{Assignment, CatChoiceValue, CatChoices, Distribution, ParamValue};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizationAcquireRequest, FinalizationIntent, FinalizationObservation,
    FinalizationToken, FinalizedStateRequest, ImportBatchResult, ImportStudy, ImportTrial,
    LeaseObservation, OutboxAdvanceRequest, OutboxCursor, OutboxEffect, OutboxEffectCompletion,
    OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPage, OutboxPageItem, OutboxPageRequest,
    OutboxPhase, OutboxRecord, ParamWrite, RenewRequest, ReplacementOutcome, ReplacementSpec,
    ReservationOutcome, ReserveAndCreateRequest, Scope, SnapshotConsistency, SnapshotRequest,
    StateBlob, StudyCreateOutcome, StudyLoadOutcome, StudySummary, SyncPage, TerminalOutcome,
    TerminalRequest, TrialOwnerToken, TrialReservation,
};
use atune_core::study::StudyConfig;
use atune_core::telemetry::OperationId;
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use serde::de::{self, Visitor};
use serde::ser::{SerializeSeq, SerializeTuple};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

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

/// Version of the optional whole-import staging capability.
pub(crate) const ATOMIC_IMPORT_VERSION: u32 = 1;

/// Version of the optional study-wide finalization ownership capability.
pub(crate) const FINALIZATION_OWNERSHIP_VERSION: u32 = 1;

/// The largest single frame either side will read, in bytes (64 MiB).
///
/// A frame longer than this is rejected *before* its bytes are accumulated, so
/// a hostile peer cannot make the reader allocate without bound. Since wire 3
/// no read is *sized* by this number — every unbounded read is paged (see
/// [`PageLimit`]) — so it is the hard backstop, not the working budget.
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

/// The floor a byte budget is clamped to, so a hostile or clumsy peer cannot
/// ask for pages too small to carry one trial head and make progress.
const MIN_PAGE_BYTES: usize = 64 * 1024;

/// Room left inside [`MAX_FRAME_BYTES`] for the envelope a paged body sits in
/// (the `WireResult`/`Payload` tags, the cursor, the chunk bookkeeping).
const FRAME_RESERVE: usize = 1024 * 1024;

/// Stable prefix for an item that cannot fit even as the first item of a page.
/// Server-side mapping promotes this storage text to [`WireError::PageTooLarge`]
/// before response framing, so the client never has to learn through an
/// over-cap replacement frame.
pub(crate) const PAGE_ITEM_TOO_LARGE_PREFIX: &str = "remote page item exceeds page budget";

/// Prefix carried in the existing `WireError::Storage` arm for a typed core
/// backpressure refusal. Keeping the wire arm unchanged preserves v5 grammar
/// while the client still rebuilds `Error::Backpressure`.
pub(crate) const BACKPRESSURE_PREFIX: &str = "remote backpressure: ";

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
    /// The private staged-import DTO version.
    #[serde(default)]
    pub(crate) version: u32,
}

impl AtomicImportCapability {
    pub(crate) const CURRENT: Self = Self {
        version: ATOMIC_IMPORT_VERSION,
    };
}

/// Optional capability for study-wide fenced finalization ownership.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FinalizationOwnershipCapability {
    /// The private guarded-lifecycle DTO version.
    #[serde(default)]
    pub(crate) version: u32,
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

// =========================================================================
// floats
// =========================================================================

/// An `f64` that survives JSON, non-finite values included.
///
/// Finite values serialize as JSON numbers (`float_roundtrip` makes the parse
/// bit-exact); `NaN`, `inf` and `-inf` become the strings `"NaN"`, `"Infinity"`
/// and `"-Infinity"`. Mirrors the journal's `JsonF64` and the seed protocol's
/// `SafeF64` — both unreachable from here (they are `pub(super)`/private inside
/// `cfg`-gated modules), so the mechanism is re-implemented rather than shared.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WireF64(pub(crate) f64);

impl WireF64 {
    /// Wraps a slice of raw values for the wire.
    pub(crate) fn wrap_all(values: &[f64]) -> Vec<Self> {
        values.iter().copied().map(Self).collect()
    }

    /// Unwraps a slice that came off the wire.
    pub(crate) fn unwrap_all(values: &[Self]) -> Vec<f64> {
        values.iter().map(|value| value.0).collect()
    }
}

impl Serialize for WireF64 {
    fn serialize<S: Serializer>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error> {
        if self.0.is_finite() {
            serializer.serialize_f64(self.0)
        } else if self.0.is_nan() {
            serializer.serialize_str("NaN")
        } else if self.0.is_sign_positive() {
            serializer.serialize_str("Infinity")
        } else {
            serializer.serialize_str("-Infinity")
        }
    }
}

impl<'de> Deserialize<'de> for WireF64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> core::result::Result<Self, D::Error> {
        /// Accepts a JSON number or one of the three non-finite spellings.
        struct AnyFloat;

        impl Visitor<'_> for AnyFloat {
            type Value = WireF64;

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str(r#"a number, or "NaN", "Infinity" or "-Infinity""#)
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> core::result::Result<WireF64, E> {
                Ok(WireF64(value))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "a JSON integer this large is already beyond f64's exact range; reading it \
                          as closely as f64 allows beats refusing it"
            )]
            fn visit_i64<E: de::Error>(self, value: i64) -> core::result::Result<WireF64, E> {
                Ok(WireF64(value as f64))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "see visit_i64: read as closely as f64 allows"
            )]
            fn visit_u64<E: de::Error>(self, value: u64) -> core::result::Result<WireF64, E> {
                Ok(WireF64(value as f64))
            }

            fn visit_str<E: de::Error>(self, value: &str) -> core::result::Result<WireF64, E> {
                match value {
                    "NaN" => Ok(WireF64(f64::NAN)),
                    "Infinity" => Ok(WireF64(f64::INFINITY)),
                    "-Infinity" => Ok(WireF64(f64::NEG_INFINITY)),
                    other => Err(E::custom(format!("not a wire float: {other:?}"))),
                }
            }
        }

        deserializer.deserialize_any(AnyFloat)
    }
}

// =========================================================================
// value / trial reprs
// =========================================================================

/// A [`ParamValue`] whose float arm survives JSON. Shape matches `ParamValue`'s
/// own derived form (`{"F64": 0.5}`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) enum ParamValueRepr {
    /// A floating-point value.
    F64(WireF64),
    /// An integer value.
    I64(i64),
    /// A categorical choice index.
    Cat(u32),
    /// A boolean value.
    Bool(bool),
}

impl From<ParamValue> for ParamValueRepr {
    fn from(value: ParamValue) -> Self {
        match value {
            ParamValue::F64(v) => Self::F64(WireF64(v)),
            ParamValue::I64(v) => Self::I64(v),
            ParamValue::Cat(v) => Self::Cat(v),
            ParamValue::Bool(v) => Self::Bool(v),
        }
    }
}

impl From<ParamValueRepr> for ParamValue {
    fn from(value: ParamValueRepr) -> Self {
        match value {
            ParamValueRepr::F64(v) => Self::F64(v.0),
            ParamValueRepr::I64(v) => Self::I64(v),
            ParamValueRepr::Cat(v) => Self::Cat(v),
            ParamValueRepr::Bool(v) => Self::Bool(v),
        }
    }
}

/// An [`Assignment`] in wire form: a name-sorted map of JSON-safe values.
type AssignmentRepr = BTreeMap<String, ParamValueRepr>;

fn assignment_to_repr(assignment: &Assignment) -> AssignmentRepr {
    assignment
        .iter()
        .map(|(name, value)| (name.clone(), (*value).into()))
        .collect()
}

fn assignment_from_repr(repr: &AssignmentRepr) -> Assignment {
    let mut assignment = Assignment::new();
    for (name, value) in repr {
        assignment.insert(name.clone(), (*value).into());
    }
    assignment
}

/// A [`TrialTemplate`] in wire form (its fixed params may hold non-finite
/// floats, so they go through [`ParamValueRepr`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct TrialTemplateRepr {
    #[serde(default)]
    fixed: AssignmentRepr,
    #[serde(default)]
    parent: Option<TrialId>,
}

impl From<TrialTemplate> for TrialTemplateRepr {
    fn from(template: TrialTemplate) -> Self {
        Self {
            fixed: assignment_to_repr(&template.fixed),
            parent: template.parent,
        }
    }
}

impl From<TrialTemplateRepr> for TrialTemplate {
    fn from(repr: TrialTemplateRepr) -> Self {
        Self {
            fixed: assignment_from_repr(&repr.fixed),
            parent: repr.parent,
        }
    }
}

/// One entry of a `write_params` batch. The distribution's bounds are finite by
/// construction (its constructors reject non-finite ones), so it ships plain;
/// only the value needs [`ParamValueRepr`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ParamEntryRepr {
    name: String,
    dist: Distribution,
    value: ParamValueRepr,
}

/// Converts a `write_params` batch for the wire.
pub(crate) fn batch_to_repr(batch: &[(String, Distribution, ParamValue)]) -> Vec<ParamEntryRepr> {
    batch
        .iter()
        .map(|(name, dist, value)| ParamEntryRepr {
            name: name.clone(),
            dist: dist.clone(),
            value: (*value).into(),
        })
        .collect()
}

/// Converts a `write_params` batch that came off the wire.
pub(crate) fn batch_from_repr(
    batch: Vec<ParamEntryRepr>,
) -> Vec<(String, Distribution, ParamValue)> {
    batch
        .into_iter()
        .map(|entry| (entry.name, entry.dist, entry.value.into()))
        .collect()
}

/// A [`FrozenTrial`] in wire form: every float field goes through [`WireF64`].
///
/// `replicates` is a `Vec<ReplicateResult>` verbatim — that type already carries
/// its own non-finite-safe serde — and it (like `constraints`) is empty on a
/// snapshot read straight from storage anyway.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct FrozenTrialRepr {
    id: TrialId,
    number: TrialNumber,
    study: StudyId,
    state: TrialState,
    params: AssignmentRepr,
    distributions: BTreeMap<String, Distribution>,
    values: Option<Vec<WireF64>>,
    intermediates: Vec<(u64, Vec<WireF64>)>,
    created_at_millis: u64,
    finished_at_millis: Option<u64>,
    heartbeat_millis: Option<u64>,
    retries: u32,
    error: Option<String>,
    worker: Option<WorkerId>,
    parent: Option<TrialId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    replicates: Vec<ReplicateResult>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    constraints: Vec<WireF64>,
    #[serde(default, skip_serializing_if = "UserAttrs::is_empty")]
    user_attrs: UserAttrs,
}

impl FrozenTrialRepr {
    /// Builds the immutable trial head without copying any intermediate
    /// reports. Paging uses this as the fixed portion of every chunk; report
    /// rows are copied only after their encoded size admits them.
    fn from_trial_head(trial: &FrozenTrial) -> Self {
        Self {
            id: trial.id,
            number: trial.number,
            study: trial.study,
            state: trial.state,
            params: assignment_to_repr(&trial.params),
            distributions: trial.distributions.clone(),
            values: trial
                .values
                .as_ref()
                .map(|values| WireF64::wrap_all(values)),
            intermediates: Vec::new(),
            created_at_millis: trial.created_at_millis,
            finished_at_millis: trial.finished_at_millis,
            heartbeat_millis: trial.heartbeat_millis,
            retries: trial.retries,
            error: trial.error.clone(),
            worker: trial.worker,
            parent: trial.parent,
            replicates: trial.replicates.clone(),
            constraints: WireF64::wrap_all(&trial.constraints),
            user_attrs: trial.user_attrs.clone(),
        }
    }

    /// Compares all immutable trial metadata while ignoring the report window
    /// carried by a page. This is the client-side guard against combining
    /// chunks from two revisions when a peer violates the session contract.
    pub(crate) fn same_head(&self, other: &Self) -> bool {
        self.id == other.id
            && self.number == other.number
            && self.study == other.study
            && self.state == other.state
            && assignment_bits_eq(&self.params, &other.params)
            && distributions_bits_eq(&self.distributions, &other.distributions)
            && option_wire_f64s_eq(self.values.as_deref(), other.values.as_deref())
            && self.created_at_millis == other.created_at_millis
            && self.finished_at_millis == other.finished_at_millis
            && self.heartbeat_millis == other.heartbeat_millis
            && self.retries == other.retries
            && self.error == other.error
            && self.worker == other.worker
            && self.parent == other.parent
            && replicate_results_bits_eq(&self.replicates, &other.replicates)
            && wire_f64s_eq(&self.constraints, &other.constraints)
            && self.user_attrs == other.user_attrs
    }
}

/// `WireF64` deliberately keeps ordinary `f64` equality for the public wire
/// DTO: callers may still inspect it as a float and NaN retains Rust's usual
/// semantics. Continuation validation is different. It needs an identity
/// relation, so equal NaNs and the two signed zero spellings must remain
/// distinguishable by their exact IEEE bits.
fn wire_f64_bits_eq(left: WireF64, right: WireF64) -> bool {
    left.0.to_bits() == right.0.to_bits()
}

fn wire_f64s_eq(left: &[WireF64], right: &[WireF64]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .copied()
            .zip(right.iter().copied())
            .all(|(left, right)| wire_f64_bits_eq(left, right))
}

fn option_wire_f64s_eq(left: Option<&[WireF64]>, right: Option<&[WireF64]>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => wire_f64s_eq(left, right),
        _ => false,
    }
}

fn param_value_bits_eq(left: ParamValueRepr, right: ParamValueRepr) -> bool {
    match (left, right) {
        (ParamValueRepr::F64(left), ParamValueRepr::F64(right)) => wire_f64_bits_eq(left, right),
        (ParamValueRepr::I64(left), ParamValueRepr::I64(right)) => left == right,
        (ParamValueRepr::Cat(left), ParamValueRepr::Cat(right)) => left == right,
        (ParamValueRepr::Bool(left), ParamValueRepr::Bool(right)) => left == right,
        _ => false,
    }
}

fn assignment_bits_eq(left: &AssignmentRepr, right: &AssignmentRepr) -> bool {
    left.len() == right.len()
        && left.iter().all(|(name, value)| {
            right
                .get(name)
                .copied()
                .is_some_and(|other| param_value_bits_eq(*value, other))
        })
}

fn distributions_bits_eq(
    left: &BTreeMap<String, Distribution>,
    right: &BTreeMap<String, Distribution>,
) -> bool {
    left.len() == right.len()
        && left.iter().all(|(name, distribution)| {
            right
                .get(name)
                .is_some_and(|other| distribution_bits_eq(distribution, other))
        })
}

fn distribution_bits_eq(left: &Distribution, right: &Distribution) -> bool {
    match (left, right) {
        (
            Distribution::Float {
                low: left_lower,
                high: left_high,
                log: left_log_scale,
                step: left_step,
            },
            Distribution::Float {
                low: right_lower,
                high: right_high,
                log: right_log_scale,
                step: right_step,
            },
        ) => {
            left_lower.to_bits() == right_lower.to_bits()
                && left_high.to_bits() == right_high.to_bits()
                && left_log_scale == right_log_scale
                && match (left_step, right_step) {
                    (None, None) => true,
                    (Some(left), Some(right)) => left.to_bits() == right.to_bits(),
                    _ => false,
                }
        }
        (
            Distribution::Int {
                low: left_lower,
                high: left_high,
                log: left_log_scale,
                step: left_step,
            },
            Distribution::Int {
                low: right_lower,
                high: right_high,
                log: right_log_scale,
                step: right_step,
            },
        ) => {
            left_lower == right_lower
                && left_high == right_high
                && left_log_scale == right_log_scale
                && left_step == right_step
        }
        (Distribution::Cat { choices: left }, Distribution::Cat { choices: right }) => {
            left == right
        }
        (Distribution::Bool, Distribution::Bool) => true,
        _ => false,
    }
}

fn replicate_results_bits_eq(left: &[ReplicateResult], right: &[ReplicateResult]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            left.replicate == right.replicate
                && left.seed == right.seed
                && wire_values_bits_eq(&left.values, &right.values)
                && wire_steps_bits_eq(&left.intermediates, &right.intermediates)
                && wire_values_bits_eq(&left.constraints, &right.constraints)
        })
}

fn wire_values_bits_eq(left: &[f64], right: &[f64]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

fn wire_steps_bits_eq(left: &[(u64, Vec<f64>)], right: &[(u64, Vec<f64>)]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|((left_step, left_values), (right_step, right_values))| {
                left_step == right_step && wire_values_bits_eq(left_values, right_values)
            })
}

impl From<FrozenTrial> for FrozenTrialRepr {
    fn from(trial: FrozenTrial) -> Self {
        // Keep this owned conversion move-based.  Page sizing uses the
        // borrowed `from_trial_head` helper, but a complete response must not
        // clone every immutable trial field before serializing it.
        let params = trial
            .params
            .into_iter()
            .map(|(name, value)| (name, value.into()))
            .collect();
        Self {
            id: trial.id,
            number: trial.number,
            study: trial.study,
            state: trial.state,
            params,
            distributions: trial.distributions,
            values: trial
                .values
                .map(|values| values.into_iter().map(WireF64).collect::<Vec<_>>()),
            intermediates: trial
                .intermediates
                .into_iter()
                .map(|(step, values)| (step, values.into_iter().map(WireF64).collect::<Vec<_>>()))
                .collect(),
            created_at_millis: trial.created_at_millis,
            finished_at_millis: trial.finished_at_millis,
            heartbeat_millis: trial.heartbeat_millis,
            retries: trial.retries,
            error: trial.error,
            worker: trial.worker,
            parent: trial.parent,
            replicates: trial.replicates,
            constraints: trial.constraints.into_iter().map(WireF64).collect(),
            user_attrs: trial.user_attrs,
        }
    }
}

impl From<FrozenTrialRepr> for FrozenTrial {
    fn from(repr: FrozenTrialRepr) -> Self {
        Self {
            id: repr.id,
            number: repr.number,
            study: repr.study,
            state: repr.state,
            params: assignment_from_repr(&repr.params),
            distributions: repr.distributions,
            values: repr.values.map(|values| WireF64::unwrap_all(&values)),
            intermediates: repr
                .intermediates
                .into_iter()
                .map(|(step, values)| (step, WireF64::unwrap_all(&values)))
                .collect(),
            created_at_millis: repr.created_at_millis,
            finished_at_millis: repr.finished_at_millis,
            heartbeat_millis: repr.heartbeat_millis,
            retries: repr.retries,
            error: repr.error,
            worker: repr.worker,
            parent: repr.parent,
            replicates: repr.replicates,
            constraints: WireF64::unwrap_all(&repr.constraints),
            user_attrs: repr.user_attrs,
        }
    }
}

/// A [`TrialDelta`] in wire form.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TrialDeltaRepr {
    seq: u64,
    trial: FrozenTrialRepr,
}

/// The source-compatible storage snapshot request in v5 wire form.
///
/// `SnapshotRequest` intentionally keeps its selectors private so callers use
/// its builder/getter API. The transport owns this versioned representation,
/// including deterministic vectors for the ordered selector sets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SnapshotRequestRepr {
    pub(crate) study: StudyId,
    pub(crate) cursor: Cursor,
    #[serde(default)]
    pub(crate) scopes: Vec<Scope>,
    #[serde(default)]
    pub(crate) trial_state_kinds: Vec<String>,
    #[serde(default)]
    pub(crate) named_prefixes: Vec<String>,
    #[serde(default)]
    pub(crate) include_trial_scopes: bool,
    #[serde(default)]
    pub(crate) include_outbox: bool,
}

impl From<&SnapshotRequest> for SnapshotRequestRepr {
    fn from(request: &SnapshotRequest) -> Self {
        Self {
            study: request.study(),
            cursor: request.cursor(),
            scopes: request.scopes().cloned().collect(),
            trial_state_kinds: request.trial_state_kinds().map(str::to_owned).collect(),
            named_prefixes: request.named_prefixes().map(str::to_owned).collect(),
            include_trial_scopes: request.includes_trial_scopes(),
            include_outbox: request.includes_outbox(),
        }
    }
}

impl From<SnapshotRequestRepr> for SnapshotRequest {
    fn from(repr: SnapshotRequestRepr) -> Self {
        let mut request = SnapshotRequest::new(repr.study).after(repr.cursor);
        request = request.with_scopes(repr.scopes);
        for kind in repr.trial_state_kinds {
            request = request.with_trial_state_kind(kind);
        }
        for prefix in repr.named_prefixes {
            request = request.with_named_prefix(prefix);
        }
        if repr.include_trial_scopes {
            request = request.with_trial_scopes();
        }
        if repr.include_outbox {
            request = request.with_outbox();
        }
        request
    }
}

/// The consistency marker carried on every page of one snapshot walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum SnapshotConsistencyRepr {
    Atomic,
    BestEffort,
}

impl From<SnapshotConsistency> for SnapshotConsistencyRepr {
    fn from(consistency: SnapshotConsistency) -> Self {
        match consistency {
            SnapshotConsistency::Atomic => Self::Atomic,
            SnapshotConsistency::BestEffort => Self::BestEffort,
        }
    }
}

impl From<SnapshotConsistencyRepr> for SnapshotConsistency {
    fn from(consistency: SnapshotConsistencyRepr) -> Self {
        match consistency {
            SnapshotConsistencyRepr::Atomic => Self::Atomic,
            SnapshotConsistencyRepr::BestEffort => Self::BestEffort,
        }
    }
}

/// Keeps `StorageSnapshot`'s in-memory representation out of the public wire
/// grammar while retaining every requested component in deterministic order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SnapshotPageRepr {
    pub(crate) deltas: Vec<TrialDeltaChunkRepr>,
    pub(crate) cursor: Cursor,
    pub(crate) states: Vec<(Scope, StateBlob)>,
    pub(crate) outboxes: Vec<LifecycleOutboxRecordRepr>,
    pub(crate) consistency: SnapshotConsistencyRepr,
    pub(crate) more: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) session: Option<PageToken>,
}

impl From<TrialDelta> for TrialDeltaRepr {
    fn from(delta: TrialDelta) -> Self {
        Self {
            seq: delta.seq,
            trial: delta.trial.into(),
        }
    }
}

impl From<TrialDeltaRepr> for TrialDelta {
    fn from(repr: TrialDeltaRepr) -> Self {
        Self {
            seq: repr.seq,
            trial: repr.trial.into(),
        }
    }
}

// =========================================================================
// paging
// =========================================================================

/// What a reader is willing to receive in one response.
///
/// The cap alone was never a *lever*: a client that asked for a study denser
/// than the frame limit got an error telling it to use a smaller window it had
/// no way to ask for. These are that window, sent with the request, so the
/// server can size its answer instead of discovering afterwards that it does
/// not fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[allow(
    clippy::struct_field_names,
    reason = "every field is a maximum and says so; dropping the prefix would leave `trials` and \
              `bytes`, which read as counts of what is present rather than bounds on it"
)]
pub(crate) struct PageLimit {
    /// Trials per `sync` page.
    pub(crate) max_trials: u32,
    /// Intermediate reports per trial chunk.
    pub(crate) max_intermediates: u32,
    /// Encoded-payload accounting budget for the response body.
    pub(crate) max_bytes: u32,
}

impl Default for PageLimit {
    fn default() -> Self {
        Self {
            max_trials: DEFAULT_PAGE_TRIALS,
            max_intermediates: DEFAULT_PAGE_INTERMEDIATES,
            max_bytes: DEFAULT_PAGE_BYTES,
        }
    }
}

impl PageLimit {
    /// The byte budget, clamped into the range the server will honour.
    ///
    /// A peer's number is advisory in both directions: too small and no page
    /// could carry a trial head, too large and the frame cap would reject the
    /// result anyway.
    pub(crate) fn budget(self) -> usize {
        (self.max_bytes as usize).clamp(MIN_PAGE_BYTES, MAX_FRAME_BYTES - FRAME_RESERVE)
    }

    /// The trial bound as a `usize`, with `0` meaning *no bound* exactly as
    /// [`Storage::sync_limited`](atune_core::storage::Storage::sync_limited)
    /// defines it.
    pub(crate) fn trials(self) -> usize {
        self.max_trials as usize
    }

    /// The intermediate bound, never zero: a chunk that carries no report can
    /// never finish a trial, so a peer asking for zero gets one.
    fn intermediates(self) -> usize {
        (self.max_intermediates as usize).max(1)
    }
}

/// A `Write` that allocates nothing and only counts.
///
/// Sizing a payload by serializing it into a `Vec` is exactly the bug this
/// writer exists to prevent, so every budget decision below measures through
/// this instead.
struct CountingWriter {
    bytes: usize,
}

impl Write for CountingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.bytes = self.bytes.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The exact serialized length of `value`, without allocating it.
///
/// # Errors
///
/// An [`io::Error`] if serialization fails.
pub(crate) fn encoded_len<T: Serialize>(value: &T) -> io::Result<usize> {
    let mut counter = CountingWriter { bytes: 0 };
    serde_json::to_writer(&mut counter, value).map_err(io::Error::other)?;
    Ok(counter.bytes)
}

/// A borrowed JSON representation of one intermediate report.  It exists for
/// sizing retained sessions without first cloning every report into wire
/// wrappers.  The emitted chunk still owns its selected rows.
struct IntermediateRef<'a> {
    step: u64,
    values: &'a [f64],
}

impl Serialize for IntermediateRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error> {
        let mut tuple = serializer.serialize_tuple(2)?;
        tuple.serialize_element(&self.step)?;
        tuple.serialize_element(&WireValuesRef(self.values))?;
        tuple.end()
    }
}

struct WireValuesRef<'a>(&'a [f64]);

impl Serialize for WireValuesRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error> {
        let mut sequence = serializer.serialize_seq(Some(self.0.len()))?;
        for value in self.0 {
            sequence.serialize_element(&WireF64(*value))?;
        }
        sequence.end()
    }
}

/// Exact JSON size of a full trial representation, measured without cloning
/// its report history.
pub(crate) fn encoded_len_frozen_trial(trial: &FrozenTrial) -> io::Result<usize> {
    let head = FrozenTrialRepr::from_trial_head(trial);
    let mut bytes = encoded_len(&head)?;
    for (index, (step, values)) in trial.intermediates.iter().enumerate() {
        bytes = bytes.saturating_add(encoded_len(&IntermediateRef {
            step: *step,
            values,
        })?);
        if index != 0 {
            bytes = bytes.saturating_add(1);
        }
    }
    Ok(bytes)
}

/// Exact JSON size of one full sync delta representation, measured without
/// cloning its report history.
pub(crate) fn encoded_len_trial_delta(delta: &TrialDelta) -> io::Result<usize> {
    let head = TrialDeltaRepr {
        seq: delta.seq,
        trial: FrozenTrialRepr::from_trial_head(&delta.trial),
    };
    let mut bytes = encoded_len(&head)?;
    for (index, (step, values)) in delta.trial.intermediates.iter().enumerate() {
        bytes = bytes.saturating_add(encoded_len(&IntermediateRef {
            step: *step,
            values,
        })?);
        if index != 0 {
            bytes = bytes.saturating_add(1);
        }
    }
    Ok(bytes)
}

/// Exact JSON size of a vector of full sync delta representations, measured
/// without cloning report histories.
pub(crate) fn encoded_len_trial_deltas(deltas: &[TrialDelta]) -> io::Result<usize> {
    let mut bytes = 2_usize; // `[]`
    for (index, delta) in deltas.iter().enumerate() {
        if index != 0 {
            bytes = bytes.saturating_add(1);
        }
        bytes = bytes.saturating_add(encoded_len_trial_delta(delta)?);
    }
    Ok(bytes)
}

/// Structural work performed while making one trial chunk.  These counters
/// describe emitted work, not elapsed time or throughput.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ChunkWork {
    /// Number of fixed trial heads copied into wire chunks.
    pub(crate) trial_heads_cloned: usize,
    /// Number of report rows inspected from the indexed continuation window.
    pub(crate) report_rows_scanned: usize,
    /// Number of report rows copied into the emitted chunk.
    pub(crate) report_rows_cloned: usize,
    /// Number of sizing serializations performed.
    pub(crate) encoded_components: usize,
}

/// One trial, or as much of it as the budget allowed.
///
/// A trial's unbounded dimension is its intermediate reports, so that is the
/// only field a chunk splits: `trial.intermediates` holds the window starting
/// at `from`, and `total` says how many exist. A reader that has not got them
/// all asks again from where it stopped, so a legal trial is retrievable at
/// any size.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TrialChunkRepr {
    /// The trial, carrying only this window of intermediates.
    pub(crate) trial: FrozenTrialRepr,
    /// Index of the first intermediate carried.
    pub(crate) from: u64,
    /// How many intermediates the sender holds in total.
    pub(crate) total: u64,
    /// The server-pinned session used for follow-up chunks, if incomplete.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) session: Option<PageToken>,
}

impl TrialChunkRepr {
    /// Whether this chunk carries the trial's last intermediate.
    pub(crate) fn is_complete(&self) -> bool {
        self.next_from() >= self.total
    }

    /// The index a follow-up request must resume from.
    pub(crate) fn next_from(&self) -> u64 {
        self.from
            .saturating_add(self.trial.intermediates.len() as u64)
    }

    /// How many intermediates this chunk actually carries.
    pub(crate) fn len(&self) -> usize {
        self.trial.intermediates.len()
    }

    /// The trial being walked, for the reader's own bookkeeping.
    pub(crate) fn trial_id(&self) -> TrialId {
        self.trial.id
    }

    /// Consumes the chunk into its trial head and that trial's intermediates.
    pub(crate) fn split(self) -> (FrozenTrialRepr, Vec<(u64, Vec<WireF64>)>) {
        let mut trial = self.trial;
        let intermediates = core::mem::take(&mut trial.intermediates);
        (trial, intermediates)
    }
}

/// A `sync` delta whose trial may have been split.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TrialDeltaChunkRepr {
    /// The delta's sequence number.
    pub(crate) seq: u64,
    /// The trial, whole or windowed.
    pub(crate) chunk: TrialChunkRepr,
}

/// Splits `trial` into the chunk starting at `from` that fits `budget`.
///
/// Every first item must fit the encoded page budget. A page that carries no
/// item cannot advance, but emitting an over-budget item would violate the
/// bound and force the transport to replace the response after sizing. The
/// caller can retry with a larger page budget or handle the typed refusal.
///
/// # Errors
///
/// An [`io::Error`] if measuring the payload fails.
pub(crate) fn chunk_trial(
    trial: &FrozenTrial,
    from: u64,
    limit: PageLimit,
    budget: usize,
) -> io::Result<(TrialChunkRepr, usize)> {
    let mut work = ChunkWork::default();
    chunk_trial_with_work(trial, from, limit, budget, &mut work)
}

/// [`chunk_trial`] with structural work counters for the remote server's
/// diagnostics and deterministic allocation-shape tests.
pub(crate) fn chunk_trial_with_work(
    trial: &FrozenTrial,
    from: u64,
    limit: PageLimit,
    budget: usize,
    work: &mut ChunkWork,
) -> io::Result<(TrialChunkRepr, usize)> {
    let mut repr = FrozenTrialRepr::from_trial_head(trial);
    work.trial_heads_cloned = work.trial_heads_cloned.saturating_add(1);
    // `repr` is now the head — everything whose size the study's shape bounds
    // rather than its history.
    let mut used = encoded_len(&repr)?;
    work.encoded_components = work.encoded_components.saturating_add(1);
    if used > budget {
        return Err(page_item_too_large("trial head", used, budget));
    }

    let start = usize::try_from(from)
        .unwrap_or(usize::MAX)
        .min(trial.intermediates.len());
    let end = start
        .saturating_add(limit.intermediates())
        .min(trial.intermediates.len());
    let mut window = Vec::with_capacity(end.saturating_sub(start));
    for (step, values) in &trial.intermediates[start..end] {
        work.report_rows_scanned = work.report_rows_scanned.saturating_add(1);
        // One separator per entry, so the accounting never undershoots.
        let entry_bytes = encoded_len(&IntermediateRef {
            step: *step,
            values,
        })?
        .saturating_add(1);
        work.encoded_components = work.encoded_components.saturating_add(1);
        if used.saturating_add(entry_bytes) > budget {
            if window.is_empty() {
                return Err(page_item_too_large(
                    "trial intermediate",
                    entry_bytes,
                    budget.saturating_sub(used),
                ));
            }
            break;
        }
        used = used.saturating_add(entry_bytes);
        work.report_rows_cloned = work.report_rows_cloned.saturating_add(1);
        window.push((*step, WireF64::wrap_all(values)));
    }
    repr.intermediates = window;

    Ok((
        TrialChunkRepr {
            trial: repr,
            from,
            total: trial.intermediates.len() as u64,
            session: None,
        },
        used,
    ))
}

/// Turns a bounded [`SyncPage`] into a response body that fits `limit`.
///
/// The page arrives already bounded by trial count; this bounds it by *bytes*,
/// which is the dimension a dense study actually blows. A delta dropped here is
/// simply not covered by the returned cursor, so the reader gets it next time.
///
/// # Errors
///
/// An [`io::Error`] if measuring a payload fails.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn chunk_sync_page(page: SyncPage, limit: PageLimit) -> io::Result<Payload> {
    let budget = limit.budget();
    let mut deltas = Vec::new();
    let mut dropped = false;
    let mut spent = false;
    let mut last = page.cursor;
    let mut used = 0_usize;

    for delta in page.deltas {
        // `spent` is the honest signal: a chunk that had to be truncated used up
        // whatever was left, and comparing bytes alone would miss it by the
        // width of one report — the loop stops just *below* the budget.
        if !deltas.is_empty() && (spent || used >= budget) {
            // Stop before this delta and leave the cursor behind it.
            dropped = true;
            break;
        }
        let seq = delta.seq;
        let (chunk, bytes) = match chunk_trial(&delta.trial, 0, limit, budget) {
            Ok(result) => result,
            Err(error) if !deltas.is_empty() && is_page_item_too_large(&error) => {
                dropped = true;
                break;
            }
            Err(error) => return Err(error),
        };
        if !deltas.is_empty() && used.saturating_add(bytes) > budget {
            dropped = true;
            break;
        }
        used = used.saturating_add(bytes);
        spent = !chunk.is_complete();
        last = Cursor::new(seq);
        deltas.push(TrialDeltaChunkRepr { seq, chunk });
    }

    Ok(Payload::Sync {
        deltas,
        // A dropped delta must stay uncovered; otherwise it is lost silently.
        cursor: if dropped { last } else { page.cursor },
        more: page.more || dropped,
        session: None,
    })
}

// =========================================================================
// private lifecycle-v1 DTOs
// =========================================================================

/// A lifecycle parameter value. This is intentionally separate from the
/// public `ParamValue` enum so a future trait shape does not silently become a
/// wire grammar change.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) enum LifecycleParamValueRepr {
    /// A floating-point value, including the non-finite spellings.
    F64(WireF64),
    /// A signed integer value.
    I64(i64),
    /// A categorical index.
    Cat(u32),
    /// A boolean value.
    Bool(bool),
}

impl From<ParamValue> for LifecycleParamValueRepr {
    fn from(value: ParamValue) -> Self {
        match value {
            ParamValue::F64(value) => Self::F64(WireF64(value)),
            ParamValue::I64(value) => Self::I64(value),
            ParamValue::Cat(value) => Self::Cat(value),
            ParamValue::Bool(value) => Self::Bool(value),
        }
    }
}

impl From<LifecycleParamValueRepr> for ParamValue {
    fn from(value: LifecycleParamValueRepr) -> Self {
        match value {
            LifecycleParamValueRepr::F64(value) => Self::F64(value.0),
            LifecycleParamValueRepr::I64(value) => Self::I64(value),
            LifecycleParamValueRepr::Cat(value) => Self::Cat(value),
            LifecycleParamValueRepr::Bool(value) => Self::Bool(value),
        }
    }
}

/// A tagged categorical scalar in the lifecycle grammar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub(crate) enum LifecycleChoiceValueRepr {
    /// A boolean choice.
    Bool(bool),
    /// An integer choice.
    I64(i64),
    /// A finite floating-point choice.
    F64(WireF64),
    /// A string choice.
    String(String),
}

impl From<CatChoiceValue> for LifecycleChoiceValueRepr {
    fn from(value: CatChoiceValue) -> Self {
        match value {
            CatChoiceValue::Bool(value) => Self::Bool(value),
            CatChoiceValue::I64(value) => Self::I64(value),
            CatChoiceValue::F64(value) => Self::F64(WireF64(value)),
            CatChoiceValue::String(value) => Self::String(value),
        }
    }
}

impl From<LifecycleChoiceValueRepr> for CatChoiceValue {
    fn from(value: LifecycleChoiceValueRepr) -> Self {
        match value {
            LifecycleChoiceValueRepr::Bool(value) => Self::Bool(value),
            LifecycleChoiceValueRepr::I64(value) => Self::I64(value),
            LifecycleChoiceValueRepr::F64(value) => Self::F64(value.0),
            LifecycleChoiceValueRepr::String(value) => Self::String(value),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LifecycleChoiceRepr {
    label: String,
    value: LifecycleChoiceValueRepr,
}

/// Versioned categorical payload kept inside lifecycle distributions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleChoicesRepr {
    version: u32,
    choices: Vec<LifecycleChoiceRepr>,
}

const LIFECYCLE_CATEGORICAL_VERSION: u32 = 1;

impl From<CatChoices> for LifecycleChoicesRepr {
    fn from(choices: CatChoices) -> Self {
        let records = choices
            .as_slice()
            .iter()
            .cloned()
            .zip(choices.values().iter().cloned())
            .map(|(label, value)| LifecycleChoiceRepr {
                label,
                value: value.into(),
            })
            .collect();
        Self {
            version: LIFECYCLE_CATEGORICAL_VERSION,
            choices: records,
        }
    }
}

impl TryFrom<LifecycleChoicesRepr> for CatChoices {
    type Error = Error;

    fn try_from(repr: LifecycleChoicesRepr) -> Result<Self> {
        if repr.version != LIFECYCLE_CATEGORICAL_VERSION {
            return Err(Error::Incompatible {
                param: "<categorical>".to_owned(),
                reason: format!(
                    "lifecycle categorical schema version {} is not supported",
                    repr.version
                ),
            });
        }
        CatChoices::from_typed(
            repr.choices
                .into_iter()
                .map(|choice| (choice.label, choice.value.into())),
        )
    }
}

/// A distribution translated into lifecycle-owned wire fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleDistributionRepr {
    /// A float range.
    Float {
        low: WireF64,
        high: WireF64,
        log: bool,
        step: Option<WireF64>,
    },
    /// An integer range.
    Int {
        low: i64,
        high: i64,
        log: bool,
        step: i64,
    },
    /// A versioned categorical range.
    Cat { choices: LifecycleChoicesRepr },
    /// A boolean range.
    Bool,
}

impl From<Distribution> for LifecycleDistributionRepr {
    fn from(distribution: Distribution) -> Self {
        match distribution {
            Distribution::Float {
                low,
                high,
                log,
                step,
            } => Self::Float {
                low: WireF64(low),
                high: WireF64(high),
                log,
                step: step.map(WireF64),
            },
            Distribution::Int {
                low,
                high,
                log,
                step,
            } => Self::Int {
                low,
                high,
                log,
                step,
            },
            Distribution::Cat { choices } => Self::Cat {
                choices: choices.into(),
            },
            Distribution::Bool => Self::Bool,
        }
    }
}

impl TryFrom<LifecycleDistributionRepr> for Distribution {
    type Error = Error;

    fn try_from(repr: LifecycleDistributionRepr) -> Result<Self> {
        match repr {
            LifecycleDistributionRepr::Float {
                low,
                high,
                log,
                step,
            } => Self::new_float(low.0, high.0, log, step.map(|value| value.0)),
            LifecycleDistributionRepr::Int {
                low,
                high,
                log,
                step,
            } => Self::new_int(low, high, log, step),
            LifecycleDistributionRepr::Cat { choices } => Ok(Self::cat(choices.try_into()?)),
            LifecycleDistributionRepr::Bool => Ok(Self::boolean()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleParamEntryRepr {
    name: String,
    distribution: LifecycleDistributionRepr,
    value: LifecycleParamValueRepr,
}

impl From<ParamWrite> for LifecycleParamEntryRepr {
    fn from((name, distribution, value): ParamWrite) -> Self {
        Self {
            name,
            distribution: distribution.into(),
            value: value.into(),
        }
    }
}

pub(crate) fn lifecycle_batch_to_repr(batch: &[ParamWrite]) -> Vec<LifecycleParamEntryRepr> {
    batch.iter().cloned().map(Into::into).collect()
}

pub(crate) fn lifecycle_batch_from_repr(
    batch: Vec<LifecycleParamEntryRepr>,
) -> Result<Vec<ParamWrite>> {
    batch
        .into_iter()
        .map(|entry| {
            Ok((
                entry.name,
                entry.distribution.try_into()?,
                entry.value.into(),
            ))
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum LifecycleScopeRepr {
    /// Study-scoped state.
    Study(u64),
    /// Sampler-scoped state.
    Sampler(u64),
    /// Scheduler-scoped state.
    Scheduler(u64),
    /// Trial-scoped state.
    Trial(u64),
    /// Named study state.
    Named { study: u64, name: String },
}

impl From<Scope> for LifecycleScopeRepr {
    fn from(scope: Scope) -> Self {
        match scope {
            Scope::Study(study) => Self::Study(study.get()),
            Scope::Sampler(study) => Self::Sampler(study.get()),
            Scope::Scheduler(study) => Self::Scheduler(study.get()),
            Scope::Trial(trial) => Self::Trial(trial.get()),
            Scope::Named(study, name) => Self::Named {
                study: study.get(),
                name,
            },
        }
    }
}

impl From<LifecycleScopeRepr> for Scope {
    fn from(scope: LifecycleScopeRepr) -> Self {
        match scope {
            LifecycleScopeRepr::Study(study) => Self::Study(StudyId::new(study)),
            LifecycleScopeRepr::Sampler(study) => Self::Sampler(StudyId::new(study)),
            LifecycleScopeRepr::Scheduler(study) => Self::Scheduler(StudyId::new(study)),
            LifecycleScopeRepr::Trial(trial) => Self::Trial(TrialId::new(trial)),
            LifecycleScopeRepr::Named { study, name } => Self::Named(StudyId::new(study), name),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleStateBlobRepr {
    kind: String,
    version: u32,
    data: serde_json::Value,
}

impl From<StateBlob> for LifecycleStateBlobRepr {
    fn from(blob: StateBlob) -> Self {
        Self {
            kind: blob.kind,
            version: blob.version,
            data: blob.data,
        }
    }
}

impl From<LifecycleStateBlobRepr> for StateBlob {
    fn from(blob: LifecycleStateBlobRepr) -> Self {
        Self {
            kind: blob.kind,
            version: blob.version,
            data: blob.data,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleStateWriteRepr {
    scope: LifecycleScopeRepr,
    blob: LifecycleStateBlobRepr,
}

impl LifecycleStateWriteRepr {
    pub(crate) fn into_core(self) -> (Scope, StateBlob) {
        (self.scope.into(), self.blob.into())
    }
}

/// A private, explicit representation of one terminal-finalization key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxKeyRepr {
    trial: u64,
    worker: u64,
    epoch: u64,
}

impl From<OutboxKey> for LifecycleOutboxKeyRepr {
    fn from(key: OutboxKey) -> Self {
        Self {
            trial: key.trial_id().get(),
            worker: key.worker().get(),
            epoch: key.epoch(),
        }
    }
}

impl From<LifecycleOutboxKeyRepr> for OutboxKey {
    fn from(key: LifecycleOutboxKeyRepr) -> Self {
        Self::new(
            TrialId::new(key.trial),
            WorkerId::new(key.worker),
            key.epoch,
        )
    }
}

/// One effect in the version-one finalization grammar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub(crate) enum LifecycleOutboxEffectRepr {
    /// Resume a paused trial.
    Resume { trial: u64 },
    /// Create a retry/fork replacement exactly once.
    CreateReplacement {
        template: TrialTemplateRepr,
        attempt: u32,
        retry_of: Option<u64>,
        max_trials: Option<u64>,
        /// Additive v5 field: present only for a restart replacement.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        restart: Option<LifecycleReplacementRestartRepr>,
    },
}

/// The donor and mode of a restart replacement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleReplacementRestartRepr {
    donor: u64,
    mode: RestartMode,
}

impl From<OutboxEffect> for LifecycleOutboxEffectRepr {
    fn from(effect: OutboxEffect) -> Self {
        match effect {
            OutboxEffect::Resume { trial } => Self::Resume { trial: trial.get() },
            OutboxEffect::CreateReplacement(replacement) => Self::CreateReplacement {
                template: replacement.template.into(),
                attempt: replacement.attempt,
                retry_of: replacement.retry_of.map(TrialId::get),
                max_trials: replacement.max_trials,
                restart: replacement
                    .restart
                    .map(|restart| LifecycleReplacementRestartRepr {
                        donor: restart.donor.get(),
                        mode: restart.mode,
                    }),
            },
        }
    }
}

impl From<LifecycleOutboxEffectRepr> for OutboxEffect {
    fn from(effect: LifecycleOutboxEffectRepr) -> Self {
        match effect {
            LifecycleOutboxEffectRepr::Resume { trial } => Self::Resume {
                trial: TrialId::new(trial),
            },
            LifecycleOutboxEffectRepr::CreateReplacement {
                template,
                attempt,
                retry_of,
                max_trials,
                restart,
            } => {
                let replacement =
                    ReplacementSpec::new(template.into(), attempt, retry_of.map(TrialId::new))
                        .with_max_trials(max_trials);
                Self::CreateReplacement(match restart {
                    Some(restart) => {
                        replacement.with_restart(TrialId::new(restart.donor), restart.mode)
                    }
                    None => replacement,
                })
            }
        }
    }
}

/// A stable effect id and action in the version-one finalization grammar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxEffectIntentRepr {
    id: u32,
    effect: LifecycleOutboxEffectRepr,
}

impl From<OutboxEffectIntent> for LifecycleOutboxEffectIntentRepr {
    fn from(intent: OutboxEffectIntent) -> Self {
        Self {
            id: intent.id,
            effect: intent.effect.into(),
        }
    }
}

impl From<LifecycleOutboxEffectIntentRepr> for OutboxEffectIntent {
    fn from(intent: LifecycleOutboxEffectIntentRepr) -> Self {
        Self::new(intent.id, intent.effect.into())
    }
}

/// The initial callback state and effect set committed with a terminal result.
///
/// Conversion intentionally preserves effect order and duplicate ids. The
/// lifecycle planner owns duplicate validation, and must see the original
/// payload so it can return its typed `Conflict` (including for terminal and
/// stale-failure requests).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleFinalizationIntentRepr {
    #[serde(default)]
    sampler_state: Option<LifecycleStateBlobRepr>,
    #[serde(default)]
    scheduler_state: Option<LifecycleStateBlobRepr>,
    #[serde(default)]
    effects: Vec<LifecycleOutboxEffectIntentRepr>,
}

impl From<FinalizationIntent> for LifecycleFinalizationIntentRepr {
    fn from(intent: FinalizationIntent) -> Self {
        Self {
            sampler_state: intent.sampler_state.map(Into::into),
            scheduler_state: intent.scheduler_state.map(Into::into),
            effects: intent.effects.into_iter().map(Into::into).collect(),
        }
    }
}

impl TryFrom<LifecycleFinalizationIntentRepr> for FinalizationIntent {
    type Error = Error;

    fn try_from(intent: LifecycleFinalizationIntentRepr) -> Result<Self> {
        let mut converted = FinalizationIntent::new();
        if let Some(state) = intent.sampler_state {
            converted = converted.with_sampler_state(state.into());
        }
        if let Some(state) = intent.scheduler_state {
            converted = converted.with_scheduler_state(state.into());
        }
        for effect in intent.effects {
            let id = effect.id;
            let action: OutboxEffect = effect.effect.into();
            converted = converted.with_effect(OutboxEffectIntent::new(id, action));
        }
        Ok(converted)
    }
}

/// The explicit phase tag used by lifecycle-v1 outbox operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum LifecycleOutboxPhaseRepr {
    Initial,
    Sampler,
    Scheduler,
    Resume,
    Effects,
    Done,
}

impl From<OutboxPhase> for LifecycleOutboxPhaseRepr {
    fn from(phase: OutboxPhase) -> Self {
        match phase {
            OutboxPhase::Initial => Self::Initial,
            OutboxPhase::Sampler => Self::Sampler,
            OutboxPhase::Scheduler => Self::Scheduler,
            OutboxPhase::Resume => Self::Resume,
            OutboxPhase::Effects => Self::Effects,
            OutboxPhase::Done => Self::Done,
        }
    }
}

impl From<LifecycleOutboxPhaseRepr> for OutboxPhase {
    fn from(phase: LifecycleOutboxPhaseRepr) -> Self {
        match phase {
            LifecycleOutboxPhaseRepr::Initial => Self::Initial,
            LifecycleOutboxPhaseRepr::Sampler => Self::Sampler,
            LifecycleOutboxPhaseRepr::Scheduler => Self::Scheduler,
            LifecycleOutboxPhaseRepr::Resume => Self::Resume,
            LifecycleOutboxPhaseRepr::Effects => Self::Effects,
            LifecycleOutboxPhaseRepr::Done => Self::Done,
        }
    }
}

/// A stable effect key, including its parent terminal-finalization key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxEffectKeyRepr {
    outbox: LifecycleOutboxKeyRepr,
    effect: u32,
}

impl From<OutboxEffectKey> for LifecycleOutboxEffectKeyRepr {
    fn from(key: OutboxEffectKey) -> Self {
        Self {
            outbox: key.outbox().into(),
            effect: key.effect_id(),
        }
    }
}

impl From<LifecycleOutboxEffectKeyRepr> for OutboxEffectKey {
    fn from(key: LifecycleOutboxEffectKeyRepr) -> Self {
        Self::new(key.outbox.into(), key.effect)
    }
}

/// A durable outbox record in the private lifecycle-v1 grammar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxRecordRepr {
    key: LifecycleOutboxKeyRepr,
    terminal: LifecycleTerminalOutcomeRepr,
    phase: LifecycleOutboxPhaseRepr,
    intent: LifecycleFinalizationIntentRepr,
    #[serde(default)]
    completed_effects: Vec<LifecycleOutboxEffectKeyRepr>,
}

impl From<OutboxRecord> for LifecycleOutboxRecordRepr {
    fn from(record: OutboxRecord) -> Self {
        Self {
            key: record.key.into(),
            terminal: record.terminal.into(),
            phase: record.phase.into(),
            intent: record.intent.into(),
            completed_effects: record
                .completed_effects
                .into_iter()
                .map(Into::into)
                .collect(),
        }
    }
}

impl TryFrom<LifecycleOutboxRecordRepr> for OutboxRecord {
    type Error = Error;

    fn try_from(record: LifecycleOutboxRecordRepr) -> Result<Self> {
        let key: OutboxKey = record.key.into();
        let intent: FinalizationIntent = record.intent.try_into()?;
        let mut completed = Vec::new();
        let mut completed_ids = BTreeSet::new();
        for effect in record.completed_effects {
            let effect: OutboxEffectKey = effect.into();
            if effect.outbox() != key {
                return Err(Error::Conflict(
                    "remote outbox completion key has the wrong parent".into(),
                ));
            }
            if !completed_ids.insert(effect) {
                return Err(Error::Conflict(
                    "remote outbox record repeats a completed effect".into(),
                ));
            }
            if !intent
                .effects
                .iter()
                .any(|candidate| candidate.id() == effect.effect_id())
            {
                return Err(Error::Conflict(
                    "remote outbox record completes an unknown effect".into(),
                ));
            }
            completed.push(effect);
        }
        Ok(Self {
            key,
            terminal: record.terminal.into(),
            phase: record.phase.into(),
            intent,
            completed_effects: completed,
        })
    }
}

/// The opaque study-scoped cursor used by bounded outbox traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxCursorRepr {
    study: u64,
    horizon: u64,
    position: u64,
    key: LifecycleOutboxKeyRepr,
}

impl From<OutboxCursor> for LifecycleOutboxCursorRepr {
    fn from(cursor: OutboxCursor) -> Self {
        Self {
            study: cursor.study().get(),
            horizon: cursor.horizon(),
            position: cursor.position(),
            key: cursor.key().into(),
        }
    }
}

impl From<LifecycleOutboxCursorRepr> for OutboxCursor {
    fn from(cursor: LifecycleOutboxCursorRepr) -> Self {
        Self::new(
            StudyId::new(cursor.study),
            cursor.horizon,
            cursor.position,
            cursor.key.into(),
        )
    }
}

/// A bounded outbox page request in the private lifecycle grammar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxPageRequestRepr {
    study: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    after: Option<LifecycleOutboxCursorRepr>,
    max_records: u64,
    max_bytes: u64,
}

impl From<OutboxPageRequest> for LifecycleOutboxPageRequestRepr {
    fn from(request: OutboxPageRequest) -> Self {
        Self {
            study: request.study().get(),
            after: request.after().map(Into::into),
            max_records: request.max_records() as u64,
            max_bytes: request.max_bytes() as u64,
        }
    }
}

impl TryFrom<LifecycleOutboxPageRequestRepr> for OutboxPageRequest {
    type Error = Error;

    fn try_from(request: LifecycleOutboxPageRequestRepr) -> Result<Self> {
        let max_records =
            usize::try_from(request.max_records).map_err(|_| Error::ResourceLimit {
                resource: "outbox page records".to_owned(),
                limit: usize::MAX,
            })?;
        let max_bytes = usize::try_from(request.max_bytes).map_err(|_| Error::ResourceLimit {
            resource: "outbox page bytes".to_owned(),
            limit: usize::MAX,
        })?;
        if max_records > MAX_OUTBOX_PAGE_RECORDS {
            return Err(Error::ResourceLimit {
                resource: "outbox page records".to_owned(),
                limit: MAX_OUTBOX_PAGE_RECORDS,
            });
        }
        if max_bytes > MAX_OUTBOX_PAGE_BYTES {
            return Err(Error::ResourceLimit {
                resource: "outbox page bytes".to_owned(),
                limit: MAX_OUTBOX_PAGE_BYTES,
            });
        }
        let after = request.after;
        let request =
            OutboxPageRequest::try_new(StudyId::new(request.study), max_records, max_bytes)?;
        Ok(match after {
            Some(after) => request.with_after(after.into()),
            None => request,
        })
    }
}

/// One bounded outbox record and its post-record cursor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxPageItemRepr {
    cursor: LifecycleOutboxCursorRepr,
    record: LifecycleOutboxRecordRepr,
}

impl From<OutboxPageItem> for LifecycleOutboxPageItemRepr {
    fn from(item: OutboxPageItem) -> Self {
        Self {
            cursor: item.cursor.into(),
            record: item.record.into(),
        }
    }
}

impl TryFrom<LifecycleOutboxPageItemRepr> for OutboxPageItem {
    type Error = Error;

    fn try_from(item: LifecycleOutboxPageItemRepr) -> Result<Self> {
        Ok(Self::new(item.cursor.into(), item.record.try_into()?))
    }
}

/// A bounded outbox page returned by the private lifecycle grammar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxPageRepr {
    items: Vec<LifecycleOutboxPageItemRepr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    next: Option<LifecycleOutboxCursorRepr>,
    horizon: u64,
    more: bool,
}

impl From<OutboxPage> for LifecycleOutboxPageRepr {
    fn from(page: OutboxPage) -> Self {
        Self {
            items: page.items.into_iter().map(Into::into).collect(),
            next: page.next.map(Into::into),
            horizon: page.horizon,
            more: page.more,
        }
    }
}

impl TryFrom<LifecycleOutboxPageRepr> for OutboxPage {
    type Error = Error;

    fn try_from(page: LifecycleOutboxPageRepr) -> Result<Self> {
        let items = page
            .items
            .into_iter()
            .map(TryInto::try_into)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::new(
            items,
            page.next.map(Into::into),
            page.horizon,
            page.more,
        ))
    }
}

/// A phase advance with optional seam-state replacement and newly discovered
/// effects.
///
/// Conversion intentionally performs no effect-id validation. The backend
/// planner first checks whether the requested phase already passed; in that
/// case even malformed or conflicting payload is an idempotent no-op. If the
/// phase is current, the planner validates the preserved payload itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxAdvanceRepr {
    key: LifecycleOutboxKeyRepr,
    phase: LifecycleOutboxPhaseRepr,
    #[serde(default)]
    sampler_state: Option<LifecycleStateBlobRepr>,
    #[serde(default)]
    scheduler_state: Option<LifecycleStateBlobRepr>,
    #[serde(default)]
    effects: Vec<LifecycleOutboxEffectIntentRepr>,
}

impl From<OutboxAdvanceRequest> for LifecycleOutboxAdvanceRepr {
    fn from(request: OutboxAdvanceRequest) -> Self {
        Self {
            key: request.key.into(),
            phase: request.phase.into(),
            sampler_state: request.sampler_state.map(Into::into),
            scheduler_state: request.scheduler_state.map(Into::into),
            effects: request.effects.into_iter().map(Into::into).collect(),
        }
    }
}

impl TryFrom<LifecycleOutboxAdvanceRepr> for OutboxAdvanceRequest {
    type Error = Error;

    fn try_from(request: LifecycleOutboxAdvanceRepr) -> Result<Self> {
        let mut converted = Self::new(request.key.into(), request.phase.into());
        if let Some(state) = request.sampler_state {
            converted = converted.with_sampler_state(state.into());
        }
        if let Some(state) = request.scheduler_state {
            converted = converted.with_scheduler_state(state.into());
        }
        for effect in request.effects {
            converted = converted.with_effect(effect.into());
        }
        Ok(converted)
    }
}

/// A request to complete one externally executed effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxEffectCompletionRepr {
    key: LifecycleOutboxEffectKeyRepr,
}

impl From<OutboxEffectCompletion> for LifecycleOutboxEffectCompletionRepr {
    fn from(request: OutboxEffectCompletion) -> Self {
        Self {
            key: request.key.into(),
        }
    }
}

impl From<LifecycleOutboxEffectCompletionRepr> for OutboxEffectCompletion {
    fn from(request: LifecycleOutboxEffectCompletionRepr) -> Self {
        Self::new(request.key.into())
    }
}

/// A terminal trial state replacement that is not owner-fenced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleFinalizedStateRepr {
    trial: u64,
    scope: LifecycleScopeRepr,
    blob: LifecycleStateBlobRepr,
}

impl From<FinalizedStateRequest> for LifecycleFinalizedStateRepr {
    fn from(request: FinalizedStateRequest) -> Self {
        Self {
            trial: request.trial.get(),
            scope: request.scope.into(),
            blob: request.blob.into(),
        }
    }
}

impl From<LifecycleFinalizedStateRepr> for FinalizedStateRequest {
    fn from(request: LifecycleFinalizedStateRepr) -> Self {
        Self::new(
            TrialId::new(request.trial),
            request.scope.into(),
            request.blob.into(),
        )
    }
}

/// An idempotent replacement-creation result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum LifecycleReplacementOutcomeRepr {
    Created(LifecycleReservationRepr),
    AlreadyCreated(LifecycleReservationRepr),
    Exhausted,
}

impl From<ReplacementOutcome> for LifecycleReplacementOutcomeRepr {
    fn from(outcome: ReplacementOutcome) -> Self {
        match outcome {
            ReplacementOutcome::Created(reservation) => Self::Created(reservation.into()),
            ReplacementOutcome::AlreadyCreated(reservation) => {
                Self::AlreadyCreated(reservation.into())
            }
            ReplacementOutcome::Exhausted => Self::Exhausted,
        }
    }
}

impl From<LifecycleReplacementOutcomeRepr> for ReplacementOutcome {
    fn from(outcome: LifecycleReplacementOutcomeRepr) -> Self {
        match outcome {
            LifecycleReplacementOutcomeRepr::Created(reservation) => {
                Self::Created(reservation.into())
            }
            LifecycleReplacementOutcomeRepr::AlreadyCreated(reservation) => {
                Self::AlreadyCreated(reservation.into())
            }
            LifecycleReplacementOutcomeRepr::Exhausted => Self::Exhausted,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleReservationRepr {
    trial: u64,
}

impl From<TrialReservation> for LifecycleReservationRepr {
    fn from(reservation: TrialReservation) -> Self {
        Self {
            trial: reservation.trial_id().get(),
        }
    }
}

impl From<LifecycleReservationRepr> for TrialReservation {
    fn from(reservation: LifecycleReservationRepr) -> Self {
        Self::from_parts(TrialId::new(reservation.trial))
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct LifecycleOwnerTokenRepr {
    trial: u64,
    worker: u64,
    epoch: u64,
}

impl From<TrialOwnerToken> for LifecycleOwnerTokenRepr {
    fn from(token: TrialOwnerToken) -> Self {
        Self {
            trial: token.trial_id().get(),
            worker: token.worker().get(),
            epoch: token.epoch(),
        }
    }
}

impl From<LifecycleOwnerTokenRepr> for TrialOwnerToken {
    fn from(token: LifecycleOwnerTokenRepr) -> Self {
        Self::from_parts(
            TrialId::new(token.trial),
            WorkerId::new(token.worker),
            token.epoch,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum LifecycleTrialStateRepr {
    /// Waiting for a worker.
    Waiting,
    /// Owned by a worker.
    Running,
    /// Paused and eligible for reclaim.
    Paused,
    /// Successfully complete.
    Complete,
    /// Pruned by a scheduler.
    Pruned,
    /// Failed.
    Failed,
}

impl From<TrialState> for LifecycleTrialStateRepr {
    fn from(state: TrialState) -> Self {
        match state {
            TrialState::Waiting => Self::Waiting,
            TrialState::Running => Self::Running,
            TrialState::Paused => Self::Paused,
            TrialState::Complete => Self::Complete,
            TrialState::Pruned => Self::Pruned,
            TrialState::Failed => Self::Failed,
        }
    }
}

impl From<LifecycleTrialStateRepr> for TrialState {
    fn from(state: LifecycleTrialStateRepr) -> Self {
        match state {
            LifecycleTrialStateRepr::Waiting => Self::Waiting,
            LifecycleTrialStateRepr::Running => Self::Running,
            LifecycleTrialStateRepr::Paused => Self::Paused,
            LifecycleTrialStateRepr::Complete => Self::Complete,
            LifecycleTrialStateRepr::Pruned => Self::Pruned,
            LifecycleTrialStateRepr::Failed => Self::Failed,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct LifecycleObservationRepr {
    trial: u64,
    state: LifecycleTrialStateRepr,
    owner: Option<u64>,
    epoch: u64,
    heartbeat_millis: Option<u64>,
    heartbeat_seq: u64,
}

impl From<LeaseObservation> for LifecycleObservationRepr {
    fn from(observation: LeaseObservation) -> Self {
        Self {
            trial: observation.trial_id().get(),
            state: observation.state().into(),
            owner: observation.owner().map(WorkerId::get),
            epoch: observation.epoch(),
            heartbeat_millis: observation.heartbeat_millis(),
            heartbeat_seq: observation.heartbeat_seq(),
        }
    }
}

impl From<LifecycleObservationRepr> for LeaseObservation {
    fn from(observation: LifecycleObservationRepr) -> Self {
        Self::from_parts(
            TrialId::new(observation.trial),
            observation.state.into(),
            observation.owner.map(WorkerId::new),
            observation.epoch,
            observation.heartbeat_millis,
            observation.heartbeat_seq,
        )
    }
}

/// The opaque study-wide finalization owner token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleFinalizationTokenRepr {
    study: u64,
    fence: u64,
}

impl From<FinalizationToken> for LifecycleFinalizationTokenRepr {
    fn from(token: FinalizationToken) -> Self {
        Self {
            study: token.study().get(),
            fence: token.fence(),
        }
    }
}

impl From<LifecycleFinalizationTokenRepr> for FinalizationToken {
    fn from(token: LifecycleFinalizationTokenRepr) -> Self {
        Self::from_parts(StudyId::new(token.study), token.fence)
    }
}

/// One read-only observation of a study-wide finalization claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleFinalizationObservationRepr {
    study: u64,
    fence: u64,
    heartbeat_seq: u64,
    held: bool,
}

impl From<FinalizationObservation> for LifecycleFinalizationObservationRepr {
    fn from(observation: FinalizationObservation) -> Self {
        Self {
            study: observation.study().get(),
            fence: observation.fence(),
            heartbeat_seq: observation.heartbeat_seq(),
            held: observation.held(),
        }
    }
}

impl From<LifecycleFinalizationObservationRepr> for FinalizationObservation {
    fn from(observation: LifecycleFinalizationObservationRepr) -> Self {
        Self::from_parts(
            StudyId::new(observation.study),
            observation.fence,
            observation.heartbeat_seq,
            observation.held,
        )
    }
}

/// A finalization claim acquisition request, including an optional exact stale
/// observation used for reclaim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleFinalizationAcquireRepr {
    study: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stale_observation: Option<LifecycleFinalizationObservationRepr>,
}

impl From<FinalizationAcquireRequest> for LifecycleFinalizationAcquireRepr {
    fn from(request: FinalizationAcquireRequest) -> Self {
        Self {
            study: request.study.get(),
            stale_observation: request.stale_observation.map(Into::into),
        }
    }
}

impl From<LifecycleFinalizationAcquireRepr> for FinalizationAcquireRequest {
    fn from(request: LifecycleFinalizationAcquireRepr) -> Self {
        let request = Self::new(StudyId::new(request.study));
        request.stale_observation.map_or(request, |observation| {
            request.with_stale_observation(observation)
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleClaimTargetRepr {
    /// A newly reserved trial.
    Reservation(LifecycleReservationRepr),
    /// A paused trial being reclaimed.
    Paused { trial: u64 },
}

impl From<ClaimTarget> for LifecycleClaimTargetRepr {
    fn from(target: ClaimTarget) -> Self {
        match target {
            ClaimTarget::Reservation(reservation) => Self::Reservation(reservation.into()),
            ClaimTarget::Paused(trial) => Self::Paused { trial: trial.get() },
        }
    }
}

impl From<LifecycleClaimTargetRepr> for ClaimTarget {
    fn from(target: LifecycleClaimTargetRepr) -> Self {
        match target {
            LifecycleClaimTargetRepr::Reservation(reservation) => {
                Self::Reservation(reservation.into())
            }
            LifecycleClaimTargetRepr::Paused { trial } => Self::Paused(TrialId::new(trial)),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleMutationRepr {
    /// Write sampled parameters and distributions.
    WriteParams { batch: Vec<LifecycleParamEntryRepr> },
    /// Write one intermediate report with safe floats.
    Report { step: u64, values: Vec<WireF64> },
    /// Insert or replace one trial user attribute.
    SetUserAttr {
        key: String,
        value: serde_json::Value,
    },
    /// Write a trial-owned state blob.
    PutState {
        scope: LifecycleScopeRepr,
        blob: LifecycleStateBlobRepr,
    },
    /// Write the canonical constraint blob while establishing/checking study
    /// arity atomically in the backend.
    PutConstraints {
        scope: LifecycleScopeRepr,
        blob: LifecycleStateBlobRepr,
        arity: u32,
    },
    /// Pause the current owner.
    Pause,
    /// Pause the current owner while replacing both study seam states.
    PauseWithState {
        #[serde(default)]
        sampler_state: Option<LifecycleStateBlobRepr>,
        #[serde(default)]
        scheduler_state: Option<LifecycleStateBlobRepr>,
    },
}

impl From<FencedMutation> for LifecycleMutationRepr {
    fn from(mutation: FencedMutation) -> Self {
        match mutation {
            FencedMutation::WriteParams(batch) => Self::WriteParams {
                batch: lifecycle_batch_to_repr(&batch),
            },
            FencedMutation::Report { step, values } => Self::Report {
                step,
                values: WireF64::wrap_all(&values),
            },
            FencedMutation::SetUserAttr { key, value } => Self::SetUserAttr { key, value },
            FencedMutation::PutState { scope, blob } => Self::PutState {
                scope: scope.into(),
                blob: blob.into(),
            },
            FencedMutation::PutConstraints { scope, blob, arity } => Self::PutConstraints {
                scope: scope.into(),
                blob: blob.into(),
                arity,
            },
            FencedMutation::Pause => Self::Pause,
            FencedMutation::PauseWithState {
                sampler_state,
                scheduler_state,
            } => Self::PauseWithState {
                sampler_state: sampler_state.map(Into::into),
                scheduler_state: scheduler_state.map(Into::into),
            },
        }
    }
}

impl LifecycleMutationRepr {
    pub(crate) fn into_core(self) -> Result<FencedMutation> {
        match self {
            Self::WriteParams { batch } => Ok(FencedMutation::WriteParams(
                lifecycle_batch_from_repr(batch)?,
            )),
            Self::Report { step, values } => Ok(FencedMutation::Report {
                step,
                values: WireF64::unwrap_all(&values),
            }),
            Self::SetUserAttr { key, value } => Ok(FencedMutation::SetUserAttr { key, value }),
            Self::PutState { scope, blob } => Ok(FencedMutation::PutState {
                scope: scope.into(),
                blob: blob.into(),
            }),
            Self::PutConstraints { scope, blob, arity } => Ok(FencedMutation::PutConstraints {
                scope: scope.into(),
                blob: blob.into(),
                arity,
            }),
            Self::Pause => Ok(FencedMutation::Pause),
            Self::PauseWithState {
                sampler_state,
                scheduler_state,
            } => Ok(FencedMutation::PauseWithState {
                sampler_state: sampler_state.map(Into::into),
                scheduler_state: scheduler_state.map(Into::into),
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum LifecycleTerminalOutcomeRepr {
    /// Complete with safe objective values.
    Complete { values: Vec<WireF64> },
    /// Prune the trial.
    Pruned,
    /// Fail the trial with a durable reason.
    Failed { reason: String },
}

impl From<TerminalOutcome> for LifecycleTerminalOutcomeRepr {
    fn from(outcome: TerminalOutcome) -> Self {
        match outcome {
            TerminalOutcome::Complete(values) => Self::Complete {
                values: WireF64::wrap_all(&values),
            },
            TerminalOutcome::Pruned => Self::Pruned,
            TerminalOutcome::Failed(reason) => Self::Failed { reason },
        }
    }
}

impl From<LifecycleTerminalOutcomeRepr> for TerminalOutcome {
    fn from(outcome: LifecycleTerminalOutcomeRepr) -> Self {
        match outcome {
            LifecycleTerminalOutcomeRepr::Complete { values } => {
                Self::Complete(WireF64::unwrap_all(&values))
            }
            LifecycleTerminalOutcomeRepr::Pruned => Self::Pruned,
            LifecycleTerminalOutcomeRepr::Failed { reason } => Self::Failed(reason),
        }
    }
}

/// A private V1 operation identity. The server keeps the completed response
/// under this key so a client can reconnect and replay the exact same
/// mutation after losing its response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct LifecycleOperationId {
    /// The operation-id grammar version.
    pub(crate) version: u32,
    /// A client-process namespace, unique for the lifetime of the server in
    /// normal operation.
    pub(crate) client: u64,
    /// A monotonically increasing operation number within that namespace.
    pub(crate) sequence: u64,
}

impl LifecycleOperationId {
    /// Builds a V1 operation identity.
    pub(crate) const fn v1(client: u64, sequence: u64) -> Self {
        Self {
            version: LIFECYCLE_OPERATION_VERSION,
            client,
            sequence,
        }
    }

    /// Whether this id uses the operation-id grammar understood by this build.
    pub(crate) const fn is_v1(self) -> bool {
        self.version == LIFECYCLE_OPERATION_VERSION
    }

    /// Reduces the private three-part replay identity to the telemetry
    /// contract's single `u64` operation field without discarding the client
    /// namespace. The reduction is for joining bounded diagnostics, not an
    /// authentication value; unlike using `sequence` alone, two clients that
    /// issue the same sequence do not intentionally share one correlation.
    pub(crate) const fn telemetry_operation(self) -> OperationId {
        let mut mixed = 0x9e37_79b9_7f4a_7c15_u64 ^ self.version as u64;
        mixed = mixed
            .wrapping_add(self.client)
            .rotate_left(27)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ self.sequence.rotate_left(31)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^= mixed >> 31;
        mixed = mixed.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed ^= mixed >> 27;
        OperationId::new(if mixed == 0 { 1 } else { mixed })
    }
}

/// The request body paired with its private V1 operation identity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleV1RequestEnvelope {
    /// The idempotency key for this logical operation.
    pub(crate) operation_id: LifecycleOperationId,
    /// Whether this frame starts execution or retries after a lost response.
    #[serde(default)]
    pub(crate) attempt: LifecycleAttempt,
    /// The caller's lifecycle correlation id.
    ///
    /// Deliberately *not* the same thing as `operation_id`, which exists to
    /// make a replayed mutation idempotent and is minted per call. This one is
    /// minted per trial lifecycle by the study that owns it, so a claim, its
    /// renewals and its terminal commit all arrive at the server carrying the
    /// id the worker's own events carry — which is what makes a log on one
    /// machine joinable to a log on the other. Defaulted so a frame written
    /// before it existed decodes as [`OperationId::NONE`] rather than failing.
    /// The core outbox/finalized-state request bodies remain source-compatible
    /// and carry no durable operation field. Their additive lifecycle context
    /// methods supply this envelope value when a live caller has one; legacy
    /// and recovery calls leave it as `NONE`, while `operation_id` remains the
    /// replay identity.
    #[serde(default)]
    pub(crate) correlation: OperationId,
    /// The version-one lifecycle request DTO.
    pub(crate) request: LifecycleV1Request,
}

/// The only lifecycle request envelope. The version is explicit and separate
/// from the existing CRUD request grammar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleRequestEnvelope {
    /// Version one of the lifecycle grammar.
    #[serde(rename = "LifecycleV1")]
    LifecycleV1(LifecycleV1RequestEnvelope),
}

/// Version-one lifecycle operations. These fields are private DTOs rather
/// than a serialization of `TrialLifecycleStorage` itself.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleV1Request {
    /// Reserve and create if the durable budget allows it.
    ReserveAndCreate {
        study: u64,
        max_trials: Option<u64>,
        #[serde(default)]
        template: Option<TrialTemplateRepr>,
    },
    /// Conditionally abandon an unclaimed reservation.
    Abandon {
        reservation: LifecycleReservationRepr,
        reason: String,
    },
    /// Read the complete lease observation.
    Observe { trial: u64 },
    /// Read the study-wide finalization ownership observation.
    ObserveFinalization { study: u64 },
    /// Acquire or reclaim the study-wide finalization owner.
    AcquireFinalization {
        request: LifecycleFinalizationAcquireRepr,
    },
    /// Renew a held study-wide finalization owner.
    RenewFinalization {
        token: LifecycleFinalizationTokenRepr,
    },
    /// Release a held study-wide finalization owner.
    ReleaseFinalization {
        token: LifecycleFinalizationTokenRepr,
    },
    /// Claim a reservation or paused trial with initial data.
    Claim {
        target: LifecycleClaimTargetRepr,
        worker: u64,
        heartbeat_millis: u64,
        #[serde(default)]
        params: Vec<LifecycleParamEntryRepr>,
        #[serde(default)]
        state: Option<LifecycleStateWriteRepr>,
    },
    /// Renew an owner token.
    Renew {
        token: LifecycleOwnerTokenRepr,
        heartbeat_millis: u64,
    },
    /// Conditionally fail a stale owner.
    FailStale {
        observation: LifecycleObservationRepr,
        now_millis: u64,
        grace_millis: u64,
        reason: String,
        #[serde(default)]
        intent: LifecycleFinalizationIntentRepr,
    },
    /// Apply one fenced mutation.
    FencedMutate {
        token: LifecycleOwnerTokenRepr,
        mutation: LifecycleMutationRepr,
    },
    /// Apply one fenced terminal outcome.
    Terminal {
        token: LifecycleOwnerTokenRepr,
        outcome: LifecycleTerminalOutcomeRepr,
    },
    /// Atomically commit a terminal outcome and its initial outbox intent.
    TerminalWithIntent {
        token: LifecycleOwnerTokenRepr,
        outcome: LifecycleTerminalOutcomeRepr,
        intent: LifecycleFinalizationIntentRepr,
    },
    /// Atomically commit a terminal result and initial intent under a
    /// study-wide finalization owner.
    TerminalWithIntentOwned {
        owner: LifecycleFinalizationTokenRepr,
        token: LifecycleOwnerTokenRepr,
        outcome: LifecycleTerminalOutcomeRepr,
        intent: LifecycleFinalizationIntentRepr,
    },
    /// Apply one fenced mutation under a study-wide finalization owner.
    MutateOwned {
        owner: LifecycleFinalizationTokenRepr,
        token: LifecycleOwnerTokenRepr,
        mutation: LifecycleMutationRepr,
    },
    /// Advance one outbox phase under a study-wide finalization owner.
    AdvanceOutboxOwned {
        owner: LifecycleFinalizationTokenRepr,
        request: LifecycleOutboxAdvanceRepr,
    },
    /// Atomically advance one outbox phase and any current-phase payload.
    AdvanceOutbox { request: LifecycleOutboxAdvanceRepr },
    /// Read one outbox record.
    GetOutbox { key: LifecycleOutboxKeyRepr },
    /// List all outbox records in key order.
    ListOutbox,
    /// Read one bounded study-scoped outbox page.
    ListOutboxPage {
        request: LifecycleOutboxPageRequestRepr,
    },
    /// Acknowledge one externally executed effect.
    CompleteOutboxEffect {
        request: LifecycleOutboxEffectCompletionRepr,
    },
    /// Idempotently create a replacement for one effect key.
    CreateReplacement { key: LifecycleOutboxEffectKeyRepr },
    /// Replace state on a terminal lifecycle-managed trial.
    PutFinalizedState {
        request: LifecycleFinalizedStateRepr,
    },
}

impl LifecycleV1Request {
    /// Stable operation name used only for tracing.
    pub(crate) const fn method(&self) -> &'static str {
        match self {
            Self::ReserveAndCreate { .. } => "lifecycle.reserve_and_create",
            Self::Abandon { .. } => "lifecycle.abandon",
            Self::Observe { .. } => "lifecycle.observe",
            Self::ObserveFinalization { .. } => "lifecycle.observe_finalization",
            Self::AcquireFinalization { .. } => "lifecycle.acquire_finalization",
            Self::RenewFinalization { .. } => "lifecycle.renew_finalization",
            Self::ReleaseFinalization { .. } => "lifecycle.release_finalization",
            Self::Claim { .. } => "lifecycle.claim",
            Self::Renew { .. } => "lifecycle.renew",
            Self::FailStale { .. } => "lifecycle.fail_stale",
            Self::FencedMutate { .. } => "lifecycle.fenced_mutate",
            Self::Terminal { .. } => "lifecycle.terminal",
            Self::TerminalWithIntent { .. } => "lifecycle.terminal_with_intent",
            Self::TerminalWithIntentOwned { .. } => "lifecycle.terminal_with_intent_owned",
            Self::MutateOwned { .. } => "lifecycle.mutate_owned",
            Self::AdvanceOutboxOwned { .. } => "lifecycle.advance_outbox_owned",
            Self::AdvanceOutbox { .. } => "lifecycle.advance_outbox",
            Self::GetOutbox { .. } => "lifecycle.get_outbox",
            Self::ListOutbox => "lifecycle.list_outbox",
            Self::ListOutboxPage { .. } => "lifecycle.list_outbox_page",
            Self::CompleteOutboxEffect { .. } => "lifecycle.complete_outbox_effect",
            Self::CreateReplacement { .. } => "lifecycle.create_replacement",
            Self::PutFinalizedState { .. } => "lifecycle.put_finalized_state",
        }
    }

    /// Whether executing this request can change durable lifecycle state and
    /// therefore must be retained in the server replay ledger.
    pub(crate) const fn is_mutation(&self) -> bool {
        !matches!(
            self,
            Self::Observe { .. }
                | Self::ObserveFinalization { .. }
                | Self::GetOutbox { .. }
                | Self::ListOutbox
                | Self::ListOutboxPage { .. }
        )
    }

    /// Whether this request uses the optional study-wide finalization owner.
    pub(crate) const fn requires_finalization_ownership(&self) -> bool {
        matches!(
            self,
            Self::ObserveFinalization { .. }
                | Self::AcquireFinalization { .. }
                | Self::RenewFinalization { .. }
                | Self::ReleaseFinalization { .. }
                | Self::TerminalWithIntentOwned { .. }
                | Self::MutateOwned { .. }
                | Self::AdvanceOutboxOwned { .. }
        )
    }
}

impl From<ReserveAndCreateRequest> for LifecycleV1Request {
    fn from(request: ReserveAndCreateRequest) -> Self {
        Self::ReserveAndCreate {
            study: request.study.get(),
            max_trials: request.max_trials,
            template: request.template.map(Into::into),
        }
    }
}

impl From<AbandonRequest> for LifecycleV1Request {
    fn from(request: AbandonRequest) -> Self {
        Self::Abandon {
            reservation: request.reservation.into(),
            reason: request.reason,
        }
    }
}

impl From<ClaimRequest> for LifecycleV1Request {
    fn from(request: ClaimRequest) -> Self {
        Self::Claim {
            target: request.target.into(),
            worker: request.worker.get(),
            heartbeat_millis: request.heartbeat_millis,
            params: lifecycle_batch_to_repr(&request.params),
            state: request.state.map(|(scope, blob)| LifecycleStateWriteRepr {
                scope: scope.into(),
                blob: blob.into(),
            }),
        }
    }
}

impl From<RenewRequest> for LifecycleV1Request {
    fn from(request: RenewRequest) -> Self {
        Self::Renew {
            token: request.token.into(),
            heartbeat_millis: request.heartbeat_millis,
        }
    }
}

impl From<FailStaleRequest> for LifecycleV1Request {
    fn from(request: FailStaleRequest) -> Self {
        Self::FailStale {
            observation: request.observation.into(),
            now_millis: request.now_millis,
            grace_millis: request.grace_millis,
            reason: request.reason,
            intent: request.intent.into(),
        }
    }
}

impl From<FencedMutationRequest> for LifecycleV1Request {
    fn from(request: FencedMutationRequest) -> Self {
        Self::FencedMutate {
            token: request.token.into(),
            mutation: request.mutation.into(),
        }
    }
}

impl From<TerminalRequest> for LifecycleV1Request {
    fn from(request: TerminalRequest) -> Self {
        Self::Terminal {
            token: request.token.into(),
            outcome: request.outcome.into(),
        }
    }
}

impl From<(TerminalRequest, FinalizationIntent)> for LifecycleV1Request {
    fn from((request, intent): (TerminalRequest, FinalizationIntent)) -> Self {
        Self::TerminalWithIntent {
            token: request.token.into(),
            outcome: request.outcome.into(),
            intent: intent.into(),
        }
    }
}

impl From<OutboxAdvanceRequest> for LifecycleV1Request {
    fn from(request: OutboxAdvanceRequest) -> Self {
        Self::AdvanceOutbox {
            request: request.into(),
        }
    }
}

impl From<OutboxKey> for LifecycleV1Request {
    fn from(key: OutboxKey) -> Self {
        Self::GetOutbox { key: key.into() }
    }
}

impl From<OutboxEffectCompletion> for LifecycleV1Request {
    fn from(request: OutboxEffectCompletion) -> Self {
        Self::CompleteOutboxEffect {
            request: request.into(),
        }
    }
}

impl From<OutboxEffectKey> for LifecycleV1Request {
    fn from(key: OutboxEffectKey) -> Self {
        Self::CreateReplacement { key: key.into() }
    }
}

impl From<FinalizedStateRequest> for LifecycleV1Request {
    fn from(request: FinalizedStateRequest) -> Self {
        Self::PutFinalizedState {
            request: request.into(),
        }
    }
}

/// A private result envelope matching [`LifecycleRequestEnvelope`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleResponseEnvelope {
    /// Version one of the lifecycle grammar.
    #[serde(rename = "LifecycleV1")]
    LifecycleV1(LifecycleV1Response),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleReservationOutcomeRepr {
    /// The budget was exhausted.
    Exhausted,
    /// A waiting trial was created.
    Created(LifecycleReservationRepr),
}

impl From<ReservationOutcome> for LifecycleReservationOutcomeRepr {
    fn from(outcome: ReservationOutcome) -> Self {
        match outcome {
            ReservationOutcome::Exhausted => Self::Exhausted,
            ReservationOutcome::Created(reservation) => Self::Created(reservation.into()),
        }
    }
}

impl From<LifecycleReservationOutcomeRepr> for ReservationOutcome {
    fn from(outcome: LifecycleReservationOutcomeRepr) -> Self {
        match outcome {
            LifecycleReservationOutcomeRepr::Exhausted => Self::Exhausted,
            LifecycleReservationOutcomeRepr::Created(reservation) => {
                Self::Created(reservation.into())
            }
        }
    }
}

/// Version-one lifecycle results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleV1Response {
    /// A unit result.
    Unit,
    /// A reservation result.
    Reservation(LifecycleReservationOutcomeRepr),
    /// A boolean race result.
    Bool(bool),
    /// A complete lease observation.
    Observation(LifecycleObservationRepr),
    /// A study-wide finalization ownership observation.
    FinalizationObservation(LifecycleFinalizationObservationRepr),
    /// A newly issued owner token.
    OwnerToken(LifecycleOwnerTokenRepr),
    /// A newly issued study-wide finalization token.
    FinalizationToken(LifecycleFinalizationTokenRepr),
    /// The key of a newly committed initial outbox record.
    OutboxKey(LifecycleOutboxKeyRepr),
    /// The current outbox phase.
    OutboxPhase(LifecycleOutboxPhaseRepr),
    /// One optional outbox record.
    Outbox(Option<LifecycleOutboxRecordRepr>),
    /// All outbox records in key order.
    Outboxes(Vec<LifecycleOutboxRecordRepr>),
    /// One bounded study-scoped outbox page.
    OutboxPage(LifecycleOutboxPageRepr),
    /// The result of idempotent replacement creation.
    Replacement(LifecycleReplacementOutcomeRepr),
}

// =========================================================================
// requests and responses
// =========================================================================

/// Wire-isolated result of an atomic catalog create.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) enum CatalogCreateOutcomeRepr {
    Created(StudyId),
    Occupied,
}

impl From<StudyCreateOutcome> for CatalogCreateOutcomeRepr {
    fn from(outcome: StudyCreateOutcome) -> Self {
        match outcome {
            StudyCreateOutcome::Created(id) => Self::Created(id),
            StudyCreateOutcome::Occupied => Self::Occupied,
        }
    }
}

impl From<CatalogCreateOutcomeRepr> for StudyCreateOutcome {
    fn from(outcome: CatalogCreateOutcomeRepr) -> Self {
        match outcome {
            CatalogCreateOutcomeRepr::Created(id) => Self::Created(id),
            CatalogCreateOutcomeRepr::Occupied => Self::Occupied,
        }
    }
}

/// Wire-isolated result of a catalog lookup.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) enum CatalogLoadOutcomeRepr {
    Loaded(StudyId),
    NotFound,
    Conflict,
}

impl From<StudyLoadOutcome> for CatalogLoadOutcomeRepr {
    fn from(outcome: StudyLoadOutcome) -> Self {
        match outcome {
            StudyLoadOutcome::Loaded(id) => Self::Loaded(id),
            StudyLoadOutcome::NotFound => Self::NotFound,
            StudyLoadOutcome::Conflict => Self::Conflict,
        }
    }
}

impl From<CatalogLoadOutcomeRepr> for StudyLoadOutcome {
    fn from(outcome: CatalogLoadOutcomeRepr) -> Self {
        match outcome {
            CatalogLoadOutcomeRepr::Loaded(id) => Self::Loaded(id),
            CatalogLoadOutcomeRepr::NotFound => Self::NotFound,
            CatalogLoadOutcomeRepr::Conflict => Self::Conflict,
        }
    }
}

/// Opaque identity for one staged whole-import session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct AtomicImportToken {
    /// The server process that minted this session.
    server_incarnation: u64,
    /// The process-local session number.
    sequence: u64,
}

impl AtomicImportToken {
    pub(crate) const fn new(server_incarnation: u64, sequence: u64) -> Self {
        Self {
            server_incarnation,
            sequence,
        }
    }

    /// The server incarnation that minted this session.
    pub(crate) const fn server_incarnation(self) -> u64 {
        self.server_incarnation
    }

    /// The process-local session number.
    #[allow(dead_code)]
    pub(crate) const fn sequence(self) -> u64 {
        self.sequence
    }
}

/// One versioned request in the optional atomic-import capability.
///
/// Begin and chunk only touch bounded server staging. Commit is the sole arm
/// that invokes the backend capability, and it consumes the session before
/// doing so so a lost response cannot be retried as a second publication.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum AtomicImportV1Request {
    /// Start one empty staged batch with source-order cardinalities.
    Begin { studies: u64, trials: u64 },
    /// Append source-order studies and/or trials to a staged batch.
    Chunk {
        session: AtomicImportToken,
        studies: Vec<ImportStudy>,
        trials: Vec<ImportTrial>,
    },
    /// Publish the complete staged batch exactly once.
    Commit { session: AtomicImportToken },
    /// Abandon a staged batch without touching the backend.
    Abort { session: AtomicImportToken },
}

impl AtomicImportV1Request {
    /// Stable operation name used for bounded diagnostics.
    pub(crate) const fn method(&self) -> &'static str {
        match self {
            Self::Begin { .. } => "atomic_import.begin",
            Self::Chunk { .. } => "atomic_import.chunk",
            Self::Commit { .. } => "atomic_import.commit",
            Self::Abort { .. } => "atomic_import.abort",
        }
    }
}

/// The versioned optional atomic-import request envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum AtomicImportRequestEnvelope {
    /// Version one of the staged import grammar.
    #[serde(rename = "AtomicImportV1")]
    AtomicImportV1(AtomicImportV1Request),
}

/// One versioned response in the optional atomic-import capability.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum AtomicImportV1Response {
    /// The newly allocated opaque staging session.
    Session(AtomicImportToken),
    /// A chunk or abort was accepted.
    Unit,
    /// The backend's all-or-none publication result.
    Result(ImportBatchResult),
}

/// The versioned optional atomic-import response envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum AtomicImportResponseEnvelope {
    /// Version one of the staged import grammar.
    #[serde(rename = "AtomicImportV1")]
    AtomicImportV1(AtomicImportV1Response),
}

/// One [`Storage`](atune_core::storage::Storage) call, in flight.
///
/// Exactly one variant per method of the frozen 13-method trait, carrying
/// repr-typed arguments where a raw one would drop non-finite floats.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(
    clippy::large_enum_variant,
    reason = "a transient wire message built once per request and immediately serialized; boxing \
              the large variants would only add an allocation on the hot path"
)]
pub(crate) enum Request {
    /// [`create_study`](atune_core::storage::Storage::create_study).
    CreateStudy { cfg: StudyConfig },
    /// [`study_config`](atune_core::storage::Storage::study_config).
    StudyConfig { study: StudyId },
    /// [`study_user_attrs`](atune_core::storage::Storage::study_user_attrs).
    StudyUserAttrs { study: StudyId },
    /// [`set_study_user_attr`](atune_core::storage::Storage::set_study_user_attr).
    SetStudyUserAttr {
        study: StudyId,
        key: String,
        value: serde_json::Value,
    },
    /// [`StudyCatalog::create_if_empty`](atune_core::storage::StudyCatalog::create_if_empty).
    CatalogCreateIfEmpty { cfg: StudyConfig },
    /// [`StudyCatalog::list_studies`](atune_core::storage::StudyCatalog::list_studies).
    CatalogList,
    /// [`StudyCatalog::find_by_name`](atune_core::storage::StudyCatalog::find_by_name).
    CatalogFindByName { name: String },
    /// [`create_trial`](atune_core::storage::Storage::create_trial).
    CreateTrial {
        study: StudyId,
        template: Option<TrialTemplateRepr>,
    },
    /// [`try_transition`](atune_core::storage::Storage::try_transition).
    TryTransition {
        trial: TrialId,
        from: TrialState,
        to: TrialState,
    },
    /// [`write_params`](atune_core::storage::Storage::write_params).
    WriteParams {
        trial: TrialId,
        batch: Vec<ParamEntryRepr>,
    },
    /// [`report`](atune_core::storage::Storage::report).
    Report {
        trial: TrialId,
        step: u64,
        values: Vec<WireF64>,
    },
    /// [`set_values`](atune_core::storage::Storage::set_values).
    SetValues {
        trial: TrialId,
        values: Vec<WireF64>,
    },
    /// [`set_error`](atune_core::storage::Storage::set_error).
    SetError { trial: TrialId, message: String },
    /// [`heartbeat`](atune_core::storage::Storage::heartbeat).
    Heartbeat { trial: TrialId, now_millis: u64 },
    /// [`set_trial_user_attr`](atune_core::storage::Storage::set_trial_user_attr).
    SetTrialUserAttr {
        trial: TrialId,
        key: String,
        value: serde_json::Value,
    },
    /// [`put_state`](atune_core::storage::Storage::put_state).
    PutState { scope: Scope, blob: StateBlob },
    /// [`get_state`](atune_core::storage::Storage::get_state).
    GetState { scope: Scope },
    /// [`sync_limited`](atune_core::storage::Storage::sync_limited), which an
    /// unbounded [`sync`](atune_core::storage::Storage::sync) pages over.
    Sync {
        study: StudyId,
        cursor: Cursor,
        limit: PageLimit,
        /// A token returned by an earlier v5 page, or `None` to materialize a
        /// new immutable feed.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session: Option<PageToken>,
    },
    /// [`get_trial`](atune_core::storage::Storage::get_trial), resuming at
    /// `from` intermediates in so a trial of any size is retrievable.
    GetTrial {
        trial: TrialId,
        from: u64,
        limit: PageLimit,
        /// A token returned by an earlier v5 trial chunk.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session: Option<PageToken>,
    },
    /// [`Storage::read_snapshot`](atune_core::storage::Storage::read_snapshot)
    /// with a server-pinned page session.
    Snapshot {
        request: SnapshotRequestRepr,
        limit: PageLimit,
        /// A token returned by an earlier v5 snapshot page.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session: Option<PageToken>,
    },
    /// The optional staged whole-import capability.
    AtomicImport {
        request: AtomicImportRequestEnvelope,
    },
    /// The versioned atomic trial-lifecycle envelope.
    Lifecycle { envelope: LifecycleRequestEnvelope },
}

impl Request {
    /// Stable operation name for tracing without serializing request payloads.
    pub(crate) const fn method(&self) -> &'static str {
        match self {
            Self::CreateStudy { .. } => "create_study",
            Self::StudyConfig { .. } => "study_config",
            Self::StudyUserAttrs { .. } => "study_user_attrs",
            Self::SetStudyUserAttr { .. } => "set_study_user_attr",
            Self::CatalogCreateIfEmpty { .. } => "catalog_create_if_empty",
            Self::CatalogList => "catalog_list",
            Self::CatalogFindByName { .. } => "catalog_find_by_name",
            Self::CreateTrial { .. } => "create_trial",
            Self::TryTransition { .. } => "try_transition",
            Self::WriteParams { .. } => "write_params",
            Self::Report { .. } => "report",
            Self::SetValues { .. } => "set_values",
            Self::SetError { .. } => "set_error",
            Self::Heartbeat { .. } => "heartbeat",
            Self::SetTrialUserAttr { .. } => "set_trial_user_attr",
            Self::PutState { .. } => "put_state",
            Self::GetState { .. } => "get_state",
            Self::Sync { .. } => "sync",
            Self::GetTrial { .. } => "get_trial",
            Self::Snapshot { .. } => "read_snapshot",
            Self::AtomicImport { request } => match request {
                AtomicImportRequestEnvelope::AtomicImportV1(request) => request.method(),
            },
            Self::Lifecycle { envelope } => match envelope {
                LifecycleRequestEnvelope::LifecycleV1(envelope) => envelope.request.method(),
            },
        }
    }

    /// Returns the private lifecycle operation identity and whether the
    /// request needs replay protection.
    pub(crate) fn lifecycle_operation(
        &self,
    ) -> Option<(LifecycleOperationId, bool, LifecycleAttempt)> {
        match self {
            Self::Lifecycle {
                envelope: LifecycleRequestEnvelope::LifecycleV1(envelope),
            } => Some((
                envelope.operation_id,
                envelope.request.is_mutation(),
                envelope.attempt,
            )),
            _ => None,
        }
    }

    /// Whether this request changes durable state.
    pub(crate) const fn is_mutation(&self) -> bool {
        match self {
            Self::StudyConfig { .. }
            | Self::StudyUserAttrs { .. }
            | Self::CatalogList
            | Self::CatalogFindByName { .. }
            | Self::GetState { .. }
            | Self::Sync { .. }
            | Self::GetTrial { .. }
            | Self::Snapshot { .. } => false,
            Self::Lifecycle { envelope } => match envelope {
                LifecycleRequestEnvelope::LifecycleV1(envelope) => envelope.request.is_mutation(),
            },
            _ => true,
        }
    }
}

/// The payload of a successful response, one variant per return shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(
    clippy::large_enum_variant,
    reason = "a transient wire message built once per response and immediately serialized; boxing \
              the large variants would only add an allocation on the hot path"
)]
pub(crate) enum Payload {
    /// A `()` return.
    Unit,
    /// A created study's id.
    StudyId(StudyId),
    /// A study's configuration.
    StudyConfig(StudyConfig),
    /// A complete study user-attribute map.
    UserAttrs(UserAttrs),
    /// An atomic study-catalog create result.
    CatalogCreate(CatalogCreateOutcomeRepr),
    /// Deterministically ordered study summaries.
    StudySummaries(Vec<StudySummary>),
    /// A typed catalog lookup result.
    CatalogLoad(CatalogLoadOutcomeRepr),
    /// A created trial's record.
    TrialRecord(TrialRecord),
    /// A `try_transition` outcome (`Ok(false)` is a lost race, not an error).
    Bool(bool),
    /// A `get_state` result.
    State(Option<StateBlob>),
    /// One page of a `sync` result.
    Sync {
        deltas: Vec<TrialDeltaChunkRepr>,
        cursor: Cursor,
        more: bool,
        /// A token for the remaining immutable sync feed, if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session: Option<PageToken>,
    },
    /// A trial snapshot, whole or windowed.
    Trial(TrialChunkRepr),
    /// One page of a canonical storage snapshot.
    Snapshot(SnapshotPageRepr),
    /// A versioned staged whole-import result.
    AtomicImport(AtomicImportResponseEnvelope),
    /// A versioned atomic trial-lifecycle result.
    Lifecycle(LifecycleResponseEnvelope),
}

/// A response: the payload, or a reconstructable error.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(
    clippy::large_enum_variant,
    reason = "a transient wire message; the large arm is the common (success) case, so boxing it \
              would add an allocation on every successful response"
)]
pub(crate) enum WireResult {
    /// The call succeeded.
    Ok(Payload),
    /// The call failed with a typed error.
    Err(WireError),
}

/// The sequence number a peer uses when it has none to echo.
///
/// A server that could not parse the request envelope at all still owes the
/// client a frame, and it has no number to put on it. `0` is that "unknown":
/// the client's counter starts at `1`, so an unknown can never collide with a
/// live request and the client always treats it as a mismatch.
pub(crate) const SEQ_UNKNOWN: u64 = 0;

/// The request identity a peer uses when it could not recover a v5 envelope.
///
/// This is intentionally separate from [`SEQ_UNKNOWN`]. `seq` detects a
/// surplus or offset frame on one connection; `request_id` identifies the
/// logical request envelope and remains a second, independently validated
/// binding on every response.
pub(crate) const REQUEST_ID_UNKNOWN: u64 = 0;

/// The first request id allocated by a connection. Starting in a distinct
/// range makes accidental use of the transport sequence visible in captures
/// while keeping both values compact and JSON-native.
pub(crate) const REQUEST_ID_FIRST: u64 = 1 << 32;

/// A request plus the number that binds it to exactly one response.
///
/// Before wire 4 a response was identified purely by its **position** in the
/// byte stream. That is sound only while the stream is exactly one response per
/// request: a peer that emits one surplus frame — a duplicate, or garbage that
/// happens to parse — shifts every later answer by one, and the client returns
/// call *n*'s `Ok` for call *n + 1* with nothing anywhere able to notice. The
/// framing rules (the frame cap, poison-on-torn-stream) prevent a stream that
/// is *broken*; they cannot detect one that is merely *offset*, because every
/// frame on it is individually well-formed.
///
/// `seq` closes that: it is a per-connection counter the client increments once
/// per call and the server copies verbatim onto the answer, so an offset stream
/// is a number mismatch on the very next call rather than silent wrong data.
/// Wire v5 also carries `request_id`, a distinct client-generated identity that
/// the server echoes and the client validates. It is deliberately not the
/// lifecycle replay/idempotency key: the request id binds one transport
/// envelope, while the replay key survives reconnects. The client still holds
/// the connection mutex across the whole exchange and never has two calls in
/// flight on one socket.
#[derive(Debug, Deserialize)]
pub(crate) struct RequestEnvelope {
    pub(crate) seq: u64,
    pub(crate) request_id: u64,
    pub(crate) request: Request,
}

/// [`RequestEnvelope`] as the sender builds it, borrowing the request it wraps
/// so encoding a call costs no clone of its arguments.
#[derive(Debug, Serialize)]
pub(crate) struct RequestEnvelopeRef<'a> {
    pub(crate) seq: u64,
    pub(crate) request_id: u64,
    pub(crate) request: &'a Request,
}

/// A response and the two request identities it answers.
#[derive(Debug, Deserialize)]
pub(crate) struct ResponseEnvelope {
    pub(crate) seq: u64,
    pub(crate) request_id: u64,
    pub(crate) result: WireResult,
}

/// [`ResponseEnvelope`] as the server builds it, borrowing the result.
#[derive(Debug, Serialize)]
pub(crate) struct ResponseEnvelopeRef<'a> {
    pub(crate) seq: u64,
    pub(crate) request_id: u64,
    pub(crate) result: &'a WireResult,
}

/// The identities of a frame whose body did not parse.
///
/// A request whose *envelope* is intact but whose `request` is not — the schema
/// skew the categorical grammar can produce — is a clean per-call error that
/// must leave the connection usable, and a usable connection needs the answer to
/// carry the right number. This recovers it from the same bytes without
/// re-parsing the part that failed.
#[derive(Debug, Deserialize)]
pub(crate) struct FrameSeq {
    pub(crate) seq: u64,
    #[serde(default)]
    pub(crate) request_id: u64,
}

/// A [`Storage`](atune_core::storage::Storage) [`Error`] flattened for the wire.
///
/// [`Error`] is not `Serialize` (it has an `Objective(Box<dyn Error>)` arm), so
/// the variants a Storage method can actually return are carried as a tag plus
/// string fields and rebuilt on the far side. Getting `Incompatible { param }`,
/// `NotFound` and `Conflict` back *as those variants* is required by the
/// conformance suite, which matches them exactly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum WireError {
    /// [`Error::NotFound`].
    NotFound(String),
    /// [`Error::Conflict`].
    Conflict(String),
    /// [`Error::Incompatible`]; `param` is destructured by the suite.
    Incompatible { param: String, reason: String },
    /// [`Error::InvalidSpace`].
    InvalidSpace(String),
    /// [`Error::OutOfRange`].
    OutOfRange { param: String, detail: String },
    /// [`Error::ResourceLimit`].
    ResourceLimit { resource: String, limit: usize },
    /// [`Error::Storage`] — and the catch-all for any variant a Storage method
    /// is not documented to return (its `Display` text is preserved).
    Storage(String),
    /// [`Error::Unsupported`].
    Unsupported(String),
    /// [`Error::LeaseLost`].
    LeaseLost,
    /// A pinned page session is no longer available. The caller must restart
    /// the complete read from its original cursor/trial.
    PageRestart(String),
    /// The immutable snapshot cannot fit the configured server bound.
    PageTooLarge(String),
    /// A lifecycle replay could not be proven safe to execute.
    ReplayUnavailable(String),
    /// The handshake negotiated the observer role and this request mutates.
    ObserverReadOnly,
}

impl WireError {
    /// Flattens an [`Error`] for the wire.
    pub(crate) fn from_error(err: &Error) -> Self {
        match err {
            Error::NotFound(message) => Self::NotFound(message.clone()),
            Error::Conflict(message) => Self::Conflict(message.clone()),
            Error::Incompatible { param, reason } => Self::Incompatible {
                param: param.clone(),
                reason: reason.clone(),
            },
            Error::InvalidSpace(message) => Self::InvalidSpace(message.clone()),
            Error::OutOfRange { param, detail } => Self::OutOfRange {
                param: param.clone(),
                detail: detail.clone(),
            },
            Error::ResourceLimit { resource, limit } => Self::ResourceLimit {
                resource: resource.clone(),
                limit: *limit,
            },
            Error::Unsupported(message) => Self::Unsupported(message.clone()),
            Error::LeaseLost => Self::LeaseLost,
            Error::Backpressure(message) => {
                Self::Storage(format!("{BACKPRESSURE_PREFIX}{message}"))
            }
            Error::Storage(message) if message.starts_with("remote page session expired") => {
                Self::PageRestart(message.clone())
            }
            Error::Storage(message) if message.starts_with("remote page session belongs") => {
                Self::PageRestart(message.clone())
            }
            Error::Storage(message) if message.starts_with("remote page session exceeds") => {
                Self::PageTooLarge(message.clone())
            }
            Error::Storage(message) if message.starts_with(PAGE_ITEM_TOO_LARGE_PREFIX) => {
                Self::PageTooLarge(message.clone())
            }
            Error::Storage(message) => Self::Storage(message.clone()),
            // No Storage method returns any other variant; preserve the message
            // rather than inventing a variant, so debugging text is not lost.
            other => Self::Storage(other.to_string()),
        }
    }

    /// Rebuilds the [`Error`] on the client side.
    pub(crate) fn into_error(self) -> Error {
        match self {
            Self::NotFound(message) => Error::NotFound(message),
            Self::Conflict(message) => Error::Conflict(message),
            Self::Incompatible { param, reason } => Error::Incompatible { param, reason },
            Self::InvalidSpace(message) => Error::InvalidSpace(message),
            Self::OutOfRange { param, detail } => Error::OutOfRange { param, detail },
            Self::ResourceLimit { resource, limit } => Error::ResourceLimit { resource, limit },
            Self::Unsupported(message) => Error::Unsupported(message),
            Self::LeaseLost => Error::LeaseLost,
            Self::PageRestart(reason) => {
                Error::Storage(format!("remote: page session restart required: {reason}"))
            }
            Self::PageTooLarge(reason) => {
                Error::Storage(format!("remote: page item is too large: {reason}"))
            }
            Self::ReplayUnavailable(reason) => {
                Error::Unsupported(format!("remote: lifecycle replay unavailable: {reason}"))
            }
            Self::ObserverReadOnly => {
                Error::Unsupported("remote observer role is read-only".to_owned())
            }
            Self::Storage(message) if message.starts_with(BACKPRESSURE_PREFIX) => {
                Error::Backpressure(message[BACKPRESSURE_PREFIX.len()..].to_owned())
            }
            Self::Storage(message) => Error::Storage(message),
        }
    }
}

// =========================================================================
// framing
// =========================================================================

/// Serializes `value` as one compact JSON line and writes it, newline included.
///
/// Used only for frames that are small by construction (the handshake, a typed
/// error). A payload that could grow past [`MAX_FRAME_BYTES`] — a `Sync`
/// snapshot, a dense `GetTrial`, a large request — must go through
/// [`write_response`] (server) or the client's request pre-check via
/// [`encode_frame`], which refuse to put an over-cap frame on the wire.
///
/// # Errors
///
/// An [`io::Error`] if serialization fails or the write does.
pub(crate) fn write_frame<W: Write, T: Serialize>(writer: W, value: &T) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(value).map_err(io::Error::other)?;
    bytes.push(b'\n');
    write_bytes(writer, &bytes)
}

/// Writes an already-encoded frame (newline included) and flushes.
///
/// # Errors
///
/// An [`io::Error`] if the underlying write or flush fails.
pub(crate) fn write_bytes<W: Write>(mut writer: W, bytes: &[u8]) -> io::Result<()> {
    writer.write_all(bytes)?;
    writer.flush()
}

/// Serializes `value` to one newline-terminated frame **iff** it fits `cap`.
///
/// Returns `Ok(None)` when the serialized frame would exceed `cap`. The caller
/// must then NOT transmit it: an over-cap frame is fatal to the connection
/// because the peer's [`read_frame`] rejects it at the cap *without draining to
/// the terminating newline*, leaving the byte stream offset by a whole frame so
/// a later read returns the wrong response as `Ok`. Instead the server
/// substitutes a small error frame (see [`write_response`]) and the client
/// fails the oversized call before sending a byte — both keep the stream
/// aligned.
///
/// # Errors
///
/// An [`io::Error`] if serialization fails.
pub(crate) fn encode_frame<T: Serialize>(value: &T, cap: usize) -> io::Result<Option<Vec<u8>>> {
    // Count first, so an oversized response is rejected before `Vec` reserves
    // space proportional to an untrusted/backend-sized payload. The second
    // serialization is bounded by the same cap for ordinary deterministic
    // serde values used by this protocol.
    let size = encoded_len(value)?;
    if size > cap {
        return Ok(None);
    }
    let mut bytes = Vec::with_capacity(size.saturating_add(1));
    serde_json::to_writer(&mut bytes, value).map_err(io::Error::other)?;
    bytes.push(b'\n');
    Ok(Some(bytes))
}

/// Writes a response frame, capped at [`MAX_FRAME_BYTES`].
///
/// Since wire 3 every unbounded read is paged, so a response is sized to its
/// [`PageLimit`] long before this. The substitution stays as the backstop it
/// always was: rather than transmit an over-cap frame — which the client's
/// capped [`read_frame`] would reject mid-stream, desyncing every later call
/// into silent wrong data — a small `Storage` error frame goes out instead, the
/// connection stays byte-aligned, and the client can retry with a smaller page.
///
/// # Errors
///
/// An [`io::Error`] if serialization or the underlying write fails.
pub(crate) fn write_response<W: Write>(
    writer: W,
    seq: u64,
    request_id: u64,
    response: &WireResult,
) -> io::Result<()> {
    write_response_capped(writer, seq, request_id, response, MAX_FRAME_BYTES)
}

/// Writes an atomic-import commit response with an ambiguity marker if the
/// response itself cannot fit the transport frame. The backend has already
/// consumed the staged session before this point, so a caller must not be
/// invited to retry merely because the result was too large to acknowledge.
pub(crate) fn write_response_atomic_import_commit<W: Write>(
    writer: W,
    seq: u64,
    request_id: u64,
    response: &WireResult,
) -> io::Result<()> {
    write_response_capped_with_context(writer, seq, request_id, response, MAX_FRAME_BYTES, true)
}

/// [`write_response`] with an explicit cap, so the substitution path is testable
/// without materializing a 64-MiB payload.
fn write_response_capped<W: Write>(
    writer: W,
    seq: u64,
    request_id: u64,
    response: &WireResult,
    cap: usize,
) -> io::Result<()> {
    write_response_capped_with_context(writer, seq, request_id, response, cap, false)
}

#[cfg(test)]
fn write_response_capped_atomic_import_commit<W: Write>(
    writer: W,
    seq: u64,
    request_id: u64,
    response: &WireResult,
    cap: usize,
) -> io::Result<()> {
    write_response_capped_with_context(writer, seq, request_id, response, cap, true)
}

fn write_response_capped_with_context<W: Write>(
    writer: W,
    seq: u64,
    request_id: u64,
    response: &WireResult,
    cap: usize,
    atomic_import_commit: bool,
) -> io::Result<()> {
    let envelope = ResponseEnvelopeRef {
        seq,
        request_id,
        result: response,
    };
    match encode_frame(&envelope, cap)? {
        Some(bytes) => write_bytes(writer, &bytes),
        // The substitute answers the same call, so it carries the same number:
        // the client must be able to read it as this call's failure and keep
        // going, not mistake it for a stray frame and poison the connection.
        None => write_frame(
            writer,
            &ResponseEnvelopeRef {
                seq,
                request_id,
                result: &over_cap_response(cap, atomic_import_commit),
            },
        ),
    }
}

/// The small, aligned error frame substituted for a response that overflows the
/// cap.
fn over_cap_response(cap: usize, atomic_import_commit: bool) -> WireResult {
    let message = if atomic_import_commit {
        format!("{ATOMIC_IMPORT_UNKNOWN_PREFIX}response exceeds the {cap}-byte frame limit")
    } else {
        format!("response exceeds the {cap}-byte frame limit; retry with a smaller page limit")
    };
    WireResult::Err(WireError::Storage(message))
}

/// Trims an outbox page until its complete response envelope fits `cap`.
///
/// Core page accounting measures only the durable record representations. The
/// lifecycle DTO adds a cursor and page wrapper around every item, so the
/// transport performs one final exact check before writing. Removing only the
/// trailing items preserves the keyset continuation: the final retained
/// cursor becomes the next page's `after` anchor. A page whose one remaining
/// item cannot fit is converted to the existing typed page-too-large error.
pub(crate) fn trim_outbox_page_response(
    seq: u64,
    request_id: u64,
    response: &mut WireResult,
    cap: usize,
) -> io::Result<()> {
    if !matches!(
        response,
        WireResult::Ok(Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(
            LifecycleV1Response::OutboxPage(_)
        )))
    ) {
        return Ok(());
    }
    loop {
        let size = encoded_len(&ResponseEnvelopeRef {
            seq,
            request_id,
            result: response,
        })?;
        if size <= cap {
            return Ok(());
        }

        let WireResult::Ok(Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(
            LifecycleV1Response::OutboxPage(page),
        ))) = response
        else {
            return Ok(());
        };

        if page.items.len() <= 1 {
            *response = WireResult::Err(WireError::PageTooLarge(format!(
                "{PAGE_ITEM_TOO_LARGE_PREFIX}: outbox page item cannot fit the {cap}-byte frame"
            )));
            return Ok(());
        }

        page.items.pop();
        page.next = page.items.last().map(|item| item.cursor);
        page.more = true;
    }
}

/// Reads one newline-terminated frame, capped at `cap` bytes.
///
/// Returns `Ok(None)` on a clean EOF at a frame boundary (the peer closed the
/// connection). A frame that would exceed `cap` is rejected *before* the excess
/// is buffered, so the caller can never be made to allocate without bound.
///
/// # Errors
///
/// [`io::ErrorKind::InvalidData`] if the frame exceeds `cap`;
/// [`io::ErrorKind::UnexpectedEof`] if the stream ends mid-frame; any other
/// [`io::Error`] the underlying reader raises.
pub(crate) fn read_frame<R: BufRead>(reader: &mut R, cap: usize) -> io::Result<Option<Vec<u8>>> {
    let mut frame = Vec::new();
    loop {
        let chunk = match reader.fill_buf() {
            Ok(chunk) => chunk,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if chunk.is_empty() {
            if frame.is_empty() {
                return Ok(None);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "connection closed mid-frame",
            ));
        }
        if let Some(pos) = chunk.iter().position(|&byte| byte == b'\n') {
            if frame.len().saturating_add(pos) > cap {
                return Err(frame_too_large(cap));
            }
            frame.extend_from_slice(&chunk[..pos]);
            reader.consume(pos + 1);
            return Ok(Some(frame));
        }
        // No terminator in this chunk: reject before buffering if it would blow
        // the cap, otherwise append the whole chunk and read more.
        if frame.len().saturating_add(chunk.len()) > cap {
            return Err(frame_too_large(cap));
        }
        let consumed = chunk.len();
        frame.extend_from_slice(chunk);
        reader.consume(consumed);
    }
}

/// Reads one frame while enforcing an absolute socket deadline.
///
/// [`TcpStream`] timeouts are per system call. Calling [`read_frame`] once
/// with the remaining handshake duration would therefore let a peer that
/// supplies one byte per read keep resetting the effective budget. This
/// variant refreshes the socket timeout before each buffered read and checks
/// the deadline between chunks, so the total exchange remains bounded even
/// for an active trickle. It is intentionally specialized to the handshake's
/// `BufReader<TcpStream>`; ordinary request frames use the longer idle timeout.
pub(crate) fn read_frame_with_deadline(
    reader: &mut BufReader<TcpStream>,
    cap: usize,
    deadline: Instant,
) -> io::Result<Option<Vec<u8>>> {
    let mut frame = Vec::new();
    loop {
        if Instant::now() >= deadline {
            return Err(frame_deadline_exceeded());
        }
        set_io_deadline(reader.get_ref(), deadline);
        let chunk = match reader.fill_buf() {
            Ok(chunk) => chunk,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if Instant::now() >= deadline {
            return Err(frame_deadline_exceeded());
        }
        if chunk.is_empty() {
            if frame.is_empty() {
                return Ok(None);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "connection closed mid-frame",
            ));
        }
        if let Some(pos) = chunk.iter().position(|&byte| byte == b'\n') {
            if frame.len().saturating_add(pos) > cap {
                return Err(frame_too_large(cap));
            }
            frame.extend_from_slice(&chunk[..pos]);
            reader.consume(pos + 1);
            return Ok(Some(frame));
        }
        if frame.len().saturating_add(chunk.len()) > cap {
            return Err(frame_too_large(cap));
        }
        let consumed = chunk.len();
        frame.extend_from_slice(chunk);
        reader.consume(consumed);
    }
}

/// Writes one small handshake frame under an absolute deadline.
///
/// The ordinary [`write_frame`] helper is sufficient for normal responses,
/// whose socket carries the idle timeout. The handshake needs the same
/// absolute, trickle-resistant bound as [`read_frame_with_deadline`].
pub(crate) fn write_frame_with_deadline<T: Serialize>(
    stream: &TcpStream,
    value: &T,
    deadline: Instant,
) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(value).map_err(io::Error::other)?;
    bytes.push(b'\n');
    let mut written = 0;
    while written < bytes.len() {
        if Instant::now() >= deadline {
            return Err(frame_deadline_exceeded());
        }
        set_io_deadline(stream, deadline);
        let mut writer = stream;
        match writer.write(&bytes[written..]) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "connection closed while writing frame",
                ));
            }
            Ok(count) => written += count,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    if Instant::now() >= deadline {
        return Err(frame_deadline_exceeded());
    }
    set_io_deadline(stream, deadline);
    let mut writer = stream;
    writer.flush()
}

fn frame_deadline_exceeded() -> io::Error {
    io::Error::new(io::ErrorKind::TimedOut, "frame deadline exceeded")
}

fn frame_too_large(cap: usize) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("frame exceeds the {cap}-byte cap"),
    )
}

fn page_item_too_large(kind: &str, item_bytes: usize, budget: usize) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "{PAGE_ITEM_TOO_LARGE_PREFIX}: {kind} is {item_bytes} encoded bytes, page budget is {budget}"
        ),
    )
}

pub(crate) fn is_page_item_too_large(error: &io::Error) -> bool {
    error.to_string().starts_with(PAGE_ITEM_TOO_LARGE_PREFIX)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "tests may panic and compare exact values"
)]
mod tests {
    use super::{
        ATOMIC_IMPORT_UNKNOWN_PREFIX, AtomicImportResponseEnvelope, AtomicImportV1Response,
        ChunkWork, ClientHello, ClientRole, DEFAULT_PAGE_BYTES, FRAME_RESERVE, FrozenTrialRepr,
        LIFECYCLE_VERSION, LifecycleChoicesRepr, LifecycleOutboxCursorRepr, LifecycleOutboxKeyRepr,
        LifecycleOutboxPageItemRepr, LifecycleOutboxPageRepr, LifecycleOutboxPageRequestRepr,
        LifecycleResponseEnvelope, LifecycleV1Response, MAX_FRAME_BYTES, MIN_PAGE_BYTES, PageLimit,
        Payload, Request, RequestEnvelope, RequestEnvelopeRef, ResponseEnvelope,
        ResponseEnvelopeRef, ServerHello, WIRE_VERSION, WireError, WireF64, WireResult,
        chunk_sync_page, chunk_trial, chunk_trial_with_work, encode_frame, encoded_len,
        encoded_len_frozen_trial, read_frame, trim_outbox_page_response, write_frame,
        write_response_capped, write_response_capped_atomic_import_commit,
    };
    use atune_core::error::Error;
    use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
    use atune_core::seed_protocol::ReplicateResult;
    use atune_core::space::{CatChoices, Distribution, ParamValue};
    use atune_core::storage::{
        ImportBatchResult, ImportTrialOutcome, OutboxCursor, OutboxKey, OutboxPageItem,
        OutboxPageRequest, OutboxPhase, OutboxRecord, SyncPage, TerminalOutcome,
    };
    use atune_core::trial::{FrozenTrial, TrialDelta};
    use std::io::Cursor;

    /// A trial with `reports` intermediate values, the only dimension a study's
    /// history — rather than its shape — can grow without bound.
    fn dense_trial(id: u64, reports: u64) -> FrozenTrial {
        let mut trial =
            FrozenTrial::new(TrialId::new(id), TrialNumber::new(id), StudyId::new(1), 0);
        // The step carries the ordering the tests check; the value only has to
        // exist, so it stays a constant rather than a lossy cast of the step.
        trial.intermediates = (0..reports).map(|step| (step, vec![0.5])).collect();
        trial
    }

    #[test]
    fn encoded_len_measures_without_allocating_the_payload() {
        let trial = FrozenTrialRepr::from(dense_trial(1, 64));
        assert_eq!(
            encoded_len(&trial).unwrap(),
            serde_json::to_vec(&trial).unwrap().len()
        );
    }

    #[test]
    fn a_trial_denser_than_one_page_is_split_and_reassembles_whole() {
        const REPORTS: u64 = 500;
        let limit = PageLimit {
            max_intermediates: 32,
            ..PageLimit::default()
        };

        let trial = dense_trial(1, REPORTS);
        let mut collected: Vec<(u64, Vec<WireF64>)> = Vec::new();
        let mut from = 0;
        loop {
            let (chunk, _) =
                chunk_trial(&trial, from, limit, MIN_PAGE_BYTES).expect("chunking must succeed");
            assert_eq!(chunk.total, REPORTS);
            assert_eq!(chunk.from, from);
            assert!(chunk.len() <= 32, "a chunk must honour its bound");
            let complete = chunk.is_complete();
            from = chunk.next_from();
            let (_, window) = chunk.split();
            collected.extend(window);
            if complete {
                break;
            }
        }

        assert_eq!(collected.len() as u64, REPORTS);
        assert!(
            collected
                .iter()
                .enumerate()
                .all(|(index, (step, _))| *step == index as u64),
            "the windows must concatenate in report order"
        );
    }

    #[test]
    fn indexed_continuation_scans_only_the_emitted_window() {
        let trial = dense_trial(1, 10_000);
        let limit = PageLimit {
            max_intermediates: 2,
            ..PageLimit::default()
        };
        let mut work = ChunkWork::default();
        let (chunk, _) = chunk_trial_with_work(&trial, 9_000, limit, MIN_PAGE_BYTES, &mut work)
            .expect("the indexed window fits");
        assert_eq!(chunk.from, 9_000);
        assert_eq!(chunk.len(), 2);
        assert_eq!(work.report_rows_cloned, 2);
        assert!(
            work.report_rows_scanned <= 3,
            "continuation work must not rescan the 9,000-row prefix: {work:?}"
        );
        assert_eq!(work.trial_heads_cloned, 1);
    }

    #[test]
    fn full_trial_sizing_matches_the_wire_representation_without_report_cloning() {
        let trial = dense_trial(1, 33);
        let expected = encoded_len(&FrozenTrialRepr::from(trial.clone())).unwrap();
        assert_eq!(encoded_len_frozen_trial(&trial).unwrap(), expected);
    }

    #[test]
    fn multi_page_trial_head_identity_preserves_nonfinite_and_signed_zero_bits() {
        let mut trial = dense_trial(1, 97);
        trial.values = Some(vec![f64::NAN, -0.0, f64::INFINITY]);
        trial.constraints = vec![f64::NAN, -0.0, f64::NEG_INFINITY];
        trial.params.insert("float", ParamValue::F64(f64::NAN));
        trial.distributions.insert(
            "float".to_owned(),
            Distribution::float(-0.0, 1.0).expect("finite distribution bounds"),
        );
        trial.replicates = vec![ReplicateResult {
            replicate: 0,
            seed: 7,
            values: vec![f64::NAN, -0.0],
            intermediates: vec![(1, vec![f64::INFINITY, -0.0])],
            constraints: vec![f64::NEG_INFINITY, f64::NAN],
        }];

        let limit = PageLimit {
            max_intermediates: 7,
            ..PageLimit::default()
        };
        let mut from = 0;
        let mut head: Option<FrozenTrialRepr> = None;
        let mut pages = 0;
        loop {
            let (chunk, _) = chunk_trial(&trial, from, limit, MIN_PAGE_BYTES)
                .expect("the nonfinite trial must split into bounded pages");
            let (page_head, _) = chunk.clone().split();
            if let Some(expected) = &head {
                assert!(
                    expected.same_head(&page_head),
                    "all continuation pages must carry the same exact float-bit head"
                );
            } else {
                head = Some(page_head);
            }
            pages += 1;
            if chunk.is_complete() {
                break;
            }
            from = chunk.next_from();
        }
        assert!(
            pages > 1,
            "the regression must exercise a real multi-page walk"
        );

        let mut signed_zero = head.clone().expect("first page head");
        signed_zero.values.as_mut().expect("values")[1] = WireF64(0.0);
        assert!(
            !head
                .as_ref()
                .expect("first page head")
                .same_head(&signed_zero),
            "continuation identity must distinguish -0.0 from +0.0"
        );
        let mut nan = head.expect("first page head");
        nan.params.insert(
            "float".to_owned(),
            super::ParamValueRepr::F64(WireF64(f64::NAN)),
        );
        let same_nan = nan.clone();
        assert!(
            nan.same_head(&same_nan),
            "the exact same NaN bits must compare equal to itself"
        );
    }

    #[test]
    fn a_single_report_over_the_page_budget_is_rejected_before_emission() {
        let mut trial = dense_trial(1, 0);
        trial.intermediates = vec![(0, vec![0.5; 20_000])];
        let error = chunk_trial(&trial, 0, PageLimit::default(), MIN_PAGE_BYTES)
            .expect_err("a report larger than one page must fail closed");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("page budget"), "{error}");
    }

    #[test]
    fn a_trial_head_over_the_page_budget_is_rejected_before_emission() {
        let mut trial = dense_trial(1, 0);
        trial.user_attrs.insert(
            "large".to_owned(),
            serde_json::Value::String("x".repeat(MIN_PAGE_BYTES)),
        );
        let error = chunk_trial(&trial, 0, PageLimit::default(), MIN_PAGE_BYTES)
            .expect_err("a trial head larger than one page must fail closed");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("page budget"), "{error}");
    }

    #[test]
    fn a_sync_page_over_budget_drops_a_delta_instead_of_covering_it() {
        // Two trials, each far past a minimum page: the second cannot fit, so
        // it must be left *behind the cursor* rather than silently skipped.
        let page = SyncPage {
            deltas: vec![
                TrialDelta::new(10, dense_trial(1, 20_000)),
                TrialDelta::new(20, dense_trial(2, 20_000)),
            ],
            cursor: atune_core::storage::Cursor::new(20),
            more: false,
        };
        let payload = chunk_sync_page(
            page,
            PageLimit {
                max_bytes: 0,
                ..PageLimit::default()
            },
        )
        .expect("chunking must succeed");

        let Payload::Sync {
            deltas,
            cursor,
            more,
            ..
        } = payload
        else {
            panic!("expected a sync payload");
        };
        assert_eq!(deltas.len(), 1, "the second delta must not be transmitted");
        assert!(more, "the reader must be told to come back");
        assert_eq!(
            cursor.get(),
            10,
            "the cursor must stay behind the delta that was dropped"
        );
    }

    #[test]
    fn an_untruncated_sync_page_keeps_the_backend_cursor() {
        let page = SyncPage {
            deltas: vec![TrialDelta::new(7, dense_trial(1, 4))],
            cursor: atune_core::storage::Cursor::new(9),
            more: false,
        };
        let payload = chunk_sync_page(page, PageLimit::default()).expect("chunking must succeed");
        let Payload::Sync { cursor, more, .. } = payload else {
            panic!("expected a sync payload");
        };
        assert!(!more);
        assert_eq!(cursor.get(), 9, "nothing was dropped, so the head stands");
    }

    /// The encoded response stays within the requested budget plus the stated
    /// framing reserve, independent of the study behind it.
    ///
    /// What this proves, exactly: the wire accounting path bounds the encoded
    /// frame (`encode_frame` serializes once into one `Vec`; every size decision
    /// before it goes through [`encoded_len`], which writes into a counter and
    /// allocates nothing). It does **not** claim a strict process-memory bound:
    /// backend materialization, serde/container allocations, allocator
    /// overhead, and framing reserve remain outside this accounting.
    ///
    /// The stated overhead is [`FRAME_RESERVE`] (1 MiB): the payload's own
    /// envelope — the `WireResult`/`Payload` tags, the cursor, the `more` flag,
    /// and one `TrialDeltaChunkRepr` wrapper plus trial head per delta — sits
    /// outside the byte budget the chunker spends on reports. The assertion
    /// below is against `budget + FRAME_RESERVE`, and the printed slack shows
    /// how much of that reserve any of these cases actually needs.
    #[test]
    fn a_paged_response_stays_within_encoded_budget_plus_stated_overhead() {
        // Far more history than any budget here can carry: 64 trials of 20k
        // reports encode to tens of megabytes unpaged.
        let whole: Vec<TrialDelta> = (1..=64)
            .map(|id| TrialDelta::new(id * 10, dense_trial(id, 20_000)))
            .collect();
        let unpaged = encoded_len(&whole).unwrap();

        for max_bytes in [0_u32, 128 * 1024, 1024 * 1024, DEFAULT_PAGE_BYTES] {
            let limit = PageLimit {
                max_bytes,
                ..PageLimit::default()
            };
            let budget = limit.budget();
            let payload = chunk_sync_page(
                SyncPage {
                    deltas: whole.clone(),
                    cursor: atune_core::storage::Cursor::new(640),
                    more: false,
                },
                limit,
            )
            .expect("chunking must succeed");

            let frame = encoded_len(&WireResult::Ok(payload)).unwrap();
            let ceiling = budget + FRAME_RESERVE;
            assert!(
                frame <= ceiling,
                "a {budget}-byte budget produced a {frame}-byte frame, over the {ceiling}-byte \
                 ceiling"
            );
            assert!(
                frame < unpaged,
                "the page must be smaller than the whole feed ({frame} vs {unpaged})"
            );
            // The frame the reader will accept must also fit the hard cap, or
            // the bound would only hold on paper.
            assert!(
                encode_frame(&"placeholder", MAX_FRAME_BYTES)
                    .unwrap()
                    .is_some()
                    && frame <= MAX_FRAME_BYTES,
                "a budgeted frame must still fit the transport cap"
            );
            println!(
                "budget {budget} -> frame {frame} ({} of the {FRAME_RESERVE}-byte reserve used)",
                frame.saturating_sub(budget)
            );
        }
    }

    /// One trial's chunk obeys the same ceiling, at every resume point.
    #[test]
    fn a_trial_chunk_stays_within_encoded_budget_plus_stated_overhead() {
        let trial = dense_trial(1, 50_000);
        let limit = PageLimit::default();
        let budget = MIN_PAGE_BYTES;

        let mut from = 0;
        let mut walks = 0;
        loop {
            let (chunk, measured) = chunk_trial(&trial, from, limit, budget).unwrap();
            let frame = encoded_len(&WireResult::Ok(Payload::Trial(chunk.clone()))).unwrap();
            assert!(
                frame <= budget + FRAME_RESERVE,
                "chunk from {from} encoded to {frame}, over the {}-byte ceiling",
                budget + FRAME_RESERVE
            );
            assert!(
                measured <= frame,
                "the chunker's own accounting ({measured}) must not exceed the real frame \
                 ({frame}), or a budget decision was made on a number that was too small"
            );
            let complete = chunk.is_complete();
            from = chunk.next_from();
            walks += 1;
            assert!(walks < 200, "the walk must terminate");
            if complete {
                break;
            }
        }
        assert!(
            walks > 1,
            "a 50k-report trial must actually have been split"
        );
    }

    /// A restart replacement carries its donor and mode across the wire, and a
    /// plain fork or retry replacement keeps its pre-restart bytes.
    #[test]
    fn a_restart_replacement_round_trips_and_plain_ones_keep_their_bytes() {
        use super::LifecycleOutboxEffectRepr;
        use atune_core::scheduler::RestartMode;
        use atune_core::space::Assignment;
        use atune_core::storage::{OutboxEffect, ReplacementSpec};
        use atune_core::trial::TrialTemplate;

        let plain = ReplacementSpec::new(TrialTemplate::fixed(Assignment::new()), 0, None);
        let restart = plain.clone().with_restart(
            TrialId::new(3),
            RestartMode::shrink_perturb(0.5, 0.01).unwrap(),
        );
        for spec in [plain.clone(), restart] {
            let effect = OutboxEffect::CreateReplacement(spec);
            let bytes =
                serde_json::to_vec(&LifecycleOutboxEffectRepr::from(effect.clone())).unwrap();
            let decoded: LifecycleOutboxEffectRepr = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(OutboxEffect::from(decoded), effect);
        }
        let plain_json = serde_json::to_string(&LifecycleOutboxEffectRepr::from(
            OutboxEffect::CreateReplacement(plain),
        ))
        .unwrap();
        assert!(!plain_json.contains("restart"), "{plain_json}");
    }

    #[test]
    fn a_frame_round_trips() {
        let mut buf = Vec::new();
        write_frame(&mut buf, &"hello").unwrap();
        assert_eq!(buf.last(), Some(&b'\n'));
        let mut reader = Cursor::new(buf);
        let frame = read_frame(&mut reader, MAX_FRAME_BYTES).unwrap().unwrap();
        let value: String = serde_json::from_slice(&frame).unwrap();
        assert_eq!(value, "hello");
        // A second read at EOF is a clean end of stream.
        assert!(read_frame(&mut reader, MAX_FRAME_BYTES).unwrap().is_none());
    }

    /// An oversized line is rejected at the cap, without a huge allocation.
    #[test]
    fn an_oversized_frame_is_rejected_at_the_cap() {
        // 40 bytes with no newline, against a 16-byte cap.
        let mut reader = Cursor::new(vec![b'x'; 40]);
        let err = read_frame(&mut reader, 16).expect_err("must reject");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("cap"), "{err}");

        // A line exactly at the cap is fine; one byte over is not.
        let mut ok = vec![b'a'; 16];
        ok.push(b'\n');
        assert_eq!(
            read_frame(&mut Cursor::new(ok), 16).unwrap().unwrap().len(),
            16
        );
        let mut over = vec![b'a'; 17];
        over.push(b'\n');
        assert!(read_frame(&mut Cursor::new(over), 16).is_err());
    }

    /// The write side is capped too: a frame over the cap is never encoded for
    /// transmission (`Ok(None)`), so an over-cap frame can never reach — and
    /// desync — the peer's capped `read_frame`.
    #[test]
    fn encode_frame_refuses_to_emit_an_over_cap_frame() {
        // A value serializing to more than the cap yields no bytes to send.
        let big = "x".repeat(64);
        assert!(
            encode_frame(&big, 16).unwrap().is_none(),
            "an over-cap frame must not be encoded for the wire"
        );
        // A value within the cap encodes with its terminating newline.
        let encoded = encode_frame(&"ok", 64).unwrap().expect("fits the cap");
        assert_eq!(encoded.last(), Some(&b'\n'));
        let value: String = serde_json::from_slice(&encoded[..encoded.len() - 1]).unwrap();
        assert_eq!(value, "ok");
    }

    /// The server substitutes a *small* aligned error frame for an over-cap
    /// response instead of transmitting the giant frame, so the connection stays
    /// byte-aligned: a follow-up frame reads back cleanly and in order, never as
    /// the capped one.
    #[test]
    fn write_response_substitutes_a_small_error_frame_over_cap() {
        let mut buf = Vec::new();
        // A tiny cap forces the substitution for an ordinary small response.
        let response = WireResult::Ok(Payload::StudyId(StudyId::new(123_456_789)));
        write_response_capped(&mut buf, 7, 0x1_0000_0007, &response, 8).unwrap();
        // A normal follow-up frame written right after must remain readable.
        write_frame(&mut buf, &"next").unwrap();

        let mut reader = Cursor::new(buf);
        let first = read_frame(&mut reader, MAX_FRAME_BYTES).unwrap().unwrap();
        let envelope: ResponseEnvelope = serde_json::from_slice(&first).unwrap();
        assert_eq!(
            envelope.seq, 7,
            "the substitute answers the same call, so it keeps that call's number"
        );
        assert_eq!(envelope.request_id, 0x1_0000_0007);
        match envelope.result {
            WireResult::Err(WireError::Storage(message)) => {
                assert!(message.contains("frame limit"), "{message}");
            }
            other => panic!("expected a substituted Storage error, got {other:?}"),
        }
        // Alignment held: the follow-up is read as itself, not as the capped one.
        let second = read_frame(&mut reader, MAX_FRAME_BYTES).unwrap().unwrap();
        let value: String = serde_json::from_slice(&second).unwrap();
        assert_eq!(value, "next", "the stream must stay aligned after a cap");
    }

    #[test]
    fn atomic_import_over_cap_response_marks_commit_outcome_unknown() {
        let response = WireResult::Ok(Payload::AtomicImport(
            AtomicImportResponseEnvelope::AtomicImportV1(AtomicImportV1Response::Result(
                ImportBatchResult {
                    study_ids: Vec::new(),
                    outcomes: vec![ImportTrialOutcome::Committed],
                },
            )),
        ));
        let mut buf = Vec::new();
        write_response_capped_atomic_import_commit(&mut buf, 7, 0x1_0000_0007, &response, 8)
            .unwrap();
        let frame = read_frame(&mut Cursor::new(buf), MAX_FRAME_BYTES)
            .unwrap()
            .expect("the replacement error frame is present");
        let envelope: ResponseEnvelope = serde_json::from_slice(&frame).unwrap();
        assert!(matches!(
            envelope.result,
            WireResult::Err(WireError::Storage(message))
                if message.starts_with(ATOMIC_IMPORT_UNKNOWN_PREFIX)
        ));
    }

    #[test]
    fn outbox_page_final_wire_size_trims_trailing_items_with_a_cursor() {
        fn item(id: u64) -> LifecycleOutboxPageItemRepr {
            let key = OutboxKey::new(TrialId::new(id), WorkerId::new(1), 0);
            LifecycleOutboxPageItemRepr::from(OutboxPageItem::new(
                OutboxCursor::new(StudyId::new(1), 3, id, key),
                OutboxRecord {
                    key,
                    terminal: TerminalOutcome::Pruned,
                    phase: OutboxPhase::Initial,
                    intent: atune_core::storage::FinalizationIntent::new(),
                    completed_effects: Vec::new(),
                },
            ))
        }

        let cursor = |id| LifecycleOutboxCursorRepr {
            study: 1,
            horizon: 3,
            position: id,
            key: LifecycleOutboxKeyRepr {
                trial: id,
                worker: 1,
                epoch: 0,
            },
        };
        let page = LifecycleOutboxPageRepr {
            items: vec![item(1), item(2), item(3)],
            next: Some(cursor(3)),
            horizon: 3,
            more: false,
        };
        let full = WireResult::Ok(Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(
            LifecycleV1Response::OutboxPage(page.clone()),
        )));
        let mut two = page;
        two.items.pop();
        two.next = two.items.last().map(|entry| entry.cursor);
        two.more = true;
        let two_response = WireResult::Ok(Payload::Lifecycle(
            LifecycleResponseEnvelope::LifecycleV1(LifecycleV1Response::OutboxPage(two)),
        ));
        let cap = encoded_len(&ResponseEnvelopeRef {
            seq: 7,
            request_id: 0x1_0000_0007,
            result: &two_response,
        })
        .unwrap();
        let mut trimmed = full;
        trim_outbox_page_response(7, 0x1_0000_0007, &mut trimmed, cap).unwrap();
        let WireResult::Ok(Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(
            LifecycleV1Response::OutboxPage(page),
        ))) = &trimmed
        else {
            panic!("expected a trimmed outbox page");
        };
        assert_eq!(page.items.len(), 2);
        assert!(page.more);
        assert_eq!(page.next, page.items.last().map(|entry| entry.cursor));
        assert!(
            encoded_len(&ResponseEnvelopeRef {
                seq: 7,
                request_id: 0x1_0000_0007,
                result: &trimmed,
            })
            .unwrap()
                <= cap
        );
    }

    #[test]
    fn v5_transport_request_id_round_trips_independently_of_sequence() {
        let request = Request::CatalogList;
        let request_envelope = RequestEnvelopeRef {
            seq: 7,
            request_id: 0x1_0000_0007,
            request: &request,
        };
        let encoded = serde_json::to_vec(&request_envelope).expect("request envelope serializes");
        let decoded: RequestEnvelope =
            serde_json::from_slice(&encoded).expect("request envelope deserializes");
        assert_eq!(decoded.seq, 7);
        assert_eq!(decoded.request_id, 0x1_0000_0007);

        let result = WireResult::Ok(Payload::Unit);
        let response_envelope = ResponseEnvelopeRef {
            seq: decoded.seq,
            request_id: decoded.request_id,
            result: &result,
        };
        let response =
            serde_json::to_vec(&response_envelope).expect("response envelope serializes");
        let decoded: ResponseEnvelope =
            serde_json::from_slice(&response).expect("response envelope deserializes");
        assert_eq!(decoded.seq, 7);
        assert_eq!(decoded.request_id, 0x1_0000_0007);
        assert_ne!(decoded.seq, decoded.request_id);
    }

    /// FIX C: with a socket read timeout set, a silent peer surfaces as a
    /// `WouldBlock`/`TimedOut` error rather than blocking `read_frame` forever —
    /// which is what lets the client release the connection `Mutex` and poison it.
    #[test]
    fn read_frame_surfaces_a_socket_timeout_instead_of_hanging() {
        use std::io::BufReader;
        use std::net::{TcpListener, TcpStream};
        use std::time::{Duration, Instant};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        // Accept, then stay silent — never send a byte.
        let server = std::thread::spawn(move || {
            let _held = listener.accept().unwrap();
            std::thread::sleep(Duration::from_millis(500));
        });

        let stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        let mut reader = BufReader::new(stream);

        let start = Instant::now();
        let err = read_frame(&mut reader, MAX_FRAME_BYTES)
            .expect_err("a silent peer must time out, not hang");
        assert!(
            matches!(
                err.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            ),
            "expected a timeout error, got {err:?}"
        );
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "read_frame must not have hung"
        );
        let _ = server.join();
    }

    /// A stream that ends without a terminator is a torn frame, not a clean EOF.
    #[test]
    fn a_torn_frame_is_an_error() {
        let mut reader = Cursor::new(b"half a line".to_vec());
        let err = read_frame(&mut reader, MAX_FRAME_BYTES).expect_err("torn");
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
    }

    /// The non-finite trio survives a JSON round trip; a finite value stays a
    /// bit-exact number.
    #[test]
    fn non_finite_floats_survive_json() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let json = serde_json::to_string(&WireF64(value)).unwrap();
            let back: WireF64 = serde_json::from_str(&json).unwrap();
            if value.is_nan() {
                assert!(back.0.is_nan(), "{json}");
            } else {
                assert_eq!(back.0, value, "{json}");
            }
        }
        // A finite value serializes as a bare number, not a string.
        assert_eq!(serde_json::to_string(&WireF64(0.5)).unwrap(), "0.5");
        // -0.0 keeps its sign, and 17-digit values round-trip exactly.
        for value in [-0.0_f64, 1.0 / 3.0, 1.234_567_890_123_456_7e-17] {
            let json = serde_json::to_string(&WireF64(value)).unwrap();
            let back: WireF64 = serde_json::from_str(&json).unwrap();
            assert_eq!(back.0.to_bits(), value.to_bits(), "{json}");
        }
    }

    /// The typed-error variants the conformance suite matches survive the wire.
    #[test]
    fn wire_error_preserves_the_matched_variants() {
        let cases = [
            Error::NotFound("gone".into()),
            Error::Conflict("finished".into()),
            Error::Incompatible {
                param: "lr".into(),
                reason: "kind changed".into(),
            },
            Error::InvalidSpace("bad".into()),
            Error::Backpressure("full".into()),
            Error::OutOfRange {
                param: "x".into(),
                detail: "nope".into(),
            },
            Error::Unsupported("capability".into()),
            Error::LeaseLost,
            Error::Storage("io".into()),
        ];
        for original in cases {
            let wire = WireError::from_error(&original);
            let json = serde_json::to_string(&wire).unwrap();
            let back: WireError = serde_json::from_str(&json).unwrap();
            let rebuilt = back.into_error();
            match (&original, &rebuilt) {
                (Error::NotFound(_), Error::NotFound(_))
                | (Error::Conflict(_), Error::Conflict(_))
                | (Error::InvalidSpace(_), Error::InvalidSpace(_))
                | (Error::Storage(_), Error::Storage(_))
                | (Error::Unsupported(_), Error::Unsupported(_))
                | (Error::Backpressure(_), Error::Backpressure(_))
                | (Error::LeaseLost, Error::LeaseLost) => {}
                (Error::Incompatible { param: a, .. }, Error::Incompatible { param: b, .. }) => {
                    assert_eq!(a, b, "the offending parameter must survive");
                }
                (Error::OutOfRange { param: a, .. }, Error::OutOfRange { param: b, .. }) => {
                    assert_eq!(a, b);
                }
                other => panic!("variant not preserved: {other:?}"),
            }
        }
    }

    #[test]
    fn v5_page_and_replay_errors_remain_typed_after_round_trip() {
        let cases = [
            WireError::PageRestart("expired".to_owned()),
            WireError::PageTooLarge("bounded".to_owned()),
            WireError::ReplayUnavailable("evicted".to_owned()),
            WireError::ObserverReadOnly,
        ];
        for wire in cases {
            let json = serde_json::to_string(&wire).unwrap();
            let rebuilt: WireError = serde_json::from_str(&json).unwrap();
            let error = rebuilt.into_error();
            match error {
                Error::Storage(message)
                    if message.contains("remote: page session restart required")
                        || message.contains("remote: page item is too large") => {}
                Error::Unsupported(message) if message.contains("remote") => {}
                other => panic!("v5 wire error lost its typed remote meaning: {other:?}"),
            }
        }
    }

    #[test]
    fn newer_lifecycle_categorical_schema_is_incompatible() {
        let error = CatChoices::try_from(LifecycleChoicesRepr {
            version: 99,
            choices: Vec::new(),
        })
        .unwrap_err();
        assert!(matches!(
            error,
            Error::Incompatible { param, reason }
                if param == "<categorical>" && reason.contains("schema version 99")
        ));
    }

    #[test]
    fn remote_outbox_page_rejects_limits_above_server_budget() {
        let request = LifecycleOutboxPageRequestRepr {
            study: 1,
            after: None,
            max_records: u64::MAX - 1,
            max_bytes: u64::MAX - 1,
        };
        let error = OutboxPageRequest::try_from(request)
            .expect_err("the remote must not forward near-unbounded page limits");
        assert!(matches!(error, Error::ResourceLimit { .. }), "{error:?}");
    }

    #[test]
    fn lifecycle_telemetry_identity_keeps_client_namespace() {
        let first = super::LifecycleOperationId::v1(11, 7)
            .telemetry_operation()
            .get();
        let other_client = super::LifecycleOperationId::v1(12, 7)
            .telemetry_operation()
            .get();
        let other_sequence = super::LifecycleOperationId::v1(11, 8)
            .telemetry_operation()
            .get();
        assert_ne!(first, 0);
        assert_ne!(first, other_client, "sequence alone is not a correlation");
        assert_ne!(
            first, other_sequence,
            "each operation remains distinguishable"
        );
    }

    #[test]
    fn user_attrs_are_explicitly_versioned_and_old_trial_frames_default_empty() {
        assert_eq!(WIRE_VERSION, 5);
        assert_eq!(LIFECYCLE_VERSION, 4);

        let mut trial = FrozenTrial::new(TrialId::new(9), TrialNumber::new(2), StudyId::new(1), 7);
        trial.user_attrs.insert(
            "metadata".into(),
            serde_json::json!({"nested": [true, null, 3]}),
        );
        let encoded = serde_json::to_string(&FrozenTrialRepr::from(trial)).unwrap();
        let decoded: FrozenTrial = serde_json::from_str::<FrozenTrialRepr>(&encoded)
            .unwrap()
            .into();
        assert_eq!(
            decoded.user_attrs["metadata"],
            serde_json::json!({"nested": [true, null, 3]})
        );

        let mut old = serde_json::from_str::<serde_json::Value>(&encoded).unwrap();
        old.as_object_mut().unwrap().remove("user_attrs");
        let decoded: FrozenTrial = serde_json::from_value::<FrozenTrialRepr>(old)
            .unwrap()
            .into();
        assert!(decoded.user_attrs.is_empty());
    }

    /// v4 payload vectors remain decodable for diagnostics and golden-file
    /// coverage. The v5 handshake still refuses a peer that does not negotiate
    /// the pinned-session capability, but missing additive fields never turn a
    /// valid old frame into a panic or an untyped decode failure.
    #[test]
    fn v4_read_frames_default_the_v5_metadata() {
        let payload: Payload =
            serde_json::from_str(r#"{"Sync":{"deltas":[],"cursor":0,"more":false}}"#)
                .expect("the v4 sync vector remains readable");
        let Payload::Sync { session, .. } = payload else {
            panic!("expected a sync payload");
        };
        assert!(session.is_none());

        let request: Request = serde_json::from_str(
            r#"{"GetTrial":{"trial":1,"from":0,"limit":{"max_trials":1,"max_intermediates":1,"max_bytes":65536}}}"#,
        )
        .expect("the v4 trial vector remains readable");
        let Request::GetTrial { session, .. } = request else {
            panic!("expected a trial request");
        };
        assert!(session.is_none());

        let hello: ClientHello =
            serde_json::from_str(r#"{"atune_wire":4}"#).expect("the v4 hello remains readable");
        assert_eq!(hello.role, ClientRole::Writer);
        let server: ServerHello = serde_json::from_str(r#"{"atune_wire":4,"accepted":false}"#)
            .expect("the v4 server hello remains readable");
        assert_eq!(server.server_incarnation, 0);
        assert!(!server.page_tokens);
    }

    #[test]
    fn v5_handshake_matches_the_checked_in_compatibility_fixture() {
        use super::{
            AtomicImportCapability, FinalizationOwnershipCapability, LifecycleCapability,
            OutboxPagesCapability,
        };

        let client = ClientHello {
            atune_wire: WIRE_VERSION,
            lifecycle: Some(LifecycleCapability::CURRENT),
            outbox_pages: Some(OutboxPagesCapability::CURRENT),
            atomic_import: Some(AtomicImportCapability::CURRENT),
            finalization_ownership: Some(FinalizationOwnershipCapability::CURRENT),
            role: ClientRole::Writer,
        };
        let server = ServerHello {
            atune_wire: WIRE_VERSION,
            accepted: true,
            lifecycle: Some(LifecycleCapability::CURRENT),
            outbox_pages: Some(OutboxPagesCapability::CURRENT),
            atomic_import: Some(AtomicImportCapability::CURRENT),
            finalization_ownership: Some(FinalizationOwnershipCapability::CURRENT),
            error: None,
            server_incarnation: 1,
            role: ClientRole::Writer,
            page_tokens: true,
        };
        let actual = format!(
            "{}\n{}\n",
            serde_json::to_string(&client).expect("client hello serializes"),
            serde_json::to_string(&server).expect("server hello serializes")
        );
        assert_eq!(
            actual,
            include_str!("../../tests/fixtures/remote-handshake-v5.jsonl")
        );
    }
}
