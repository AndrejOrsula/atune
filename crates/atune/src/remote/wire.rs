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
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::seed_protocol::ReplicateResult;
use atune_core::space::{Assignment, Distribution, ParamValue};
use atune_core::storage::{
    Cursor, Scope, SnapshotConsistency, SnapshotRequest, StateBlob, StudyCreateOutcome,
    StudyLoadOutcome, StudySummary, SyncPage,
};
use atune_core::study::StudyConfig;
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use serde::de::{self, Visitor};
use serde::ser::{SerializeSeq, SerializeTuple};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

mod atomic_import;
mod conversions;
mod framing;
mod lifecycle;

pub(crate) use atomic_import::{
    AtomicImportRequestEnvelope, AtomicImportResponseEnvelope, AtomicImportToken,
    AtomicImportV1Request, AtomicImportV1Response,
};
pub(crate) use conversions::*;
use framing::page_item_too_large;
pub(crate) use framing::{
    encode_frame, is_page_item_too_large, read_frame, read_frame_with_deadline,
    trim_outbox_page_response, write_bytes, write_frame, write_frame_with_deadline, write_response,
    write_response_atomic_import_commit,
};
#[cfg(test)]
pub(crate) use lifecycle::{
    LifecycleChoicesRepr, LifecycleOutboxCursorRepr, LifecycleOutboxEffectRepr,
    LifecycleOutboxKeyRepr, LifecycleOutboxPageItemRepr, LifecycleOutboxPageRepr,
    LifecycleOutboxPhaseRepr, LifecycleReservationOutcomeRepr,
};
pub(crate) use lifecycle::{
    LifecycleOperationId, LifecycleOutboxPageRequestRepr, LifecycleOutboxRecordRepr,
    LifecycleRequestEnvelope, LifecycleResponseEnvelope, LifecycleStateWriteRepr,
    LifecycleV1Request, LifecycleV1RequestEnvelope, LifecycleV1Response, lifecycle_batch_from_repr,
};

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

/// Prefix carried in the existing `WireError::Storage` arm for a typed core
/// [`Error::OutcomeUncertain`], as [`BACKPRESSURE_PREFIX`] is for
/// backpressure. Keeping the wire arm unchanged preserves v5 grammar: a peer
/// built before the variant decodes the frame as `Error::Storage` text that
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
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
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
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// Accepts a JSON number or one of the three non-finite spellings.
        struct AnyFloat;

        impl Visitor<'_> for AnyFloat {
            type Value = WireF64;

            fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                formatter.write_str(r#"a number, or "NaN", "Infinity" or "-Infinity""#)
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<WireF64, E> {
                Ok(WireF64(v))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "a JSON integer this large is already beyond f64's exact range; reading it \
                          as closely as f64 allows beats refusing it"
            )]
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<WireF64, E> {
                Ok(WireF64(v as f64))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "see visit_i64: read as closely as f64 allows"
            )]
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<WireF64, E> {
                Ok(WireF64(v as f64))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<WireF64, E> {
                match v {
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
#[expect(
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
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut tuple = serializer.serialize_tuple(2)?;
        tuple.serialize_element(&self.step)?;
        tuple.serialize_element(&WireValuesRef(self.values))?;
        tuple.end()
    }
}

struct WireValuesRef<'a>(&'a [f64]);

impl Serialize for WireValuesRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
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
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.trial.intermediates.len()
    }

    /// Whether this chunk carries no intermediates at all.
    pub(crate) fn is_empty(&self) -> bool {
        self.trial.intermediates.is_empty()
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
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "a test seam; only tests call it")
)]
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

/// One [`Storage`](atune_core::storage::Storage) call, in flight.
///
/// Exactly one variant per method of the frozen 13-method trait, carrying
/// repr-typed arguments where a raw one would drop non-finite floats.
#[derive(Debug, Clone, Serialize, Deserialize)]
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
#[expect(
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
    /// is not documented to return (its `Display` text is preserved). It also
    /// carries [`Error::Backpressure`] and [`Error::OutcomeUncertain`] behind
    /// stable prefixes, so those typed errors need no new v5 grammar arm.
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
            Error::OutcomeUncertain(message) => {
                Self::Storage(format!("{OUTCOME_UNCERTAIN_PREFIX}{message}"))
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
            Self::Storage(message) if message.starts_with(OUTCOME_UNCERTAIN_PREFIX) => {
                Error::OutcomeUncertain(message[OUTCOME_UNCERTAIN_PREFIX.len()..].to_owned())
            }
            Self::Storage(message) => Error::Storage(message),
        }
    }
}

#[cfg(test)]
mod tests;
