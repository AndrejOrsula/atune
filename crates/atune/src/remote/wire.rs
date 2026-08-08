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
use atune_core::seed_protocol::ReplicateResult;
use atune_core::space::{Assignment, CatChoiceValue, CatChoices, Distribution, ParamValue};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizationIntent, FinalizedStateRequest, LeaseObservation,
    OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion, OutboxEffectIntent,
    OutboxEffectKey, OutboxKey, OutboxPhase, OutboxRecord, ParamWrite, RenewRequest,
    ReplacementOutcome, ReplacementSpec, ReservationOutcome, ReserveAndCreateRequest, Scope,
    StateBlob, StudyCreateOutcome, StudyLoadOutcome, StudySummary, SyncPage, TerminalOutcome,
    TerminalRequest, TrialOwnerToken, TrialReservation,
};
use atune_core::study::StudyConfig;
use atune_core::telemetry::OperationId;
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Write};
use std::net::TcpStream;
use std::time::Duration;

/// The wire protocol version this build speaks.
///
/// Bumping it is a breaking change to the protocol; a peer announcing a
/// different version is refused at the handshake (`ServerHello::accepted`).
pub(crate) const WIRE_VERSION: u32 = 3;

/// Version of the optional atomic trial-lifecycle capability carried inside
/// the stable transport protocol. Version 2 adds the worker to outbox keys;
/// version 3 adds ownership-fenced trial user attributes; version 4 carries
/// the caller's correlation id alongside the replay key.
pub(crate) const LIFECYCLE_VERSION: u32 = 4;

/// Version of the private operation-id/idempotency envelope inside lifecycle
/// V1. This is separate from the transport and lifecycle DTO versions so a
/// future replay protocol can fail closed without changing CRUD framing.
pub(crate) const LIFECYCLE_OPERATION_VERSION: u32 = 1;

/// The largest single frame either side will read, in bytes (64 MiB).
///
/// A frame longer than this is rejected *before* its bytes are accumulated, so
/// a hostile peer cannot make the reader allocate without bound.
/// Since wire 3 no read is *sized* by
/// this number — every unbounded read is paged (see [`PageLimit`]) — so it is
/// the hard backstop, not the working budget.
pub(crate) const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// The working budget for one paged response body, in bytes.
///
/// Small enough that a server holds a bounded buffer per in-flight response
/// even at the connection cap, large enough that an ordinary study syncs in
/// one round trip.
pub(crate) const DEFAULT_PAGE_BYTES: u32 = 4 * 1024 * 1024;

/// The largest number of trials one `sync` page carries.
pub(crate) const DEFAULT_PAGE_TRIALS: u32 = 512;

/// The largest number of intermediate reports one trial chunk carries.
pub(crate) const DEFAULT_PAGE_INTERMEDIATES: u32 = 16_384;

/// The floor a byte budget is clamped to, so a hostile or clumsy peer cannot
/// ask for pages too small to carry one trial head and make progress.
const MIN_PAGE_BYTES: usize = 64 * 1024;

/// Room left inside [`MAX_FRAME_BYTES`] for the envelope a paged body sits in
/// (the `WireResult`/`Payload` tags, the cursor, the chunk bookkeeping).
const FRAME_RESERVE: usize = 1024 * 1024;

/// The default address `atune serve` binds when `--bind` is omitted: loopback
/// only, so the store is not exposed off the machine unless asked ([add
/// workers](https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/)).
pub const DEFAULT_BIND: &str = "127.0.0.1:7878";

/// The read/write timeout applied to every remote socket, on both the client
/// side and each accepted server connection.
///
/// The transport this protocol targets — tailscale, a VPN, a trusted LAN — can
/// partition *silently* (no FIN, no RST), which would otherwise block a reader
/// forever while it holds the shared connection `Mutex`, wedging every thread on
/// the handle. A finite timeout turns that into a failed call: the read returns
/// a `WouldBlock`/`TimedOut` error, the client poisons the connection and
/// releases the lock, and a stalled server handler thread returns and frees
/// itself. It is deliberately generous — a legitimate large `sync` on a LAN
/// completes in well under this — while still detecting a partition in minutes.
pub(crate) const IO_TIMEOUT: Duration = Duration::from_secs(300);

/// Applies [`IO_TIMEOUT`] to both directions of `stream`.
///
/// Best-effort, like [`TcpStream::set_nodelay`]: if the platform refuses a
/// timeout the socket still works, merely without the partition guard.
pub(crate) fn set_io_timeouts(stream: &TcpStream) {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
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
    pub(crate) const V2: Self = Self {
        version: LIFECYCLE_VERSION,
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
    /// A typed handshake failure, when the advertised optional capability is
    /// not understood. Old peers ignore this unknown field and still fail
    /// closed because `accepted` is false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<WireError>,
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
#[derive(Debug, Clone, Serialize, Deserialize)]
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

impl From<FrozenTrial> for FrozenTrialRepr {
    fn from(trial: FrozenTrial) -> Self {
        Self {
            id: trial.id,
            number: trial.number,
            study: trial.study,
            state: trial.state,
            params: assignment_to_repr(&trial.params),
            distributions: trial.distributions,
            values: trial.values.map(|values| WireF64::wrap_all(&values)),
            intermediates: trial
                .intermediates
                .into_iter()
                .map(|(step, values)| (step, WireF64::wrap_all(&values)))
                .collect(),
            created_at_millis: trial.created_at_millis,
            finished_at_millis: trial.finished_at_millis,
            heartbeat_millis: trial.heartbeat_millis,
            retries: trial.retries,
            error: trial.error,
            worker: trial.worker,
            parent: trial.parent,
            replicates: trial.replicates,
            constraints: WireF64::wrap_all(&trial.constraints),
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Soft byte budget for the response body.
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
/// slice exists to remove, so every budget decision below measures through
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

/// One trial, or as much of it as the budget allowed.
///
/// A trial's unbounded dimension is its intermediate reports, so that is the
/// only field a chunk splits: `trial.intermediates` holds the window starting
/// at `from`, and `total` says how many exist. A reader that has not got them
/// all asks again from where it stopped, so a legal trial is retrievable at
/// any size — the point of pagination.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TrialChunkRepr {
    /// The trial, carrying only this window of intermediates.
    pub(crate) trial: FrozenTrialRepr,
    /// Index of the first intermediate carried.
    pub(crate) from: u64,
    /// How many intermediates the sender holds in total.
    pub(crate) total: u64,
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
/// The first intermediate in the window is always taken even when it alone
/// overruns: a chunk that carries nothing cannot advance, and a reader that
/// cannot advance is the deadlock version of the bug being fixed.
///
/// # Errors
///
/// An [`io::Error`] if measuring the payload fails.
pub(crate) fn chunk_trial(
    trial: FrozenTrial,
    from: u64,
    limit: PageLimit,
    budget: usize,
) -> io::Result<(TrialChunkRepr, usize)> {
    let mut repr = FrozenTrialRepr::from(trial);
    let all = core::mem::take(&mut repr.intermediates);
    let total = all.len() as u64;

    // `repr` is now the head — everything whose size the study's *shape*
    // bounds, rather than its history.
    let mut used = encoded_len(&repr)?;
    let mut window = Vec::new();
    for entry in all
        .into_iter()
        .skip(usize::try_from(from).unwrap_or(usize::MAX))
        .take(limit.intermediates())
    {
        // One separator per entry, so the accounting never undershoots.
        let entry_bytes = encoded_len(&entry)?.saturating_add(1);
        if !window.is_empty() && used.saturating_add(entry_bytes) > budget {
            break;
        }
        used = used.saturating_add(entry_bytes);
        window.push(entry);
    }
    repr.intermediates = window;

    Ok((
        TrialChunkRepr {
            trial: repr,
            from,
            total,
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
        let remaining = budget.saturating_sub(used).max(MIN_PAGE_BYTES);
        let (chunk, bytes) = chunk_trial(delta.trial, 0, limit, remaining)?;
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
    },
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
            } => Self::CreateReplacement(
                ReplacementSpec::new(template.into(), attempt, retry_of.map(TrialId::new))
                    .with_max_trials(max_trials),
            ),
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
        let mut ids = BTreeSet::new();
        let mut converted = FinalizationIntent::new();
        if let Some(state) = intent.sampler_state {
            converted = converted.with_sampler_state(state.into());
        }
        if let Some(state) = intent.scheduler_state {
            converted = converted.with_scheduler_state(state.into());
        }
        for effect in intent.effects {
            if !ids.insert(effect.id) {
                return Err(Error::Conflict(format!(
                    "duplicate remote outbox effect id {}",
                    effect.id
                )));
            }
            converted = converted.with_effect(effect.into());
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

/// A phase advance with optional seam-state replacement and newly discovered
/// effects.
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
        let mut ids = BTreeSet::new();
        for effect in request.effects {
            if !ids.insert(effect.id) {
                return Err(Error::Conflict(format!(
                    "duplicate remote outbox effect id {}",
                    effect.id
                )));
            }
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
}

/// The request body paired with its private V1 operation identity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleV1RequestEnvelope {
    /// The idempotency key for this logical operation.
    pub(crate) operation_id: LifecycleOperationId,
    /// The caller's lifecycle correlation id.
    ///
    /// Deliberately *not* the same thing as `operation_id`, which exists to
    /// make a replayed mutation idempotent and is minted per call. This one is
    /// minted per trial lifecycle by the study that owns it, so a claim, its
    /// renewals and its terminal commit all arrive at the server carrying the
    /// id the worker's own events carry — which is what makes a log on one
    /// machine joinable to a log on the other. Defaulted so a frame written
    /// before it existed decodes as [`OperationId::NONE`] rather than failing.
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
    /// Atomically advance one outbox phase and any current-phase payload.
    AdvanceOutbox { request: LifecycleOutboxAdvanceRepr },
    /// Read one outbox record.
    GetOutbox { key: LifecycleOutboxKeyRepr },
    /// List all outbox records in key order.
    ListOutbox,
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
            Self::Claim { .. } => "lifecycle.claim",
            Self::Renew { .. } => "lifecycle.renew",
            Self::FailStale { .. } => "lifecycle.fail_stale",
            Self::FencedMutate { .. } => "lifecycle.fenced_mutate",
            Self::Terminal { .. } => "lifecycle.terminal",
            Self::TerminalWithIntent { .. } => "lifecycle.terminal_with_intent",
            Self::AdvanceOutbox { .. } => "lifecycle.advance_outbox",
            Self::GetOutbox { .. } => "lifecycle.get_outbox",
            Self::ListOutbox => "lifecycle.list_outbox",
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
            Self::Observe { .. } | Self::GetOutbox { .. } | Self::ListOutbox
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
    /// A newly issued owner token.
    OwnerToken(LifecycleOwnerTokenRepr),
    /// The key of a newly committed initial outbox record.
    OutboxKey(LifecycleOutboxKeyRepr),
    /// The current outbox phase.
    OutboxPhase(LifecycleOutboxPhaseRepr),
    /// One optional outbox record.
    Outbox(Option<LifecycleOutboxRecordRepr>),
    /// All outbox records in key order.
    Outboxes(Vec<LifecycleOutboxRecordRepr>),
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

/// One [`Storage`](atune_core::storage::Storage) call, in flight.
///
/// Exactly one variant per method of the frozen 13-method trait, carrying
/// repr-typed arguments where a raw one would drop non-finite floats.
#[derive(Debug, Serialize, Deserialize)]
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
    },
    /// [`get_trial`](atune_core::storage::Storage::get_trial), resuming at
    /// `from` intermediates in so a trial of any size is retrievable.
    GetTrial {
        trial: TrialId,
        from: u64,
        limit: PageLimit,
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
            Self::Lifecycle { envelope } => match envelope {
                LifecycleRequestEnvelope::LifecycleV1(envelope) => envelope.request.method(),
            },
        }
    }

    /// Returns the private lifecycle operation identity and whether the
    /// request needs replay protection.
    pub(crate) fn lifecycle_operation(&self) -> Option<(LifecycleOperationId, bool)> {
        match self {
            Self::Lifecycle {
                envelope: LifecycleRequestEnvelope::LifecycleV1(envelope),
            } => Some((envelope.operation_id, envelope.request.is_mutation())),
            _ => None,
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
    },
    /// A trial snapshot, whole or windowed.
    Trial(TrialChunkRepr),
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
    /// [`Error::Storage`] — and the catch-all for any variant a Storage method
    /// is not documented to return (its `Display` text is preserved).
    Storage(String),
    /// [`Error::Unsupported`].
    Unsupported(String),
    /// [`Error::LeaseLost`].
    LeaseLost,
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
            Error::Unsupported(message) => Self::Unsupported(message.clone()),
            Error::LeaseLost => Self::LeaseLost,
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
            Self::Unsupported(message) => Error::Unsupported(message),
            Self::LeaseLost => Error::LeaseLost,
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
    let mut bytes = serde_json::to_vec(value).map_err(io::Error::other)?;
    if bytes.len() > cap {
        return Ok(None);
    }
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
pub(crate) fn write_response<W: Write>(writer: W, response: &WireResult) -> io::Result<()> {
    write_response_capped(writer, response, MAX_FRAME_BYTES)
}

/// [`write_response`] with an explicit cap, so the substitution path is testable
/// without materializing a 64-MiB payload.
fn write_response_capped<W: Write>(writer: W, response: &WireResult, cap: usize) -> io::Result<()> {
    match encode_frame(response, cap)? {
        Some(bytes) => write_bytes(writer, &bytes),
        None => write_frame(writer, &over_cap_response(cap)),
    }
}

/// The small, aligned error frame substituted for a response that overflows the
/// cap.
fn over_cap_response(cap: usize) -> WireResult {
    WireResult::Err(WireError::Storage(format!(
        "response exceeds the {cap}-byte frame limit; retry with a smaller page limit"
    )))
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

fn frame_too_large(cap: usize) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("frame exceeds the {cap}-byte cap"),
    )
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
        DEFAULT_PAGE_BYTES, FRAME_RESERVE, FrozenTrialRepr, LIFECYCLE_VERSION,
        LifecycleChoicesRepr, MAX_FRAME_BYTES, MIN_PAGE_BYTES, PageLimit, Payload, WIRE_VERSION,
        WireError, WireF64, WireResult, chunk_sync_page, chunk_trial, encode_frame, encoded_len,
        read_frame, write_frame, write_response_capped,
    };
    use atune_core::error::Error;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::space::CatChoices;
    use atune_core::storage::SyncPage;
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

        let mut collected: Vec<(u64, Vec<WireF64>)> = Vec::new();
        let mut from = 0;
        loop {
            let (chunk, _) = chunk_trial(dense_trial(1, REPORTS), from, limit, MIN_PAGE_BYTES)
                .expect("chunking must succeed");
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
    fn a_chunk_always_carries_one_report_even_when_it_alone_overruns() {
        // A page that carries nothing can never finish a trial: a reader that
        // cannot advance is the deadlock version of the bug being fixed.
        let (chunk, _) = chunk_trial(dense_trial(1, 8), 0, PageLimit::default(), 1)
            .expect("chunking must succeed");
        assert_eq!(chunk.len(), 1);
        assert!(!chunk.is_complete());
        assert_eq!(chunk.next_from(), 1);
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

    /// The response the server allocates is bounded by the budget it was asked
    /// for, not by the study behind it.
    ///
    /// What this proves, exactly: the only response-sized allocation the server
    /// makes is the encoded frame (`encode_frame` serializes once into one
    /// `Vec`; every size decision before it goes through [`encoded_len`], which
    /// writes into a counter and allocates nothing). So bounding the encoded
    /// length bounds the allocation. It does **not** claim anything about what
    /// the *backend* holds — a dense study is the backend's memory either way,
    /// and paging the wire was never going to change that.
    ///
    /// The stated overhead is [`FRAME_RESERVE`] (1 MiB): the payload's own
    /// envelope — the `WireResult`/`Payload` tags, the cursor, the `more` flag,
    /// and one `TrialDeltaChunkRepr` wrapper plus trial head per delta — sits
    /// outside the byte budget the chunker spends on reports. The assertion
    /// below is against `budget + FRAME_RESERVE`, and the printed slack shows
    /// how much of that reserve any of these cases actually needs.
    #[test]
    fn a_paged_response_never_allocates_more_than_its_budget_plus_the_stated_overhead() {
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
    fn a_trial_chunk_never_allocates_more_than_its_budget_plus_the_stated_overhead() {
        let trial = dense_trial(1, 50_000);
        let limit = PageLimit::default();
        let budget = MIN_PAGE_BYTES;

        let mut from = 0;
        let mut walks = 0;
        loop {
            let (chunk, measured) = chunk_trial(trial.clone(), from, limit, budget).unwrap();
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

    /// an oversized line is rejected without a huge allocation.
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
        write_response_capped(&mut buf, &response, 8).unwrap();
        // A normal follow-up frame written right after must remain readable.
        write_frame(&mut buf, &"next").unwrap();

        let mut reader = Cursor::new(buf);
        let first = read_frame(&mut reader, MAX_FRAME_BYTES).unwrap().unwrap();
        let decoded: WireResult = serde_json::from_slice(&first).unwrap();
        match decoded {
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
    fn user_attrs_are_explicitly_versioned_and_old_trial_frames_default_empty() {
        assert_eq!(WIRE_VERSION, 3);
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
}
