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
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::seed_protocol::ReplicateResult;
use atune_core::space::{Assignment, Distribution, ParamValue};
use atune_core::storage::{Cursor, Scope, StateBlob};
use atune_core::study::StudyConfig;
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::net::TcpStream;
use std::time::Duration;

/// The wire protocol version this build speaks.
///
/// Bumping it is a breaking change to the protocol; a peer announcing a
/// different version is refused at the handshake (`ServerHello::accepted`).
pub(crate) const WIRE_VERSION: u32 = 1;

/// The largest single frame either side will read, in bytes (64 MiB).
///
/// A frame longer than this is rejected *before* its bytes are accumulated, so
/// a hostile peer cannot make the reader allocate without bound.
/// It is generous enough for a
/// whole-study `sync` snapshot yet finite.
pub(crate) const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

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

/// The first line a client sends: the version it speaks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct ClientHello {
    /// The client's [`WIRE_VERSION`].
    pub(crate) atune_wire: u32,
}

/// The server's reply to a [`ClientHello`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct ServerHello {
    /// The server's [`WIRE_VERSION`].
    pub(crate) atune_wire: u32,
    /// Whether the server accepted the client's announced version. On `false`
    /// the server closes the connection immediately after this reply.
    pub(crate) accepted: bool,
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

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str(r#"a number, or "NaN", "Infinity" or "-Infinity""#)
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> Result<WireF64, E> {
                Ok(WireF64(value))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "a JSON integer this large is already beyond f64's exact range; reading it \
                          as closely as f64 allows beats refusing it"
            )]
            fn visit_i64<E: de::Error>(self, value: i64) -> Result<WireF64, E> {
                Ok(WireF64(value as f64))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "see visit_i64: read as closely as f64 allows"
            )]
            fn visit_u64<E: de::Error>(self, value: u64) -> Result<WireF64, E> {
                Ok(WireF64(value as f64))
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<WireF64, E> {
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
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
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
// requests and responses
// =========================================================================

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
    /// [`put_state`](atune_core::storage::Storage::put_state).
    PutState { scope: Scope, blob: StateBlob },
    /// [`get_state`](atune_core::storage::Storage::get_state).
    GetState { scope: Scope },
    /// [`sync`](atune_core::storage::Storage::sync).
    Sync { study: StudyId, cursor: Cursor },
    /// [`get_trial`](atune_core::storage::Storage::get_trial).
    GetTrial { trial: TrialId },
}

/// The payload of a successful response, one variant per return shape.
#[derive(Debug, Serialize, Deserialize)]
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
    /// A created trial's record.
    TrialRecord(TrialRecord),
    /// A `try_transition` outcome (`Ok(false)` is a lost race, not an error).
    Bool(bool),
    /// A `get_state` result.
    State(Option<StateBlob>),
    /// A `sync` result.
    Sync {
        deltas: Vec<TrialDeltaRepr>,
        cursor: Cursor,
    },
    /// A trial snapshot.
    Trial(FrozenTrialRepr),
}

/// A response: the payload, or a reconstructable error.
#[derive(Debug, Serialize, Deserialize)]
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
/// A whole-study `Sync` snapshot or a `GetTrial` with dense intermediates can
/// serialize past the cap. Rather than transmit an over-cap frame — which the
/// client's capped [`read_frame`] would reject mid-stream, desyncing every later
/// call into silent wrong data — a small `Storage` error frame is substituted.
/// The connection stays byte-aligned and usable; the client sees a clean error
/// and pulls the study incrementally with a smaller cursor window.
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
        "response exceeds the {cap}-byte frame limit; sync incrementally with a smaller cursor window"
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
        MAX_FRAME_BYTES, Payload, WireError, WireF64, WireResult, encode_frame, read_frame,
        write_frame, write_response_capped,
    };
    use atune_core::error::Error;
    use atune_core::id::StudyId;
    use std::io::Cursor;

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
                | (Error::Storage(_), Error::Storage(_)) => {}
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
}
