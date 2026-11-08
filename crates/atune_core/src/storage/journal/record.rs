//! The on-disk record format: one JSON object per line.
//!
//! The virtual journal stream begins with a [`Header`], followed by JSON Lines
//! [`OpRecord`] values. V1-v5 store that stream directly; v6-v8 store
//! operations in checksummed immutable extents and publish a bounded tip head.
//! Physical data files may contain unpublished tails, so a raw `grep` is not a
//! committed-history query. A compacted v7/v8 journal's stream starts over at an
//! [`Op::Base`] record that carries the whole state the compacted records built.
//!
//! # Why the floats are special
//!
//! A trial may report `NaN` or `±inf` — a diverging run is a real observation
//! (`Storage::report` stores values verbatim, non-finite ones included). JSON
//! has no such literals, and `serde_json` silently writes `null` for them,
//! which then fails to deserialize back into an `f64`. Every float this module
//! writes therefore goes through [`JsonF64`], which encodes the three
//! non-finite values as the strings `"NaN"`, `"Infinity"` and `"-Infinity"`
//! and everything else as a plain JSON number.

use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::space::{Assignment, CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER, Distribution, ParamValue};
use crate::storage::{
    FinalizationIntent, OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPhase, Scope,
    StateBlob,
};
use crate::study_data::StudyConfig;
use crate::trial::{TrialState, TrialTemplate};
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;

use super::admission::{self, JournalLimits};
use super::state::StateRepr;

/// The newest journal format version this build understands.
///
/// Bumping it is a breaking change to the on-disk format; a journal whose
/// header carries a *higher* version is refused rather than guessed at.
///
/// # Version history
///
/// - **v1**: the base op log — the nine mutation records, the versioned
///   header, non-finite floats as strings.
/// - **v2**: the multi-seed protocol. The record grammar is *unchanged* —
///   a replicate fan rides on the existing `put-state` op as a typed blob on the
///   trial's scope, and the snapshot's trial mirror gains an optional
///   `replicates` field. A **v1 journal still opens** under this reader
///   ([`read_header`](super::log::Log) accepts any format `<= FORMAT_VERSION`),
///   and every one of its trials reads back as a single implicit replicate (an
///   empty fan). The version is bumped so that a file this build produced —
///   which *may* contain fan blobs an older build would not understand — is
///   marked as such and refused by that older build.
/// - **v3**: the trial-lifecycle capability. Lifecycle reservation,
///   ownership, lease observations and fenced mutations are new tagged ops;
///   the version bump makes a v2 reader reject them from the header rather
///   than guessing at an unknown operation. v1 and v2 journals remain
///   readable because replay accepts every older format.
/// - **v4**: terminal/failover intent, callback-phase advances,
///   effect completion, idempotent replacement creation and finalized trial
///   state are durable tagged ops. v1-v3 journals remain readable because
///   every v4-only field is optional on older records and the new variants are
///   never emitted while replaying an older file.
/// - **v5**: study and trial user attributes are durable raw ops, fenced
///   user-attribute mutations are durable lifecycle payloads, and snapshots
///   mirror both attribute maps. v1-v4 records and snapshots remain readable;
///   omitted maps default to empty and omitted ops simply never apply.
/// - **v6**: bounded generation-fenced heads point into immutable append-only
///   per-writer data files; extents chain by back-pointers. Writable legacy
///   journals migrate once after all older handles stop. Virtual offsets stay
///   in the header-and-operation stream; unreferenced tails never replay.
/// - **v7**: online compaction. A compacted journal's header carries a
///   [`Compaction`] and its stream starts over at one [`Op::Base`] record, so
///   the record and byte caps count the live journal, not its lifetime. The
///   framing is v6's. A v6 journal keeps its header until its first
///   compaction, so older builds read it until then; new journals and
///   migrated v1-v5 journals are v7.
/// - **v8**: pruned terminals can carry optional objective values.
///   Only value-bearing pruning raises the header, atomically with its first
///   records. Other journals retain v7 output. v8 compaction bases and snapshot
///   format 8 preserve both trial and outbox values; v7 readers refuse the
///   journal header. All older journals remain readable.
pub(super) const FORMAT_VERSION: u32 = 8;

/// Ordinary journals retain the v7 grammar and bytes.
pub(super) const DEFAULT_FORMAT_VERSION: u32 = 7;

/// The existing typed newer-format refusal, shared by headers and state documents.
pub(super) fn check_format_version(
    format: u32,
    supported: u32,
    param: &str,
    source: &str,
) -> Result<()> {
    if format > supported {
        return Err(Error::Incompatible {
            param: param.into(),
            reason: format!(
                "{source}: format version {format} was written by a newer atune; this build understands up to {supported}"
            ),
        });
    }
    Ok(())
}

/// The first format stored as extents behind a bounded head (v6). Older
/// formats are one JSON Lines stream in the canonical file.
pub(super) const FIRST_EXTENT_FORMAT: u32 = 6;

// =========================================================================
// floats
// =========================================================================

/// An `f64` that survives JSON, non-finite values included.
///
/// Finite values are written as JSON numbers (`serde_json` uses the shortest
/// representation that round-trips bit-exactly); `NaN`, `inf` and `-inf`
/// become the strings `"NaN"`, `"Infinity"` and `"-Infinity"`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct JsonF64(pub f64);

impl JsonF64 {
    /// Wraps a slice for writing.
    pub(super) fn wrap_all(values: &[f64]) -> Vec<Self> {
        values.iter().copied().map(Self).collect()
    }

    /// Unwraps a slice that was read.
    pub(super) fn unwrap_all(values: &[Self]) -> Vec<f64> {
        values.iter().map(|value| value.0).collect()
    }
}

impl Serialize for JsonF64 {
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

impl<'de> Deserialize<'de> for JsonF64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> core::result::Result<Self, D::Error> {
        /// Accepts a JSON number or one of the three non-finite spellings.
        struct AnyFloat;

        impl Visitor<'_> for AnyFloat {
            type Value = JsonF64;

            fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                formatter.write_str(r#"a number, or "NaN", "Infinity" or "-Infinity""#)
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> core::result::Result<JsonF64, E> {
                Ok(JsonF64(v))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "a JSON integer that large is already beyond f64's exact range; the \
                          alternative is refusing to read it at all"
            )]
            fn visit_i64<E: de::Error>(self, v: i64) -> core::result::Result<JsonF64, E> {
                Ok(JsonF64(v as f64))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "see visit_i64: the value is read as closely as f64 allows"
            )]
            fn visit_u64<E: de::Error>(self, v: u64) -> core::result::Result<JsonF64, E> {
                Ok(JsonF64(v as f64))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> core::result::Result<JsonF64, E> {
                match v {
                    "NaN" => Ok(JsonF64(f64::NAN)),
                    "Infinity" => Ok(JsonF64(f64::INFINITY)),
                    "-Infinity" => Ok(JsonF64(f64::NEG_INFINITY)),
                    other => Err(E::custom(format!("not a journal float: {other:?}"))),
                }
            }
        }

        deserializer.deserialize_any(AnyFloat)
    }
}

// =========================================================================
// values
// =========================================================================

/// A [`ParamValue`] whose float arm survives JSON.
///
/// The shape matches [`ParamValue`]'s own derived representation
/// (`{"F64": 0.5}`), so a reader that does not care about non-finite values
/// can parse the log with the public type.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) enum ParamValueRepr {
    /// A floating-point value.
    F64(JsonF64),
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
            ParamValue::F64(v) => Self::F64(JsonF64(v)),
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

/// An [`Assignment`] in journal form: a name-sorted map of JSON-safe values.
pub(super) type AssignmentRepr = BTreeMap<String, ParamValueRepr>;

/// Converts an assignment for writing.
pub(super) fn assignment_to_repr(assignment: &Assignment) -> AssignmentRepr {
    assignment
        .iter()
        .map(|(name, value)| (name.clone(), (*value).into()))
        .collect()
}

/// Converts an assignment that was read.
pub(super) fn assignment_from_repr(repr: &AssignmentRepr) -> Assignment {
    let mut assignment = Assignment::new();
    for (name, value) in repr {
        assignment.insert(name.clone(), (*value).into());
    }
    assignment
}

/// A [`TrialTemplate`] in journal form.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct TrialTemplateRepr {
    /// Parameters that must not be sampled.
    #[serde(default)]
    pub fixed: AssignmentRepr,
    /// The trial this one forks from, if any.
    #[serde(default)]
    pub parent: Option<TrialId>,
}

impl From<&TrialTemplate> for TrialTemplateRepr {
    fn from(template: &TrialTemplate) -> Self {
        Self {
            fixed: assignment_to_repr(&template.fixed),
            parent: template.parent,
        }
    }
}

impl From<&TrialTemplateRepr> for TrialTemplate {
    fn from(repr: &TrialTemplateRepr) -> Self {
        Self {
            fixed: assignment_from_repr(&repr.fixed),
            parent: repr.parent,
        }
    }
}

/// One entry of a `params-batch` op.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct ParamEntry {
    /// The parameter name.
    pub name: String,
    /// The distribution it was sampled from.
    pub dist: Distribution,
    /// The value.
    pub value: ParamValueRepr,
}

/// A state write bundled into one lifecycle operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct LifecycleStateWrite {
    /// The scope owned by the claimed trial.
    pub scope: Scope,
    /// The replacement state blob.
    pub blob: StateBlob,
}

/// The state mutation arm stored inside a fenced lifecycle op.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub(super) enum FencedMutationOp {
    /// Write sampled parameters and their distributions.
    WriteParams {
        /// The complete parameter batch.
        params: Vec<ParamEntry>,
    },
    /// Append or replace an intermediate report.
    Report {
        /// The resource step.
        step: u64,
        /// The objective values.
        values: Vec<JsonF64>,
    },
    /// Insert or replace one user-owned JSON trial attribute.
    SetUserAttr {
        /// The user key; the `atune:` namespace is reserved.
        key: String,
        /// The portable JSON value.
        value: serde_json::Value,
    },
    /// Replace one allowed trial state blob.
    PutState {
        /// The trial-owned scope.
        state: LifecycleStateWrite,
    },
    /// Replace the canonical constraint blob and persist its study arity.
    PutConstraints {
        /// The canonical constraint scope.
        state: LifecycleStateWrite,
        /// The exact study-wide constraint arity.
        arity: u32,
    },
    /// Pause the running trial.
    Pause,
    /// Pause the running trial and replace both study seam states atomically.
    PauseWithState {
        /// The sampler state to persist with the pause, if any.
        sampler_state: Option<StateBlob>,
        /// The scheduler state to persist with the pause, if any.
        scheduler_state: Option<StateBlob>,
    },
}

/// The terminal result stored inside one terminal lifecycle op.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub(super) enum TerminalOutcomeOp {
    /// Complete with the final objective values.
    Complete {
        /// The values, one per study direction.
        values: Vec<JsonF64>,
    },
    /// Prune while retaining intermediate reports and optional objectives (v8).
    Pruned {
        /// Optional imported objectives; present only behind a v8 header.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        values: Option<Vec<JsonF64>>,
    },
    /// Fail with a durable reason.
    Failed {
        /// The failure reason.
        reason: String,
    },
}

impl From<crate::storage::TerminalOutcome> for TerminalOutcomeOp {
    fn from(outcome: crate::storage::TerminalOutcome) -> Self {
        use crate::storage::TerminalOutcome;
        match outcome {
            TerminalOutcome::Complete(values) => Self::Complete {
                values: JsonF64::wrap_all(&values),
            },
            TerminalOutcome::Pruned(values) => Self::Pruned {
                values: values.as_deref().map(JsonF64::wrap_all),
            },
            TerminalOutcome::Failed(reason) => Self::Failed { reason },
        }
    }
}

impl From<&TerminalOutcomeOp> for crate::storage::TerminalOutcome {
    fn from(outcome: &TerminalOutcomeOp) -> Self {
        match outcome {
            TerminalOutcomeOp::Complete { values } => Self::Complete(JsonF64::unwrap_all(values)),
            TerminalOutcomeOp::Pruned { values } => {
                Self::Pruned(values.as_deref().map(JsonF64::unwrap_all))
            }
            TerminalOutcomeOp::Failed { reason } => Self::Failed(reason.clone()),
        }
    }
}

// =========================================================================
// lines
// =========================================================================

impl Op {
    /// Minimum header version required by this payload.
    pub(super) fn format(&self) -> u32 {
        if matches!(
            self,
            Self::LifecycleTerminal {
                outcome: TerminalOutcomeOp::Pruned { values: Some(_) },
                ..
            }
        ) {
            FORMAT_VERSION
        } else {
            FIRST_EXTENT_FORMAT
        }
    }
}

/// One line of a journal.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "kebab-case")]
pub(super) enum Line {
    /// The first line of the file.
    Header(Header),
    /// Every other line.
    Op(OpRecord),
}

/// The versioned first line of a journal.
///
/// It is what makes the file self-describing: a reader can tell the format
/// version, the `atune` build that created the file and when, before parsing
/// anything else.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Header {
    /// The on-disk format version: v7 by default, v8 after value-bearing pruning.
    pub format: u32,
    /// The `atune_core` version that created the journal, for forensics.
    pub atune: String,
    /// When the journal was created, from the creator's [`Clock`](crate::clock::Clock).
    pub created_at_millis: u64,
    /// Which worker created it.
    pub created_by: WorkerId,
    /// The latest compaction, absent until the first one (v7).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction: Option<Compaction>,
}

impl Header {
    /// The header this build writes.
    pub(super) fn new(created_at_millis: u64, created_by: WorkerId) -> Self {
        Self {
            format: DEFAULT_FORMAT_VERSION,
            atune: env!("CARGO_PKG_VERSION").to_owned(),
            created_at_millis,
            created_by,
            compaction: None,
        }
    }

    /// How many times the journal has been compacted.
    pub(super) fn generation(&self) -> u64 {
        self.compaction
            .as_ref()
            .map_or(0, |compaction| compaction.generation)
    }
}

/// Which compaction produced the journal's current stream.
///
/// A compaction keeps the journal's identity (`atune`, `created_at_millis`,
/// `created_by`) and raises `generation`, which is how a reader that cached
/// the previous header tells a compaction from a replaced file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Compaction {
    /// One more than the previous compaction's, starting at 1.
    pub generation: u64,
    /// When it ran, from the compacting writer's clock.
    pub at_millis: u64,
    /// Which worker ran it.
    pub by: WorkerId,
}

/// One mutation, with its provenance.
///
/// `seq` is the record's ordinal in the file (the header is 0), so a journal
/// with a gap or a repeat has been corrupted or hand-edited and is refused
/// rather than replayed into a state nobody wrote. `worker` and `at_millis`
/// answer "who wrote this, and when" for every byte in the file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct OpRecord {
    /// The record's position in the file: 1 for the first op.
    pub seq: u64,
    /// The worker that appended it.
    pub worker: WorkerId,
    /// The writer's clock reading when it did.
    ///
    /// This is also the timestamp replay uses wherever [`MemStorage`] would
    /// read its injected clock — a trial's creation and completion time —
    /// which is what makes a replay in another process at another time produce
    /// byte-identical state.
    ///
    /// [`MemStorage`]: crate::storage::MemStorage
    pub at_millis: u64,
    /// What happened.
    pub op: Op,
}

/// The journal representation of an outbox key.
///
/// The worker was absent from v4 outbox keys. Keeping it optional here lets
/// replay distinguish a legacy key from a new exact key; legacy keys are
/// resolved against the already-replayed durable outbox record.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) struct OutboxKeyRepr {
    pub(super) trial: TrialId,
    #[serde(default)]
    pub(super) worker: Option<WorkerId>,
    pub(super) epoch: u64,
}

impl From<OutboxKey> for OutboxKeyRepr {
    fn from(key: OutboxKey) -> Self {
        Self {
            trial: key.trial_id(),
            worker: Some(key.worker()),
            epoch: key.epoch(),
        }
    }
}

/// The journal representation of an outbox effect key.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) struct OutboxEffectKeyRepr {
    pub(super) outbox: OutboxKeyRepr,
    pub(super) effect: u32,
}

impl From<OutboxEffectKey> for OutboxEffectKeyRepr {
    fn from(key: OutboxEffectKey) -> Self {
        Self {
            outbox: key.outbox().into(),
            effect: key.effect_id(),
        }
    }
}

/// One mutation.
///
/// There is one variant per mutating [`Storage`](crate::storage::Storage)
/// method, and the kebab-case tag is the method's name, plus [`Op::Base`],
/// which only compaction writes. A state-machine audit must follow the
/// published head; raw data files can include unpublished ops.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub(super) enum Op {
    /// The whole state the compacted records built (v7).
    ///
    /// Only compaction writes it, only as record 1 of a journal whose header
    /// carries a `compaction`, and replay replaces its state with it rather
    /// than applying it as a change. Its payload is the snapshot side file's
    /// state mirror, so that mirror's serialized shape is part of the journal
    /// format.
    Base {
        /// The replayed state, as a snapshot stores it.
        state: Box<StateRepr>,
    },
    /// A study was created.
    CreateStudy {
        /// The identity assigned by the writer (derived from replay position).
        study: StudyId,
        /// The stored configuration.
        config: StudyConfig,
    },
    /// A trial was created.
    CreateTrial {
        /// The owning study.
        study: StudyId,
        /// The identity assigned by the writer.
        trial: TrialId,
        /// The per-study ordinal assigned by the writer.
        number: TrialNumber,
        /// The template it was created from, if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        template: Option<TrialTemplateRepr>,
    },
    /// A trial changed state. Only ever written by the caller that *won* the
    /// transition; replay still refuses one whose `from` is not the trial's
    /// current state, whose move the state machine forbids, or that names a
    /// lifecycle-managed trial.
    Transition {
        /// The trial.
        trial: TrialId,
        /// The state it was in.
        from: TrialState,
        /// The state it is in now.
        to: TrialState,
    },
    /// Sampled parameters were recorded, all-or-nothing.
    ParamsBatch {
        /// The trial.
        trial: TrialId,
        /// The whole batch, in the order it was written.
        params: Vec<ParamEntry>,
    },
    /// An intermediate value was reported.
    Report {
        /// The trial.
        trial: TrialId,
        /// The step, in the study's resource unit.
        step: u64,
        /// The reported values.
        values: Vec<JsonF64>,
    },
    /// Final objective values were recorded.
    SetValues {
        /// The trial.
        trial: TrialId,
        /// The values, one per direction.
        values: Vec<JsonF64>,
    },
    /// A failure message was recorded.
    SetError {
        /// The trial.
        trial: TrialId,
        /// The message, verbatim.
        message: String,
    },
    /// A heartbeat was recorded.
    Heartbeat {
        /// The trial.
        trial: TrialId,
        /// The **caller's** timestamp, never the writer's clock.
        at_millis: u64,
    },
    /// A study user attribute was inserted or replaced.
    SetStudyUserAttr {
        /// The owning study.
        study: StudyId,
        /// The user key; the `atune:` namespace is reserved.
        key: String,
        /// The portable JSON value.
        value: serde_json::Value,
    },
    /// A raw trial user attribute was inserted or replaced.
    SetTrialUserAttr {
        /// The owning trial.
        trial: TrialId,
        /// The user key; the `atune:` namespace is reserved.
        key: String,
        /// The portable JSON value.
        value: serde_json::Value,
    },
    /// A state blob was written.
    PutState {
        /// What it belongs to.
        scope: Scope,
        /// The blob.
        blob: StateBlob,
    },
    /// A lifecycle-managed trial was reserved and created under the budget.
    LifecycleReserve {
        /// The owning study.
        study: StudyId,
        /// The identity assigned by the writer.
        trial: TrialId,
        /// The per-study ordinal assigned by the writer.
        number: TrialNumber,
        /// The template it was created from, if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        template: Option<TrialTemplateRepr>,
        /// Explicit schema marker distinguishing lifecycle records from raw
        /// `create-trial` records.
        managed: bool,
    },
    /// A reserved lifecycle trial was conditionally abandoned.
    LifecycleAbandon {
        /// The reserved trial.
        trial: TrialId,
        /// The durable failure reason.
        reason: String,
    },
    /// A reservation or paused trial was claimed and started at a new epoch.
    LifecycleClaim {
        /// The trial being claimed.
        trial: TrialId,
        /// The state required by the claim target.
        from: TrialState,
        /// The new owner.
        worker: WorkerId,
        /// The first heartbeat supplied by the owner.
        heartbeat_millis: u64,
        /// The new ownership epoch.
        epoch: u64,
        /// The first heartbeat sequence in the new epoch.
        heartbeat_seq: u64,
        /// Parameters written atomically with the claim.
        params: Vec<ParamEntry>,
        /// Optional trial-owned state written atomically with the claim.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        state: Option<LifecycleStateWrite>,
    },
    /// A lifecycle owner renewed its heartbeat.
    LifecycleRenew {
        /// The owned trial.
        trial: TrialId,
        /// The owner fence.
        worker: WorkerId,
        /// The ownership epoch.
        epoch: u64,
        /// The caller's new heartbeat timestamp.
        heartbeat_millis: u64,
        /// The resulting heartbeat sequence.
        heartbeat_seq: u64,
    },
    /// A stale trial was conditionally failed from a complete observation.
    LifecycleFailStale {
        /// The observed trial.
        trial: TrialId,
        /// The complete observed state.
        observed_state: TrialState,
        /// The complete observed owner marker.
        owner: Option<WorkerId>,
        /// The complete observed epoch.
        epoch: u64,
        /// The complete observed heartbeat timestamp.
        heartbeat_millis: Option<u64>,
        /// The complete observed heartbeat sequence.
        heartbeat_seq: u64,
        /// The timestamp used for the stale comparison.
        now_millis: u64,
        /// The stale grace threshold.
        grace_millis: u64,
        /// The durable failure reason.
        reason: String,
        /// The initial outbox intent, absent on pre-v4 records.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        intent: Option<FinalizationIntent>,
    },
    /// One ownership-fenced lifecycle mutation.
    LifecycleFenced {
        /// The owned trial.
        trial: TrialId,
        /// The owner fence.
        worker: WorkerId,
        /// The ownership epoch.
        epoch: u64,
        /// The mutation payload.
        mutation: FencedMutationOp,
    },
    /// One ownership-fenced terminal transition.
    LifecycleTerminal {
        /// The owned trial.
        trial: TrialId,
        /// The owner fence.
        worker: WorkerId,
        /// The ownership epoch.
        epoch: u64,
        /// The terminal payload, including values/error and state.
        outcome: TerminalOutcomeOp,
        /// The initial outbox intent, absent on pre-v4 records.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        intent: Option<FinalizationIntent>,
    },
    /// Atomically persists callback state/effects and advances one outbox.
    OutboxAdvance {
        /// The durable terminal-finalization key.
        key: OutboxKeyRepr,
        /// The phase being committed.
        phase: OutboxPhase,
        /// Replacement sampler seam state, if supplied.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sampler_state: Option<StateBlob>,
        /// Replacement scheduler seam state, if supplied.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scheduler_state: Option<StateBlob>,
        /// Effects discovered at this callback boundary.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        effects: Vec<OutboxEffectIntent>,
    },
    /// Durably acknowledges one externally executed outbox effect.
    OutboxEffectComplete {
        /// The effect being acknowledged.
        key: OutboxEffectKeyRepr,
    },
    /// Atomically creates a replacement and marks its effect complete.
    OutboxReplacement {
        /// The idempotency key of the replacement effect.
        effect: OutboxEffectKeyRepr,
        /// The study receiving the replacement.
        study: StudyId,
        /// The identity assigned by the writer.
        trial: TrialId,
        /// The per-study ordinal assigned by the writer.
        number: TrialNumber,
        /// The replacement's fixed template, if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        template: Option<TrialTemplateRepr>,
        /// The retry attempt metadata.
        attempt: u32,
        /// The failed source trial when this is a retry.
        retry_of: Option<TrialId>,
    },
    /// Replaces a state blob on a terminal lifecycle trial.
    LifecycleFinalizedState {
        /// The terminal trial receiving the state.
        trial: TrialId,
        /// The exact trial-owned scope.
        scope: Scope,
        /// The replacement blob.
        blob: StateBlob,
    },
}

/// Serializes one line after admitting its encoded size, including the JSONL
/// newline. The byte-counting pass bounds the encoded allocation; collection
/// admission then checks those bytes before the caller can publish the line.
pub(super) fn encode_limited(line: &Line, limits: JournalLimits) -> Result<Vec<u8>> {
    limits.validate()?;
    let body_limit = limits
        .record_bytes
        .checked_sub(1)
        .ok_or_else(|| admission::limit_error(admission::RECORD_BYTES_RESOURCE, 0))?;
    let body_len = admission::encoded_json_len(line, body_limit, admission::RECORD_BYTES_RESOURCE)?;
    let encoded_len = body_len.checked_add(1).ok_or_else(|| {
        admission::limit_error(admission::RECORD_BYTES_RESOURCE, limits.record_bytes)
    })?;
    limits.check_record_bytes(encoded_len)?;
    let mut bytes =
        admission::encode_json(line, body_len, admission::RECORD_BYTES_RESOURCE, body_limit)?;
    bytes.push(b'\n');
    limits.check_record_entries(&bytes)?;
    Ok(bytes)
}

/// Parses one line.
///
/// # Errors
///
/// [`Error::Incompatible`] if the record contains a newer categorical schema;
/// [`Error::Storage`], naming the byte offset, if the line is not valid UTF-8
/// or is otherwise not a journal record.
pub(super) fn decode(bytes: &[u8], at_byte: u64) -> Result<Line> {
    let text = core::str::from_utf8(bytes)
        .map_err(|err| Error::Storage(format!("journal: byte {at_byte} is not UTF-8: {err}")))?;
    serde_json::from_str(text).map_err(|err| {
        let detail = err.to_string();
        if detail.contains(CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER) {
            Error::Incompatible {
                param: "<categorical>".to_owned(),
                reason: format!("journal record at byte {at_byte}: {detail}"),
            }
        } else {
            Error::Storage(format!("journal: bad record at byte {at_byte}: {detail}"))
        }
    })
}

/// Decodes one already-framed line after checking its byte and entry limits.
pub(super) fn decode_limited(bytes: &[u8], at_byte: u64, limits: JournalLimits) -> Result<Line> {
    limits.check_record_bytes(bytes.len())?;
    match limits.check_record_entries(bytes) {
        Ok(()) => {}
        Err(error @ Error::ResourceLimit { .. }) => return Err(error),
        Err(_) => return decode(bytes, at_byte),
    }
    decode(bytes, at_byte)
}

#[cfg(test)]
mod tests {
    use super::{
        CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER, Distribution, Line, Op, OpRecord, StudyConfig,
        StudyId, WorkerId,
    };
    use crate::error::Error;
    use crate::space::{CatChoices, ParamSpec, SpaceSchema};

    fn categorical_line() -> Line {
        let choices = CatChoices::try_new(["a"]).unwrap();
        let space = SpaceSchema::try_new([ParamSpec::try_new(
            "choice",
            Distribution::new_with_categorical_choices(choices),
        )
        .unwrap()])
        .unwrap();
        Line::Op(OpRecord {
            seq: 1,
            worker: WorkerId::new(0),
            at_millis: 0,
            op: Op::CreateStudy {
                study: StudyId::new(0),
                config: StudyConfig::new("categorical").with_space(space),
            },
        })
    }

    #[test]
    fn newer_categorical_schema_is_incompatible_at_journal_decode() {
        let cases = [
            (r#""version":1"#, r#""version":99"#),
            (r#""type":"string""#, r#""type":"future_scalar""#),
        ];
        for (old, newer) in cases {
            let json = serde_json::to_string(&categorical_line())
                .unwrap()
                .replace(old, newer);
            let error = super::decode(json.as_bytes(), 17).unwrap_err();
            assert!(
                matches!(
                    &error,
                    Error::Incompatible { param, reason }
                        if param == "<categorical>"
                            && reason.contains(CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER)
                ),
                "newer categorical schema must be typed: {error:?}"
            );
        }
    }
}
