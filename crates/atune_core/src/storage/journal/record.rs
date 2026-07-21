//! The on-disk record format: one JSON object per line.
//!
//! A journal is JSON Lines. The **first** line is a [`Header`]; every line
//! after it is an [`OpRecord`] describing exactly one mutation. Both are
//! internally tagged with `"record"`, so `head -1` tells you which format you
//! are looking at and `grep '"kind":"report"'` finds every intermediate value
//! in a study without a parser.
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
use crate::space::{Assignment, Distribution, ParamValue};
use crate::storage::{Scope, StateBlob};
use crate::study::StudyConfig;
use crate::trial::{TrialState, TrialTemplate};
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;

/// The journal format version this build writes.
///
/// Bumping it is a breaking change to the on-disk format; a journal whose
/// entry; a journal whose header carries a *higher*
/// version is refused rather than guessed at.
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
pub(super) const FORMAT_VERSION: u32 = 2;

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

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str(r#"a number, or "NaN", "Infinity" or "-Infinity""#)
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> core::result::Result<JsonF64, E> {
                Ok(JsonF64(value))
            }

            #[allow(
                clippy::cast_precision_loss,
                reason = "a JSON integer that large is already beyond f64's exact range; the \
                          alternative is refusing to read it at all"
            )]
            fn visit_i64<E: de::Error>(self, value: i64) -> core::result::Result<JsonF64, E> {
                Ok(JsonF64(value as f64))
            }

            #[allow(
                clippy::cast_precision_loss,
                reason = "see visit_i64: the value is read as closely as f64 allows"
            )]
            fn visit_u64<E: de::Error>(self, value: u64) -> core::result::Result<JsonF64, E> {
                Ok(JsonF64(value as f64))
            }

            fn visit_str<E: de::Error>(self, value: &str) -> core::result::Result<JsonF64, E> {
                match value {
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

// =========================================================================
// lines
// =========================================================================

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
    /// The on-disk format version — [`FORMAT_VERSION`] when this build wrote it.
    pub format: u32,
    /// The `atune_core` version that created the journal, for forensics.
    pub atune: String,
    /// When the journal was created, from the creator's [`Clock`](crate::clock::Clock).
    pub created_at_millis: u64,
    /// Which worker created it.
    pub created_by: WorkerId,
}

impl Header {
    /// The header this build writes.
    pub(super) fn current(created_at_millis: u64, created_by: WorkerId) -> Self {
        Self {
            format: FORMAT_VERSION,
            atune: env!("CARGO_PKG_VERSION").to_owned(),
            created_at_millis,
            created_by,
        }
    }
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

/// One mutation.
///
/// There is exactly one variant per mutating [`Storage`](crate::storage::Storage)
/// method, and the kebab-case tag is the method's name: `grep '"kind":"transition"'`
/// is a complete audit of a study's state machine.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub(super) enum Op {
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
    /// transition, so replay applies it unconditionally.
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
    /// A state blob was written.
    PutState {
        /// What it belongs to.
        scope: Scope,
        /// The blob.
        blob: StateBlob,
    },
}

/// Serializes one line, newline included.
///
/// # Errors
///
/// [`Error::Storage`] if the record cannot be serialized, which for the types
/// above means a `StudyConfig` or `StateBlob` that serde rejects.
pub(super) fn encode(line: &Line) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(line)
        .map_err(|err| Error::Storage(format!("journal: cannot serialize a record: {err}")))?;
    bytes.push(b'\n');
    Ok(bytes)
}

/// Parses one line.
///
/// # Errors
///
/// [`Error::Storage`], naming the byte offset, if the line is not valid UTF-8
/// or not a journal record.
pub(super) fn decode(bytes: &[u8], at_byte: u64) -> Result<Line> {
    let text = core::str::from_utf8(bytes)
        .map_err(|err| Error::Storage(format!("journal: byte {at_byte} is not UTF-8: {err}")))?;
    serde_json::from_str(text)
        .map_err(|err| Error::Storage(format!("journal: bad record at byte {at_byte}: {err}")))
}
