//! The optional atomic-import capability's opaque session token and its
//! versioned request and response envelopes. V1 is byte-stable; V2 adds
//! `pruned_values` to each staged trial, retaining the legacy outcome tag and
//! using `WireF64` for every objective. Both operate inside transport v5.

use super::WireF64;
use atune_core::storage::{ImportBatchResult, ImportOutcome, ImportStudy, ImportTrial};
use serde::{Deserialize, Serialize};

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
}

/// One versioned request in the optional atomic-import capability.
///
/// Begin and chunk only touch bounded server staging. Commit is the sole arm
/// that invokes the backend capability, and it consumes the session before
/// doing so so a lost response cannot be retried as a second publication.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum AtomicImportRequest<T> {
    /// Start one empty staged batch with source-order cardinalities.
    Begin { studies: u64, trials: u64 },
    /// Append source-order studies and/or trials to a staged batch.
    Chunk {
        session: AtomicImportToken,
        studies: Vec<ImportStudy>,
        trials: Vec<T>,
    },
    /// Publish the complete staged batch exactly once.
    Commit { session: AtomicImportToken },
    /// Abandon a staged batch without touching the backend.
    Abort { session: AtomicImportToken },
}

impl<T> AtomicImportRequest<T> {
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

/// V1 retains the original core import serialization byte for byte.
pub(crate) type AtomicImportV1Request = AtomicImportRequest<ImportTrial>;
/// V2 carries an explicit optional objective vector beside a legacy trial.
pub(crate) type AtomicImportV2Request = AtomicImportRequest<ImportTrialV2>;

/// V2 trial DTO. The base uses V1's value-less prune tag; the separate field
/// preserves its objective vector with the wire's non-finite-safe floats.
/// Owned requests take the vector from the base; sizing borrows the trial.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ImportTrialV2<T = ImportTrial> {
    #[serde(flatten)]
    trial: T,
    pruned_values: Option<Vec<WireF64>>,
}

impl From<ImportTrial> for ImportTrialV2 {
    fn from(mut trial: ImportTrial) -> Self {
        let pruned_values = match &mut trial.outcome {
            ImportOutcome::Pruned(values) => values.take().map(|v| WireF64::wrap_all(&v)),
            _ => None,
        };
        Self {
            trial,
            pruned_values,
        }
    }
}

impl<'a> From<&'a ImportTrial> for ImportTrialV2<&'a ImportTrial> {
    fn from(trial: &'a ImportTrial) -> Self {
        let pruned_values = match &trial.outcome {
            ImportOutcome::Pruned(values) => values.as_ref().map(|v| WireF64::wrap_all(v)),
            _ => None,
        };
        Self {
            trial,
            pruned_values,
        }
    }
}

impl TryFrom<ImportTrialV2> for ImportTrial {
    type Error = atune_core::error::Error;

    fn try_from(mut value: ImportTrialV2) -> Result<Self, Self::Error> {
        if let Some(values) = value.pruned_values {
            let ImportOutcome::Pruned(pruned) = &mut value.trial.outcome else {
                return Err(Self::Error::Incompatible {
                    param: "remote.atomic_import.pruned_values".to_owned(),
                    reason: "objective vector requires a pruned outcome".to_owned(),
                });
            };
            *pruned = Some(WireF64::unwrap_all(&values));
        }
        Ok(value.trial)
    }
}

impl AtomicImportV1Request {
    pub(crate) fn into_v2(self) -> AtomicImportV2Request {
        match self {
            Self::Begin { studies, trials } => AtomicImportRequest::Begin { studies, trials },
            Self::Chunk {
                session,
                studies,
                trials,
            } => AtomicImportRequest::Chunk {
                session,
                studies,
                trials: trials.into_iter().map(Into::into).collect(),
            },
            Self::Commit { session } => AtomicImportRequest::Commit { session },
            Self::Abort { session } => AtomicImportRequest::Abort { session },
        }
    }
}

impl AtomicImportV2Request {
    pub(crate) fn into_v1(self) -> atune_core::error::Result<AtomicImportV1Request> {
        Ok(match self {
            Self::Begin { studies, trials } => AtomicImportRequest::Begin { studies, trials },
            Self::Chunk {
                session,
                studies,
                trials,
            } => AtomicImportRequest::Chunk {
                session,
                studies,
                trials: trials
                    .into_iter()
                    .map(TryInto::try_into)
                    .collect::<Result<_, _>>()?,
            },
            Self::Commit { session } => AtomicImportRequest::Commit { session },
            Self::Abort { session } => AtomicImportRequest::Abort { session },
        })
    }
}

/// The versioned optional atomic-import request envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum AtomicImportRequestEnvelope {
    /// Version one of the staged import grammar.
    #[serde(rename = "AtomicImportV1")]
    AtomicImportV1(AtomicImportV1Request),
    /// V2 preserves pruned values; sent only after selecting capability V2.
    AtomicImportV2(AtomicImportV2Request),
}

impl AtomicImportRequestEnvelope {
    pub(crate) fn new(request: AtomicImportV1Request, version: u32) -> Self {
        if version == 2 {
            Self::AtomicImportV2(request.into_v2())
        } else {
            Self::AtomicImportV1(request)
        }
    }

    pub(crate) fn version(&self) -> u32 {
        match self {
            Self::AtomicImportV1(_) => 1,
            Self::AtomicImportV2(_) => 2,
        }
    }

    pub(crate) fn into_request(self) -> atune_core::error::Result<AtomicImportV1Request> {
        match self {
            Self::AtomicImportV1(r) => Ok(r),
            Self::AtomicImportV2(r) => r.into_v1(),
        }
    }

    /// Commit response loss has publication ambiguity in both grammars.
    pub(crate) const fn is_commit(&self) -> bool {
        matches!(
            self,
            Self::AtomicImportV1(AtomicImportRequest::Commit { .. })
                | Self::AtomicImportV2(AtomicImportRequest::Commit { .. })
        )
    }

    pub(crate) const fn method(&self) -> &'static str {
        match self {
            Self::AtomicImportV1(r) => r.method(),
            Self::AtomicImportV2(r) => r.method(),
        }
    }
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
    /// V2 acknowledgement; publication result and token shapes are unchanged.
    AtomicImportV2(AtomicImportV1Response),
}

impl AtomicImportResponseEnvelope {
    pub(crate) fn new(response: AtomicImportV1Response, version: u32) -> Self {
        if version == 2 {
            Self::AtomicImportV2(response)
        } else {
            Self::AtomicImportV1(response)
        }
    }

    pub(crate) fn into_response(self, version: u32) -> Option<AtomicImportV1Response> {
        match (self, version) {
            (Self::AtomicImportV1(r), 1) | (Self::AtomicImportV2(r), 2) => Some(r),
            _ => None,
        }
    }
}
