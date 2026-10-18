//! The optional atomic-import capability's opaque session token and its
//! versioned request and response envelopes.

use atune_core::storage::{ImportBatchResult, ImportStudy, ImportTrial};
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
