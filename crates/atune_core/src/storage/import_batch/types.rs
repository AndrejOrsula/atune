use crate::attrs::UserAttrs;
use crate::error::Result;
use crate::id::StudyId;
use crate::storage::ParamWrite;
use crate::study_data::StudyConfig;
use crate::trial::Intermediate;
use core::result;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// One serializable, fully staged import.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportBatch {
    /// Studies in source order.
    pub studies: Vec<ImportStudy>,
    /// Trials in source order. Each trial's [`ImportTrial::study`] indexes
    /// [`studies`](Self::studies).
    pub trials: Vec<ImportTrial>,
}

/// One study staged for import.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportStudy {
    /// The complete study configuration.
    pub config: StudyConfig,
    /// Portable user-owned study attributes.
    pub user_attrs: UserAttrs,
}

/// One trial staged for import.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportTrial {
    /// Source-study index into [`ImportBatch::studies`].
    pub study: usize,
    /// Parameters and their source distributions, in source order.
    pub params: Vec<ParamWrite>,
    /// Accepted intermediate reports, in source order.
    #[serde(with = "crate::storage::json_float::steps")]
    pub intermediates: Vec<Intermediate>,
    /// Portable user-owned trial attributes.
    pub user_attrs: UserAttrs,
    /// Optional typed constraint vector.
    #[serde(with = "crate::storage::json_float::optional_f64_vec")]
    pub constraints: Option<Vec<f64>>,
    /// The source trial's terminal or unfinished state.
    pub outcome: ImportOutcome,
}

/// Terminal state represented by a staged import trial.
///
/// Serialization retains the legacy V1 import grammar, which has no pruned
/// objective vector. Remote atomic-import V2 uses a separate value-bearing DTO;
/// V1-only peers refuse such batches before sending any request.
#[derive(Debug, Clone, PartialEq)]
pub enum ImportOutcome {
    /// Record final objective values and complete the trial.
    Complete(Vec<f64>),
    /// Preserve accepted intermediates and optional final objective values.
    /// Supplied values must match the study's objective arity.
    Pruned(Option<Vec<f64>>),
    /// Record the failure reason and leave a failed terminal trial.
    Failed(String),
    /// Preserve the trial as paused, without terminal objective values.
    Unfinished,
}

impl Serialize for ImportOutcome {
    fn serialize<S: Serializer>(&self, serializer: S) -> result::Result<S::Ok, S::Error> {
        // Keep the original V1 bytes. Value-bearing remote imports use the
        // negotiated V2 DTO instead of this legacy outcome encoding.
        #[derive(Serialize)]
        #[serde(rename = "ImportOutcome")]
        enum Legacy<'values> {
            Complete(#[serde(with = "crate::storage::json_float::f64_vec")] &'values [f64]),
            Pruned,
            Failed(&'values str),
            Unfinished,
        }
        match self {
            Self::Complete(values) => Legacy::Complete(values),
            Self::Pruned(_) => Legacy::Pruned,
            Self::Failed(reason) => Legacy::Failed(reason),
            Self::Unfinished => Legacy::Unfinished,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ImportOutcome {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "ImportOutcome")]
        enum Legacy {
            Complete(#[serde(with = "crate::storage::json_float::f64_vec")] Vec<f64>),
            Pruned,
            Failed(String),
            Unfinished,
        }
        Ok(match Legacy::deserialize(deserializer)? {
            Legacy::Complete(values) => Self::Complete(values),
            Legacy::Pruned => Self::Pruned(None),
            Legacy::Failed(reason) => Self::Failed(reason),
            Legacy::Unfinished => Self::Unfinished,
        })
    }
}

/// Outcome for one staged trial in an [`ImportBatchResult`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImportTrialOutcome {
    /// The trial was committed in the destination.
    Committed,
    /// The trial was safely abandoned as an incompatible source record.
    Incompatible {
        /// The parameter or metadata that could not be represented.
        param: String,
        /// The backend's explanation of the incompatibility.
        reason: String,
    },
}

/// Result of one atomic import publication.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportBatchResult {
    /// Destination study ids, in the same order as [`ImportBatch::studies`].
    pub study_ids: Vec<StudyId>,
    /// Per-trial outcomes, in the same order as [`ImportBatch::trials`].
    pub outcomes: Vec<ImportTrialOutcome>,
}

/// Optional storage capability for all-or-none import publication.
pub trait AtomicImportStorage: Send + Sync {
    /// Publishes one completely staged batch at one backend commit point.
    ///
    /// `Incompatible` is a successful, explicit skip. Any other error aborts
    /// the complete batch. A lost response after a backend commit is
    /// ambiguous; implementations must not silently retry the submission.
    ///
    /// # Errors
    ///
    /// Returns a backend error when publication fails. An incompatible trial
    /// is reported in the successful result as an explicit skip.
    /// [`crate::error::Error::OutcomeUncertain`] means the backend cannot tell whether its
    /// commit point was reached (`SQLite` reports it for a failed `COMMIT`):
    /// the batch may have been published, so read the destination before
    /// submitting it again.
    fn import_batch(&self, batch: &ImportBatch) -> Result<ImportBatchResult>;
}
