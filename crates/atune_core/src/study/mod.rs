//! Configure, inspect, and run studies.
//!
//! A study combines its search space, objective directions, seed, budget, and
//! evaluated trials. This module exposes its configuration and snapshots, as
//! well as the handle that drives it:
//!
//! - [`StudyConfig`] and [`Budget`] configure a study. Samplers and schedulers
//!   read its raw [`StudyView`]; observers can read a hydrated
//!   [`StudySnapshot`].
//! - [`Study`] binds storage, sampler, scheduler, and clock. Its `ask`/`tell`
//!   methods drive trials, and [`optimize`](Study::optimize) runs the loop.
//!
//! # One sync per decision point
//!
//! Before sampling a fresh trial, `ask` syncs once from this handle's cursor.
//! Stop, deadline, queued work, or an exhausted trial budget can return before
//! that sync. Terminal finalization refreshes the view when callbacks run. Each
//! handle keeps its own view, while concurrent workers coordinate through
//! shared storage.
//!
pub(crate) mod finalization;
pub(crate) mod runtime;
pub(crate) mod space_policy;

mod estimate;
mod handle;
#[cfg(feature = "system")]
mod lease_renewals;
mod ledger;
mod lineage;
mod locator;
mod observer;
mod reader;
#[cfg(feature = "system")]
mod renewer;
mod snapshot;
mod stop;

#[cfg(test)]
mod loop_tests;

pub use estimate::{
    ESTIMATE_BLOB_KIND, ESTIMATE_BLOB_VERSION, EstimateRecord, EstimateSource, Evaluation,
    TrialEstimates,
};
pub use handle::{FinalReport, ReevalEntry, RetryPolicy, RetryRecord, Study, StudyBuilder};
pub use ledger::{EvaluationStage, LedgerEntry, LedgerEvaluation, ResourceLedger};
pub use lineage::{
    ForkOrigin, LINEAGE_BLOB_KIND, LINEAGE_BLOB_VERSION, LineageEntry, RECIPE_SCHEMA,
    RECIPE_VERSION, Recipe, RecipeEvent, RecipeSegment, Restart, fork_lineage,
};
pub use locator::StudyLocator;
pub use observer::{StudyEvent, StudyObserver, TracingObserver};
pub use reader::StudyReader;
pub use snapshot::StudySnapshot;
pub use stop::StopHandle;

// The identity data types live beside the storage capability, but are
// re-exported here because adapters meet them through `StudyLocator`.
pub use crate::storage::{StudyCatalog, StudyCreateOutcome, StudyLoadOutcome, StudySummary};

// Re-exported for convenience: a cursor is a storage concept, but almost every
// caller meets it through a `StudyView`.
pub use crate::storage::Cursor;

#[cfg(test)]
#[path = "configuration_tests.rs"]
mod configuration;

// The study's data types are defined in the crate-private modules
// `crate::direction`, `crate::study_data` and `crate::view`, so the seams can
// name them without importing `study`; this module stays their public
// path.
pub use crate::direction::Direction;
pub use crate::study_data::{Budget, ResourceUnit, StudyConfig};
pub use crate::view::{IncumbentPoint, StudyView};
