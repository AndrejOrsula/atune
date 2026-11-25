//! Studies: configuration, budgets, the read snapshot, and the loop.
//!
//! A study is a search space, a direction (or several), a seed, a budget and
//! the trials evaluated so far. This module owns both halves:
//!
//! - the *data*: the [`StudyConfig`] a study is created from, its [`Budget`],
//!   the raw [`StudyView`] samplers and schedulers see, and the hydrated
//!   [`StudySnapshot`] observers use;
//! - the *driving*: [`Study`], the handle that binds storage, sampler,
//!   scheduler and clock together and turns them into ask/tell and
//!   [`optimize`](Study::optimize).
//!
//! # One sync per decision point
//!
//! A fresh-trial `ask` syncs once from this handle's cursor. Terminal
//! finalization refreshes the view when callbacks run. Early returns for stop,
//! deadline, queued work, or spent trial budget can skip the ask sync. Each
//! handle maintains its own view; concurrent workers coordinate through shared
//! storage.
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
