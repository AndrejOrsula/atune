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
//! A handle keeps its view and advances it through a [`Cursor`]. `Study::view`
//! calls storage sync once from that cursor and folds in the returned deltas.
//! `ask` has this sync on its fresh-trial path; stop, budget, resume, and
//! replacement paths can return before it. The decision points are `ask` and
//! each terminal `tell`.
//!
//! Other reads ride beside the sync, each only when its feature is in use: a
//! full snapshot per `ask` when the study has a target, each newly reporting
//! trial's `atune.lineage` record, once, under a fidelity budget, and constraint
//! state for newly synced completed and pruned trials when the sampler reads
//! constraints. Resumes, replacements and forks also read the trial records and
//! checkpoints they start from.

pub(crate) mod finalization;
pub(crate) mod runtime;
pub(crate) mod space_policy;

mod estimate;
mod handle;
mod ledger;
mod lineage;
mod locator;
mod observer;
mod reader;
#[cfg(feature = "system")]
mod renewer;
mod snapshot;
mod stop;
mod view;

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
pub use view::{IncumbentPoint, StudyView};

// The identity data types live beside the storage capability, but are
// re-exported here because adapters meet them through `StudyLocator`.
pub use crate::storage::{StudyCatalog, StudyCreateOutcome, StudyLoadOutcome, StudySummary};

// Re-exported for convenience: a cursor is a storage concept, but almost every
// caller meets it through a `StudyView`.
pub use crate::storage::Cursor;

mod budget;
mod config;
mod direction;

#[cfg(test)]
#[path = "configuration_tests.rs"]
mod configuration;

pub use budget::{Budget, ResourceUnit};
pub use config::StudyConfig;
pub use direction::Direction;
