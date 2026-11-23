//! The storage seam: the only thing workers coordinate through.
//!
//! There is no coordinator process in `atune`. Every worker — a thread, a
//! process running `atune run`, a SLURM array task — talks to one
//! [`Storage`] and to nothing else. Everything that makes that safe is a
//! property of this trait — the guide's [Storage](https://andrejorsula.github.io/atune/latest/concepts/storage/)
//! is the prose version:
//!
//! - trial **numbers are contiguous and race-safe**, so seeds derived from
//!   them are too;
//! - state changes go through [`Storage::try_transition`], which reports a
//!   lost race as `Ok(false)` rather than an error;
//! - **finished trials are immutable** — which is why a failing worker records
//!   its error text with [`Storage::set_error`] *before* it transitions the
//!   trial to [`crate::trial::TrialState::Failed`], and why that text then survives;
//! - reads are **incremental**: [`Storage::sync`] returns only what happened
//!   after a [`Cursor`], which is what keeps the study loop from re-reading
//!   the whole study on every decision;
//! - side-channel state is **typed and versioned** ([`StateBlob`]), not a
//!   pickled-object junk drawer.
//!
//! Every backend passes one shared conformance suite: the `conformance`
//! module, exported by the crate feature of the same name, generates one test
//! per invariant for any backend that hands it a factory. [`MemStorage`] is
//! the reference implementation and the oracle the suite is calibrated
//! against.

#[cfg(any(feature = "conformance", test))]
pub mod conformance;
pub mod failover;
pub mod finalization;
mod finite;
mod history;
mod import_batch;
#[cfg(feature = "system")]
mod journal;
pub(crate) mod json_float;
pub mod lifecycle;
#[cfg(any(feature = "conformance", test))]
pub mod lifecycle_conformance;
mod mem;
pub mod outbox;
pub mod outbox_page;
pub(crate) mod trial_state;

pub use failover::{FailedOver, FailoverPolicy, fail_over_stale};
pub use finalization::{
    FinalizationAcquireRequest, FinalizationHold, FinalizationObservation, FinalizationToken,
};
pub use history::append_terminal_trial;
pub use import_batch::{
    AtomicImportStorage, ImportBatch, ImportBatchResult, ImportOutcome, ImportStudy, ImportTrial,
    ImportTrialOutcome, apply_import_batch,
};
#[cfg(feature = "system")]
pub use journal::{Durability, JournalOptions, JournalStorage};
#[doc(hidden)]
pub use json_float::SafeF64;
pub use lifecycle::{
    AbandonRequest, ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizedStateRequest, LeaseObservation, ParamWrite, RenewRequest,
    ReservationOutcome, ReserveAndCreateRequest, ReserveOutcome, TerminalOutcome, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
};
pub use mem::MemStorage;
pub use outbox::{
    EffectIntent, FinalizationAdvanceRequest, FinalizationIntent, FinalizationPhase,
    OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion, OutboxEffectIntent,
    OutboxEffectKey, OutboxKey, OutboxPhase, OutboxRecord, REPLACEMENT_BLOB_KIND,
    REPLACEMENT_BLOB_VERSION, ReplacementOutcome, ReplacementRestart, ReplacementSpec,
    replacement_scope,
};
pub use outbox_page::{
    DEFAULT_OUTBOX_PAGE_MAX_BYTES, DEFAULT_OUTBOX_PAGE_MAX_RECORDS, OutboxCursor, OutboxPage,
    OutboxPageItem, OutboxPageRequest,
};

mod api;
mod snapshot;

pub use api::{
    Cursor, Scope, StateBlob, Storage, StudyCatalog, StudyCreateOutcome, StudyLoadOutcome,
    StudySummary, SyncPage,
};
pub use snapshot::{SnapshotConsistency, SnapshotRequest, StorageSnapshot};
