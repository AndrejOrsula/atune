//! The replayed in-memory model: what a journal *means*.
//!
//! Replaying a journal produces exactly the shape
//! [`MemStorage`](crate::storage::MemStorage) keeps — the same study entries,
//! the same trial snapshots, the same per-study sequence numbers — because the
//! two backends have to be indistinguishable through the
//! [`Storage`](crate::storage::Storage) trait
//! (they share one conformance suite, and that suite is the spec).
//!
//! Every write therefore happens in two halves:
//!
//! 1. **plan** ([`JournalState::plan_create_trial`] and friends) — validate the
//!    call against the current state and, if it is legal, return the [`Op`]
//!    that expresses it. Planning mutates nothing, so a rejected call leaves
//!    both the state *and* the file exactly as they were.
//! 2. **apply** ([`JournalState::apply`]) — fold an op into the state. This is
//!    the only mutation path, and it is the same code on the write path and on
//!    the replay path, which is what makes "resume by replay" mean the same
//!    thing as "the state the writer had".
//!
//! Identities (`StudyId`, `TrialId`, `TrialNumber`) and per-study sequence
//! numbers are **derived from the log position**, not from a counter that
//! lives only in the writer: the *n*-th `create-trial` op in a journal always
//! yields the same trial. The writer records the identity it derived anyway,
//! and replay checks it — a mismatch means the file was edited or interleaved
//! by something that was not holding the lock, and is reported rather than
//! papered over.
// Design provenance:
// the trial lifecycle and fail-over — `docs/concepts/study-and-trial.md`.

use super::record::{
    FencedMutationOp, JsonF64, LifecycleStateWrite, Op, OutboxEffectKeyRepr, OutboxKeyRepr,
    ParamEntry, ParamValueRepr, TerminalOutcomeOp, TrialTemplateRepr,
};
use crate::attrs::UserAttrs;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::space::{Distribution, ParamValue};
use crate::storage::finalization::{
    FinalizationAcquireRequest, FinalizationObservation, FinalizationToken, FinalizationWriteKind,
};
use crate::storage::lifecycle::{
    AbandonRequest, ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation,
    FencedMutationRequest, LeaseObservation, LifecycleEffectTarget, LifecycleFacts, LifecyclePlan,
    LifecycleRequest, LifecycleTrialFacts, ParamWrite, RenewRequest, ReservationOutcome,
    TerminalOutcome, TerminalRequest, TrialOwnerToken, TrialReservation,
};
use crate::storage::outbox_page::BorrowedOutboxRecord;
use crate::storage::{
    Cursor, FinalizationIntent, OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion,
    OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPageRequest, OutboxPhase, OutboxRecord,
    ReplacementOutcome, Scope, SnapshotConsistency, SnapshotRequest, StateBlob, StorageSnapshot,
    StudyCreateOutcome, StudyLoadOutcome, StudySummary, SyncPage,
};
use crate::study_data::StudyConfig;
use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Unbounded};

mod apply;
mod lifecycle_ops;
mod outbox_repr;
mod planning;
mod snapshot_repr;
mod state_model;
mod validation;

pub(super) use snapshot_repr::StateRepr;
pub(super) use state_model::JournalState;
use state_model::{LifecycleEntry, StudyEntry, TrialEntry};
#[cfg(test)]
use std::cell::Cell;
use validation::{
    apply_param_entries, canonical_state_scope, corrupt, finalization_blob,
    mutation_replaces_canonical_state, no_study, no_trial, outbox_write_kind, overflow,
    unsupported, validate_finalization_access, validate_replayed_transition,
    validate_replayed_values, validate_state_owner,
};

#[cfg(test)]
std::thread_local! { static SYNC_VISITS: Cell<usize> = const { Cell::new(0) }; }

#[cfg(test)]
pub(super) fn take_sync_visits() -> usize {
    SYNC_VISITS.replace(0)
}

#[cfg(test)]
std::thread_local! { static OUTBOX_VISITS: Cell<usize> = const { Cell::new(0) }; }

/// The outbox records this thread's page selections visited since the last
/// call.
#[cfg(test)]
pub(super) fn take_outbox_visits() -> usize {
    OUTBOX_VISITS.replace(0)
}
