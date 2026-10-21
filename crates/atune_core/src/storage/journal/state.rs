//! The replayed in-memory model: what a journal *means*.
//!
//! Replaying a journal produces exactly the shape
//! [`MemStorage`](crate::storage::MemStorage) keeps — the same study entries,
//! the same trial snapshots, the same per-study sequence numbers — because the
//! two backends have to be indistinguishable through the [`Storage`] trait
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
    ParamEntry, ParamValueRepr, TerminalOutcomeOp, TrialTemplateRepr, assignment_from_repr,
};
use crate::attrs::{UserAttrs, validate_user_attr_key};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::space::{Distribution, ParamValue};
use crate::storage::finalization::{
    FinalizationAcquireRequest, FinalizationObservation, FinalizationToken, FinalizationWriteKind,
    finalization_scope, is_reserved_finalization_scope, plan_finalization_acquire,
    plan_finalization_release, plan_finalization_renew, read_finalization_observation,
    validate_guarded_access,
};
use crate::storage::lifecycle::{
    AbandonRequest, ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation,
    FencedMutationRequest, LeaseObservation, LifecycleEffectTarget, LifecycleFacts, LifecyclePlan,
    LifecycleRequest, LifecycleTrialFacts, RenewRequest, ReservationOutcome, TerminalOutcome,
    TerminalRequest, TrialOwnerToken, TrialReservation, named_trial_scope_id, plan_lifecycle,
    validate_outbox_terminal,
};
use crate::storage::outbox_page::BorrowedOutboxRecord;
use crate::storage::{
    Cursor, FinalizationIntent, OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion,
    OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPageRequest, OutboxPhase, OutboxRecord,
    ReplacementOutcome, Scope, SnapshotConsistency, SnapshotRequest, StateBlob, StorageSnapshot,
    StudyCreateOutcome, StudyLoadOutcome, StudySummary, SyncPage,
};
use crate::study::StudyConfig;
use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Unbounded};

mod apply;
mod lifecycle_ops;
mod planning;
mod snapshot_repr;

pub(super) use snapshot_repr::StateRepr;

/// Everything one study owns.
#[derive(Debug)]
struct StudyEntry {
    /// The stored configuration, verbatim.
    cfg: StudyConfig,
    /// User-owned JSON metadata attached to the study.
    user_attrs: UserAttrs,
    /// The next [`TrialNumber`] to hand out — contiguous, starting at 0.
    next_number: u64,
    /// The study's change-log head. Every trial mutation bumps it by one.
    seq: u64,
    /// The study's trials, in creation (= number) order.
    trials: Vec<TrialId>,
    /// Derived latest-change positions; rebuilt from trial entries on snapshot
    /// load and never serialized. The id preserves ties in older snapshots.
    updates: BTreeSet<(u64, TrialId)>,
    /// The first distribution the study ever saw for each parameter name.
    seen: BTreeMap<String, Distribution>,
    /// Exact constraint vector width, fixed by the first accepted write.
    constraint_arity: Option<u32>,
}

/// One trial plus the sequence number of its last change.
#[derive(Debug)]
struct TrialEntry {
    /// The owning study.
    study: StudyId,
    /// The study-local sequence number of this trial's last change.
    seq: u64,
    /// The snapshot itself.
    trial: FrozenTrial,
}

/// Durable ownership metadata for a lifecycle-managed trial.
#[derive(Debug, Clone, Copy)]
struct LifecycleEntry {
    /// Explicit marker separating capability-managed records from raw CRUD
    /// records. The map contains only `true` entries, but the marker is also
    /// persisted in snapshots so the schema is self-describing.
    managed: bool,
    /// The current owner, if the trial is running.
    owner: Option<WorkerId>,
    /// The monotonically increasing ownership epoch.
    epoch: u64,
    /// The monotonically increasing heartbeat sequence.
    heartbeat_seq: u64,
}

/// The whole replayed state of one journal.
#[derive(Debug, Default)]
pub(super) struct JournalState {
    /// Studies by identity.
    studies: BTreeMap<StudyId, StudyEntry>,
    /// Trials by identity.
    trials: BTreeMap<TrialId, TrialEntry>,
    /// Durable ownership metadata for lifecycle-managed trials.
    lifecycle: BTreeMap<TrialId, LifecycleEntry>,
    /// State blobs by scope.
    states: BTreeMap<Scope, StateBlob>,
    /// Durable terminal-finalization records by trial/owner epoch.
    outboxes: BTreeMap<OutboxKey, OutboxRecord>,
    /// Idempotent replacement results keyed by their effect.
    replacement_effects: BTreeMap<OutboxEffectKey, TrialReservation>,
    /// The next study identity to hand out.
    next_study: u64,
    /// The next trial identity to hand out.
    next_trial: u64,
}

#[cfg(test)]
std::thread_local! { static SYNC_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

#[cfg(test)]
pub(super) fn take_sync_visits() -> usize {
    SYNC_VISITS.replace(0)
}

fn no_study(study: StudyId) -> Error {
    Error::NotFound(format!("{study}"))
}

fn no_trial(trial: TrialId) -> Error {
    Error::NotFound(format!("{trial}"))
}

fn overflow(what: &str) -> Error {
    Error::Storage(format!("{what} counter overflowed"))
}

fn corrupt(detail: &str) -> Error {
    Error::Storage(format!("journal replay: {detail}"))
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("{what} requires the trial lifecycle capability"))
}

/// Returns the durable study-wide finalization claim, if it has been
/// activated.
fn finalization_blob(state: &JournalState, study: StudyId) -> Option<&StateBlob> {
    state.states.get(&finalization_scope(study))
}

/// Validates an optional study-wide finalization owner against the durable
/// claim in this replayed image.
fn validate_finalization_access(
    state: &JournalState,
    study: StudyId,
    owner: Option<FinalizationToken>,
    kind: FinalizationWriteKind,
) -> Result<()> {
    validate_guarded_access(finalization_blob(state, study), study, owner, kind)
}

fn canonical_state_scope(scope: &Scope) -> Option<StudyId> {
    match scope {
        Scope::Sampler(study) | Scope::Scheduler(study) => Some(*study),
        Scope::Study(_) | Scope::Trial(_) | Scope::Named(_, _) => None,
    }
}

fn mutation_replaces_canonical_state(mutation: &FencedMutation) -> bool {
    match mutation {
        FencedMutation::PutState { scope, .. } => canonical_state_scope(scope).is_some(),
        FencedMutation::PauseWithState {
            sampler_state,
            scheduler_state,
        } => sampler_state.is_some() || scheduler_state.is_some(),
        FencedMutation::WriteParams(_)
        | FencedMutation::Report { .. }
        | FencedMutation::SetUserAttr { .. }
        | FencedMutation::PutConstraints { .. }
        | FencedMutation::Pause => false,
    }
}

fn outbox_write_kind(request: &OutboxAdvanceRequest) -> FinalizationWriteKind {
    if request.sampler_state.is_some() || request.scheduler_state.is_some() {
        FinalizationWriteKind::CanonicalStateReplacement
    } else if matches!(request.phase, OutboxPhase::Initial | OutboxPhase::Sampler) {
        FinalizationWriteKind::InitialSamplerAdvance
    } else {
        // Once the initial sampler boundary has passed, effect-only outbox
        // progress is recoverable by any worker. A no-op and a later effect
        // acknowledgement must not be blocked by a finalization claim.
        FinalizationWriteKind::Other
    }
}

/// Validates a state scope while replaying a raw `put-state` record.
fn validate_state_owner(state: &JournalState, scope: &Scope) -> Result<()> {
    match scope {
        Scope::Study(study)
        | Scope::Sampler(study)
        | Scope::Scheduler(study)
        | Scope::Named(study, _) => {
            if !state.studies.contains_key(study) {
                return Err(corrupt(&format!(
                    "state scope {scope:?} references unknown study {study}"
                )));
            }
        }
        Scope::Trial(trial) => {
            if !state.trials.contains_key(trial) {
                return Err(corrupt(&format!(
                    "state scope {scope:?} references unknown trial {trial}"
                )));
            }
        }
    }
    Ok(())
}

/// Validates the semantics of an ordinary transition record during replay.
fn validate_replayed_transition(
    state: &JournalState,
    trial: TrialId,
    from: TrialState,
    to: TrialState,
) -> Result<()> {
    if state.lifecycle.contains_key(&trial) {
        return Err(corrupt(&format!(
            "ordinary transition was recorded for lifecycle-managed {trial}"
        )));
    }
    let entry = state
        .trials
        .get(&trial)
        .ok_or_else(|| corrupt(&format!("transition for unknown {trial}")))?;
    if entry.trial.state != from {
        return Err(corrupt(&format!(
            "transition for {trial} records from {from:?}, but current state is {:?}",
            entry.trial.state
        )));
    }
    if !from.can_transition_to(to) {
        return Err(corrupt(&format!(
            "transition for {trial} records illegal {from:?} -> {to:?}"
        )));
    }
    Ok(())
}

/// Validates final objective values against the owning study during replay.
fn validate_replayed_values(state: &JournalState, trial: TrialId, len: usize) -> Result<()> {
    let entry = state
        .trials
        .get(&trial)
        .ok_or_else(|| corrupt(&format!("set-values for unknown {trial}")))?;
    if entry.trial.state.is_finished() {
        return Err(corrupt(&format!(
            "set-values for {trial} follows terminal state {:?}",
            entry.trial.state
        )));
    }
    let study = state
        .studies
        .get(&entry.study)
        .ok_or_else(|| corrupt(&format!("{trial} belongs to unknown {}", entry.study)))?;
    let expected = study.cfg.directions().len();
    if len != expected {
        return Err(corrupt(&format!(
            "set-values for {trial} has {len} value(s), study declares {expected}"
        )));
    }
    Ok(())
}

fn apply_param_entries(
    trial: &mut FrozenTrial,
    seen: &mut BTreeMap<String, Distribution>,
    params: &[ParamEntry],
) {
    for entry in params {
        trial
            .params
            .insert(entry.name.clone(), ParamValue::from(entry.value));
        trial
            .distributions
            .insert(entry.name.clone(), entry.dist.clone());
        seen.entry(entry.name.clone())
            .or_insert_with(|| entry.dist.clone());
    }
}
