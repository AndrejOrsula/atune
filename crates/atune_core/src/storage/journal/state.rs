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

use super::admission::{self, JournalLimits};
use super::record::{
    AssignmentRepr, FencedMutationOp, JsonF64, LifecycleStateWrite, Op, OutboxEffectKeyRepr,
    OutboxKeyRepr, ParamEntry, ParamValueRepr, TerminalOutcomeOp, TrialTemplateRepr,
    assignment_from_repr, assignment_to_repr,
};
use crate::attrs::{UserAttrs, validate_user_attr_key};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::seed_protocol::ReplicateResult;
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
    LifecycleRequest, LifecycleTrialFacts, ParamWrite, RenewRequest, ReservationOutcome,
    TerminalOutcome, TerminalRequest, TrialOwnerToken, TrialReservation, plan_lifecycle,
};
use crate::storage::outbox_page::BorrowedOutboxRecord;
use crate::storage::{
    Cursor, FinalizationIntent, OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion,
    OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPageRequest, OutboxPhase, OutboxRecord,
    ReplacementOutcome, Scope, SnapshotConsistency, SnapshotRequest, StateBlob, StorageSnapshot,
    StudyCreateOutcome, StudyLoadOutcome, StudySummary,
};
use crate::study::StudyConfig;
use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Unbounded};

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

/// Checks that one outbox record still agrees with its terminal trial.
///
/// Outboxes are derived from terminal operations, but keeping this check at
/// the page boundary makes forged or otherwise inconsistent in-memory state
/// fail closed instead of producing a cursor that cannot be resumed.
fn validate_outbox_terminal(
    expected_key: OutboxKey,
    record: &OutboxRecord,
    state: TrialState,
) -> Result<()> {
    if record.key != expected_key {
        return Err(Error::Conflict(format!(
            "outbox map key does not match record key for {}:{}",
            expected_key.trial_id(),
            expected_key.epoch()
        )));
    }
    let outcome_state = match &record.terminal {
        TerminalOutcome::Complete(_) => TrialState::Complete,
        TerminalOutcome::Pruned => TrialState::Pruned,
        TerminalOutcome::Failed(_) => TrialState::Failed,
    };
    if outcome_state != state {
        return Err(Error::Conflict(format!(
            "outbox {}:{} terminal outcome disagrees with trial state",
            record.key.trial_id(),
            record.key.epoch()
        )));
    }
    Ok(())
}

const CHECKPOINT_SCOPE_PREFIX: &str = "atune.checkpoint.";
const CONSTRAINT_SCOPE_PREFIX: &str = "atune.constraints.";
const ESTIMATE_SCOPE_PREFIX: &str = "atune.estimate.";
const FAN_SCOPE_PREFIX: &str = "atune.fan.";
const LINEAGE_SCOPE_PREFIX: &str = "atune.lineage.";
const REPLACEMENT_SCOPE_PREFIX: &str = "atune.replacement.";
const RETRY_SCOPE_PREFIX: &str = "atune.retry.";

/// Returns the trial id for one of the existing trial-keyed named scopes.
fn named_trial_scope_id(name: &str) -> Option<TrialId> {
    [
        CHECKPOINT_SCOPE_PREFIX,
        CONSTRAINT_SCOPE_PREFIX,
        ESTIMATE_SCOPE_PREFIX,
        FAN_SCOPE_PREFIX,
        LINEAGE_SCOPE_PREFIX,
        REPLACEMENT_SCOPE_PREFIX,
        RETRY_SCOPE_PREFIX,
    ]
    .into_iter()
    .find_map(|prefix| {
        let raw = name.strip_prefix(prefix)?.parse::<u64>().ok()?;
        let trial = TrialId::new(raw);
        (name == format!("{prefix}{}", trial.get())).then_some(trial)
    })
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

impl JournalState {
    // ---------------------------------------------------------------- reads

    /// A study's configuration.
    pub(super) fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.studies
            .get(&study)
            .map(|entry| entry.cfg.clone())
            .ok_or_else(|| no_study(study))
    }

    /// Lists study identities in the journal's stable id order.
    pub(super) fn list_studies(&self) -> Vec<StudySummary> {
        self.studies
            .iter()
            .map(|(id, entry)| StudySummary::new(*id, entry.cfg.name()))
            .collect()
    }

    /// Resolves an exact study name without selecting an ambiguous identity.
    pub(super) fn find_by_name(&self, name: &str) -> StudyLoadOutcome {
        let mut found = None;
        for (id, entry) in &self.studies {
            if entry.cfg.name() != name {
                continue;
            }
            if found.is_some() {
                return StudyLoadOutcome::Conflict;
            }
            found = Some(*id);
        }
        found.map_or(StudyLoadOutcome::NotFound, StudyLoadOutcome::Loaded)
    }

    /// All user-owned JSON metadata attached to a study.
    pub(super) fn study_user_attrs(&self, study: StudyId) -> Result<UserAttrs> {
        self.studies
            .get(&study)
            .map(|entry| entry.user_attrs.clone())
            .ok_or_else(|| no_study(study))
    }

    /// One trial's snapshot.
    pub(super) fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.trials
            .get(&trial)
            .map(|entry| entry.trial.clone())
            .ok_or_else(|| no_trial(trial))
    }

    /// Returns the complete current lease observation for raw or managed
    /// records. Raw records have the zero metadata values used by the memory
    /// oracle; managed records read their durable owner/epoch/sequence.
    pub(super) fn observe_lifecycle(&self, trial: TrialId) -> Result<LeaseObservation> {
        let entry = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        let life = self.lifecycle.get(&trial);
        Ok(LeaseObservation::new(
            trial,
            entry.trial.state,
            life.and_then(|entry| entry.owner),
            life.map_or(0, |entry| entry.epoch),
            entry.trial.heartbeat_millis,
            life.map_or(0, |entry| entry.heartbeat_seq),
        ))
    }

    /// A state blob, if one was ever written.
    pub(super) fn get_state(&self, scope: &Scope) -> Option<StateBlob> {
        self.states.get(scope).cloned()
    }

    /// Reads the study-wide finalization ownership observation without
    /// activating the reserved claim scope.
    pub(super) fn finalization_observation(
        &self,
        study: StudyId,
    ) -> Result<FinalizationObservation> {
        if !self.studies.contains_key(&study) {
            return Err(no_study(study));
        }
        read_finalization_observation(study, finalization_blob(self, study))
    }

    /// Plans a durable finalization claim acquisition as an ordinary state
    /// record. The public raw state planner rejects this reserved scope; only
    /// this backend-owned path may emit it.
    pub(super) fn plan_finalization_acquire(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<(Op, FinalizationToken)> {
        if !self.studies.contains_key(&request.study) {
            return Err(no_study(request.study));
        }
        let scope = finalization_scope(request.study);
        let (blob, token) = {
            let current = self.states.get(&scope);
            plan_finalization_acquire(current, request)?
        };
        Ok((Op::PutState { scope, blob }, token))
    }

    /// Plans a durable finalization claim renewal as an ordinary state
    /// record.
    pub(super) fn plan_finalization_renew(
        &self,
        token: FinalizationToken,
    ) -> Result<(Op, FinalizationObservation)> {
        if !self.studies.contains_key(&token.study()) {
            return Err(no_study(token.study()));
        }
        let scope = finalization_scope(token.study());
        let (blob, observation) = {
            let current = self.states.get(&scope);
            plan_finalization_renew(current, token)?
        };
        Ok((Op::PutState { scope, blob }, observation))
    }

    /// Plans a durable finalization claim release as an ordinary state
    /// record. The activation fence remains in the replacement blob.
    pub(super) fn plan_finalization_release(&self, token: FinalizationToken) -> Result<(Op, ())> {
        if !self.studies.contains_key(&token.study()) {
            return Err(no_study(token.study()));
        }
        let scope = finalization_scope(token.study());
        let (blob, result) = {
            let current = self.states.get(&scope);
            plan_finalization_release(current, token)?
        };
        Ok((Op::PutState { scope, blob }, result))
    }

    /// Reads one durable outbox record.
    pub(super) fn get_outbox(&self, key: OutboxKey) -> Option<OutboxRecord> {
        self.outboxes.get(&key).cloned()
    }

    /// Lists durable outboxes in their stable key order.
    pub(super) fn list_outboxes(&self) -> Vec<OutboxRecord> {
        self.outboxes.values().cloned().collect()
    }

    /// Validates a page request and fixes the history horizon it may read.
    ///
    /// A first page captures the current study sequence. A continuation keeps
    /// the horizon carried by its cursor, while its anchor is checked against
    /// the current replayed image so forged, foreign, or stale cursors fail
    /// explicitly.
    pub(super) fn outbox_page_horizon(&self, request: &OutboxPageRequest) -> Result<u64> {
        request.validate()?;
        let study_id = request.study();
        let study = self
            .studies
            .get(&study_id)
            .ok_or_else(|| no_study(study_id))?;
        let study_seq = study.seq;
        let Some(cursor) = request.after() else {
            return Ok(study_seq);
        };

        if cursor.study() != study_id {
            return Err(Error::Conflict(
                "outbox page cursor belongs to another study".into(),
            ));
        }
        if cursor.horizon() > study_seq {
            return Err(Error::Conflict(
                "outbox page cursor is beyond the current study history".into(),
            ));
        }
        let record = self.outboxes.get(&cursor.key()).ok_or_else(|| {
            Error::Conflict("outbox page cursor anchor is no longer present".into())
        })?;
        let trial = self.trials.get(&cursor.key().trial_id()).ok_or_else(|| {
            Error::Conflict("outbox page cursor anchor trial is no longer present".into())
        })?;
        if trial.study != study_id {
            return Err(Error::Conflict(
                "outbox page cursor anchor belongs to another study".into(),
            ));
        }
        if trial.seq != cursor.position() || trial.seq > cursor.horizon() {
            return Err(Error::Conflict(
                "outbox page cursor anchor has an incompatible terminal sequence".into(),
            ));
        }
        if !trial.trial.state.is_finished() {
            return Err(Error::Conflict(
                "outbox page cursor anchor trial is not terminal".into(),
            ));
        }
        validate_outbox_terminal(cursor.key(), record, trial.trial.state)?;
        Ok(cursor.horizon())
    }

    /// Selects one page's borrowed outbox candidates in one metadata pass.
    ///
    /// The core page assembler retains only the smallest bounded subset and
    /// measures each selected payload before cloning it. This iterator thus
    /// never materializes the journal's complete outbox history.
    pub(super) fn outbox_page_candidates(
        &self,
        study_id: StudyId,
        after: Option<(u64, OutboxKey)>,
        horizon: u64,
    ) -> impl Iterator<Item = Result<BorrowedOutboxRecord<'_>>> + '_ {
        self.outboxes.iter().filter_map(move |(key, record)| {
            let Some(trial) = self.trials.get(&key.trial_id()) else {
                return Some(Err(no_trial(key.trial_id())));
            };
            if trial.study != study_id || trial.seq > horizon {
                return None;
            }
            let position = (trial.seq, *key);
            if after.is_some_and(|after| position <= after) {
                return None;
            }
            Some(
                validate_outbox_terminal(*key, record, trial.trial.state).map(|()| {
                    BorrowedOutboxRecord {
                        terminal_seq: trial.seq,
                        key: *key,
                        record,
                    }
                }),
            )
        })
    }

    /// Everything that happened in `study` after `cursor`.
    pub(super) fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        let entry = self.studies.get(&study).ok_or_else(|| no_study(study))?;
        let deltas: Vec<TrialDelta> = entry
            .updates
            .range((Excluded((cursor.get(), TrialId::new(u64::MAX))), Unbounded))
            .inspect(|_| {
                #[cfg(test)]
                SYNC_VISITS.set(SYNC_VISITS.get() + 1);
            })
            .filter_map(|(seq, id)| {
                self.trials
                    .get(id)
                    .map(|trial| TrialDelta::new(*seq, trial.trial.clone()))
            })
            .collect();
        Ok((deltas, Cursor::new(entry.seq.max(cursor.get()))))
    }

    /// Reads trials, selected side state, and finalization records from this
    /// already caught-up journal image.
    pub(super) fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
        let (deltas, cursor) = self.sync(request.study(), request.cursor())?;
        let mut scopes = request.concrete_scopes(&deltas);
        for scope in self.states.keys() {
            let Scope::Named(study, name) = scope else {
                continue;
            };
            if *study == request.study()
                && request
                    .named_prefixes()
                    .any(|prefix| name.starts_with(prefix))
            {
                scopes.insert(scope.clone());
            }
        }
        let states = scopes
            .into_iter()
            .filter_map(|scope| self.states.get(&scope).cloned().map(|blob| (scope, blob)))
            .collect();

        let mut outboxes = Vec::new();
        if request.includes_outbox() {
            for record in self.outboxes.values() {
                let trial = self
                    .trials
                    .get(&record.key.trial_id())
                    .ok_or_else(|| no_trial(record.key.trial_id()))?;
                if trial.study == request.study() {
                    outboxes.push(record.clone());
                }
            }
        }

        Ok(StorageSnapshot::new(
            deltas,
            cursor,
            states,
            outboxes,
            SnapshotConsistency::Atomic,
        ))
    }

    // ---------------------------------------------------------------- plans

    /// Validates a study creation and returns the op that expresses it.
    pub(super) fn plan_create_study(&self, cfg: StudyConfig) -> Result<(Op, StudyId)> {
        // Defence in depth, exactly as in `MemStorage`: no public API can
        // present an invalid configuration today, and the trait promises
        // `Error::InvalidSpace` here if one ever could.
        cfg.validate()?;
        if self.next_study == u64::MAX {
            return Err(overflow("study id"));
        }
        let study = StudyId::new(self.next_study);
        Ok((Op::CreateStudy { study, config: cfg }, study))
    }

    /// Plans the atomic catalog create-if-empty operation.
    ///
    /// The caller invokes this only after the journal append lease has been
    /// acquired and the state has caught up with the current file tail. A
    /// losing caller therefore returns `Occupied` without emitting an op.
    pub(super) fn plan_create_if_empty(
        &self,
        cfg: StudyConfig,
    ) -> Result<(Option<Op>, StudyCreateOutcome)> {
        cfg.validate()?;
        if !self.studies.is_empty() {
            return Ok((None, StudyCreateOutcome::Occupied));
        }
        let (op, study) = self.plan_create_study(cfg)?;
        Ok((Some(op), StudyCreateOutcome::Created(study)))
    }

    /// Validates a trial creation and returns the op plus what the caller sees.
    pub(super) fn plan_create_trial(
        &self,
        study: StudyId,
        template: Option<&TrialTemplate>,
        now: u64,
    ) -> Result<(Op, TrialRecord)> {
        let entry = self.studies.get(&study).ok_or_else(|| no_study(study))?;
        let number = entry.next_number;
        // Reserve everything before anything is written: an overflow must
        // leave the study exactly as it was rather than half-advanced.
        number
            .checked_add(1)
            .ok_or_else(|| overflow("trial number"))?;
        entry
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;
        let raw_id = self.next_trial;
        raw_id.checked_add(1).ok_or_else(|| overflow("trial id"))?;

        let id = TrialId::new(raw_id);
        let number = TrialNumber::new(number);
        Ok((
            Op::CreateTrial {
                study,
                trial: id,
                number,
                template: template.map(TrialTemplateRepr::from),
            },
            TrialRecord {
                id,
                number,
                study,
                state: TrialState::Waiting,
                created_at_millis: now,
            },
        ))
    }

    /// Validates a transition.
    ///
    /// `Ok(None)` is a **lost race**: the trial is in some other state, which
    /// is normal and writes nothing at all — a lost race must not grow the
    /// journal.
    pub(super) fn plan_transition(
        &self,
        trial: TrialId,
        from: TrialState,
        to: TrialState,
    ) -> Result<Option<Op>> {
        if self.lifecycle.contains_key(&trial) {
            return Err(unsupported("try_transition"));
        }
        let entry = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        // The current-state check comes first, so a stale `from` can never be
        // reported as an illegal transition.
        if entry.trial.state != from {
            return Ok(None);
        }
        if !from.can_transition_to(to) {
            return Err(Error::Conflict(format!(
                "{trial}: {from:?} -> {to:?} is not a legal transition"
            )));
        }
        self.reserve_seq(entry.study)?;
        Ok(Some(Op::Transition { trial, from, to }))
    }

    /// Validates a parameter batch — all of it, before any of it is written.
    pub(super) fn plan_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<Op> {
        let study = self.writable(trial, "write_params")?;
        let seen = &self
            .studies
            .get(&study)
            .ok_or_else(|| no_study(study))?
            .seen;

        let mut in_batch: BTreeMap<&str, &Distribution> = BTreeMap::new();
        for (name, dist, value) in batch {
            dist.validate()?;
            let recorded = seen
                .get(name.as_str())
                .or_else(|| in_batch.get(name.as_str()).copied());
            if let Some(previous) = recorded
                && !previous.is_compatible_with(dist)
            {
                return Err(Error::Incompatible {
                    param: name.clone(),
                    reason: format!("recorded as {previous:?}, written as {dist:?}"),
                });
            }
            if !dist.contains(value) {
                return Err(Error::OutOfRange {
                    param: name.clone(),
                    detail: format!("{value:?} is not in the support of {dist:?}"),
                });
            }
            in_batch.entry(name.as_str()).or_insert(dist);
        }

        Ok(Op::ParamsBatch {
            trial,
            params: batch
                .iter()
                .map(|(name, dist, value)| ParamEntry {
                    name: name.clone(),
                    dist: dist.clone(),
                    value: ParamValueRepr::from(*value),
                })
                .collect(),
        })
    }

    /// Validates an intermediate report.
    pub(super) fn plan_report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<Op> {
        self.writable(trial, "report")?;
        Ok(Op::Report {
            trial,
            step,
            values: JsonF64::wrap_all(values),
        })
    }

    /// Validates final objective values against the study's direction count.
    pub(super) fn plan_set_values(&self, trial: TrialId, values: &[f64]) -> Result<Op> {
        let study = self.writable(trial, "set_values")?;
        let expected = self
            .studies
            .get(&study)
            .ok_or_else(|| no_study(study))?
            .cfg
            .directions()
            .len();
        if values.len() != expected {
            return Err(Error::Conflict(format!(
                "set_values: study declares {expected} objective(s), got {}",
                values.len()
            )));
        }
        Ok(Op::SetValues {
            trial,
            values: JsonF64::wrap_all(values),
        })
    }

    /// Validates one raw study user-attribute write.
    pub(super) fn plan_set_study_user_attr(
        &self,
        study: StudyId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<Op> {
        validate_user_attr_key(key)?;
        self.studies.get(&study).ok_or_else(|| no_study(study))?;
        Ok(Op::SetStudyUserAttr {
            study,
            key: key.to_owned(),
            value,
        })
    }

    /// Validates one raw unfinished-trial user-attribute write.
    pub(super) fn plan_set_trial_user_attr(
        &self,
        trial: TrialId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<Op> {
        validate_user_attr_key(key)?;
        self.writable(trial, "set_trial_user_attr")?;
        Ok(Op::SetTrialUserAttr {
            trial,
            key: key.to_owned(),
            value,
        })
    }

    /// Validates an error message.
    pub(super) fn plan_set_error(&self, trial: TrialId, message: &str) -> Result<Op> {
        self.writable(trial, "set_error")?;
        Ok(Op::SetError {
            trial,
            message: message.to_owned(),
        })
    }

    /// Validates a heartbeat.
    pub(super) fn plan_heartbeat(&self, trial: TrialId, at_millis: u64) -> Result<Op> {
        self.writable(trial, "heartbeat")?;
        Ok(Op::Heartbeat { trial, at_millis })
    }

    /// Validates a state write: the scope's owner has to exist.
    pub(super) fn plan_put_state(&self, scope: Scope, blob: StateBlob) -> Result<Op> {
        if let Some(trial) = self.managed_trial_for_scope(&scope) {
            return Err(unsupported(&format!("put_state for {trial}")));
        }
        match &scope {
            Scope::Study(study)
            | Scope::Sampler(study)
            | Scope::Scheduler(study)
            | Scope::Named(study, _) => {
                if !self.studies.contains_key(study) {
                    return Err(no_study(*study));
                }
                if is_reserved_finalization_scope(&scope, *study) {
                    return Err(Error::Unsupported(
                        "finalization ownership state is reserved".into(),
                    ));
                }
                if canonical_state_scope(&scope).is_some() {
                    validate_finalization_access(
                        self,
                        *study,
                        None,
                        FinalizationWriteKind::CanonicalStateReplacement,
                    )?;
                }
            }
            Scope::Trial(trial) => {
                if !self.trials.contains_key(trial) {
                    return Err(no_trial(*trial));
                }
            }
        }
        Ok(Op::PutState { scope, blob })
    }

    /// The study of a trial that may still be written to.
    ///
    /// Mirrors `MemStorage`'s `write_trial` preamble: unknown trials are
    /// `NotFound`, finished trials are immutable, and the study's sequence
    /// number must have room to advance.
    fn writable(&self, trial: TrialId, what: &str) -> Result<StudyId> {
        if self.lifecycle.contains_key(&trial) {
            return Err(unsupported(what));
        }
        let entry = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        if entry.trial.state.is_finished() {
            return Err(Error::Conflict(format!(
                "{what}: {trial} is {:?} and finished trials are immutable",
                entry.trial.state
            )));
        }
        self.reserve_seq(entry.study)?;
        Ok(entry.study)
    }

    /// Checks that `study`'s sequence number can still advance.
    fn reserve_seq(&self, study: StudyId) -> Result<()> {
        let entry = self.studies.get(&study).ok_or_else(|| no_study(study))?;
        entry
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;
        Ok(())
    }

    /// Returns the managed trial owning a scope, if the scope is one of the
    /// trial-keyed lifecycle scopes.
    fn managed_trial_for_scope(&self, scope: &Scope) -> Option<TrialId> {
        match scope {
            Scope::Trial(trial) if self.lifecycle.contains_key(trial) => Some(*trial),
            Scope::Named(study, name) => {
                let trial = named_trial_scope_id(name)?;
                let entry = self.trials.get(&trial)?;
                (entry.study == *study && self.lifecycle.contains_key(&trial)).then_some(trial)
            }
            Scope::Study(_) | Scope::Sampler(_) | Scope::Scheduler(_) | Scope::Trial(_) => None,
        }
    }

    /// Returns a lifecycle entry, distinguishing raw records from unknown
    /// trials as the public capability contract requires.
    fn lifecycle_entry(&self, trial: TrialId) -> Result<LifecycleEntry> {
        if !self.trials.contains_key(&trial) {
            return Err(no_trial(trial));
        }
        self.lifecycle
            .get(&trial)
            .copied()
            .filter(|entry| entry.managed)
            .ok_or_else(|| unsupported("trial lifecycle operation"))
    }

    /// Tests an owner/epoch token without changing state.
    fn token_matches(&self, token: TrialOwnerToken) -> Result<bool> {
        let life = self.lifecycle_entry(token.trial_id())?;
        let trial = self
            .trials
            .get(&token.trial_id())
            .ok_or_else(|| no_trial(token.trial_id()))?;
        Ok(trial.trial.state == TrialState::Running
            && life.owner == Some(token.worker())
            && life.epoch == token.epoch())
    }

    /// Converts public parameter writes into their JSON-safe record form.
    fn params_to_repr(params: &[ParamWrite]) -> Vec<ParamEntry> {
        params
            .iter()
            .map(|(name, dist, value)| ParamEntry {
                name: name.clone(),
                dist: dist.clone(),
                value: ParamValueRepr::from(*value),
            })
            .collect()
    }

    /// Converts the journal-safe parameter form back to planner inputs.
    fn params_from_repr(params: &[ParamEntry]) -> Vec<ParamWrite> {
        params
            .iter()
            .map(|entry| {
                (
                    entry.name.clone(),
                    entry.dist.clone(),
                    ParamValue::from(entry.value),
                )
            })
            .collect()
    }

    /// Converts a state write into its record form.
    fn state_to_repr(state: Option<(Scope, StateBlob)>) -> Option<LifecycleStateWrite> {
        state.map(|(scope, blob)| LifecycleStateWrite { scope, blob })
    }

    /// Validates and returns the next study-local sequence for a trial.
    fn next_seq_for(&self, trial: TrialId) -> Result<u64> {
        let entry = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        let study = self
            .studies
            .get(&entry.study)
            .ok_or_else(|| no_study(entry.study))?;
        study.seq.checked_add(1).ok_or_else(|| overflow("sequence"))
    }

    fn lifecycle_facts<'a>(
        &'a self,
        trial: TrialId,
        states: &'a BTreeMap<Scope, StateBlob>,
        outbox: Option<&'a OutboxRecord>,
        effect_targets: &'a [LifecycleEffectTarget],
    ) -> Result<LifecycleFacts<'a>> {
        let entry = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        let study = self
            .studies
            .get(&entry.study)
            .ok_or_else(|| no_study(entry.study))?;
        let life = self.lifecycle.get(&trial);
        Ok(LifecycleFacts::new(
            LifecycleTrialFacts::new(
                trial,
                entry.study,
                entry.trial.state,
                life.and_then(|life| life.owner),
                life.map_or(0, |life| life.epoch),
                entry.trial.heartbeat_millis,
                life.map_or(0, |life| life.heartbeat_seq),
                life.is_some_and(|life| life.managed),
            ),
            study.cfg.directions().len(),
            study.constraint_arity,
            u64::try_from(study.trials.len())
                .map_err(|_| Error::Storage("trial count does not fit in u64".into()))?,
            study.next_number,
            study.seq,
            TrialId::new(self.next_trial),
            &study.seen,
            states,
            outbox,
            effect_targets,
        ))
    }

    fn lifecycle_states<I>(&self, scopes: I) -> BTreeMap<Scope, StateBlob>
    where
        I: IntoIterator<Item = Scope>,
    {
        scopes
            .into_iter()
            .filter_map(|scope| self.states.get(&scope).cloned().map(|blob| (scope, blob)))
            .collect()
    }

    fn lifecycle_effect_targets(
        &self,
        effects: &[OutboxEffectIntent],
    ) -> Vec<LifecycleEffectTarget> {
        effects
            .iter()
            .filter_map(|effect| {
                let OutboxEffect::Resume { trial } = &effect.effect else {
                    return None;
                };
                let entry = self.trials.get(trial)?;
                Some(LifecycleEffectTarget::new(
                    *trial,
                    entry.study,
                    entry.trial.state,
                ))
            })
            .collect()
    }

    // ------------------------------------------------------ lifecycle plans

    /// Plans one atomic lifecycle reservation and creation.
    pub(super) fn plan_lifecycle_reserve(
        &self,
        request: &crate::storage::lifecycle::ReserveAndCreateRequest,
    ) -> Result<(Option<Op>, ReservationOutcome)> {
        let study = self
            .studies
            .get(&request.study)
            .ok_or_else(|| no_study(request.study))?;
        let created = u64::try_from(study.trials.len())
            .map_err(|_| Error::Storage("trial count does not fit in u64".into()))?;
        if request.max_trials.is_some_and(|limit| created >= limit) {
            return Ok((None, ReservationOutcome::Exhausted));
        }
        let number = study.next_number;
        number
            .checked_add(1)
            .ok_or_else(|| overflow("trial number"))?;
        study
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;
        let raw_id = self.next_trial;
        raw_id.checked_add(1).ok_or_else(|| overflow("trial id"))?;
        let trial = TrialId::new(raw_id);
        let reservation = TrialReservation::new(trial);
        Ok((
            Some(Op::LifecycleReserve {
                study: request.study,
                trial,
                number: TrialNumber::new(number),
                template: request.template.as_ref().map(TrialTemplateRepr::from),
                managed: true,
            }),
            ReservationOutcome::Created(reservation),
        ))
    }

    /// Plans a conditional abandonment. `None` is a lost claim/abandon race
    /// and therefore emits no journal record.
    pub(super) fn plan_lifecycle_abandon(
        &self,
        request: &AbandonRequest,
    ) -> Result<(Option<Op>, bool)> {
        let trial = request.reservation.trial_id();
        let life = self.lifecycle_entry(trial)?;
        let current = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        if current.trial.state != TrialState::Waiting || life.owner.is_some() {
            return Ok((None, false));
        }
        self.next_seq_for(trial)?;
        Ok((
            Some(Op::LifecycleAbandon {
                trial,
                reason: request.reason.clone(),
            }),
            true,
        ))
    }

    /// Plans a reservation or paused-trial claim, including all writes that
    /// must commit with the new owner epoch.
    pub(super) fn plan_lifecycle_claim(
        &self,
        request: ClaimRequest,
    ) -> Result<(Op, TrialOwnerToken)> {
        let trial = match request.target {
            ClaimTarget::Reservation(reservation) => reservation.trial_id(),
            ClaimTarget::Paused(trial) => trial,
        };
        let states = request
            .state
            .as_ref()
            .map_or_else(BTreeMap::new, |(scope, _)| {
                self.lifecycle_states([scope.clone()])
            });
        let (epoch, heartbeat_seq) = {
            let facts = self.lifecycle_facts(trial, &states, None, &[])?;
            let plan = plan_lifecycle(&facts, LifecycleRequest::Claim(&request))?;
            let LifecyclePlan::Claim {
                epoch,
                heartbeat_seq,
                ..
            } = plan
            else {
                return Err(Error::Storage("claim planner returned wrong plan".into()));
            };
            (epoch, heartbeat_seq)
        };
        let token = TrialOwnerToken::new(trial, request.worker, epoch);
        Ok((
            Op::LifecycleClaim {
                trial,
                from: match request.target {
                    ClaimTarget::Reservation(_) => TrialState::Waiting,
                    ClaimTarget::Paused(_) => TrialState::Paused,
                },
                worker: request.worker,
                heartbeat_millis: request.heartbeat_millis,
                epoch,
                heartbeat_seq,
                params: Self::params_to_repr(&request.params),
                state: Self::state_to_repr(request.state),
            },
            token,
        ))
    }

    /// Plans a heartbeat renewal and its resulting observation.
    pub(super) fn plan_lifecycle_renew(
        &self,
        request: RenewRequest,
    ) -> Result<(Op, LeaseObservation)> {
        if !self.token_matches(request.token)? {
            return Err(Error::LeaseLost);
        }
        let trial = request.token.trial_id();
        let life = self
            .lifecycle
            .get(&trial)
            .copied()
            .ok_or_else(|| unsupported("renew"))?;
        let heartbeat_seq = life
            .heartbeat_seq
            .checked_add(1)
            .ok_or_else(|| overflow("heartbeat sequence"))?;
        self.next_seq_for(trial)?;
        let observation = LeaseObservation::new(
            trial,
            TrialState::Running,
            Some(request.token.worker()),
            request.token.epoch(),
            Some(request.heartbeat_millis),
            heartbeat_seq,
        );
        Ok((
            Op::LifecycleRenew {
                trial,
                worker: request.token.worker(),
                epoch: request.token.epoch(),
                heartbeat_millis: request.heartbeat_millis,
                heartbeat_seq,
            },
            observation,
        ))
    }

    /// Plans a conditional stale failure from the complete observed lease.
    pub(super) fn plan_lifecycle_fail_stale(
        &self,
        request: &FailStaleRequest,
    ) -> Result<(Option<Op>, bool)> {
        let observation = request.observation;
        let trial = observation.trial_id();
        let current = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        let existing_outbox = observation
            .owner()
            .and_then(|owner| {
                self.outboxes
                    .get(&OutboxKey::new(trial, owner, observation.epoch()))
            })
            .cloned();
        let targets = self.lifecycle_effect_targets(&request.intent.effects);
        let mut scopes = Vec::new();
        if request.intent.sampler_state.is_some() {
            scopes.push(Scope::Sampler(current.study));
        }
        if request.intent.scheduler_state.is_some() {
            scopes.push(Scope::Scheduler(current.study));
        }
        let states = self.lifecycle_states(scopes);
        let plan = {
            let facts = self.lifecycle_facts(trial, &states, existing_outbox.as_ref(), &targets)?;
            plan_lifecycle(&facts, LifecycleRequest::FailStale(request))?
        };
        match plan {
            LifecyclePlan::StaleRaceLost => return Ok((None, false)),
            LifecyclePlan::StaleWon { .. } => {}
            _ => return Err(Error::Storage("stale planner returned wrong plan".into())),
        }
        Ok((
            Some(Op::LifecycleFailStale {
                trial,
                observed_state: observation.state(),
                owner: observation.owner(),
                epoch: observation.epoch(),
                heartbeat_millis: observation.heartbeat_millis(),
                heartbeat_seq: observation.heartbeat_seq(),
                now_millis: request.now_millis,
                grace_millis: request.grace_millis,
                reason: request.reason.clone(),
                intent: Some(request.intent.clone()),
            }),
            true,
        ))
    }

    /// Plans one owner/epoch-fenced mutation.
    pub(super) fn plan_lifecycle_fenced(&self, request: FencedMutationRequest) -> Result<Op> {
        self.plan_lifecycle_fenced_with_owner(request, None)
    }

    /// Plans one owner/epoch-fenced mutation under a study-wide finalization
    /// owner when supplied.
    pub(super) fn plan_lifecycle_fenced_owned(
        &self,
        owner: FinalizationToken,
        request: FencedMutationRequest,
    ) -> Result<Op> {
        self.plan_lifecycle_fenced_with_owner(request, Some(owner))
    }

    fn plan_lifecycle_fenced_with_owner(
        &self,
        request: FencedMutationRequest,
        finalization_owner: Option<FinalizationToken>,
    ) -> Result<Op> {
        let trial = request.token.trial_id();
        let current = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        if finalization_owner.is_some() {
            validate_finalization_access(
                self,
                current.study,
                finalization_owner,
                FinalizationWriteKind::Owned,
            )?;
        } else if mutation_replaces_canonical_state(&request.mutation) {
            validate_finalization_access(
                self,
                current.study,
                None,
                FinalizationWriteKind::CanonicalStateReplacement,
            )?;
        }
        let scopes = match &request.mutation {
            FencedMutation::PutState { scope, .. }
            | FencedMutation::PutConstraints { scope, .. } => vec![scope.clone()],
            FencedMutation::PauseWithState {
                sampler_state,
                scheduler_state,
            } => {
                let mut scopes = Vec::new();
                if sampler_state.is_some() {
                    scopes.push(Scope::Sampler(current.study));
                }
                if scheduler_state.is_some() {
                    scopes.push(Scope::Scheduler(current.study));
                }
                scopes
            }
            FencedMutation::WriteParams(_)
            | FencedMutation::Report { .. }
            | FencedMutation::SetUserAttr { .. }
            | FencedMutation::Pause => Vec::new(),
        };
        let states = self.lifecycle_states(scopes);
        {
            let facts = self.lifecycle_facts(trial, &states, None, &[])?;
            let _ = plan_lifecycle(&facts, LifecycleRequest::Fenced(&request))?;
        }
        let mutation = match request.mutation {
            FencedMutation::WriteParams(params) => FencedMutationOp::WriteParams {
                params: Self::params_to_repr(&params),
            },
            FencedMutation::Report { step, values } => FencedMutationOp::Report {
                step,
                values: JsonF64::wrap_all(&values),
            },
            FencedMutation::SetUserAttr { key, value } => {
                FencedMutationOp::SetUserAttr { key, value }
            }
            FencedMutation::PutState { scope, blob } => FencedMutationOp::PutState {
                state: LifecycleStateWrite { scope, blob },
            },
            FencedMutation::PutConstraints { scope, blob, arity } => {
                FencedMutationOp::PutConstraints {
                    state: LifecycleStateWrite { scope, blob },
                    arity,
                }
            }
            FencedMutation::Pause => FencedMutationOp::Pause,
            FencedMutation::PauseWithState {
                sampler_state,
                scheduler_state,
            } => FencedMutationOp::PauseWithState {
                sampler_state,
                scheduler_state,
            },
        };
        Ok(Op::LifecycleFenced {
            trial,
            worker: request.token.worker(),
            epoch: request.token.epoch(),
            mutation,
        })
    }

    /// Plans a terminal result and its initial outbox in one journal op.
    pub(super) fn plan_lifecycle_terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<(Op, OutboxKey)> {
        self.plan_lifecycle_terminal_with_owner(request, intent, None)
    }

    /// Plans a terminal result and its initial outbox under a study-wide
    /// finalization owner when supplied.
    pub(super) fn plan_lifecycle_terminal_with_intent_owned(
        &self,
        owner: FinalizationToken,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<(Op, OutboxKey)> {
        self.plan_lifecycle_terminal_with_owner(request, intent, Some(owner))
    }

    fn plan_lifecycle_terminal_with_owner(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
        finalization_owner: Option<FinalizationToken>,
    ) -> Result<(Op, OutboxKey)> {
        let trial = request.token.trial_id();
        let current = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        if finalization_owner.is_some() {
            validate_finalization_access(
                self,
                current.study,
                finalization_owner,
                FinalizationWriteKind::Owned,
            )?;
        } else if intent.sampler_state.is_some() || intent.scheduler_state.is_some() {
            validate_finalization_access(
                self,
                current.study,
                None,
                FinalizationWriteKind::CanonicalStateReplacement,
            )?;
        }
        let expected_key = OutboxKey::from_token(request.token);
        let existing_outbox = self.outboxes.get(&expected_key).cloned();
        let targets = self.lifecycle_effect_targets(&intent.effects);
        let mut scopes = Vec::new();
        if intent.sampler_state.is_some() {
            scopes.push(Scope::Sampler(current.study));
        }
        if intent.scheduler_state.is_some() {
            scopes.push(Scope::Scheduler(current.study));
        }
        let states = self.lifecycle_states(scopes);
        let key = {
            let facts = self.lifecycle_facts(trial, &states, existing_outbox.as_ref(), &targets)?;
            let plan = plan_lifecycle(
                &facts,
                LifecycleRequest::Terminal {
                    request: &request,
                    intent: &intent,
                },
            )?;
            let LifecyclePlan::Terminal { key } = plan else {
                return Err(Error::Storage(
                    "terminal planner returned wrong plan".into(),
                ));
            };
            key
        };
        let outcome = match request.outcome {
            TerminalOutcome::Complete(values) => TerminalOutcomeOp::Complete {
                values: JsonF64::wrap_all(&values),
            },
            TerminalOutcome::Pruned => TerminalOutcomeOp::Pruned,
            TerminalOutcome::Failed(reason) => TerminalOutcomeOp::Failed { reason },
        };
        Ok((
            Op::LifecycleTerminal {
                trial,
                worker: request.token.worker(),
                epoch: request.token.epoch(),
                outcome,
                intent: Some(intent),
            },
            key,
        ))
    }

    /// Plans one atomic callback-phase advance for an existing outbox.
    #[allow(
        clippy::too_many_lines,
        reason = "phase validation and the single planned operation must remain one atomic state-machine decision"
    )]
    pub(super) fn plan_outbox_advance(
        &self,
        request: OutboxAdvanceRequest,
    ) -> Result<(Option<Op>, OutboxPhase)> {
        self.plan_outbox_advance_with_owner(request, None)
    }

    /// Plans one outbox phase advance under a study-wide finalization owner
    /// when supplied.
    pub(super) fn plan_outbox_advance_owned(
        &self,
        owner: FinalizationToken,
        request: OutboxAdvanceRequest,
    ) -> Result<(Option<Op>, OutboxPhase)> {
        self.plan_outbox_advance_with_owner(request, Some(owner))
    }

    fn plan_outbox_advance_with_owner(
        &self,
        request: OutboxAdvanceRequest,
        finalization_owner: Option<FinalizationToken>,
    ) -> Result<(Option<Op>, OutboxPhase)> {
        let record = self.outboxes.get(&request.key).cloned().ok_or_else(|| {
            Error::NotFound(format!(
                "outbox {}:{}",
                request.key.trial_id(),
                request.key.epoch()
            ))
        })?;
        let trial = self
            .trials
            .get(&request.key.trial_id())
            .ok_or_else(|| no_trial(request.key.trial_id()))?;
        if finalization_owner.is_some() {
            validate_finalization_access(
                self,
                trial.study,
                finalization_owner,
                FinalizationWriteKind::Owned,
            )?;
        }
        let mut scopes = Vec::new();
        if request.sampler_state.is_some() {
            scopes.push(Scope::Sampler(trial.study));
        }
        if request.scheduler_state.is_some() {
            scopes.push(Scope::Scheduler(trial.study));
        }
        let states = self.lifecycle_states(scopes);
        let targets = self.lifecycle_effect_targets(&request.effects);
        let plan = {
            let facts =
                self.lifecycle_facts(request.key.trial_id(), &states, Some(&record), &targets)?;
            plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&request))?
        };
        let LifecyclePlan::AdvanceOutbox { phase, changed } = plan else {
            return Err(Error::Storage("outbox planner returned wrong plan".into()));
        };
        if !changed {
            return Ok((None, phase));
        }
        if finalization_owner.is_none() {
            validate_finalization_access(self, trial.study, None, outbox_write_kind(&request))?;
        }
        Ok((
            Some(Op::OutboxAdvance {
                key: request.key.into(),
                phase: request.phase,
                sampler_state: request.sampler_state,
                scheduler_state: request.scheduler_state,
                effects: request.effects,
            }),
            phase,
        ))
    }

    /// Plans one idempotent external effect acknowledgement.
    pub(super) fn plan_outbox_effect_complete(
        &self,
        request: OutboxEffectCompletion,
    ) -> Result<Option<Op>> {
        let record = self.outboxes.get(&request.key.outbox()).ok_or_else(|| {
            Error::NotFound(format!(
                "outbox {}:{}",
                request.key.outbox().trial_id(),
                request.key.outbox().epoch()
            ))
        })?;
        let effect = record
            .intent
            .effects
            .iter()
            .find(|effect| effect.id == request.key.effect_id())
            .ok_or_else(|| {
                Error::NotFound(format!(
                    "outbox effect {}:{}",
                    request.key.outbox().trial_id(),
                    request.key.effect_id()
                ))
            })?;
        if record.completed_effects.contains(&request.key) {
            return Ok(None);
        }
        if matches!(effect.effect, OutboxEffect::CreateReplacement(_))
            && !self.replacement_effects.contains_key(&request.key)
        {
            return Err(Error::Conflict(
                "replacement effect must be completed by create_replacement".into(),
            ));
        }
        Ok(Some(Op::OutboxEffectComplete {
            key: request.key.into(),
        }))
    }

    /// Plans an idempotent replacement creation keyed by its effect.
    pub(super) fn plan_outbox_replacement(
        &self,
        effect_key: OutboxEffectKey,
    ) -> Result<(Option<Op>, ReplacementOutcome)> {
        let record = self.outboxes.get(&effect_key.outbox()).ok_or_else(|| {
            Error::NotFound(format!(
                "outbox {}:{}",
                effect_key.outbox().trial_id(),
                effect_key.outbox().epoch()
            ))
        })?;
        let effect = record
            .intent
            .effects
            .iter()
            .find(|effect| effect.id == effect_key.effect_id())
            .cloned()
            .ok_or_else(|| {
                Error::NotFound(format!(
                    "outbox effect {}:{}",
                    effect_key.outbox().trial_id(),
                    effect_key.effect_id()
                ))
            })?;
        if let Some(reservation) = self.replacement_effects.get(&effect_key) {
            return Ok((None, ReplacementOutcome::AlreadyCreated(*reservation)));
        }
        let source = self
            .trials
            .get(&effect_key.outbox().trial_id())
            .ok_or_else(|| no_trial(effect_key.outbox().trial_id()))?;
        let next_scope =
            crate::storage::replacement_scope(source.study, TrialId::new(self.next_trial));
        let states = self.lifecycle_states([next_scope]);
        let targets = self.lifecycle_effect_targets(&record.intent.effects);
        let plan = {
            let facts = self.lifecycle_facts(
                effect_key.outbox().trial_id(),
                &states,
                Some(record),
                &targets,
            )?;
            plan_lifecycle(&facts, LifecycleRequest::CreateReplacement(effect_key))?
        };
        let (trial, number, _metadata) = match plan {
            LifecyclePlan::ReplacementExhausted => {
                return Ok((None, ReplacementOutcome::Exhausted));
            }
            LifecyclePlan::CreateReplacement {
                trial,
                number,
                metadata,
            } => (trial, number, metadata),
            _ => {
                return Err(Error::Storage(
                    "replacement planner returned wrong plan".into(),
                ));
            }
        };
        let OutboxEffect::CreateReplacement(ref replacement) = effect.effect else {
            return Err(Error::Storage(
                "replacement planner accepted a non-replacement effect".into(),
            ));
        };
        let reservation = TrialReservation::new(trial);
        Ok((
            Some(Op::OutboxReplacement {
                effect: effect_key.into(),
                study: source.study,
                trial,
                number: TrialNumber::new(number),
                template: Some(TrialTemplateRepr::from(&replacement.template)),
                attempt: replacement.attempt,
                retry_of: replacement.retry_of,
            }),
            ReplacementOutcome::Created(reservation),
        ))
    }

    /// Plans a terminal trial-scoped finalized-state replacement.
    pub(super) fn plan_lifecycle_finalized_state(
        &self,
        request: crate::storage::FinalizedStateRequest,
    ) -> Result<Op> {
        let states = self.lifecycle_states([request.scope.clone()]);
        let facts = self.lifecycle_facts(request.trial, &states, None, &[])?;
        let plan = plan_lifecycle(&facts, LifecycleRequest::FinalizedState(&request))?;
        debug_assert!(matches!(plan, LifecyclePlan::FinalizedState));
        Ok(Op::LifecycleFinalizedState {
            trial: request.trial,
            scope: request.scope,
            blob: request.blob,
        })
    }

    // --------------------------------------------------------------- apply

    /// Resolves an outbox key from the journal representation.
    ///
    /// v4 records did not contain a worker. Their trial/epoch pair is resolved
    /// only against the outbox already produced by the terminal op; a live
    /// exact key always carries its worker and is never widened to a
    /// trial/epoch lookup.
    fn resolve_outbox_key(&self, repr: OutboxKeyRepr) -> Result<OutboxKey> {
        if let Some(worker) = repr.worker {
            return Ok(OutboxKey::new(repr.trial, worker, repr.epoch));
        }

        let mut match_key = None;
        for record in self.outboxes.values() {
            if record.key.trial_id() == repr.trial
                && record.key.epoch() == repr.epoch
                && match_key.replace(record.key).is_some()
            {
                return Err(corrupt(&format!(
                    "legacy outbox key {}/{} is ambiguous",
                    repr.trial, repr.epoch
                )));
            }
        }
        match_key.ok_or_else(|| {
            corrupt(&format!(
                "legacy outbox key {}/{} has no durable record",
                repr.trial, repr.epoch
            ))
        })
    }

    fn resolve_outbox_effect_key(&self, repr: OutboxEffectKeyRepr) -> Result<OutboxEffectKey> {
        Ok(OutboxEffectKey::new(
            self.resolve_outbox_key(repr.outbox)?,
            repr.effect,
        ))
    }

    /// Folds one op into the state.
    ///
    /// `at` is the writer's clock reading (the record's `at_millis`), used
    /// wherever `MemStorage` would consult its injected clock, and `worker` is
    /// the writer — which is how [`FrozenTrial::worker`] finally gets a writer
    /// (fail-over has to know whose trial a stale heartbeat belongs to).
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the op cannot be applied — an unknown trial, an
    /// identity that does not match the one replay derives, an overflowing
    /// counter. All of those mean the file is corrupt or was written by
    /// something that ignored the lock, so the honest answer is to refuse the
    /// journal rather than to invent a state.
    #[allow(
        clippy::too_many_lines,
        reason = "the exhaustive journal dispatcher keeps replay ordering explicit"
    )]
    pub(super) fn apply(&mut self, op: &Op, at: u64, worker: WorkerId) -> Result<()> {
        match op {
            Op::CreateStudy { study, config } => self.apply_create_study(*study, config),
            Op::CreateTrial {
                study,
                trial,
                number,
                template,
            } => self.apply_create_trial(
                *study,
                *trial,
                *number,
                template.as_ref(),
                at,
                Some(worker),
            ),
            Op::Transition { trial, from, to } => {
                validate_replayed_transition(self, *trial, *from, *to)?;
                let finished_at = to.is_finished().then_some(at);
                self.edit(*trial, |record| {
                    record.state = *to;
                    if let Some(at) = finished_at {
                        record.finished_at_millis = Some(at);
                    }
                    if *to == TrialState::Running {
                        // Ownership moves with the transition into `Running`:
                        // whoever started (or restarted, after a fail-over)
                        // the trial owns it.
                        record.worker = Some(worker);
                    }
                })
            }
            Op::ParamsBatch { trial, params } => self.apply_params(*trial, params),
            Op::Report {
                trial,
                step,
                values,
            } => {
                let values = JsonF64::unwrap_all(values);
                self.edit(*trial, |record| {
                    // A repeated step overwrites in place, so the vector never
                    // grows twice for one step and an earlier step never moves
                    // behind a later one.
                    if let Some(slot) = record
                        .intermediates
                        .iter_mut()
                        .find(|(existing, _)| existing == step)
                    {
                        slot.1 = values;
                    } else {
                        record.intermediates.push((*step, values));
                    }
                })
            }
            Op::SetValues { trial, values } => {
                validate_replayed_values(self, *trial, values.len())?;
                let values = JsonF64::unwrap_all(values);
                self.edit(*trial, |record| record.values = Some(values))
            }
            Op::SetError { trial, message } => {
                self.edit(*trial, |record| record.error = Some(message.clone()))
            }
            Op::Heartbeat { trial, at_millis } => {
                self.edit(*trial, |record| record.heartbeat_millis = Some(*at_millis))
            }
            Op::SetStudyUserAttr { study, key, value } => {
                self.apply_study_user_attr(*study, key, value)
            }
            Op::SetTrialUserAttr { trial, key, value } => {
                self.apply_trial_user_attr(*trial, key, value)
            }
            Op::PutState { scope, blob } => {
                if let Some(trial) = self.managed_trial_for_scope(scope) {
                    return Err(corrupt(&format!(
                        "ordinary put-state was recorded for lifecycle-managed {trial}"
                    )));
                }
                validate_state_owner(self, scope)?;
                if let Scope::Named(study, _) = scope
                    && is_reserved_finalization_scope(scope, *study)
                {
                    read_finalization_observation(*study, Some(blob))
                        .map_err(|error| corrupt(&format!("finalization claim state: {error}")))?;
                }
                self.states.insert(scope.clone(), blob.clone());
                Ok(())
            }
            Op::LifecycleReserve {
                study,
                trial,
                number,
                template,
                managed,
            } => self.apply_lifecycle_reserve(
                *study,
                *trial,
                *number,
                template.as_ref(),
                *managed,
                at,
            ),
            Op::LifecycleAbandon { trial, reason } => {
                self.apply_lifecycle_abandon(*trial, reason, at)
            }
            Op::LifecycleClaim {
                trial,
                from,
                worker,
                heartbeat_millis,
                epoch,
                heartbeat_seq,
                params,
                state,
            } => self.apply_lifecycle_claim(
                *trial,
                *from,
                *worker,
                *heartbeat_millis,
                *epoch,
                *heartbeat_seq,
                params,
                state.as_ref(),
            ),
            Op::LifecycleRenew {
                trial,
                worker,
                epoch,
                heartbeat_millis,
                heartbeat_seq,
            } => self.apply_lifecycle_renew(
                *trial,
                *worker,
                *epoch,
                *heartbeat_millis,
                *heartbeat_seq,
            ),
            Op::LifecycleFailStale {
                trial,
                observed_state,
                owner,
                epoch,
                heartbeat_millis,
                heartbeat_seq,
                now_millis,
                grace_millis,
                reason,
                intent,
            } => self.apply_lifecycle_fail_stale(
                *trial,
                *observed_state,
                *owner,
                *epoch,
                *heartbeat_millis,
                *heartbeat_seq,
                *now_millis,
                *grace_millis,
                reason,
                intent.as_ref(),
                at,
            ),
            Op::LifecycleFenced {
                trial,
                worker,
                epoch,
                mutation,
            } => self.apply_lifecycle_fenced(*trial, *worker, *epoch, mutation),
            Op::LifecycleTerminal {
                trial,
                worker,
                epoch,
                outcome,
                intent,
            } => {
                self.apply_lifecycle_terminal(*trial, *worker, *epoch, outcome, intent.as_ref(), at)
            }
            Op::OutboxAdvance {
                key,
                phase,
                sampler_state,
                scheduler_state,
                effects,
            } => {
                let key = self.resolve_outbox_key(*key)?;
                self.apply_outbox_advance(
                    key,
                    *phase,
                    sampler_state.as_ref(),
                    scheduler_state.as_ref(),
                    effects,
                )
            }
            Op::OutboxEffectComplete { key } => {
                let key = self.resolve_outbox_effect_key(*key)?;
                self.apply_outbox_effect_complete(key)
            }
            Op::OutboxReplacement {
                effect,
                study,
                trial,
                number,
                template,
                attempt,
                retry_of,
            } => {
                let effect = self.resolve_outbox_effect_key(*effect)?;
                self.apply_outbox_replacement(
                    effect,
                    *study,
                    *trial,
                    *number,
                    template.as_ref(),
                    *attempt,
                    *retry_of,
                    at,
                )
            }
            Op::LifecycleFinalizedState { trial, scope, blob } => {
                self.apply_lifecycle_finalized_state(*trial, scope, blob)
            }
        }
    }

    /// Applies a `create-study` op, checking the identity replay derives.
    fn apply_create_study(&mut self, study: StudyId, cfg: &StudyConfig) -> Result<()> {
        if study.get() != self.next_study {
            return Err(corrupt(&format!(
                "{study} was recorded where replay derives study#{}",
                self.next_study
            )));
        }
        self.next_study = study
            .get()
            .checked_add(1)
            .ok_or_else(|| overflow("study id"))?;
        self.studies.insert(
            study,
            StudyEntry {
                cfg: cfg.clone(),
                user_attrs: UserAttrs::new(),
                next_number: 0,
                seq: 0,
                trials: Vec::new(),
                updates: BTreeSet::new(),
                seen: BTreeMap::new(),
                constraint_arity: None,
            },
        );
        Ok(())
    }

    /// Applies a raw study user-attribute write.
    fn apply_study_user_attr(
        &mut self,
        study: StudyId,
        key: &str,
        value: &serde_json::Value,
    ) -> Result<()> {
        validate_user_attr_key(key)
            .map_err(|error| corrupt(&format!("study user attribute key: {error}")))?;
        self.studies
            .get_mut(&study)
            .ok_or_else(|| corrupt(&format!("user attribute for unknown study {study}")))?
            .user_attrs
            .insert(key.to_owned(), value.clone());
        Ok(())
    }

    /// Applies a raw unfinished-trial user-attribute write.
    fn apply_trial_user_attr(
        &mut self,
        trial: TrialId,
        key: &str,
        value: &serde_json::Value,
    ) -> Result<()> {
        validate_user_attr_key(key)
            .map_err(|error| corrupt(&format!("trial user attribute key: {error}")))?;
        if self.lifecycle.contains_key(&trial) {
            return Err(corrupt(&format!(
                "raw user attribute was recorded for lifecycle-managed {trial}"
            )));
        }
        let entry = self
            .trials
            .get(&trial)
            .ok_or_else(|| corrupt(&format!("user attribute for unknown {trial}")))?;
        if entry.trial.state.is_finished() {
            return Err(corrupt(&format!(
                "user attribute follows terminal state {:?} for {trial}",
                entry.trial.state
            )));
        }
        self.edit(trial, |record| {
            record.user_attrs.insert(key.to_owned(), value.clone());
        })
    }

    /// Applies the atomic lifecycle reservation/create op.
    fn apply_lifecycle_reserve(
        &mut self,
        study: StudyId,
        id: TrialId,
        number: TrialNumber,
        template: Option<&TrialTemplateRepr>,
        managed: bool,
        at: u64,
    ) -> Result<()> {
        if !managed {
            return Err(corrupt("lifecycle reserve is missing its managed marker"));
        }
        if self.lifecycle.contains_key(&id) {
            return Err(corrupt(&format!("lifecycle reserve repeats {id}")));
        }
        self.apply_create_trial(study, id, number, template, at, None)?;
        self.lifecycle.insert(
            id,
            LifecycleEntry {
                managed,
                owner: None,
                epoch: 0,
                heartbeat_seq: 0,
            },
        );
        Ok(())
    }

    /// Applies a conditional reservation abandonment.
    fn apply_lifecycle_abandon(&mut self, trial: TrialId, reason: &str, at: u64) -> Result<()> {
        let life = self.lifecycle_entry(trial)?;
        let current = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        if current.trial.state != TrialState::Waiting || life.owner.is_some() {
            return Err(corrupt(&format!(
                "abandon applied to non-reservation {trial}"
            )));
        }
        let next_seq = self.next_seq_for(trial)?;
        let mut updated = current.trial.clone();
        updated.error = Some(reason.to_owned());
        updated.state = TrialState::Failed;
        updated.finished_at_millis = Some(at);
        self.commit_trial_at(trial, updated, next_seq)
    }

    /// Applies the claim, including parameters, state, owner and heartbeat in
    /// one study sequence change.
    #[allow(
        clippy::too_many_arguments,
        reason = "the replay shape mirrors the single durable claim operation"
    )]
    fn apply_lifecycle_claim(
        &mut self,
        trial: TrialId,
        from: TrialState,
        worker: WorkerId,
        heartbeat_millis: u64,
        epoch: u64,
        heartbeat_seq: u64,
        params: &[ParamEntry],
        state: Option<&LifecycleStateWrite>,
    ) -> Result<()> {
        let life = self.lifecycle_entry(trial)?;
        let current = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        if current.trial.state != from
            || !matches!(from, TrialState::Waiting | TrialState::Paused)
            || life.owner.is_some()
        {
            return Err(corrupt(&format!("claim applied to non-claimable {trial}")));
        }
        let params_for_plan = Self::params_from_repr(params);
        let state_for_plan = state.map(|state| (state.scope.clone(), state.blob.clone()));
        let states = state.map_or_else(BTreeMap::new, |state| {
            self.lifecycle_states([state.scope.clone()])
        });
        let target = if from == TrialState::Waiting {
            ClaimTarget::Reservation(TrialReservation::new(trial))
        } else {
            ClaimTarget::Paused(trial)
        };
        let mut claim =
            ClaimRequest::new(target, worker, heartbeat_millis).with_params(params_for_plan);
        if let Some((scope, blob)) = state_for_plan {
            claim = claim.with_state(scope, blob);
        }
        let plan = {
            let facts = self.lifecycle_facts(trial, &states, None, &[])?;
            plan_lifecycle(&facts, LifecycleRequest::Claim(&claim))?
        };
        let LifecyclePlan::Claim {
            epoch: planned_epoch,
            heartbeat_seq: planned_heartbeat_seq,
            ..
        } = plan
        else {
            return Err(Error::Storage("claim planner returned wrong plan".into()));
        };
        if epoch != planned_epoch || heartbeat_seq != planned_heartbeat_seq {
            return Err(corrupt(&format!(
                "claim epoch metadata for {trial} is inconsistent"
            )));
        }
        let study_id = current.study;
        let study = self
            .studies
            .get(&study_id)
            .ok_or_else(|| no_study(study_id))?;
        let next_seq = self.next_seq_for(trial)?;
        let mut updated = current.trial.clone();
        let mut seen = study.seen.clone();
        apply_param_entries(&mut updated, &mut seen, params);
        updated.state = TrialState::Running;
        updated.worker = Some(worker);
        updated.heartbeat_millis = Some(heartbeat_millis);

        self.studies
            .get_mut(&study_id)
            .ok_or_else(|| no_study(study_id))?
            .seen = seen;
        if let Some(state) = state {
            self.states.insert(state.scope.clone(), state.blob.clone());
        }
        let lifecycle = self
            .lifecycle
            .get_mut(&trial)
            .ok_or_else(|| unsupported("claim"))?;
        lifecycle.owner = Some(worker);
        lifecycle.epoch = epoch;
        lifecycle.heartbeat_seq = heartbeat_seq;
        self.commit_trial_at(trial, updated, next_seq)
    }

    /// Applies a heartbeat renewal and its sequence number.
    fn apply_lifecycle_renew(
        &mut self,
        trial: TrialId,
        worker: WorkerId,
        epoch: u64,
        heartbeat_millis: u64,
        heartbeat_seq: u64,
    ) -> Result<()> {
        let life = self.lifecycle_entry(trial)?;
        let current = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        let expected_seq = life
            .heartbeat_seq
            .checked_add(1)
            .ok_or_else(|| overflow("heartbeat sequence"))?;
        if current.trial.state != TrialState::Running
            || life.owner != Some(worker)
            || life.epoch != epoch
            || heartbeat_seq != expected_seq
        {
            return Err(corrupt(&format!("renew fence for {trial} is inconsistent")));
        }
        let next_seq = self.next_seq_for(trial)?;
        let mut updated = current.trial.clone();
        updated.heartbeat_millis = Some(heartbeat_millis);
        self.lifecycle
            .get_mut(&trial)
            .ok_or_else(|| unsupported("renew"))?
            .heartbeat_seq = heartbeat_seq;
        self.commit_trial_at(trial, updated, next_seq)
    }

    /// Applies stale failure only when every observed lease field still
    /// matches and the supplied observation is stale.
    #[allow(
        clippy::too_many_arguments,
        reason = "the replay shape mirrors the full conditional stale observation"
    )]
    fn apply_lifecycle_fail_stale(
        &mut self,
        trial: TrialId,
        observed_state: TrialState,
        owner: Option<WorkerId>,
        epoch: u64,
        heartbeat_millis: Option<u64>,
        heartbeat_seq: u64,
        now_millis: u64,
        grace_millis: u64,
        reason: &str,
        intent: Option<&FinalizationIntent>,
        at: u64,
    ) -> Result<()> {
        let effective_intent = intent.cloned().unwrap_or_default();
        let current = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        let mut scopes = Vec::new();
        if effective_intent.sampler_state.is_some() {
            scopes.push(Scope::Sampler(current.study));
        }
        if effective_intent.scheduler_state.is_some() {
            scopes.push(Scope::Scheduler(current.study));
        }
        let states = self.lifecycle_states(scopes);
        let targets = self.lifecycle_effect_targets(&effective_intent.effects);
        let existing_outbox = owner
            .map(|owner| OutboxKey::new(trial, owner, epoch))
            .and_then(|key| self.outboxes.get(&key).cloned());
        let observation = LeaseObservation::from_parts(
            trial,
            observed_state,
            owner,
            epoch,
            heartbeat_millis,
            heartbeat_seq,
        );
        let stale_request = FailStaleRequest::new(observation, now_millis, grace_millis, reason)
            .with_intent(effective_intent.clone());
        let plan = {
            let facts = self.lifecycle_facts(trial, &states, existing_outbox.as_ref(), &targets)?;
            plan_lifecycle(&facts, LifecycleRequest::FailStale(&stale_request))?
        };
        let planned_key = match plan {
            LifecyclePlan::StaleWon { key } => key,
            LifecyclePlan::StaleRaceLost => {
                return Err(corrupt(&format!(
                    "stale failure fence for {trial} is inconsistent"
                )));
            }
            _ => return Err(corrupt("stale replay planner returned wrong plan")),
        };
        if Some(planned_key.worker()) != owner || planned_key.epoch() != epoch {
            return Err(corrupt(&format!(
                "stale failure key for {trial} is inconsistent"
            )));
        }
        let owner = owner.ok_or_else(|| corrupt("stale failure has no owner"))?;
        let next_seq = self.next_seq_for(trial)?;
        let study_id = current.study;
        let mut updated = current.trial.clone();
        updated.error = Some(reason.to_owned());
        updated.state = TrialState::Failed;
        updated.finished_at_millis = Some(at);
        if let Some(intent) = intent {
            if let Some(state) = &intent.sampler_state {
                self.states.insert(Scope::Sampler(study_id), state.clone());
            }
            if let Some(state) = &intent.scheduler_state {
                self.states
                    .insert(Scope::Scheduler(study_id), state.clone());
            }
        }
        self.lifecycle
            .get_mut(&trial)
            .ok_or_else(|| unsupported("fail_stale"))?
            .owner = None;
        self.commit_trial_at(trial, updated, next_seq)?;
        if let Some(intent) = intent {
            let key = OutboxKey::new(trial, owner, epoch);
            self.outboxes.insert(
                key,
                OutboxRecord {
                    key,
                    terminal: TerminalOutcome::Failed(reason.to_owned()),
                    phase: OutboxPhase::Initial,
                    intent: intent.clone(),
                    completed_effects: Vec::new(),
                },
            );
        }
        Ok(())
    }

    /// Applies one fenced mutation, including any state blob, as one trial
    /// sequence change.
    #[allow(
        clippy::too_many_lines,
        reason = "all fenced mutation variants must share one ownership check and one sequence commit"
    )]
    fn apply_lifecycle_fenced(
        &mut self,
        trial: TrialId,
        worker: WorkerId,
        epoch: u64,
        mutation: &FencedMutationOp,
    ) -> Result<()> {
        let current = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        let study_id = current.study;
        let mutation_for_plan = match mutation {
            FencedMutationOp::WriteParams { params } => {
                FencedMutation::WriteParams(Self::params_from_repr(params))
            }
            FencedMutationOp::Report { step, values } => FencedMutation::Report {
                step: *step,
                values: JsonF64::unwrap_all(values),
            },
            FencedMutationOp::SetUserAttr { key, value } => FencedMutation::SetUserAttr {
                key: key.clone(),
                value: value.clone(),
            },
            FencedMutationOp::PutState { state } => FencedMutation::PutState {
                scope: state.scope.clone(),
                blob: state.blob.clone(),
            },
            FencedMutationOp::PutConstraints { state, arity } => FencedMutation::PutConstraints {
                scope: state.scope.clone(),
                blob: state.blob.clone(),
                arity: *arity,
            },
            FencedMutationOp::Pause => FencedMutation::Pause,
            FencedMutationOp::PauseWithState {
                sampler_state,
                scheduler_state,
            } => FencedMutation::PauseWithState {
                sampler_state: sampler_state.clone(),
                scheduler_state: scheduler_state.clone(),
            },
        };
        let scopes = match &mutation_for_plan {
            FencedMutation::PutState { scope, .. }
            | FencedMutation::PutConstraints { scope, .. } => vec![scope.clone()],
            FencedMutation::PauseWithState {
                sampler_state,
                scheduler_state,
            } => {
                let mut scopes = Vec::new();
                if sampler_state.is_some() {
                    scopes.push(Scope::Sampler(study_id));
                }
                if scheduler_state.is_some() {
                    scopes.push(Scope::Scheduler(study_id));
                }
                scopes
            }
            FencedMutation::WriteParams(_)
            | FencedMutation::Report { .. }
            | FencedMutation::SetUserAttr { .. }
            | FencedMutation::Pause => Vec::new(),
        };
        let states = self.lifecycle_states(scopes);
        let fenced_request = FencedMutationRequest::new(
            TrialOwnerToken::new(trial, worker, epoch),
            mutation_for_plan,
        );
        let (pause, planned_constraint_arity) = {
            let facts = self.lifecycle_facts(trial, &states, None, &[])?;
            let plan = plan_lifecycle(&facts, LifecycleRequest::Fenced(&fenced_request))?;
            let LifecyclePlan::Fenced {
                pause,
                constraint_arity,
            } = plan
            else {
                return Err(Error::Storage("fenced planner returned wrong plan".into()));
            };
            (pause, constraint_arity)
        };
        let study = self
            .studies
            .get(&study_id)
            .ok_or_else(|| no_study(study_id))?;
        let mut updated = current.trial.clone();
        let mut seen = study.seen.clone();
        let constraint_arity = planned_constraint_arity;
        let mut state_write = None;
        let mut seam_state = None;
        let applied_pause = match mutation {
            FencedMutationOp::WriteParams { params } => {
                apply_param_entries(&mut updated, &mut seen, params);
                false
            }
            FencedMutationOp::Report { step, values } => {
                let values = JsonF64::unwrap_all(values);
                if let Some(slot) = updated
                    .intermediates
                    .iter_mut()
                    .find(|(existing, _)| existing == step)
                {
                    slot.1 = values;
                } else {
                    updated.intermediates.push((*step, values));
                }
                false
            }
            FencedMutationOp::SetUserAttr { key, value } => {
                updated.user_attrs.insert(key.clone(), value.clone());
                false
            }
            FencedMutationOp::PutState { state } => {
                state_write = Some(state.clone());
                false
            }
            FencedMutationOp::PutConstraints { state, arity } => {
                debug_assert_eq!(constraint_arity, Some(*arity));
                state_write = Some(state.clone());
                false
            }
            FencedMutationOp::Pause => {
                updated.state = TrialState::Paused;
                true
            }
            FencedMutationOp::PauseWithState {
                sampler_state,
                scheduler_state,
            } => {
                seam_state = Some((sampler_state.clone(), scheduler_state.clone()));
                updated.state = TrialState::Paused;
                true
            }
        };
        let next_seq = self.next_seq_for(trial)?;
        self.studies
            .get_mut(&study_id)
            .ok_or_else(|| no_study(study_id))?
            .seen = seen;
        self.studies
            .get_mut(&study_id)
            .ok_or_else(|| no_study(study_id))?
            .constraint_arity = constraint_arity;
        if let Some(state) = state_write {
            self.states.insert(state.scope, state.blob);
        }
        if let Some((sampler_state, scheduler_state)) = seam_state {
            if let Some(state) = sampler_state {
                self.states.insert(Scope::Sampler(study_id), state);
            }
            if let Some(state) = scheduler_state {
                self.states.insert(Scope::Scheduler(study_id), state);
            }
        }
        debug_assert_eq!(pause, applied_pause);
        if applied_pause {
            self.lifecycle
                .get_mut(&trial)
                .ok_or_else(|| unsupported("pause"))?
                .owner = None;
        }
        self.commit_trial_at(trial, updated, next_seq)
    }

    /// Applies one outbox phase advance, replacing seam state and appending
    /// newly discovered effects before moving the durable cursor.
    fn apply_outbox_advance(
        &mut self,
        key: OutboxKey,
        phase: OutboxPhase,
        sampler_state: Option<&StateBlob>,
        scheduler_state: Option<&StateBlob>,
        effects: &[OutboxEffectIntent],
    ) -> Result<()> {
        let record = self
            .outboxes
            .get(&key)
            .cloned()
            .ok_or_else(|| corrupt(&format!("advance unknown outbox {key:?}")))?;
        let trial = self
            .trials
            .get(&key.trial_id())
            .ok_or_else(|| no_trial(key.trial_id()))?;
        let study_id = trial.study;
        let mut scopes = Vec::new();
        if sampler_state.is_some() {
            scopes.push(Scope::Sampler(study_id));
        }
        if scheduler_state.is_some() {
            scopes.push(Scope::Scheduler(study_id));
        }
        let states = self.lifecycle_states(scopes);
        let targets = self.lifecycle_effect_targets(effects);
        let advance = OutboxAdvanceRequest {
            key,
            phase,
            sampler_state: sampler_state.cloned(),
            scheduler_state: scheduler_state.cloned(),
            effects: effects.to_vec(),
        };
        let (planned_phase, changed) = {
            let facts = self.lifecycle_facts(key.trial_id(), &states, Some(&record), &targets)?;
            let plan = plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&advance))?;
            let LifecyclePlan::AdvanceOutbox { phase, changed } = plan else {
                return Err(Error::Storage("outbox planner returned wrong plan".into()));
            };
            (phase, changed)
        };
        if !changed {
            return Ok(());
        }
        let mut record = record;
        for effect in effects {
            if !record
                .intent
                .effects
                .iter()
                .any(|candidate| candidate.id == effect.id)
            {
                record.intent.effects.push(effect.clone());
            }
        }
        if let Some(state) = sampler_state {
            self.states.insert(Scope::Sampler(study_id), state.clone());
            record.intent.sampler_state = Some(state.clone());
        }
        if let Some(state) = scheduler_state {
            self.states
                .insert(Scope::Scheduler(study_id), state.clone());
            record.intent.scheduler_state = Some(state.clone());
        }
        record.phase = planned_phase;
        self.outboxes.insert(key, record);
        Ok(())
    }

    /// Applies an externally acknowledged effect idempotently.
    fn apply_outbox_effect_complete(&mut self, key: OutboxEffectKey) -> Result<()> {
        let record = self
            .outboxes
            .get(&key.outbox())
            .cloned()
            .ok_or_else(|| corrupt(&format!("complete unknown outbox {key:?}")))?;
        let effect = record
            .intent
            .effects
            .iter()
            .find(|effect| effect.id == key.effect_id())
            .ok_or_else(|| corrupt("complete unknown outbox effect"))?;
        if record.completed_effects.contains(&key) {
            return Ok(());
        }
        if matches!(effect.effect, OutboxEffect::CreateReplacement(_))
            && !self.replacement_effects.contains_key(&key)
        {
            return Err(corrupt(
                "replacement effect completed without a replacement result",
            ));
        }
        self.outboxes
            .get_mut(&key.outbox())
            .ok_or_else(|| corrupt("complete outbox disappeared"))?
            .completed_effects
            .push(key);
        Ok(())
    }

    /// Applies replacement creation and its effect acknowledgement in one
    /// replay step.
    #[allow(
        clippy::too_many_arguments,
        reason = "the durable replacement record carries identity and lineage"
    )]
    fn apply_outbox_replacement(
        &mut self,
        effect_key: OutboxEffectKey,
        study: StudyId,
        trial: TrialId,
        number: TrialNumber,
        template: Option<&TrialTemplateRepr>,
        attempt: u32,
        retry_of: Option<TrialId>,
        at: u64,
    ) -> Result<()> {
        if self.replacement_effects.contains_key(&effect_key) {
            return Err(corrupt("replacement effect is recorded twice"));
        }
        let record = self
            .outboxes
            .get(&effect_key.outbox())
            .cloned()
            .ok_or_else(|| corrupt("replacement references unknown outbox"))?;
        let effect = record
            .intent
            .effects
            .iter()
            .find(|effect| effect.id == effect_key.effect_id())
            .ok_or_else(|| corrupt("replacement references unknown effect"))?;
        let OutboxEffect::CreateReplacement(replacement) = &effect.effect else {
            return Err(corrupt(
                "replacement op references a non-replacement effect",
            ));
        };
        if record.completed_effects.contains(&effect_key) {
            return Err(corrupt("replacement effect was already complete"));
        }
        let source = self
            .trials
            .get(&effect_key.outbox().trial_id())
            .ok_or_else(|| no_trial(effect_key.outbox().trial_id()))?;
        let next_scope =
            crate::storage::replacement_scope(source.study, TrialId::new(self.next_trial));
        let states = self.lifecycle_states([next_scope]);
        let targets = self.lifecycle_effect_targets(&record.intent.effects);
        let plan = {
            let facts = self.lifecycle_facts(
                effect_key.outbox().trial_id(),
                &states,
                Some(&record),
                &targets,
            )?;
            plan_lifecycle(&facts, LifecycleRequest::CreateReplacement(effect_key))?
        };
        let (planned_trial, planned_number, planned_metadata) = match plan {
            LifecyclePlan::CreateReplacement {
                trial,
                number,
                metadata,
            } => (trial, number, metadata),
            LifecyclePlan::ReplacementExhausted => {
                return Err(corrupt("replacement budget was exhausted during replay"));
            }
            _ => return Err(corrupt("replacement replay planner returned wrong plan")),
        };
        if replacement.attempt != attempt
            || replacement.retry_of != retry_of
            || template != Some(&TrialTemplateRepr::from(&replacement.template))
        {
            return Err(corrupt("replacement payload differs from its intent"));
        }
        if source.study != study
            || replacement
                .retry_of
                .is_some_and(|retry_source| retry_source != effect_key.outbox().trial_id())
        {
            return Err(corrupt(
                "replacement source study or lineage is inconsistent",
            ));
        }
        let scope = crate::storage::replacement_scope(study, trial);
        if trial != planned_trial
            || number != TrialNumber::new(planned_number)
            || planned_metadata
                != StateBlob::new(
                    crate::storage::REPLACEMENT_BLOB_KIND,
                    crate::storage::REPLACEMENT_BLOB_VERSION,
                    serde_json::json!({"attempt": attempt, "retry_of": retry_of}),
                )
        {
            return Err(corrupt(
                "replacement identity is inconsistent with lifecycle state",
            ));
        }
        let state = planned_metadata;
        self.apply_lifecycle_reserve(study, trial, number, template, true, at)?;
        self.trials
            .get_mut(&trial)
            .ok_or_else(|| corrupt("replacement trial disappeared"))?
            .trial
            .retries = attempt;
        self.states.insert(scope, state);
        self.replacement_effects
            .insert(effect_key, TrialReservation::new(trial));
        self.outboxes
            .get_mut(&effect_key.outbox())
            .ok_or_else(|| corrupt("replacement outbox disappeared"))?
            .completed_effects
            .push(effect_key);
        Ok(())
    }

    /// Applies a post-terminal, trial-scoped state replacement.
    fn apply_lifecycle_finalized_state(
        &mut self,
        trial: TrialId,
        scope: &Scope,
        blob: &StateBlob,
    ) -> Result<()> {
        let states = self.lifecycle_states([scope.clone()]);
        let request =
            crate::storage::FinalizedStateRequest::new(trial, scope.clone(), blob.clone());
        let facts = self.lifecycle_facts(trial, &states, None, &[])?;
        let plan = plan_lifecycle(&facts, LifecycleRequest::FinalizedState(&request))?;
        debug_assert!(matches!(plan, LifecyclePlan::FinalizedState));
        self.states.insert(scope.clone(), blob.clone());
        Ok(())
    }

    /// Applies one terminal outcome, including values/error/state and owner
    /// release, as one durable operation.
    fn apply_lifecycle_terminal(
        &mut self,
        trial: TrialId,
        worker: WorkerId,
        epoch: u64,
        outcome: &TerminalOutcomeOp,
        intent: Option<&FinalizationIntent>,
        at: u64,
    ) -> Result<()> {
        let current = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        let study_id = current.study;
        let terminal_outcome = match outcome {
            TerminalOutcomeOp::Complete { values } => {
                TerminalOutcome::Complete(JsonF64::unwrap_all(values))
            }
            TerminalOutcomeOp::Pruned => TerminalOutcome::Pruned,
            TerminalOutcomeOp::Failed { reason } => TerminalOutcome::Failed(reason.clone()),
        };
        let effective_intent = intent.cloned().unwrap_or_default();
        let expected_key = OutboxKey::new(trial, worker, epoch);
        let existing_outbox = self.outboxes.get(&expected_key).cloned();
        let targets = self.lifecycle_effect_targets(&effective_intent.effects);
        let mut scopes = Vec::new();
        if effective_intent.sampler_state.is_some() {
            scopes.push(Scope::Sampler(study_id));
        }
        if effective_intent.scheduler_state.is_some() {
            scopes.push(Scope::Scheduler(study_id));
        }
        let states = self.lifecycle_states(scopes);
        let terminal_request = TerminalRequest::new(
            TrialOwnerToken::new(trial, worker, epoch),
            terminal_outcome.clone(),
        );
        let plan = {
            let facts = self.lifecycle_facts(trial, &states, existing_outbox.as_ref(), &targets)?;
            plan_lifecycle(
                &facts,
                LifecycleRequest::Terminal {
                    request: &terminal_request,
                    intent: &effective_intent,
                },
            )?
        };
        let LifecyclePlan::Terminal { key } = plan else {
            return Err(Error::Storage(
                "terminal planner returned wrong plan".into(),
            ));
        };
        if key != expected_key {
            return Err(corrupt(&format!(
                "terminal key for {trial} is inconsistent"
            )));
        }
        let mut updated = current.trial.clone();
        match &terminal_outcome {
            TerminalOutcome::Complete(values) => {
                updated.values = Some(values.clone());
                updated.state = TrialState::Complete;
            }
            TerminalOutcome::Pruned => {
                updated.state = TrialState::Pruned;
            }
            TerminalOutcome::Failed(reason) => {
                updated.error = Some(reason.clone());
                updated.state = TrialState::Failed;
            }
        }
        updated.finished_at_millis = Some(at);
        let next_seq = self.next_seq_for(trial)?;
        if let Some(intent) = intent {
            if let Some(state) = &intent.sampler_state {
                self.states.insert(Scope::Sampler(study_id), state.clone());
            }
            if let Some(state) = &intent.scheduler_state {
                self.states
                    .insert(Scope::Scheduler(study_id), state.clone());
            }
        }
        self.lifecycle
            .get_mut(&trial)
            .ok_or_else(|| unsupported("terminal"))?
            .owner = None;
        self.commit_trial_at(trial, updated, next_seq)?;
        if let Some(intent) = intent {
            self.outboxes.insert(
                key,
                OutboxRecord {
                    key,
                    terminal: terminal_outcome,
                    phase: OutboxPhase::Initial,
                    intent: intent.clone(),
                    completed_effects: Vec::new(),
                },
            );
        }
        Ok(())
    }

    /// Commits a prepared trial snapshot and one study-local sequence number.
    fn commit_trial_at(&mut self, trial: TrialId, updated: FrozenTrial, seq: u64) -> Result<()> {
        let study_id = self
            .trials
            .get(&trial)
            .map(|entry| entry.study)
            .ok_or_else(|| no_trial(trial))?;
        let entry = self.trials.get_mut(&trial).ok_or_else(|| no_trial(trial))?;
        let study = self
            .studies
            .get_mut(&study_id)
            .ok_or_else(|| no_study(study_id))?;
        study.updates.remove(&(entry.seq, trial));
        study.updates.insert((seq, trial));
        entry.trial = updated;
        entry.seq = seq;
        study.seq = seq;
        Ok(())
    }

    /// Applies a `create-trial` op, checking both identities replay derives.
    fn apply_create_trial(
        &mut self,
        study: StudyId,
        id: TrialId,
        number: TrialNumber,
        template: Option<&TrialTemplateRepr>,
        at: u64,
        worker: Option<WorkerId>,
    ) -> Result<()> {
        if id.get() != self.next_trial {
            return Err(corrupt(&format!(
                "{id} was recorded where replay derives trial#{}",
                self.next_trial
            )));
        }
        let entry = self
            .studies
            .get_mut(&study)
            .ok_or_else(|| corrupt(&format!("{id} belongs to unknown {study}")))?;
        if number.get() != entry.next_number {
            return Err(corrupt(&format!(
                "{id} was recorded as {number} where replay derives trial-number#{}",
                entry.next_number
            )));
        }
        let next_number = number
            .get()
            .checked_add(1)
            .ok_or_else(|| overflow("trial number"))?;
        let seq = entry
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;
        let next_trial = id
            .get()
            .checked_add(1)
            .ok_or_else(|| overflow("trial id"))?;

        let mut trial = FrozenTrial::new(id, number, study, at);
        if let Some(template) = template {
            // The fixed parameters of an enqueued (or forked) trial are known
            // before sampling; their distributions are not, so they are not
            // recorded here and do not enter the compatibility gate until a
            // `write_params` supplies them.
            trial.params = assignment_from_repr(&template.fixed);
            trial.parent = template.parent;
        }
        trial.worker = worker;

        entry.next_number = next_number;
        entry.seq = seq;
        entry.trials.push(id);
        entry.updates.insert((seq, id));
        self.next_trial = next_trial;
        self.trials.insert(id, TrialEntry { study, seq, trial });
        Ok(())
    }

    /// Applies a validated parameter batch.
    fn apply_params(&mut self, trial: TrialId, params: &[ParamEntry]) -> Result<()> {
        let entry = self
            .trials
            .get_mut(&trial)
            .ok_or_else(|| corrupt(&format!("params for unknown {trial}")))?;
        let study = self
            .studies
            .get_mut(&entry.study)
            .ok_or_else(|| corrupt(&format!("{trial} belongs to unknown {}", entry.study)))?;
        let seq = study
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;

        for param in params {
            entry
                .trial
                .params
                .insert(param.name.clone(), ParamValue::from(param.value));
            entry
                .trial
                .distributions
                .insert(param.name.clone(), param.dist.clone());
            study
                .seen
                .entry(param.name.clone())
                .or_insert_with(|| param.dist.clone());
        }

        study.updates.remove(&(entry.seq, trial));
        study.updates.insert((seq, trial));
        study.seq = seq;
        entry.seq = seq;
        Ok(())
    }

    /// Applies a single-trial edit and bumps the study's sequence number once.
    fn edit<F>(&mut self, trial: TrialId, edit: F) -> Result<()>
    where
        F: FnOnce(&mut FrozenTrial),
    {
        let entry = self
            .trials
            .get_mut(&trial)
            .ok_or_else(|| corrupt(&format!("a write against unknown {trial}")))?;
        let study = self
            .studies
            .get_mut(&entry.study)
            .ok_or_else(|| corrupt(&format!("{trial} belongs to unknown {}", entry.study)))?;
        let seq = study
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;
        edit(&mut entry.trial);
        study.updates.remove(&(entry.seq, trial));
        study.updates.insert((seq, trial));
        study.seq = seq;
        entry.seq = seq;
        Ok(())
    }

    // ------------------------------------------------------------ snapshot

    /// The whole state, in its serializable form.
    pub(super) fn to_repr(&self) -> StateRepr {
        StateRepr {
            studies: self
                .studies
                .iter()
                .map(|(id, entry)| StudyRepr {
                    id: *id,
                    cfg: entry.cfg.clone(),
                    user_attrs: entry.user_attrs.clone(),
                    next_number: entry.next_number,
                    seq: entry.seq,
                    trials: entry.trials.clone(),
                    seen: entry.seen.clone(),
                    constraint_arity: entry.constraint_arity,
                })
                .collect(),
            trials: self
                .trials
                .iter()
                .map(|(id, entry)| TrialEntryRepr {
                    id: *id,
                    study: entry.study,
                    seq: entry.seq,
                    trial: TrialRepr::from(&entry.trial),
                })
                .collect(),
            states: self
                .states
                .iter()
                .map(|(scope, blob)| (scope.clone(), blob.clone()))
                .collect(),
            lifecycle: self
                .lifecycle
                .iter()
                .map(|(trial, entry)| LifecycleRepr {
                    trial: *trial,
                    managed: entry.managed,
                    owner: entry.owner,
                    epoch: entry.epoch,
                    heartbeat_seq: entry.heartbeat_seq,
                })
                .collect(),
            outboxes: self.outboxes.values().cloned().collect(),
            replacement_effects: self
                .replacement_effects
                .iter()
                .map(|(effect, reservation)| ReplacementRepr {
                    effect: *effect,
                    trial: reservation.trial_id(),
                })
                .collect(),
            next_study: self.next_study,
            next_trial: self.next_trial,
        }
    }

    /// Validates the semantic invariants a snapshot must preserve before it
    /// can seed replay. A snapshot is an optimization, but once accepted it
    /// replaces the log prefix, so syntactic JSON/schema validation alone is
    /// not enough.
    #[allow(
        clippy::too_many_lines,
        reason = "snapshot validation keeps the persisted identity and ownership invariants together"
    )]
    fn validate_snapshot_repr(repr: &StateRepr) -> Result<()> {
        let mut studies = BTreeMap::new();
        for (index, study) in repr.studies.iter().enumerate() {
            let expected = u64::try_from(index)
                .map_err(|_| corrupt("snapshot study index does not fit in u64"))?;
            if study.id.get() != expected {
                return Err(corrupt(&format!(
                    "snapshot study identity {} does not match replay-derived study#{expected}",
                    study.id
                )));
            }
            if studies.insert(study.id, study).is_some() {
                return Err(corrupt(&format!(
                    "snapshot repeats study identity {}",
                    study.id
                )));
            }
            for key in study.user_attrs.keys() {
                validate_user_attr_key(key).map_err(|error| {
                    corrupt(&format!("snapshot study user attribute key: {error}"))
                })?;
            }
            let expected_next = u64::try_from(study.trials.len())
                .map_err(|_| corrupt("snapshot trial count does not fit in u64"))?;
            if study.next_number != expected_next {
                return Err(corrupt(&format!(
                    "snapshot {study_id} derives next trial number {}, recorded {}",
                    expected_next,
                    study.next_number,
                    study_id = study.id
                )));
            }
        }
        let expected_next_study = u64::try_from(repr.studies.len())
            .map_err(|_| corrupt("snapshot study count does not fit in u64"))?;
        if repr.next_study != expected_next_study {
            return Err(corrupt(&format!(
                "snapshot next study identity {} does not match {expected_next_study}",
                repr.next_study
            )));
        }

        let mut trials = BTreeMap::new();
        for (index, entry) in repr.trials.iter().enumerate() {
            let expected = u64::try_from(index)
                .map_err(|_| corrupt("snapshot trial index does not fit in u64"))?;
            if entry.id.get() != expected {
                return Err(corrupt(&format!(
                    "snapshot trial identity {} does not match replay-derived trial#{expected}",
                    entry.id
                )));
            }
            if entry.id != entry.trial.id {
                return Err(corrupt(&format!(
                    "snapshot trial entry {} contains record identity {}",
                    entry.id, entry.trial.id
                )));
            }
            if entry.study != entry.trial.study {
                return Err(corrupt(&format!(
                    "snapshot trial {trial} has entry owner {entry_study} but record owner {record_study}",
                    trial = entry.id,
                    entry_study = entry.study,
                    record_study = entry.trial.study
                )));
            }
            let study = studies.get(&entry.study).copied().ok_or_else(|| {
                corrupt(&format!(
                    "snapshot trial {} belongs to unknown study {}",
                    entry.id, entry.study
                ))
            })?;
            for key in entry.trial.user_attrs.keys() {
                validate_user_attr_key(key).map_err(|error| {
                    corrupt(&format!("snapshot trial user attribute key: {error}"))
                })?;
            }
            if entry.seq > study.seq {
                return Err(corrupt(&format!(
                    "snapshot trial {} has sequence {} beyond study sequence {}",
                    entry.id, entry.seq, study.seq
                )));
            }
            if let Some(values) = &entry.trial.values {
                let expected_values = study.cfg.directions().len();
                if values.len() != expected_values {
                    return Err(corrupt(&format!(
                        "snapshot trial {} has {} final value(s), study declares {expected_values}",
                        entry.id,
                        values.len()
                    )));
                }
            }
            if trials.insert(entry.id, entry).is_some() {
                return Err(corrupt(&format!(
                    "snapshot repeats trial identity {}",
                    entry.id
                )));
            }
        }
        let expected_next_trial = u64::try_from(repr.trials.len())
            .map_err(|_| corrupt("snapshot trial count does not fit in u64"))?;
        if repr.next_trial != expected_next_trial {
            return Err(corrupt(&format!(
                "snapshot next trial identity {} does not match {expected_next_trial}",
                repr.next_trial
            )));
        }

        for study in &repr.studies {
            let mut listed = BTreeSet::new();
            for (number, trial_id) in study.trials.iter().enumerate() {
                if !listed.insert(*trial_id) {
                    return Err(corrupt(&format!(
                        "snapshot study {} repeats trial {}",
                        study.id, trial_id
                    )));
                }
                let trial = trials.get(trial_id).copied().ok_or_else(|| {
                    corrupt(&format!(
                        "snapshot study {} references missing trial {}",
                        study.id, trial_id
                    ))
                })?;
                let expected_number = u64::try_from(number)
                    .map_err(|_| corrupt("snapshot trial number does not fit in u64"))?;
                if trial.study != study.id || trial.trial.number.get() != expected_number {
                    return Err(corrupt(&format!(
                        "snapshot study {} has foreign or misnumbered trial {}",
                        study.id, trial_id
                    )));
                }
            }
        }
        for entry in &repr.trials {
            let study = studies.get(&entry.study).copied().ok_or_else(|| {
                corrupt(&format!(
                    "snapshot trial {} belongs to unknown study {}",
                    entry.id, entry.study
                ))
            })?;
            if !study.trials.contains(&entry.id) {
                return Err(corrupt(&format!(
                    "snapshot trial {} is not listed by owning study {}",
                    entry.id, entry.study
                )));
            }
        }

        for (scope, blob) in &repr.states {
            match scope {
                Scope::Study(study)
                | Scope::Sampler(study)
                | Scope::Scheduler(study)
                | Scope::Named(study, _) => {
                    if !studies.contains_key(study) {
                        return Err(corrupt(&format!(
                            "snapshot state scope {scope:?} references unknown study {study}"
                        )));
                    }
                    if is_reserved_finalization_scope(scope, *study) {
                        read_finalization_observation(*study, Some(blob)).map_err(|error| {
                            corrupt(&format!("snapshot finalization claim state: {error}"))
                        })?;
                    }
                }
                Scope::Trial(trial) => {
                    if !trials.contains_key(trial) {
                        return Err(corrupt(&format!(
                            "snapshot state scope {scope:?} references unknown trial {trial}"
                        )));
                    }
                }
            }
        }

        let mut lifecycle = BTreeSet::new();
        for entry in &repr.lifecycle {
            if !entry.managed {
                return Err(corrupt(&format!(
                    "snapshot lifecycle entry {} is missing its managed marker",
                    entry.trial
                )));
            }
            let trial = trials.get(&entry.trial).copied().ok_or_else(|| {
                corrupt(&format!(
                    "snapshot lifecycle entry references unknown trial {}",
                    entry.trial
                ))
            })?;
            if let Some(owner) = entry.owner
                && trial.trial.worker != Some(owner)
            {
                return Err(corrupt(&format!(
                    "snapshot lifecycle owner {owner} for {} disagrees with trial worker provenance {:?}",
                    entry.trial, trial.trial.worker
                )));
            }
            if !lifecycle.insert(entry.trial) {
                return Err(corrupt(&format!(
                    "snapshot repeats lifecycle entry for {}",
                    entry.trial
                )));
            }
        }

        // The finalization outbox, held to the rules the *log* path already
        // enforces. [`apply_outbox_replacement`](Self::apply_outbox_replacement)
        // refuses an unknown outbox, an unknown effect, a non-replacement
        // effect, an effect completed twice and a lineage that does not match
        // its source — every one of them a `corrupt`. A snapshot replaces the
        // log prefix it folds, so a snapshot that has not been held to the same
        // rules is a way to seed a state the writer could never have written,
        // and the outbox is the one region that had no snapshot-side checks at
        // all. Pre-outbox snapshots carry empty arrays, so every loop here is a
        // no-op for them.
        let mut outbox_slots = BTreeMap::new();
        for record in &repr.outboxes {
            let trial_id = record.key.trial_id();
            let trial = trials.get(&trial_id).copied().ok_or_else(|| {
                corrupt(&format!(
                    "snapshot outbox finalizes unknown trial {trial_id}"
                ))
            })?;
            if !lifecycle.contains(&trial_id) {
                return Err(corrupt(&format!(
                    "snapshot outbox finalizes {trial_id}, which carries no lifecycle entry"
                )));
            }
            // Slotted by trial and epoch rather than by the whole key, because
            // [`from_repr`](Self::from_repr) rewrites a legacy worker-`0` key to
            // the trial's own worker: two records differing only there would
            // collapse onto one slot on restore and the later would silently
            // replace the earlier.
            if outbox_slots
                .insert((trial_id, record.key.epoch()), record)
                .is_some()
            {
                return Err(corrupt(&format!(
                    "snapshot repeats the outbox for {trial_id} at epoch {}",
                    record.key.epoch()
                )));
            }
            let study = studies.get(&trial.study).copied().ok_or_else(|| {
                corrupt(&format!(
                    "snapshot outbox for {trial_id} belongs to unknown study {}",
                    trial.study
                ))
            })?;
            if let TerminalOutcome::Complete(values) = &record.terminal {
                let expected = study.cfg.directions().len();
                if values.len() != expected {
                    return Err(corrupt(&format!(
                        "snapshot outbox for {trial_id} commits {} final value(s), study declares {expected}",
                        values.len()
                    )));
                }
            }
            let mut ids = BTreeSet::new();
            for effect in &record.intent.effects {
                if !ids.insert(effect.id) {
                    return Err(corrupt(&format!(
                        "snapshot outbox for {trial_id} repeats effect id {}",
                        effect.id
                    )));
                }
                match &effect.effect {
                    // The target's *state* is deliberately not checked: a resume
                    // intent is recorded once and the trial it names goes on
                    // living, so `Paused` is a precondition of discovering the
                    // effect, not an invariant of holding it.
                    OutboxEffect::Resume { trial: target } => {
                        let target_entry = trials.get(target).copied().ok_or_else(|| {
                            corrupt(&format!(
                                "snapshot outbox effect {} resumes unknown trial {target}",
                                effect.id
                            ))
                        })?;
                        if target_entry.study != trial.study {
                            return Err(corrupt(&format!(
                                "snapshot outbox effect {} resumes {target}, which is in another study",
                                effect.id
                            )));
                        }
                    }
                    OutboxEffect::CreateReplacement(replacement) => {
                        if replacement
                            .retry_of
                            .is_some_and(|source| source != trial_id)
                        {
                            return Err(corrupt(&format!(
                                "snapshot outbox effect {} retries a trial other than its source {trial_id}",
                                effect.id
                            )));
                        }
                    }
                }
            }
            let mut completed = BTreeSet::new();
            for done in &record.completed_effects {
                if done.outbox().trial_id() != trial_id
                    || done.outbox().epoch() != record.key.epoch()
                {
                    return Err(corrupt(&format!(
                        "snapshot outbox for {trial_id} completes an effect belonging to another outbox"
                    )));
                }
                if !ids.contains(&done.effect_id()) {
                    return Err(corrupt(&format!(
                        "snapshot outbox for {trial_id} completes unknown effect {}",
                        done.effect_id()
                    )));
                }
                if !completed.insert(done.effect_id()) {
                    return Err(corrupt(&format!(
                        "snapshot outbox for {trial_id} completes effect {} twice",
                        done.effect_id()
                    )));
                }
            }
            // `Effects` is the phase that waits: replay advances past it only
            // once every discovered effect is complete, and a done record can
            // take no further effects, so a finished record with an outstanding
            // one is a state no writer passed through.
            if record.phase.is_done() && completed.len() != ids.len() {
                return Err(corrupt(&format!(
                    "snapshot outbox for {trial_id} is done with {} of {} effect(s) complete",
                    completed.len(),
                    ids.len()
                )));
            }
        }

        let mut replacements = BTreeSet::new();
        for entry in &repr.replacement_effects {
            if !trials.contains_key(&entry.trial) {
                return Err(corrupt(&format!(
                    "snapshot replacement effect reserves unknown trial {}",
                    entry.trial
                )));
            }
            let parent = entry.effect.outbox();
            let slot = (parent.trial_id(), parent.epoch());
            if !replacements.insert((slot, entry.effect.effect_id())) {
                return Err(corrupt(&format!(
                    "snapshot repeats replacement effect {} of outbox {}:{}",
                    entry.effect.effect_id(),
                    parent.trial_id(),
                    parent.epoch()
                )));
            }
            let record = outbox_slots.get(&slot).copied().ok_or_else(|| {
                corrupt(&format!(
                    "snapshot replacement effect references unknown outbox {}:{}",
                    parent.trial_id(),
                    parent.epoch()
                ))
            })?;
            let effect = record
                .intent
                .effects
                .iter()
                .find(|effect| effect.id == entry.effect.effect_id())
                .ok_or_else(|| {
                    corrupt(&format!(
                        "snapshot replacement effect references unknown effect {} of outbox {}:{}",
                        entry.effect.effect_id(),
                        parent.trial_id(),
                        parent.epoch()
                    ))
                })?;
            if !matches!(effect.effect, OutboxEffect::CreateReplacement(_)) {
                return Err(corrupt(&format!(
                    "snapshot replacement effect {} of outbox {}:{} is not a replacement",
                    entry.effect.effect_id(),
                    parent.trial_id(),
                    parent.epoch()
                )));
            }
            // Reserving the replacement and marking its effect complete are one
            // step in `apply_outbox_replacement`; a recorded replacement whose
            // effect is still outstanding is a torn half of it.
            if !record.completed_effects.iter().any(|done| {
                done.outbox().trial_id() == parent.trial_id()
                    && done.outbox().epoch() == parent.epoch()
                    && done.effect_id() == entry.effect.effect_id()
            }) {
                return Err(corrupt(&format!(
                    "snapshot replacement effect {} of outbox {}:{} is not marked complete",
                    entry.effect.effect_id(),
                    parent.trial_id(),
                    parent.epoch()
                )));
            }
        }
        Ok(())
    }

    /// Rebuilds a state from a snapshot.
    #[allow(
        clippy::too_many_lines,
        reason = "snapshot conversion mirrors the complete persisted state shape"
    )]
    /// Rebuilds a state from a snapshot after admitting its decoded
    /// collection cardinalities.
    pub(super) fn from_repr_with_limits(repr: StateRepr, limits: JournalLimits) -> Result<Self> {
        limits.validate()?;
        validate_snapshot_admission(&repr, limits)?;
        Self::validate_snapshot_repr(&repr)?;
        let trial_workers = repr
            .trials
            .iter()
            .map(|entry| (entry.id, entry.trial.worker))
            .collect::<BTreeMap<_, _>>();
        let mut outboxes = BTreeMap::new();
        for mut record in repr.outboxes {
            let key = normalize_snapshot_key(record.key, &trial_workers);
            record.key = key;
            record.completed_effects = record
                .completed_effects
                .into_iter()
                .map(|effect| {
                    let parent = if effect.outbox().trial_id() == key.trial_id()
                        && effect.outbox().epoch() == key.epoch()
                    {
                        key
                    } else {
                        normalize_snapshot_key(effect.outbox(), &trial_workers)
                    };
                    OutboxEffectKey::new(parent, effect.effect_id())
                })
                .collect();
            outboxes.insert(key, record);
        }
        let replacement_effects = repr
            .replacement_effects
            .into_iter()
            .map(|entry| {
                let parent = outboxes
                    .values()
                    .find(|record| {
                        record.key.trial_id() == entry.effect.outbox().trial_id()
                            && record.key.epoch() == entry.effect.outbox().epoch()
                    })
                    .map_or_else(
                        || normalize_snapshot_key(entry.effect.outbox(), &trial_workers),
                        |record| record.key,
                    );
                (
                    OutboxEffectKey::new(parent, entry.effect.effect_id()),
                    TrialReservation::from_parts(entry.trial),
                )
            })
            .collect();
        let mut state = Self {
            studies: repr
                .studies
                .into_iter()
                .map(|study| {
                    (
                        study.id,
                        StudyEntry {
                            cfg: study.cfg,
                            user_attrs: study.user_attrs,
                            next_number: study.next_number,
                            seq: study.seq,
                            trials: study.trials,
                            updates: BTreeSet::new(),
                            seen: study.seen,
                            constraint_arity: study.constraint_arity,
                        },
                    )
                })
                .collect(),
            trials: repr
                .trials
                .into_iter()
                .map(|entry| {
                    (
                        entry.id,
                        TrialEntry {
                            study: entry.study,
                            seq: entry.seq,
                            trial: FrozenTrial::from(&entry.trial),
                        },
                    )
                })
                .collect(),
            states: repr.states.into_iter().collect(),
            lifecycle: repr
                .lifecycle
                .into_iter()
                .filter(|entry| entry.managed)
                .map(|entry| {
                    (
                        entry.trial,
                        LifecycleEntry {
                            managed: true,
                            owner: entry.owner,
                            epoch: entry.epoch,
                            heartbeat_seq: entry.heartbeat_seq,
                        },
                    )
                })
                .collect(),
            outboxes,
            replacement_effects,
            next_study: repr.next_study,
            next_trial: repr.next_trial,
        };
        for (id, entry) in &state.trials {
            let study = state
                .studies
                .get_mut(&entry.study)
                .ok_or_else(|| no_study(entry.study))?;
            study.updates.insert((entry.seq, *id));
        }
        Ok(state)
    }
}

/// Admits the collection sizes in a decoded snapshot before replay turns them
/// into the backend's nested maps and vectors.  The byte cap protects the
/// encoded image; this count cap protects compact forged arrays and the
/// accumulation of many individually small collections.
fn validate_snapshot_admission(repr: &StateRepr, limits: JournalLimits) -> Result<()> {
    let mut total = 0_usize;
    let mut add = |count: usize| -> Result<()> {
        total = total
            .checked_add(count)
            .ok_or_else(|| admission::limit_error(admission::RECORDS_RESOURCE, limits.records))?;
        limits.check_records(total)
    };

    limits.check_u64_records(repr.next_study)?;
    limits.check_u64_records(repr.next_trial)?;
    add(repr.studies.len())?;
    add(repr.trials.len())?;
    add(repr.states.len())?;
    add(repr.lifecycle.len())?;
    add(repr.outboxes.len())?;
    add(repr.replacement_effects.len())?;

    for study in &repr.studies {
        limits.check_u64_records(study.next_number)?;
        add(study.trials.len())?;
        add(study.seen.len())?;
        add(study.user_attrs.len())?;
    }
    for entry in &repr.trials {
        add(entry.trial.params.len())?;
        add(entry.trial.distributions.len())?;
        if let Some(values) = &entry.trial.values {
            add(values.len())?;
        }
        add(entry.trial.intermediates.len())?;
        for (_, values) in &entry.trial.intermediates {
            add(values.len())?;
        }
        add(entry.trial.replicates.len())?;
        add(entry.trial.user_attrs.len())?;
    }
    for outbox in &repr.outboxes {
        add(outbox.intent.effects.len())?;
        add(outbox.completed_effects.len())?;
        if let TerminalOutcome::Complete(values) = &outbox.terminal {
            add(values.len())?;
        }
    }
    Ok(())
}

/// Restores the worker omitted by a pre-worker outbox snapshot.
fn normalize_snapshot_key(
    key: OutboxKey,
    trial_workers: &BTreeMap<TrialId, Option<WorkerId>>,
) -> OutboxKey {
    if key.worker() == WorkerId::new(0)
        && let Some(Some(worker)) = trial_workers.get(&key.trial_id())
    {
        return OutboxKey::new(key.trial_id(), *worker, key.epoch());
    }
    key
}

// =========================================================================
// the serializable mirror
// =========================================================================

/// A whole [`JournalState`], serializably.
///
/// A mirror rather than `#[derive(Serialize)]` on the state itself, for two
/// reasons: the maps are keyed by types JSON cannot use as object keys, and
/// every `f64` has to go through [`JsonF64`] so that a `NaN` objective value
/// survives a snapshot the same way it survives the log.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct StateRepr {
    /// Studies, in identity order.
    studies: Vec<StudyRepr>,
    /// Trials, in identity order.
    trials: Vec<TrialEntryRepr>,
    /// State blobs, in scope order.
    states: Vec<(Scope, StateBlob)>,
    /// Durable lifecycle metadata. Absent from pre-lifecycle snapshots.
    #[serde(default)]
    lifecycle: Vec<LifecycleRepr>,
    /// Durable outbox records. Absent from pre-outbox snapshots.
    #[serde(default)]
    outboxes: Vec<OutboxRecord>,
    /// Idempotent replacement results. Absent from pre-outbox snapshots.
    #[serde(default)]
    replacement_effects: Vec<ReplacementRepr>,
    /// The next study identity to hand out.
    next_study: u64,
    /// The next trial identity to hand out.
    next_trial: u64,
}

/// A serializable replacement idempotency result.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReplacementRepr {
    /// The effect that owns the replacement.
    effect: OutboxEffectKey,
    /// The reserved replacement trial.
    trial: TrialId,
}

/// One explicit lifecycle-management marker and its durable lease metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct LifecycleRepr {
    /// The managed trial.
    trial: TrialId,
    /// The schema marker distinguishing capability records from raw records.
    #[serde(default = "managed_marker")]
    managed: bool,
    /// The current owner, if any.
    owner: Option<WorkerId>,
    /// The ownership epoch.
    epoch: u64,
    /// The heartbeat sequence.
    heartbeat_seq: u64,
}

const fn managed_marker() -> bool {
    true
}

/// One study, serializably.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StudyRepr {
    /// The identity.
    id: StudyId,
    /// The stored configuration.
    cfg: StudyConfig,
    /// User-owned JSON metadata attached to the study.
    #[serde(default)]
    user_attrs: UserAttrs,
    /// The next trial number.
    next_number: u64,
    /// The change-log head.
    seq: u64,
    /// The study's trials, in creation order.
    trials: Vec<TrialId>,
    /// The first distribution seen for each parameter name.
    seen: BTreeMap<String, Distribution>,
    /// Exact constraint vector width, absent from older snapshots.
    #[serde(default)]
    constraint_arity: Option<u32>,
}

/// One trial entry, serializably.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct TrialEntryRepr {
    /// The identity.
    id: TrialId,
    /// The owning study.
    study: StudyId,
    /// The sequence number of the trial's last change.
    seq: u64,
    /// The snapshot.
    trial: TrialRepr,
}

/// A [`FrozenTrial`], serializably.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct TrialRepr {
    /// Storage-global identity.
    id: TrialId,
    /// Per-study ordinal.
    number: TrialNumber,
    /// The owning study.
    study: StudyId,
    /// Life-cycle state.
    state: TrialState,
    /// Sampled parameters.
    params: AssignmentRepr,
    /// The distribution each parameter came from.
    distributions: BTreeMap<String, Distribution>,
    /// Final objective values, once known.
    values: Option<Vec<JsonF64>>,
    /// Intermediate reports, in report order.
    intermediates: Vec<(u64, Vec<JsonF64>)>,
    /// Creation time.
    created_at_millis: u64,
    /// Completion time, once finished.
    finished_at_millis: Option<u64>,
    /// Last heartbeat.
    heartbeat_millis: Option<u64>,
    /// Retry count.
    retries: u32,
    /// Why the trial failed, if it did.
    error: Option<String>,
    /// The worker that owns (or last owned) the trial.
    worker: Option<WorkerId>,
    /// The trial this one forked from.
    parent: Option<TrialId>,
    /// The per-seed sub-results of a multi-seed fan (format v2).
    ///
    /// Empty for a fan-free trial and absent from a v1 journal, which is why it
    /// carries `#[serde(default)]` — a v1 snapshot reads back with no
    /// replicates, exactly as a single implicit replicate should. The
    /// authoritative fan lives in the trial's own state blob (the sampler never
    /// needs it), so this stays empty for every trial the loop actually writes;
    /// the field exists so that the on-disk format can carry a fan without a
    /// third format change.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    replicates: Vec<ReplicateResult>,
    /// User-owned JSON metadata attached to the trial (format v5).
    #[serde(default, skip_serializing_if = "UserAttrs::is_empty")]
    user_attrs: UserAttrs,
}

impl From<&FrozenTrial> for TrialRepr {
    fn from(trial: &FrozenTrial) -> Self {
        Self {
            id: trial.id,
            number: trial.number,
            study: trial.study,
            state: trial.state,
            params: assignment_to_repr(&trial.params),
            distributions: trial.distributions.clone(),
            values: trial
                .values
                .as_ref()
                .map(|values| JsonF64::wrap_all(values)),
            intermediates: trial
                .intermediates
                .iter()
                .map(|(step, values)| (*step, JsonF64::wrap_all(values)))
                .collect(),
            created_at_millis: trial.created_at_millis,
            finished_at_millis: trial.finished_at_millis,
            heartbeat_millis: trial.heartbeat_millis,
            retries: trial.retries,
            error: trial.error.clone(),
            worker: trial.worker,
            parent: trial.parent,
            replicates: trial.replicates.clone(),
            user_attrs: trial.user_attrs.clone(),
        }
    }
}

impl From<&TrialRepr> for FrozenTrial {
    fn from(repr: &TrialRepr) -> Self {
        Self {
            id: repr.id,
            number: repr.number,
            study: repr.study,
            state: repr.state,
            params: assignment_from_repr(&repr.params),
            distributions: repr.distributions.clone(),
            values: repr
                .values
                .as_ref()
                .map(|values| JsonF64::unwrap_all(values)),
            intermediates: repr
                .intermediates
                .iter()
                .map(|(step, values)| (*step, JsonF64::unwrap_all(values)))
                .collect(),
            created_at_millis: repr.created_at_millis,
            finished_at_millis: repr.finished_at_millis,
            heartbeat_millis: repr.heartbeat_millis,
            retries: repr.retries,
            error: repr.error.clone(),
            worker: repr.worker,
            parent: repr.parent,
            replicates: repr.replicates.clone(),
            user_attrs: repr.user_attrs.clone(),
            // Constraint values are typed state on their own scope, not part of
            // the trial record — no `Storage` method writes them, so a replayed
            // trial has none and the on-disk format is unchanged. A reader that
            // wants them calls
            // `Study::trial_constraints`/`Study::pareto_front`.
            constraints: Vec::new(),
        }
    }
}
