//! Snapshot images of a [`JournalState`]: the serializable mirror, the
//! conversions to and from it, and the admission and semantic checks a decoded
//! snapshot must pass before it can seed replay.

use super::{JournalState, LifecycleEntry, StudyEntry, TrialEntry};
use crate::attrs::{self, UserAttrs};
use crate::error::Result;
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::seed_protocol::ReplicateResult;
use crate::space::Distribution;
use crate::storage::journal::admission::{self, JournalLimits};
use crate::storage::journal::record::{self, AssignmentRepr, Op, SafeF64, TerminalOutcomeOp};
use crate::storage::lifecycle::{TerminalOutcome, TrialReservation};
use crate::storage::{
    OutboxEffect, OutboxEffectKey, OutboxKey, OutboxRecord, Scope, StateBlob, finalization,
};
use crate::study_data::StudyConfig;
use crate::trial::{FrozenTrial, Intermediate, TrialState};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

impl JournalState {
    /// Minimum journal version for a state document containing these trials.
    pub(in crate::storage::journal) fn format(&self) -> u32 {
        if self
            .trials
            .values()
            .any(|entry| entry.trial.state == TrialState::Pruned && entry.trial.values.is_some())
            || self
                .outboxes
                .values()
                .any(|record| matches!(record.terminal, TerminalOutcome::Pruned(Some(_))))
        {
            record::FORMAT_VERSION
        } else {
            record::DEFAULT_FORMAT_VERSION
        }
    }

    /// Required version after this op, including raw or valueless pruning
    /// that retains values already written while the trial was running.
    pub(in crate::storage::journal) fn format_for_op(&self, op: &Op) -> u32 {
        let trial = match op {
            Op::Transition {
                trial,
                to: TrialState::Pruned,
                ..
            }
            | Op::LifecycleTerminal {
                trial,
                outcome: TerminalOutcomeOp::Pruned { .. },
                ..
            } => Some(trial),
            _ => None,
        };
        if trial
            .and_then(|trial| self.trials.get(trial))
            .is_some_and(|entry| entry.trial.values.is_some())
        {
            record::FORMAT_VERSION
        } else {
            op.format()
        }
    }

    /// The whole state, in its serializable form.
    pub(in crate::storage::journal) fn to_repr(&self) -> StateRepr {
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
    /// not enough. Each region is checked against the regions before it.
    fn validate_snapshot_repr(repr: &StateRepr) -> Result<()> {
        let studies = validate_studies(repr)?;
        let trials = validate_trials(repr, &studies)?;
        validate_study_listings(repr, &trials)?;
        validate_states(repr, &studies, &trials)?;
        let lifecycle = validate_lifecycle(repr, &trials)?;
        let outboxes = validate_outboxes(repr, &studies, &trials, &lifecycle)?;
        validate_replacements(repr, &trials, &outboxes)
    }

    /// Rebuilds a state from a snapshot after admitting its decoded
    /// collection cardinalities.
    pub(in crate::storage::journal) fn from_repr_with_limits(
        repr: StateRepr,
        limits: JournalLimits,
    ) -> Result<Self> {
        limits.validate()?;
        validate_snapshot_admission(&repr, limits)?;
        Self::validate_snapshot_repr(&repr)?;
        let trial_workers: BTreeMap<_, _> = repr
            .trials
            .iter()
            .map(|entry| (entry.id, entry.trial.worker))
            .collect();
        let outboxes = normalize_outboxes(repr.outboxes, &trial_workers);
        let replacement_effects =
            normalize_replacements(repr.replacement_effects, &outboxes, &trial_workers);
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
                .ok_or_else(|| super::no_study(entry.study))?;
            study.updates.insert((entry.seq, *id));
        }
        Ok(state)
    }
}

/// The studies of a snapshot by identity.
type SnapshotStudies<'repr> = BTreeMap<StudyId, &'repr StudyRepr>;

/// The trial entries of a snapshot by identity.
type SnapshotTrials<'repr> = BTreeMap<TrialId, &'repr TrialEntryRepr>;

/// The outbox records of a snapshot by trial and epoch.
type SnapshotOutboxes<'repr> = BTreeMap<(TrialId, u64), &'repr OutboxRecord>;

/// Checks that the studies carry the identities replay would hand out, in
/// order, with unreserved attribute keys and the next trial number their
/// trial lists derive. Identities equal to their positions are distinct, so
/// the map cannot lose a study.
fn validate_studies(repr: &StateRepr) -> Result<SnapshotStudies<'_>> {
    let mut studies = BTreeMap::new();
    for (index, study) in repr.studies.iter().enumerate() {
        validate_study(index, study)?;
        studies.insert(study.id, study);
    }
    let expected_next_study = u64::try_from(repr.studies.len())
        .map_err(|_| super::corrupt("snapshot study count does not fit in u64"))?;
    if repr.next_study != expected_next_study {
        return Err(super::corrupt(&format!(
            "snapshot next study identity {} does not match {expected_next_study}",
            repr.next_study
        )));
    }
    Ok(studies)
}

/// Checks the study at position `index`.
fn validate_study(index: usize, study: &StudyRepr) -> Result<()> {
    let expected = u64::try_from(index)
        .map_err(|_| super::corrupt("snapshot study index does not fit in u64"))?;
    if study.id.get() != expected {
        return Err(super::corrupt(&format!(
            "snapshot study identity {} does not match replay-derived study#{expected}",
            study.id
        )));
    }
    for key in study.user_attrs.keys() {
        attrs::validate_user_attr_key(key).map_err(|error| {
            super::corrupt(&format!("snapshot study user attribute key: {error}"))
        })?;
    }
    let expected_next = u64::try_from(study.trials.len())
        .map_err(|_| super::corrupt("snapshot trial count does not fit in u64"))?;
    if study.next_number != expected_next {
        return Err(super::corrupt(&format!(
            "snapshot {study_id} derives next trial number {}, recorded {}",
            expected_next,
            study.next_number,
            study_id = study.id
        )));
    }
    Ok(())
}

/// Checks that the trial entries carry the identities replay would hand
/// out, in order, each agreeing with its record and belonging to a known
/// study it does not run ahead of. Identities equal to their positions are
/// distinct, so the map cannot lose a trial.
fn validate_trials<'repr>(
    repr: &'repr StateRepr,
    studies: &SnapshotStudies<'_>,
) -> Result<SnapshotTrials<'repr>> {
    let mut trials = BTreeMap::new();
    for (index, entry) in repr.trials.iter().enumerate() {
        let expected = u64::try_from(index)
            .map_err(|_| super::corrupt("snapshot trial index does not fit in u64"))?;
        if entry.id.get() != expected {
            return Err(super::corrupt(&format!(
                "snapshot trial identity {} does not match replay-derived trial#{expected}",
                entry.id
            )));
        }
        validate_trial_entry(entry, studies)?;
        trials.insert(entry.id, entry);
    }
    let expected_next_trial = u64::try_from(repr.trials.len())
        .map_err(|_| super::corrupt("snapshot trial count does not fit in u64"))?;
    if repr.next_trial != expected_next_trial {
        return Err(super::corrupt(&format!(
            "snapshot next trial identity {} does not match {expected_next_trial}",
            repr.next_trial
        )));
    }
    Ok(trials)
}

/// Checks one trial entry against its record and its owning study.
fn validate_trial_entry(entry: &TrialEntryRepr, studies: &SnapshotStudies<'_>) -> Result<()> {
    if entry.id != entry.trial.id {
        return Err(super::corrupt(&format!(
            "snapshot trial entry {} contains record identity {}",
            entry.id, entry.trial.id
        )));
    }
    if entry.study != entry.trial.study {
        return Err(super::corrupt(&format!(
            "snapshot trial {trial} has entry owner {entry_study} but record owner {record_study}",
            trial = entry.id,
            entry_study = entry.study,
            record_study = entry.trial.study
        )));
    }
    let study = studies.get(&entry.study).copied().ok_or_else(|| {
        super::corrupt(&format!(
            "snapshot trial {} belongs to unknown study {}",
            entry.id, entry.study
        ))
    })?;
    for key in entry.trial.user_attrs.keys() {
        attrs::validate_user_attr_key(key).map_err(|error| {
            super::corrupt(&format!("snapshot trial user attribute key: {error}"))
        })?;
    }
    if entry.seq > study.seq {
        return Err(super::corrupt(&format!(
            "snapshot trial {} has sequence {} beyond study sequence {}",
            entry.id, entry.seq, study.seq
        )));
    }
    if let Some(values) = &entry.trial.values {
        let expected_values = study.cfg.directions().len();
        if values.len() != expected_values {
            return Err(super::corrupt(&format!(
                "snapshot trial {} has {} final value(s), study declares {expected_values}",
                entry.id,
                values.len()
            )));
        }
    }
    Ok(())
}

/// Checks that every study lists each of its own trials once, by number, and
/// that every trial is listed by its owner. Every trial's owner is already
/// known, so membership in the owner's list is all that remains.
fn validate_study_listings(repr: &StateRepr, trials: &SnapshotTrials<'_>) -> Result<()> {
    let mut listed_by_owner = BTreeSet::new();
    for study in &repr.studies {
        validate_study_listing(study, trials, &mut listed_by_owner)?;
    }
    match repr
        .trials
        .iter()
        .find(|entry| !listed_by_owner.contains(&entry.id))
    {
        Some(entry) => Err(super::corrupt(&format!(
            "snapshot trial {} is not listed by owning study {}",
            entry.id, entry.study
        ))),
        None => Ok(()),
    }
}

/// Checks that `study` lists each of its own trials once, by number, and adds
/// them to `listed_by_owner`.
fn validate_study_listing(
    study: &StudyRepr,
    trials: &SnapshotTrials<'_>,
    listed_by_owner: &mut BTreeSet<TrialId>,
) -> Result<()> {
    let mut listed = BTreeSet::new();
    for (number, trial_id) in study.trials.iter().enumerate() {
        if !listed.insert(*trial_id) {
            return Err(super::corrupt(&format!(
                "snapshot study {} repeats trial {}",
                study.id, trial_id
            )));
        }
        let trial = trials.get(trial_id).copied().ok_or_else(|| {
            super::corrupt(&format!(
                "snapshot study {} references missing trial {}",
                study.id, trial_id
            ))
        })?;
        let expected_number = u64::try_from(number)
            .map_err(|_| super::corrupt("snapshot trial number does not fit in u64"))?;
        if trial.study != study.id || trial.trial.number.get() != expected_number {
            return Err(super::corrupt(&format!(
                "snapshot study {} has foreign or misnumbered trial {}",
                study.id, trial_id
            )));
        }
        listed_by_owner.insert(*trial_id);
    }
    Ok(())
}

/// Checks that each state scope appears once and names a known study or
/// trial, and that a finalization claim reads back. Restore collects these
/// into a map, where a later duplicate would silently replace an earlier one;
/// the writer can only ever have persisted one blob per scope.
fn validate_states(
    repr: &StateRepr,
    studies: &SnapshotStudies<'_>,
    trials: &SnapshotTrials<'_>,
) -> Result<()> {
    let mut scopes = BTreeSet::new();
    for (scope, blob) in &repr.states {
        if !scopes.insert(scope) {
            return Err(super::corrupt(&format!(
                "snapshot repeats state scope {scope:?}"
            )));
        }
        match scope {
            Scope::Study(study)
            | Scope::Sampler(study)
            | Scope::Scheduler(study)
            | Scope::Named(study, _) => {
                if !studies.contains_key(study) {
                    return Err(super::corrupt(&format!(
                        "snapshot state scope {scope:?} references unknown study {study}"
                    )));
                }
                if finalization::is_reserved_finalization_scope(scope, *study) {
                    finalization::read_finalization_observation(*study, Some(blob)).map_err(
                        |error| {
                            super::corrupt(&format!("snapshot finalization claim state: {error}"))
                        },
                    )?;
                }
            }
            Scope::Trial(trial) => {
                if !trials.contains_key(trial) {
                    return Err(super::corrupt(&format!(
                        "snapshot state scope {scope:?} references unknown trial {trial}"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Checks each lifecycle entry: marked managed, once per known trial, and
/// owned only by the worker the trial records. Returns the managed trials.
fn validate_lifecycle(repr: &StateRepr, trials: &SnapshotTrials<'_>) -> Result<BTreeSet<TrialId>> {
    let mut lifecycle = BTreeSet::new();
    for entry in &repr.lifecycle {
        if !entry.managed {
            return Err(super::corrupt(&format!(
                "snapshot lifecycle entry {} is missing its managed marker",
                entry.trial
            )));
        }
        let trial = trials.get(&entry.trial).copied().ok_or_else(|| {
            super::corrupt(&format!(
                "snapshot lifecycle entry references unknown trial {}",
                entry.trial
            ))
        })?;
        if trial.trial.state == TrialState::Running && entry.owner.is_none() {
            return Err(super::corrupt(&format!(
                "snapshot managed Running trial {} has no lifecycle owner",
                entry.trial
            )));
        }
        if let Some(owner) = entry.owner
            && trial.trial.worker != Some(owner)
        {
            return Err(super::corrupt(&format!(
                "snapshot lifecycle owner {owner} for {} disagrees with trial worker provenance {:?}",
                entry.trial, trial.trial.worker
            )));
        }
        if !lifecycle.insert(entry.trial) {
            return Err(super::corrupt(&format!(
                "snapshot repeats lifecycle entry for {}",
                entry.trial
            )));
        }
    }
    Ok(lifecycle)
}

/// Holds the finalization outbox to the rules the *log* path already
/// enforces, and returns the records by trial and epoch.
///
/// [`apply_outbox_replacement`](JournalState::apply_outbox_replacement)
/// refuses an unknown outbox, an unknown effect, a non-replacement effect,
/// an effect completed twice and a lineage that does not match its source —
/// every one of them a `corrupt`. A snapshot replaces the log prefix it
/// folds, so a snapshot that has not been held to the same rules is a way to
/// seed a state the writer could never have written. Pre-outbox snapshots
/// carry empty arrays, so every loop here is a no-op for them.
fn validate_outboxes<'repr>(
    repr: &'repr StateRepr,
    studies: &SnapshotStudies<'_>,
    trials: &SnapshotTrials<'_>,
    lifecycle: &BTreeSet<TrialId>,
) -> Result<SnapshotOutboxes<'repr>> {
    let mut outbox_slots = BTreeMap::new();
    for record in &repr.outboxes {
        let trial_id = record.key.trial_id();
        let trial = trials.get(&trial_id).copied().ok_or_else(|| {
            super::corrupt(&format!(
                "snapshot outbox finalizes unknown trial {trial_id}"
            ))
        })?;
        if !lifecycle.contains(&trial_id) {
            return Err(super::corrupt(&format!(
                "snapshot outbox finalizes {trial_id}, which carries no lifecycle entry"
            )));
        }
        // Slotted by trial and epoch rather than by the whole key, because
        // `from_repr_with_limits` rewrites a legacy worker-`0`
        // key to the trial's own worker: two records differing only there
        // would collapse onto one slot on restore and the later would
        // silently replace the earlier.
        if outbox_slots
            .insert((trial_id, record.key.epoch()), record)
            .is_some()
        {
            return Err(super::corrupt(&format!(
                "snapshot repeats the outbox for {trial_id} at epoch {}",
                record.key.epoch()
            )));
        }
        let study = studies.get(&trial.study).copied().ok_or_else(|| {
            super::corrupt(&format!(
                "snapshot outbox for {trial_id} belongs to unknown study {}",
                trial.study
            ))
        })?;
        validate_outbox_values(record, study)?;
        let ids = validate_outbox_effects(record, trial, trials)?;
        validate_completed_effects(record, &ids)?;
    }
    Ok(outbox_slots)
}

/// Checks that the final values an outbox commits, if any, have the arity
/// of `study`'s directions — the rule the trial record is held to.
fn validate_outbox_values(record: &OutboxRecord, study: &StudyRepr) -> Result<()> {
    if let TerminalOutcome::Complete(values) | TerminalOutcome::Pruned(Some(values)) =
        &record.terminal
    {
        let expected = study.cfg.directions().len();
        if values.len() != expected {
            return Err(super::corrupt(&format!(
                "snapshot outbox for {} commits {} final value(s), study declares {expected}",
                record.key.trial_id(),
                values.len()
            )));
        }
    }
    Ok(())
}

/// Checks the effects one outbox discovered: distinct ids, a resume of a
/// known trial in the outbox's own study, and a replacement retrying only the
/// outbox's own trial. Returns the effect ids.
fn validate_outbox_effects(
    record: &OutboxRecord,
    trial: &TrialEntryRepr,
    trials: &SnapshotTrials<'_>,
) -> Result<BTreeSet<u32>> {
    let trial_id = record.key.trial_id();
    let mut ids = BTreeSet::new();
    for effect in &record.intent.effects {
        if !ids.insert(effect.id) {
            return Err(super::corrupt(&format!(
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
                    super::corrupt(&format!(
                        "snapshot outbox effect {} resumes unknown trial {target}",
                        effect.id
                    ))
                })?;
                if target_entry.study != trial.study {
                    return Err(super::corrupt(&format!(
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
                    return Err(super::corrupt(&format!(
                        "snapshot outbox effect {} retries a trial other than its source {trial_id}",
                        effect.id
                    )));
                }
            }
        }
    }
    Ok(ids)
}

/// Checks the completions one outbox holds: each its own, of a discovered
/// effect, once. `Effects` is the phase that waits: replay advances past it
/// only once every discovered effect is complete, and a done record can take
/// no further effects, so a finished record with an outstanding one is a
/// state no writer passed through.
fn validate_completed_effects(record: &OutboxRecord, ids: &BTreeSet<u32>) -> Result<()> {
    let trial_id = record.key.trial_id();
    let mut completed = BTreeSet::new();
    for done in &record.completed_effects {
        if done.outbox().trial_id() != trial_id || done.outbox().epoch() != record.key.epoch() {
            return Err(super::corrupt(&format!(
                "snapshot outbox for {trial_id} completes an effect belonging to another outbox"
            )));
        }
        if !ids.contains(&done.effect_id()) {
            return Err(super::corrupt(&format!(
                "snapshot outbox for {trial_id} completes unknown effect {}",
                done.effect_id()
            )));
        }
        if !completed.insert(done.effect_id()) {
            return Err(super::corrupt(&format!(
                "snapshot outbox for {trial_id} completes effect {} twice",
                done.effect_id()
            )));
        }
    }
    if record.phase.is_done() && completed.len() != ids.len() {
        return Err(super::corrupt(&format!(
            "snapshot outbox for {trial_id} is done with {} of {} effect(s) complete",
            completed.len(),
            ids.len()
        )));
    }
    Ok(())
}

/// Checks each recorded replacement: a known reserved trial, once per
/// effect, of a completed replacement effect of a known outbox.
fn validate_replacements(
    repr: &StateRepr,
    trials: &SnapshotTrials<'_>,
    outboxes: &SnapshotOutboxes<'_>,
) -> Result<()> {
    let mut replacements = BTreeSet::new();
    for entry in &repr.replacement_effects {
        if !trials.contains_key(&entry.trial) {
            return Err(super::corrupt(&format!(
                "snapshot replacement effect reserves unknown trial {}",
                entry.trial
            )));
        }
        let parent = entry.effect.outbox();
        let slot = (parent.trial_id(), parent.epoch());
        if !replacements.insert((slot, entry.effect.effect_id())) {
            return Err(super::corrupt(&format!(
                "snapshot repeats replacement effect {} of outbox {}:{}",
                entry.effect.effect_id(),
                parent.trial_id(),
                parent.epoch()
            )));
        }
        let record = outboxes.get(&slot).copied().ok_or_else(|| {
            super::corrupt(&format!(
                "snapshot replacement effect references unknown outbox {}:{}",
                parent.trial_id(),
                parent.epoch()
            ))
        })?;
        validate_replacement_effect(entry.effect, record)?;
    }
    Ok(())
}

/// Checks that `effect` names a completed replacement effect of `record`.
/// Reserving the replacement and marking its effect complete are one step in
/// [`apply_outbox_replacement`](JournalState::apply_outbox_replacement); a
/// recorded replacement whose effect is still outstanding is a torn half of
/// it.
fn validate_replacement_effect(effect: OutboxEffectKey, record: &OutboxRecord) -> Result<()> {
    let parent = effect.outbox();
    let discovered = record
        .intent
        .effects
        .iter()
        .find(|discovered| discovered.id == effect.effect_id())
        .ok_or_else(|| {
            super::corrupt(&format!(
                "snapshot replacement effect references unknown effect {} of outbox {}:{}",
                effect.effect_id(),
                parent.trial_id(),
                parent.epoch()
            ))
        })?;
    if !matches!(discovered.effect, OutboxEffect::CreateReplacement(_)) {
        return Err(super::corrupt(&format!(
            "snapshot replacement effect {} of outbox {}:{} is not a replacement",
            effect.effect_id(),
            parent.trial_id(),
            parent.epoch()
        )));
    }
    // Every completion `record` holds is its own (`validate_completed_effects`),
    // so the effect id alone identifies it.
    if !record
        .completed_effects
        .iter()
        .any(|done| done.effect_id() == effect.effect_id())
    {
        return Err(super::corrupt(&format!(
            "snapshot replacement effect {} of outbox {}:{} is not marked complete",
            effect.effect_id(),
            parent.trial_id(),
            parent.epoch()
        )));
    }
    Ok(())
}

/// Admits the collection sizes in a decoded snapshot before replay turns them
/// into the backend's nested maps and vectors.  The byte cap protects the
/// encoded image; this count cap protects compact forged arrays and the
/// accumulation of many individually small collections.
fn validate_snapshot_admission(repr: &StateRepr, limits: JournalLimits) -> Result<()> {
    validate_counters(repr, limits)?;
    let mut budget = EntryBudget { total: 0, limits };
    budget.add_all(&[
        repr.studies.len(),
        repr.trials.len(),
        repr.states.len(),
        repr.lifecycle.len(),
        repr.outboxes.len(),
        repr.replacement_effects.len(),
    ])?;
    repr.studies.iter().try_for_each(|study| {
        budget.add_all(&[study.trials.len(), study.seen.len(), study.user_attrs.len()])
    })?;
    repr.trials
        .iter()
        .try_for_each(|entry| budget.add_trial(&entry.trial))?;
    repr.outboxes
        .iter()
        .try_for_each(|outbox| budget.add_outbox(outbox))
}

/// Refuses identifier counters past the per-document entry cap.
fn validate_counters(repr: &StateRepr, limits: JournalLimits) -> Result<()> {
    limits.check_u64_state_entries(repr.next_study)?;
    limits.check_u64_state_entries(repr.next_trial)?;
    repr.studies
        .iter()
        .try_for_each(|study| limits.check_u64_state_entries(study.next_number))
}

/// Running total of decoded state entries, refused past the entry cap.
struct EntryBudget {
    total: usize,
    limits: JournalLimits,
}

impl EntryBudget {
    fn add(&mut self, count: usize) -> Result<()> {
        self.total = self.total.checked_add(count).ok_or_else(|| {
            admission::limit_error(
                admission::RECORD_ENTRIES_RESOURCE,
                self.limits.record_entries,
            )
        })?;
        self.limits.check_state_entries(self.total)
    }

    fn add_all(&mut self, counts: &[usize]) -> Result<()> {
        counts.iter().try_for_each(|&count| self.add(count))
    }

    fn add_trial(&mut self, trial: &TrialRepr) -> Result<()> {
        self.add_all(&[
            trial.params.len(),
            trial.distributions.len(),
            trial.values.as_ref().map_or(0, Vec::len),
            trial.intermediates.len(),
            trial.replicates.len(),
            trial.user_attrs.len(),
        ])?;
        trial
            .intermediates
            .iter()
            .try_for_each(|(_, values)| self.add(values.len()))
    }

    fn add_outbox(&mut self, outbox: &OutboxRecord) -> Result<()> {
        self.add_all(&[outbox.intent.effects.len(), outbox.completed_effects.len()])?;
        match &outbox.terminal {
            TerminalOutcome::Complete(values) | TerminalOutcome::Pruned(Some(values)) => {
                self.add(values.len())
            }
            _ => Ok(()),
        }
    }
}

/// Keys each decoded outbox record, and each completed effect it holds, as
/// the live state does: a key from a pre-worker snapshot gets its trial's
/// worker back, and an effect of the record's own trial and epoch takes the
/// record's key.
fn normalize_outboxes(
    records: Vec<OutboxRecord>,
    trial_workers: &BTreeMap<TrialId, Option<WorkerId>>,
) -> BTreeMap<OutboxKey, OutboxRecord> {
    let mut outboxes = BTreeMap::new();
    for mut record in records {
        let key = normalize_snapshot_key(record.key, trial_workers);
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
                    normalize_snapshot_key(effect.outbox(), trial_workers)
                };
                OutboxEffectKey::new(parent, effect.effect_id())
            })
            .collect();
        outboxes.insert(key, record);
    }
    outboxes
}

/// Keys each decoded replacement under the outbox of its effect's trial and
/// epoch, or, when no such outbox survives, under its own normalized key.
fn normalize_replacements(
    replacements: Vec<ReplacementRepr>,
    outboxes: &BTreeMap<OutboxKey, OutboxRecord>,
    trial_workers: &BTreeMap<TrialId, Option<WorkerId>>,
) -> BTreeMap<OutboxEffectKey, TrialReservation> {
    replacements
        .into_iter()
        .map(|entry| {
            let parent = outboxes
                .values()
                .find(|record| {
                    record.key.trial_id() == entry.effect.outbox().trial_id()
                        && record.key.epoch() == entry.effect.outbox().epoch()
                })
                .map_or_else(
                    || normalize_snapshot_key(entry.effect.outbox(), trial_workers),
                    |record| record.key,
                );
            (
                OutboxEffectKey::new(parent, entry.effect.effect_id()),
                TrialReservation::new(entry.trial),
            )
        })
        .collect()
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
/// every `f64` has to go through [`SafeF64`] so that a `NaN` objective value
/// survives a snapshot the same way it survives the log.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(in crate::storage::journal) struct StateRepr {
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
    #[serde(default, with = "super::outbox_repr")]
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
    values: Option<Vec<SafeF64>>,
    /// Intermediate reports, in report order.
    intermediates: Vec<(u64, Vec<SafeF64>)>,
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
            params: record::assignment_to_repr(&trial.params),
            distributions: trial.distributions.clone(),
            values: trial
                .values
                .as_ref()
                .map(|values| SafeF64::wrap_all(values)),
            intermediates: trial
                .intermediates
                .iter()
                .map(|intermediate| (intermediate.step, SafeF64::wrap_all(&intermediate.values)))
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
            params: record::assignment_from_repr(&repr.params),
            distributions: repr.distributions.clone(),
            values: repr
                .values
                .as_ref()
                .map(|values| SafeF64::unwrap_all(values)),
            intermediates: repr
                .intermediates
                .iter()
                .map(|(step, values)| Intermediate {
                    step: *step,
                    values: SafeF64::unwrap_all(values),
                })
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
