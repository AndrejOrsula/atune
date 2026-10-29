//! Replay and transition validation shared by journal state operations.

use super::{
    Error, FencedMutation, FinalizationToken, FinalizationWriteKind, FrozenTrial, JournalState,
    OutboxAdvanceRequest, OutboxPhase, ParamEntry, ParamValue, Result, Scope, StateBlob, StudyId,
    TrialId, TrialState,
};
use crate::space::Distribution;
use crate::storage::finalization;
use std::collections::BTreeMap;

pub(super) fn no_study(study: StudyId) -> Error {
    Error::NotFound(format!("{study}"))
}

pub(super) fn no_trial(trial: TrialId) -> Error {
    Error::NotFound(format!("{trial}"))
}

pub(super) fn overflow(what: &str) -> Error {
    Error::Storage(format!("{what} counter overflowed"))
}

pub(super) fn corrupt(detail: &str) -> Error {
    Error::Storage(format!("journal replay: {detail}"))
}

pub(super) fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("{what} requires the trial lifecycle capability"))
}

/// Returns the durable study-wide finalization claim, if it has been
/// activated.
pub(super) fn finalization_blob(state: &JournalState, study: StudyId) -> Option<&StateBlob> {
    state.states.get(&finalization::finalization_scope(study))
}

/// Validates an optional study-wide finalization owner against the durable
/// claim in this replayed image.
pub(super) fn validate_finalization_access(
    state: &JournalState,
    study: StudyId,
    owner: Option<FinalizationToken>,
    kind: FinalizationWriteKind,
) -> Result<()> {
    finalization::validate_guarded_access(finalization_blob(state, study), study, owner, kind)
}

pub(super) fn canonical_state_scope(scope: &Scope) -> Option<StudyId> {
    match scope {
        Scope::Sampler(study) | Scope::Scheduler(study) => Some(*study),
        Scope::Study(_) | Scope::Trial(_) | Scope::Named(_, _) => None,
    }
}

pub(super) fn mutation_replaces_canonical_state(mutation: &FencedMutation) -> bool {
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

pub(super) fn outbox_write_kind(request: &OutboxAdvanceRequest) -> FinalizationWriteKind {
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
pub(super) fn validate_state_owner(state: &JournalState, scope: &Scope) -> Result<()> {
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
pub(super) fn validate_replayed_transition(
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
pub(super) fn validate_replayed_values(
    state: &JournalState,
    trial: TrialId,
    len: usize,
) -> Result<()> {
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

pub(super) fn apply_param_entries(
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
