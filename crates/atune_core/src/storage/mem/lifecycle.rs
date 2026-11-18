//! `MemStorage`'s trial-lifecycle capability: owner tokens, fenced
//! mutations, finalization ownership and the replacement outbox.

use super::MemStorage;
use super::model::{Inner, LifecycleEntry, TrialEntry};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::space::Distribution;
use crate::storage::finalization::{
    self, FinalizationAcquireRequest, FinalizationObservation, FinalizationToken,
    FinalizationWriteKind,
};
use crate::storage::lifecycle::{
    self, LifecycleEffectTarget, LifecycleFacts, LifecyclePlan, LifecycleRequest,
    LifecycleTrialFacts,
};
use crate::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizationIntent, FinalizedStateRequest, LeaseObservation,
    OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion, OutboxEffectIntent,
    OutboxEffectKey, OutboxKey, OutboxPage, OutboxPageRequest, OutboxPhase, OutboxRecord,
    ParamWrite, RenewRequest, ReplacementOutcome, ReservationOutcome, ReserveAndCreateRequest,
    Scope, StateBlob, TerminalOutcome, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
    TrialReservation, outbox, outbox_page,
};
use crate::telemetry::OperationId;
use crate::trial::{FrozenTrial, Intermediate, TrialState, TrialTemplate};
use std::collections::BTreeMap;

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

fn apply_param_batch(
    trial: &mut FrozenTrial,
    seen: &mut BTreeMap<String, Distribution>,
    batch: &[ParamWrite],
) {
    for param in batch {
        trial.params.insert(param.name.clone(), param.value);
        trial
            .distributions
            .insert(param.name.clone(), param.distribution.clone());
        seen.entry(param.name.clone())
            .or_insert_with(|| param.distribution.clone());
    }
}

fn apply_fenced_mutation(
    states: &mut BTreeMap<Scope, StateBlob>,
    study_id: StudyId,
    updated: &mut FrozenTrial,
    seen: &mut BTreeMap<String, Distribution>,
    constraint_arity: &mut Option<u32>,
    mutation: FencedMutation,
) -> bool {
    match mutation {
        FencedMutation::WriteParams(batch) => {
            apply_param_batch(updated, seen, &batch);
            false
        }
        FencedMutation::Report { step, values } => {
            if let Some(slot) = updated
                .intermediates
                .iter_mut()
                .find(|existing| existing.step == step)
            {
                slot.values = values;
            } else {
                updated.intermediates.push(Intermediate { step, values });
            }
            false
        }
        FencedMutation::SetUserAttr { key, value } => {
            updated.user_attrs.insert(key, value);
            false
        }
        FencedMutation::PutState { scope, blob } => {
            states.insert(scope, blob);
            false
        }
        FencedMutation::PutConstraints { scope, blob, arity } => {
            *constraint_arity = Some(arity);
            states.insert(scope, blob);
            false
        }
        FencedMutation::Pause => {
            updated.state = TrialState::Paused;
            true
        }
        FencedMutation::PauseWithState {
            sampler_state,
            scheduler_state,
        } => {
            if let Some(state) = sampler_state {
                states.insert(Scope::Sampler(study_id), state);
            }
            if let Some(state) = scheduler_state {
                states.insert(Scope::Scheduler(study_id), state);
            }
            updated.state = TrialState::Paused;
            true
        }
    }
}

impl Inner {
    fn next_seq_for(&self, id: TrialId) -> Result<u64> {
        let trial = self.trials.get(&id).ok_or_else(|| super::no_trial(id))?;
        self.studies
            .get(&trial.study)
            .ok_or_else(|| super::no_study(trial.study))?
            .seq
            .checked_add(1)
            .ok_or_else(|| super::overflow("sequence"))
    }

    fn commit_trial_at(&mut self, id: TrialId, trial: FrozenTrial, seq: u64) -> Result<()> {
        let study_id = self
            .trials
            .get(&id)
            .map(|entry| entry.study)
            .ok_or_else(|| super::no_trial(id))?;
        let entry = self
            .trials
            .get_mut(&id)
            .ok_or_else(|| super::no_trial(id))?;
        let study = self
            .studies
            .get_mut(&study_id)
            .ok_or_else(|| super::no_study(study_id))?;
        study.updates.remove(&entry.seq);
        study.updates.insert(seq, id);
        entry.trial = trial;
        entry.seq = seq;
        study.seq = seq;
        Ok(())
    }

    fn lifecycle_entry(&self, trial: TrialId) -> Result<LifecycleEntry> {
        if !self.trials.contains_key(&trial) {
            return Err(super::no_trial(trial));
        }
        self.lifecycle
            .get(&trial)
            .copied()
            .ok_or_else(|| super::unsupported("trial lifecycle operation"))
    }

    fn token_matches(&self, token: TrialOwnerToken) -> Result<bool> {
        let life = self.lifecycle_entry(token.trial_id())?;
        let trial = self
            .trials
            .get(&token.trial_id())
            .ok_or_else(|| super::no_trial(token.trial_id()))?;
        Ok(trial.trial.state == TrialState::Running
            && life.owner == Some(token.worker())
            && life.epoch == token.epoch())
    }

    fn observation(&self, trial: TrialId) -> Result<LeaseObservation> {
        let entry = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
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

    fn lifecycle_facts<'a>(
        &'a self,
        trial: TrialId,
        states: &'a BTreeMap<Scope, StateBlob>,
        outbox: Option<&'a OutboxRecord>,
        effect_targets: &'a [LifecycleEffectTarget],
    ) -> Result<LifecycleFacts<'a>> {
        let entry = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
        let study = self
            .studies
            .get(&entry.study)
            .ok_or_else(|| super::no_study(entry.study))?;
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
                life.is_some(),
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

    fn reserve_lifecycle_trial(
        &mut self,
        study_id: StudyId,
        max_trials: Option<u64>,
        template: Option<TrialTemplate>,
        attempt: u32,
        now: u64,
    ) -> Result<ReservationOutcome> {
        let (number, next_number, next_seq) = {
            let study = self
                .studies
                .get(&study_id)
                .ok_or_else(|| super::no_study(study_id))?;
            let created = u64::try_from(study.trials.len())
                .map_err(|_| Error::Storage("trial count does not fit in u64".into()))?;
            if max_trials.is_some_and(|limit| created >= limit) {
                return Ok(ReservationOutcome::Exhausted);
            }
            let number = study.next_number;
            let next_number = number
                .checked_add(1)
                .ok_or_else(|| super::overflow("trial number"))?;
            let next_seq = study
                .seq
                .checked_add(1)
                .ok_or_else(|| super::overflow("sequence"))?;
            (number, next_number, next_seq)
        };
        let raw_id = self.next_trial;
        let next_trial = raw_id
            .checked_add(1)
            .ok_or_else(|| super::overflow("trial id"))?;
        let id = TrialId::new(raw_id);
        let mut trial = FrozenTrial::new(id, TrialNumber::new(number), study_id, now);
        if let Some(template) = template {
            trial.params = template.fixed;
            trial.parent = template.parent;
        }
        trial.retries = attempt;

        let study = self
            .studies
            .get_mut(&study_id)
            .ok_or_else(|| super::no_study(study_id))?;
        study.next_number = next_number;
        study.seq = next_seq;
        study.trials.push(id);
        study.updates.insert(next_seq, id);
        self.next_trial = next_trial;
        self.trials.insert(
            id,
            TrialEntry {
                study: study_id,
                seq: next_seq,
                trial,
            },
        );
        self.lifecycle.insert(
            id,
            LifecycleEntry {
                owner: None,
                epoch: 0,
                heartbeat_seq: 0,
            },
        );

        Ok(ReservationOutcome::Created(TrialReservation::new(id)))
    }

    fn missing_outbox(&self, key: OutboxKey) -> Error {
        if let Some(life) = self.lifecycle.get(&key.trial_id())
            && life.epoch > key.epoch()
        {
            Error::LeaseLost
        } else if self.trials.contains_key(&key.trial_id()) {
            Error::NotFound(format!("outbox {}:{}", key.trial_id(), key.epoch()))
        } else {
            super::no_trial(key.trial_id())
        }
    }
}

fn apply_fenced_mutation_with_owner(
    storage: &MemStorage,
    request: FencedMutationRequest,
    finalization_owner: Option<FinalizationToken>,
) -> Result<()> {
    let mut guard = storage.write()?;
    let inner = &mut *guard;
    let trial_id = request.token.trial_id();
    let study_id = inner
        .trials
        .get(&trial_id)
        .ok_or_else(|| super::no_trial(trial_id))?
        .study;
    if finalization_owner.is_some() {
        super::validate_finalization_access(
            inner,
            study_id,
            finalization_owner,
            FinalizationWriteKind::Owned,
        )?;
    } else if mutation_replaces_canonical_state(&request.mutation) {
        super::validate_finalization_access(
            inner,
            study_id,
            None,
            FinalizationWriteKind::CanonicalStateReplacement,
        )?;
    }
    let scopes = match &request.mutation {
        FencedMutation::PutState { scope, .. } | FencedMutation::PutConstraints { scope, .. } => {
            vec![scope.clone()]
        }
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
    let states = inner.lifecycle_states(scopes);
    let plan = {
        let facts = inner.lifecycle_facts(trial_id, &states, None, &[])?;
        lifecycle::plan_lifecycle(&facts, LifecycleRequest::Fenced(&request))?
    };
    let LifecyclePlan::Fenced {
        pause,
        constraint_arity: planned_constraint_arity,
    } = plan
    else {
        return Err(Error::Storage("fenced planner returned wrong plan".into()));
    };
    let next_seq = inner.next_seq_for(trial_id)?;
    let mut updated = inner
        .trials
        .get(&trial_id)
        .ok_or_else(|| super::no_trial(trial_id))?
        .trial
        .clone();
    // The study's `seen` map is extended in place rather than cloned and
    // written back on every call. Only a parameter write extends it, and
    // nothing after one can fail: the lookup below applies only to a pause,
    // and the commit's lookups have already succeeded above.
    let study = inner
        .studies
        .get_mut(&study_id)
        .ok_or_else(|| super::no_study(study_id))?;
    let mut constraint_arity = planned_constraint_arity;
    let applied_pause = apply_fenced_mutation(
        &mut inner.states,
        study_id,
        &mut updated,
        &mut study.seen,
        &mut constraint_arity,
        request.mutation,
    );
    debug_assert_eq!(
        pause, applied_pause,
        "the lifecycle planner and this backend's mutation must agree on whether the commit pauses the trial"
    );
    if applied_pause {
        inner
            .lifecycle
            .get_mut(&trial_id)
            .ok_or_else(|| super::unsupported("pause"))?
            .owner = None;
    }
    study.constraint_arity = constraint_arity;
    inner.commit_trial_at(trial_id, updated, next_seq)
}

/// Checks that a terminal write may touch the study's finalization state:
/// an owned write needs the owner's token, an unowned one that replaces
/// canonical sampler or scheduler state needs no live owner.
fn validate_terminal_access(
    inner: &Inner,
    study_id: StudyId,
    finalization_owner: Option<FinalizationToken>,
    intent: &FinalizationIntent,
) -> Result<()> {
    if finalization_owner.is_some() {
        super::validate_finalization_access(
            inner,
            study_id,
            finalization_owner,
            FinalizationWriteKind::Owned,
        )
    } else if intent_scopes(study_id, intent).is_empty() {
        Ok(())
    } else {
        super::validate_finalization_access(
            inner,
            study_id,
            None,
            FinalizationWriteKind::CanonicalStateReplacement,
        )
    }
}

/// The canonical state blobs a terminal intent replaces, by scope.
fn intent_states(study_id: StudyId, intent: &FinalizationIntent) -> Vec<(Scope, &StateBlob)> {
    [
        (Scope::Sampler(study_id), intent.sampler_state.as_ref()),
        (Scope::Scheduler(study_id), intent.scheduler_state.as_ref()),
    ]
    .into_iter()
    .filter_map(|(scope, state)| state.map(|state| (scope, state)))
    .collect()
}

/// The scopes a terminal intent replaces.
fn intent_scopes(study_id: StudyId, intent: &FinalizationIntent) -> Vec<Scope> {
    intent_states(study_id, intent)
        .into_iter()
        .map(|(scope, _)| scope)
        .collect()
}

fn terminal_with_intent_and_owner(
    storage: &MemStorage,
    request: TerminalRequest,
    intent: FinalizationIntent,
    finalization_owner: Option<FinalizationToken>,
) -> Result<OutboxKey> {
    // Read the clock before locking, as every other stamping write does, so
    // a slow clock never stretches the critical section.
    let now = storage.clock.now_millis();
    let mut guard = storage.write()?;
    let inner = &mut *guard;
    let trial_id = request.token.trial_id();
    let expected_key = OutboxKey::from_token(request.token);
    let study_id = inner
        .trials
        .get(&trial_id)
        .ok_or_else(|| super::no_trial(trial_id))?
        .study;
    validate_terminal_access(inner, study_id, finalization_owner, &intent)?;
    let existing_outbox = inner.outboxes.get(&expected_key);
    let targets = inner.lifecycle_effect_targets(&intent.effects);
    let states = inner.lifecycle_states(intent_scopes(study_id, &intent));
    let plan = {
        let facts = inner.lifecycle_facts(trial_id, &states, existing_outbox, &targets)?;
        lifecycle::plan_lifecycle(
            &facts,
            LifecycleRequest::Terminal {
                request: &request,
                intent: &intent,
            },
        )?
    };
    let LifecyclePlan::Terminal { key } = plan else {
        return Err(Error::Storage(
            "terminal planner returned wrong plan".into(),
        ));
    };
    let current_trial = inner
        .trials
        .get(&trial_id)
        .ok_or_else(|| super::no_trial(trial_id))?
        .trial
        .clone();
    let next_seq = inner.next_seq_for(trial_id)?;
    let mut updated = current_trial;
    request.outcome.apply_to(&mut updated);
    updated.finished_at_millis = Some(now);
    for (scope, state) in intent_states(study_id, &intent) {
        inner.states.insert(scope, state.clone());
    }
    inner
        .lifecycle
        .get_mut(&trial_id)
        .ok_or_else(|| super::unsupported("terminal"))?
        .owner = None;
    inner.commit_trial_at(trial_id, updated, next_seq)?;
    inner.outboxes.insert(
        study_id,
        OutboxRecord {
            key,
            terminal: request.outcome,
            phase: OutboxPhase::Initial,
            intent,
            completed_effects: Vec::new(),
        },
    );
    Ok(key)
}

fn advance_outbox_with_owner(
    storage: &MemStorage,
    request: OutboxAdvanceRequest,
    finalization_owner: Option<FinalizationToken>,
) -> Result<OutboxPhase> {
    let mut guard = storage.write()?;
    let inner = &mut *guard;
    let trial_study = inner
        .trials
        .get(&request.key.trial_id())
        .ok_or_else(|| super::no_trial(request.key.trial_id()))?
        .study;
    if finalization_owner.is_some() {
        super::validate_finalization_access(
            inner,
            trial_study,
            finalization_owner,
            FinalizationWriteKind::Owned,
        )?;
    }
    let targets = inner.lifecycle_effect_targets(&request.effects);
    let mut scopes = Vec::new();
    if request.sampler_state.is_some() {
        scopes.push(Scope::Sampler(trial_study));
    }
    if request.scheduler_state.is_some() {
        scopes.push(Scope::Scheduler(trial_study));
    }
    let states = inner.lifecycle_states(scopes);
    let plan = {
        let facts = inner.lifecycle_facts(
            request.key.trial_id(),
            &states,
            inner.outboxes.get(&request.key),
            &targets,
        )?;
        lifecycle::plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&request))?
    };
    let LifecyclePlan::AdvanceOutbox { phase, changed } = plan else {
        return Err(Error::Storage("outbox planner returned wrong plan".into()));
    };
    if !changed {
        return Ok(phase);
    }
    if finalization_owner.is_none() {
        if request.sampler_state.is_some() || request.scheduler_state.is_some() {
            super::validate_finalization_access(
                inner,
                trial_study,
                None,
                FinalizationWriteKind::OutboxAdvance,
            )?;
        } else if matches!(request.phase, OutboxPhase::Initial | OutboxPhase::Sampler) {
            super::validate_finalization_access(
                inner,
                trial_study,
                None,
                FinalizationWriteKind::InitialSamplerAdvance,
            )?;
        }
    }
    let mut record = inner
        .outboxes
        .get(&request.key)
        .cloned()
        .ok_or_else(|| inner.missing_outbox(request.key))?;
    if let Some(state) = request.sampler_state {
        inner
            .states
            .insert(Scope::Sampler(trial_study), state.clone());
        record.intent.sampler_state = Some(state);
    }
    if let Some(state) = request.scheduler_state {
        inner
            .states
            .insert(Scope::Scheduler(trial_study), state.clone());
        record.intent.scheduler_state = Some(state);
    }
    for effect in request.effects {
        if !record
            .intent
            .effects
            .iter()
            .any(|existing| existing.id == effect.id)
        {
            record.intent.effects.push(effect);
        }
    }
    record.phase = phase;
    inner.outboxes.insert(trial_study, record);
    Ok(phase)
}

impl TrialLifecycleStorage for MemStorage {
    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        let now = self.clock.now_millis();
        let mut guard = self.write()?;
        let inner = &mut *guard;
        inner.reserve_lifecycle_trial(request.study, request.max_trials, request.template, 0, now)
    }

    fn abandon(&self, request: AbandonRequest) -> Result<bool> {
        let now = self.clock.now_millis();
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let trial_id = request.reservation.trial_id();
        let life = inner.lifecycle_entry(trial_id)?;
        let current = inner
            .trials
            .get(&trial_id)
            .ok_or_else(|| super::no_trial(trial_id))?;
        if current.trial.state != TrialState::Waiting || life.owner.is_some() {
            return Ok(false);
        }

        let next_seq = inner.next_seq_for(trial_id)?;
        let mut updated = current.trial.clone();
        updated.error = Some(request.reason);
        updated.state = TrialState::Failed;
        updated.finished_at_millis = Some(now);
        inner.commit_trial_at(trial_id, updated, next_seq)?;
        Ok(true)
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        self.read()?.observation(trial)
    }

    fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
        let guard = self.read()?;
        if !guard.studies.contains_key(&study) {
            return Err(super::no_study(study));
        }
        finalization::read_finalization_observation(study, super::finalization_blob(&guard, study))
    }

    fn acquire_finalization(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<FinalizationToken> {
        let mut guard = self.write()?;
        if !guard.studies.contains_key(&request.study) {
            return Err(super::no_study(request.study));
        }
        let scope = finalization::finalization_scope(request.study);
        let (blob, token) = {
            let current = guard.states.get(&scope);
            finalization::plan_finalization_acquire(current, request)?
        };
        guard.states.insert(scope, blob);
        Ok(token)
    }

    fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
        let mut guard = self.write()?;
        if !guard.studies.contains_key(&token.study()) {
            return Err(super::no_study(token.study()));
        }
        let scope = finalization::finalization_scope(token.study());
        let (blob, observation) = {
            let current = guard.states.get(&scope);
            finalization::plan_finalization_renew(current, token)?
        };
        guard.states.insert(scope, blob);
        Ok(observation)
    }

    fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
        let mut guard = self.write()?;
        if !guard.studies.contains_key(&token.study()) {
            return Err(super::no_study(token.study()));
        }
        let scope = finalization::finalization_scope(token.study());
        let (blob, result) = {
            let current = guard.states.get(&scope);
            finalization::plan_finalization_release(current, token)?
        };
        guard.states.insert(scope, blob);
        Ok(result)
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        let trial_id = match request.target {
            ClaimTarget::Reservation(reservation) => reservation.trial_id(),
            ClaimTarget::Paused(trial) => trial,
        };
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let states = request
            .state
            .as_ref()
            .map_or_else(BTreeMap::new, |(scope, _)| {
                inner.lifecycle_states([scope.clone()])
            });
        let plan = {
            let facts = inner.lifecycle_facts(trial_id, &states, None, &[])?;
            lifecycle::plan_lifecycle(&facts, LifecycleRequest::Claim(&request))?
        };
        let LifecyclePlan::Claim {
            epoch,
            heartbeat_seq,
            ..
        } = plan
        else {
            return Err(Error::Storage("claim planner returned wrong plan".into()));
        };
        let next_seq = inner.next_seq_for(trial_id)?;
        // Every lookup that can fail runs before the first write, and the
        // study's `seen` map is extended in place rather than cloned and
        // written back on every claim.
        let Inner {
            trials,
            studies,
            states,
            lifecycle,
            ..
        } = &mut *inner;
        let current = trials
            .get(&trial_id)
            .ok_or_else(|| super::no_trial(trial_id))?;
        let study_id = current.study;
        let mut updated = current.trial.clone();
        let study = studies
            .get_mut(&study_id)
            .ok_or_else(|| super::no_study(study_id))?;
        let life = lifecycle
            .get_mut(&trial_id)
            .ok_or_else(|| super::unsupported("claim"))?;

        apply_param_batch(&mut updated, &mut study.seen, &request.params);
        updated.state = TrialState::Running;
        updated.worker = Some(request.worker);
        updated.heartbeat_millis = Some(request.heartbeat_millis);
        if let Some((scope, blob)) = request.state {
            states.insert(scope, blob);
        }
        life.owner = Some(request.worker);
        life.epoch = epoch;
        life.heartbeat_seq = heartbeat_seq;
        inner.commit_trial_at(trial_id, updated, next_seq)?;

        Ok(TrialOwnerToken::new(trial_id, request.worker, epoch))
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        let mut guard = self.write()?;
        let inner = &mut *guard;
        if !inner.token_matches(request.token)? {
            return Err(Error::LeaseLost);
        }
        let trial_id = request.token.trial_id();
        let current = inner
            .trials
            .get(&trial_id)
            .ok_or_else(|| super::no_trial(trial_id))?;
        let life = inner
            .lifecycle
            .get(&trial_id)
            .copied()
            .ok_or_else(|| super::unsupported("renew"))?;
        let next_heartbeat_seq = life
            .heartbeat_seq
            .checked_add(1)
            .ok_or_else(|| super::overflow("heartbeat sequence"))?;
        let next_seq = inner.next_seq_for(trial_id)?;
        let mut updated = current.trial.clone();
        updated.heartbeat_millis = Some(request.heartbeat_millis);
        inner
            .lifecycle
            .get_mut(&trial_id)
            .ok_or_else(|| super::unsupported("renew"))?
            .heartbeat_seq = next_heartbeat_seq;
        inner.commit_trial_at(trial_id, updated, next_seq)?;

        Ok(LeaseObservation::new(
            trial_id,
            TrialState::Running,
            Some(request.token.worker()),
            request.token.epoch(),
            Some(request.heartbeat_millis),
            next_heartbeat_seq,
        ))
    }

    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
        let now = self.clock.now_millis();
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let trial_id = request.observation.trial_id();
        let study_id = inner
            .trials
            .get(&trial_id)
            .ok_or_else(|| super::no_trial(trial_id))?
            .study;
        let observed_key = request
            .observation
            .owner()
            .map(|owner| OutboxKey::new(trial_id, owner, request.observation.epoch()));
        let existing_outbox = observed_key.and_then(|key| inner.outboxes.get(&key));
        let targets = inner.lifecycle_effect_targets(&request.intent.effects);
        let mut scopes = Vec::new();
        if request.intent.sampler_state.is_some() {
            scopes.push(Scope::Sampler(study_id));
        }
        if request.intent.scheduler_state.is_some() {
            scopes.push(Scope::Scheduler(study_id));
        }
        let states = inner.lifecycle_states(scopes);
        let plan = {
            let facts = inner.lifecycle_facts(trial_id, &states, existing_outbox, &targets)?;
            lifecycle::plan_lifecycle(&facts, LifecycleRequest::FailStale(&request))?
        };
        let key = match plan {
            LifecyclePlan::StaleRaceLost => return Ok(false),
            LifecyclePlan::StaleWon { key } => key,
            _ => return Err(Error::Storage("stale planner returned wrong plan".into())),
        };
        if request.intent.sampler_state.is_some() || request.intent.scheduler_state.is_some() {
            super::validate_finalization_access(
                inner,
                study_id,
                None,
                FinalizationWriteKind::CanonicalStateReplacement,
            )?;
        }
        let current = inner
            .trials
            .get(&trial_id)
            .ok_or_else(|| super::no_trial(trial_id))?;
        let next_seq = inner.next_seq_for(trial_id)?;
        let terminal = TerminalOutcome::Failed(request.reason);
        let mut updated = current.trial.clone();
        if let TerminalOutcome::Failed(reason) = &terminal {
            updated.error = Some(reason.clone());
            updated.state = TrialState::Failed;
        }
        updated.finished_at_millis = Some(now);
        if let Some(state) = &request.intent.sampler_state {
            inner.states.insert(Scope::Sampler(study_id), state.clone());
        }
        if let Some(state) = &request.intent.scheduler_state {
            inner
                .states
                .insert(Scope::Scheduler(study_id), state.clone());
        }
        inner
            .lifecycle
            .get_mut(&trial_id)
            .ok_or_else(|| super::unsupported("fail_stale"))?
            .owner = None;
        inner.commit_trial_at(trial_id, updated, next_seq)?;
        inner.outboxes.insert(
            study_id,
            OutboxRecord {
                key,
                terminal,
                phase: OutboxPhase::Initial,
                intent: request.intent,
                completed_effects: Vec::new(),
            },
        );
        Ok(true)
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        apply_fenced_mutation_with_owner(self, request, None)
    }

    fn mutate_owned(&self, owner: FinalizationToken, request: FencedMutationRequest) -> Result<()> {
        apply_fenced_mutation_with_owner(self, request, Some(owner))
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        self.terminal_with_intent(request, FinalizationIntent::default())
            .map(|_| ())
    }

    fn terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        terminal_with_intent_and_owner(self, request, intent, None)
    }

    fn terminal_with_intent_owned(
        &self,
        owner: FinalizationToken,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        terminal_with_intent_and_owner(self, request, intent, Some(owner))
    }

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        advance_outbox_with_owner(self, request, None)
    }

    fn advance_outbox_owned(
        &self,
        owner: FinalizationToken,
        request: OutboxAdvanceRequest,
        _operation: OperationId,
    ) -> Result<OutboxPhase> {
        advance_outbox_with_owner(self, request, Some(owner))
    }

    fn get_outbox(&self, key: OutboxKey) -> Result<Option<OutboxRecord>> {
        Ok(self.read()?.outboxes.get(&key).cloned())
    }

    fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
        Ok(self.read()?.outboxes.values().cloned().collect())
    }

    fn list_outbox_page(&self, request: OutboxPageRequest) -> Result<OutboxPage> {
        use crate::storage::outbox_page::BorrowedOutboxRecord;

        let guard = self.read()?;
        let inner = &*guard;
        request.validate()?;
        let study_id = request.study();
        let study = inner
            .studies
            .get(&study_id)
            .ok_or_else(|| super::no_study(study_id))?;
        let horizon = if let Some(cursor) = request.after() {
            if cursor.study() != study_id {
                return Err(Error::Conflict(
                    "outbox page cursor belongs to another study".into(),
                ));
            }
            if cursor.horizon() > study.seq {
                return Err(Error::Conflict(
                    "outbox page cursor is beyond the current study history".into(),
                ));
            }
            let record = inner.outboxes.get(&cursor.key()).ok_or_else(|| {
                Error::Conflict("outbox page cursor anchor is no longer present".into())
            })?;
            let trial = inner.trials.get(&cursor.key().trial_id()).ok_or_else(|| {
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
            lifecycle::validate_outbox_terminal("outbox", cursor.key(), record, trial.trial.state)?;
            cursor.horizon()
        } else {
            study.seq
        };

        // The study's trials are read in sequence order from the cursor's
        // position, each with its own outboxes, so a page visits the records
        // at and after its cursor instead of every outbox of the study.
        // Candidates thus arrive in ascending position, and the assembler's
        // retained limit, one record past the page, is all it can keep.
        let after = request
            .after()
            .map(|cursor| (cursor.position(), cursor.key()));
        let start = after.map_or(0, |(position, _)| position);
        let records = study
            .updates
            .range(start..)
            .take_while(|&(&seq, _)| seq <= horizon)
            .flat_map(|(_, &trial_id)| inner.outboxes.of_trial(trial_id));
        let candidates = records.filter_map(|(key, record)| {
            let trial = inner.trials.get(&key.trial_id())?;
            if trial.study != study_id || trial.seq > horizon {
                // An unrelated corrupt record cannot make another study's
                // traversal fail. A cursor pointing at it is rejected above,
                // where the requested study is known. Records created after
                // the first page's horizon belong to a later traversal.
                return None;
            }
            if after.is_some_and(|after| (trial.seq, *key) <= after) {
                return None;
            }
            if !trial.trial.state.is_finished() {
                return Some(Err(Error::Conflict(format!(
                    "outbox {}:{} belongs to nonterminal trial {}",
                    key.trial_id(),
                    key.epoch(),
                    key.trial_id()
                ))));
            }
            Some(
                lifecycle::validate_outbox_terminal("outbox", *key, record, trial.trial.state).map(
                    |()| BorrowedOutboxRecord {
                        terminal_seq: trial.seq,
                        key: *key,
                        record,
                    },
                ),
            )
        });
        let candidates = candidates.take(request.max_records().saturating_add(1));

        outbox_page::collect_bounded(&request, horizon, candidates)
    }

    fn complete_outbox_effect(&self, request: OutboxEffectCompletion) -> Result<()> {
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let record = inner
            .outboxes
            .get(&request.key.outbox())
            .ok_or_else(|| inner.missing_outbox(request.key.outbox()))?;
        let effect = record
            .intent
            .effects
            .iter()
            .find(|effect| effect.id == request.key.effect_id())
            .cloned()
            .ok_or_else(|| {
                Error::NotFound(format!(
                    "outbox effect {}:{}",
                    request.key.outbox().trial_id(),
                    request.key.effect_id()
                ))
            })?;
        if record.completed_effects.contains(&request.key) {
            return Ok(());
        }
        if matches!(effect.effect, OutboxEffect::CreateReplacement(_))
            && !inner.replacement_effects.contains_key(&request.key)
        {
            return Err(Error::Conflict(
                "replacement effect must be completed by create_replacement".into(),
            ));
        }
        let record = inner
            .outboxes
            .get_mut(&request.key.outbox())
            .ok_or_else(|| {
                Error::NotFound(format!(
                    "outbox {}:{}",
                    request.key.outbox().trial_id(),
                    request.key.outbox().epoch()
                ))
            })?;
        record.completed_effects.push(request.key);
        Ok(())
    }

    fn create_replacement(&self, effect_key: OutboxEffectKey) -> Result<ReplacementOutcome> {
        let now = self.clock.now_millis();
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let record = inner
            .outboxes
            .get(&effect_key.outbox())
            .ok_or_else(|| inner.missing_outbox(effect_key.outbox()))?;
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
        if let Some(reservation) = inner.replacement_effects.get(&effect_key) {
            return Ok(ReplacementOutcome::AlreadyCreated(*reservation));
        }
        let OutboxEffect::CreateReplacement(replacement) = effect.effect else {
            return Err(Error::Conflict(
                "outbox effect is not replacement creation".into(),
            ));
        };
        let source_study = inner
            .trials
            .get(&effect_key.outbox().trial_id())
            .ok_or_else(|| super::no_trial(effect_key.outbox().trial_id()))?
            .study;
        let targets = inner.lifecycle_effect_targets(&record.intent.effects);
        let next_scope = outbox::replacement_scope(source_study, TrialId::new(inner.next_trial));
        let states = inner.lifecycle_states([next_scope]);
        let plan = {
            let facts = inner.lifecycle_facts(
                effect_key.outbox().trial_id(),
                &states,
                Some(record),
                &targets,
            )?;
            lifecycle::plan_lifecycle(&facts, LifecycleRequest::CreateReplacement(effect_key))?
        };
        let (next_trial, metadata) = match plan {
            LifecyclePlan::ReplacementExhausted => return Ok(ReplacementOutcome::Exhausted),
            LifecyclePlan::CreateReplacement {
                trial: next_trial,
                metadata,
                ..
            } => (next_trial, metadata),
            _ => {
                return Err(Error::Storage(
                    "replacement planner returned wrong plan".into(),
                ));
            }
        };
        let next_scope = outbox::replacement_scope(source_study, next_trial);
        let outcome = inner.reserve_lifecycle_trial(
            source_study,
            replacement.max_trials,
            Some(replacement.template),
            replacement.attempt,
            now,
        )?;
        let ReservationOutcome::Created(reservation) = outcome else {
            return Ok(ReplacementOutcome::Exhausted);
        };
        debug_assert_eq!(
            reservation.trial_id(),
            next_trial,
            "the reservation must create the trial the replacement was planned for"
        );
        inner.states.insert(next_scope, metadata);
        inner.replacement_effects.insert(effect_key, reservation);
        let record = inner
            .outboxes
            .get_mut(&effect_key.outbox())
            .ok_or_else(|| {
                Error::NotFound(format!(
                    "outbox {}:{}",
                    effect_key.outbox().trial_id(),
                    effect_key.outbox().epoch()
                ))
            })?;
        record.completed_effects.push(effect_key);
        Ok(ReplacementOutcome::Created(reservation))
    }

    fn put_finalized_state(&self, request: FinalizedStateRequest) -> Result<()> {
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let states = inner.lifecycle_states([request.scope.clone()]);
        let plan = {
            let facts = inner.lifecycle_facts(request.trial, &states, None, &[])?;
            lifecycle::plan_lifecycle(&facts, LifecycleRequest::FinalizedState(&request))?
        };
        debug_assert!(
            matches!(plan, LifecyclePlan::FinalizedState),
            "the lifecycle planner answers a finalized-state request only with `FinalizedState`"
        );
        inner.states.insert(request.scope, request.blob);
        Ok(())
    }
}
