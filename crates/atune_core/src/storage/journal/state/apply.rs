//! journal state replay application.

use super::{
    BTreeMap, BTreeSet, ClaimRequest, ClaimTarget, Distribution, Error, FailStaleRequest,
    FencedMutation, FencedMutationOp, FencedMutationRequest, FinalizationIntent, FrozenTrial,
    JournalState, LifecycleEntry, LifecyclePlan, LifecycleRequest, LifecycleStateWrite,
    OutboxAdvanceRequest, OutboxEffect, OutboxEffectIntent, OutboxEffectKey, OutboxKey,
    OutboxPhase, OutboxRecord, ParamEntry, ParamValue, Result, SafeF64, Scope, StateBlob,
    StudyConfig, StudyEntry, StudyId, TerminalOutcome, TerminalOutcomeOp, TerminalRequest,
    TrialEntry, TrialId, TrialNumber, TrialOwnerToken, TrialReservation, TrialState,
    TrialTemplateRepr, UserAttrs, WorkerId,
};
use crate::storage::journal::record;
use crate::storage::{FinalizedStateRequest, lifecycle};
use crate::trial::Intermediate;
use crate::{attrs, storage};

struct ReplacementPayload<'a> {
    study: StudyId,
    trial: TrialId,
    number: TrialNumber,
    template: Option<&'a TrialTemplateRepr>,
    attempt: u32,
    retry_of: Option<TrialId>,
}

struct ClaimApplication<'a> {
    trial: TrialId,
    worker: WorkerId,
    heartbeat_millis: u64,
    lease: (u64, u64),
    params: &'a [ParamEntry],
    write: Option<&'a LifecycleStateWrite>,
    study_id: StudyId,
    current: FrozenTrial,
}

struct TerminalApplication<'a> {
    trial: TrialId,
    key: OutboxKey,
    study_id: StudyId,
    current: FrozenTrial,
    outcome: TerminalOutcome,
    intent: Option<&'a FinalizationIntent>,
    at: u64,
}

impl JournalState {
    /// Applies a `create-study` op, checking the identity replay derives.
    pub(crate) fn apply_create_study(&mut self, study: StudyId, cfg: &StudyConfig) -> Result<()> {
        if study.get() != self.next_study {
            return Err(super::corrupt(&format!(
                "{study} was recorded where replay derives study#{}",
                self.next_study
            )));
        }
        self.next_study = study
            .get()
            .checked_add(1)
            .ok_or_else(|| super::overflow("study id"))?;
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
    pub(crate) fn apply_study_user_attr(
        &mut self,
        study: StudyId,
        key: &str,
        value: &serde_json::Value,
    ) -> Result<()> {
        attrs::validate_user_attr_key(key)
            .map_err(|error| super::corrupt(&format!("study user attribute key: {error}")))?;
        self.studies
            .get_mut(&study)
            .ok_or_else(|| super::corrupt(&format!("user attribute for unknown study {study}")))?
            .user_attrs
            .insert(key.to_owned(), value.clone());
        Ok(())
    }

    /// Applies a raw unfinished-trial user-attribute write.
    pub(crate) fn apply_trial_user_attr(
        &mut self,
        trial: TrialId,
        key: &str,
        value: &serde_json::Value,
    ) -> Result<()> {
        attrs::validate_user_attr_key(key)
            .map_err(|error| super::corrupt(&format!("trial user attribute key: {error}")))?;
        if self.lifecycle.contains_key(&trial) {
            return Err(super::corrupt(&format!(
                "raw user attribute was recorded for lifecycle-managed {trial}"
            )));
        }
        let entry = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::corrupt(&format!("user attribute for unknown {trial}")))?;
        if entry.trial.state.is_finished() {
            return Err(super::corrupt(&format!(
                "user attribute follows terminal state {:?} for {trial}",
                entry.trial.state
            )));
        }
        self.edit(trial, |record| {
            record.user_attrs.insert(key.to_owned(), value.clone());
        })
    }

    /// Applies the atomic lifecycle reservation/create op.
    pub(crate) fn apply_lifecycle_reserve(
        &mut self,
        study: StudyId,
        id: TrialId,
        number: TrialNumber,
        template: Option<&TrialTemplateRepr>,
        managed: bool,
        at: u64,
    ) -> Result<()> {
        if !managed {
            return Err(super::corrupt(
                "lifecycle reserve is missing its managed marker",
            ));
        }
        if self.lifecycle.contains_key(&id) {
            return Err(super::corrupt(&format!("lifecycle reserve repeats {id}")));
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
    pub(crate) fn apply_lifecycle_abandon(
        &mut self,
        trial: TrialId,
        reason: &str,
        at: u64,
    ) -> Result<()> {
        let life = self.lifecycle_entry(trial)?;
        let current = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
        if current.trial.state != TrialState::Waiting || life.owner.is_some() {
            return Err(super::corrupt(&format!(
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
    #[expect(
        clippy::too_many_arguments,
        reason = "the replay shape mirrors the single durable claim operation"
    )]
    pub(crate) fn apply_lifecycle_claim(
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
        let (study_id, current) = validate_claim_source(self, trial, from)?;
        let request = claim_request(trial, from, worker, heartbeat_millis, params, state);
        let states = claim_states(self, state);
        validate_claim_plan(self, trial, &request, (epoch, heartbeat_seq), &states)?;
        apply_claim(
            self,
            ClaimApplication {
                trial,
                worker,
                heartbeat_millis,
                lease: (epoch, heartbeat_seq),
                params,
                write: state,
                study_id,
                current,
            },
        )
    }

    /// Applies a heartbeat renewal and its sequence number.
    pub(crate) fn apply_lifecycle_renew(
        &mut self,
        trial: TrialId,
        worker: WorkerId,
        epoch: u64,
        heartbeat_millis: u64,
        heartbeat_seq: u64,
    ) -> Result<()> {
        let current = validate_renewal(self, trial, worker, epoch, heartbeat_seq)?;
        let next_seq = self.next_seq_for(trial)?;
        let mut updated = current;
        updated.heartbeat_millis = Some(heartbeat_millis);
        self.lifecycle
            .get_mut(&trial)
            .ok_or_else(|| super::unsupported("renew"))?
            .heartbeat_seq = heartbeat_seq;
        self.commit_trial_at(trial, updated, next_seq)
    }

    /// Applies stale failure only when every observed lease field still
    /// matches and the supplied observation is stale.
    pub(super) fn apply_lifecycle_fail_stale(
        &mut self,
        replay: &FailStaleReplayRequest,
        at: u64,
    ) -> Result<()> {
        let request = &replay.request;
        let trial = request.observation.trial_id();
        let effective_intent = request.intent.clone();
        let current = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
        let states = self.lifecycle_states(lifecycle::state_scopes(
            current.study,
            effective_intent.sampler_state.as_ref(),
            effective_intent.scheduler_state.as_ref(),
        ));
        let existing_outbox = stale_outbox(
            self,
            trial,
            request.observation.owner(),
            request.observation.epoch(),
        );
        validate_stale_plan(self, trial, request, existing_outbox.as_ref(), &states)?;
        apply_stale_failure(
            self,
            request,
            replay.intent_present,
            current.study,
            current.trial.clone(),
            at,
        )
    }

    /// Applies one fenced mutation, including any state blob, as one trial
    /// sequence change.
    pub(crate) fn apply_lifecycle_fenced(
        &mut self,
        trial: TrialId,
        worker: WorkerId,
        epoch: u64,
        mutation: &FencedMutationOp,
    ) -> Result<()> {
        let current = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
        let study_id = current.study;
        let mutation_for_plan = fenced_request_mutation(mutation);
        let states = self.lifecycle_states(mutation_for_plan.lifecycle_scopes(study_id));
        let fenced_request = FencedMutationRequest::new(
            TrialOwnerToken::new(trial, worker, epoch),
            mutation_for_plan,
        );
        let facts = self.lifecycle_facts(trial, &states, None, &[])?;
        let (pause, planned_constraint_arity) = fenced_plan(&facts, &fenced_request)?;
        let study = self
            .studies
            .get(&study_id)
            .ok_or_else(|| super::no_study(study_id))?;
        let mut updated = current.trial.clone();
        let mut seen = study.seen.clone();
        let constraint_arity = planned_constraint_arity;
        let applied = apply_fenced_mutation(mutation, &mut updated, &mut seen, constraint_arity);
        let next_seq = self.next_seq_for(trial)?;
        self.studies
            .get_mut(&study_id)
            .ok_or_else(|| super::no_study(study_id))?
            .seen = seen;
        self.studies
            .get_mut(&study_id)
            .ok_or_else(|| super::no_study(study_id))?
            .constraint_arity = constraint_arity;
        write_fenced_states(
            &mut self.states,
            study_id,
            applied.state_write,
            applied.seam_state,
        );
        debug_assert_eq!(
            pause, applied.pause,
            "the lifecycle planner and this backend's mutation must agree on whether the commit pauses the trial"
        );
        release_fenced_owner(self, trial, applied.pause)?;
        self.commit_trial_at(trial, updated, next_seq)
    }

    /// Applies one outbox phase advance, replacing seam state and appending
    /// newly discovered effects before moving the durable cursor.
    pub(crate) fn apply_outbox_advance(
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
            .ok_or_else(|| super::corrupt(&format!("advance unknown outbox {key:?}")))?;
        let advance = OutboxAdvanceRequest {
            key,
            phase,
            sampler_state: sampler_state.cloned(),
            scheduler_state: scheduler_state.cloned(),
            effects: effects.to_vec(),
        };
        let (planned_phase, changed, study_id) =
            plan_outbox_advance(self, &record, &advance, effects)?;
        if !changed {
            return Ok(());
        }
        commit_outbox_advance(self, record, &advance, planned_phase, study_id);
        Ok(())
    }

    /// Applies an externally acknowledged effect idempotently.
    pub(crate) fn apply_outbox_effect_complete(&mut self, key: OutboxEffectKey) -> Result<()> {
        let record = self
            .outboxes
            .get(&key.outbox())
            .cloned()
            .ok_or_else(|| super::corrupt(&format!("complete unknown outbox {key:?}")))?;
        let effect = record
            .intent
            .effects
            .iter()
            .find(|effect| effect.id == key.effect_id())
            .ok_or_else(|| super::corrupt("complete unknown outbox effect"))?;
        if record.completed_effects.contains(&key) {
            return Ok(());
        }
        if matches!(effect.effect, OutboxEffect::CreateReplacement(_))
            && !self.replacement_effects.contains_key(&key)
        {
            return Err(super::corrupt(
                "replacement effect completed without a replacement result",
            ));
        }
        self.outboxes
            .get_mut(&key.outbox())
            .ok_or_else(|| super::corrupt("complete outbox disappeared"))?
            .completed_effects
            .push(key);
        Ok(())
    }

    /// Applies replacement creation and its effect acknowledgement in one
    /// replay step.
    #[expect(
        clippy::too_many_arguments,
        reason = "the durable replacement record carries identity and lineage"
    )]
    pub(crate) fn apply_outbox_replacement(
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
            return Err(super::corrupt("replacement effect is recorded twice"));
        }
        let payload = ReplacementPayload {
            study,
            trial,
            number,
            template,
            attempt,
            retry_of,
        };
        let (scope, state) = self.replacement_state(effect_key, &payload)?;
        self.apply_lifecycle_reserve(study, trial, number, template, true, at)?;
        self.trials
            .get_mut(&trial)
            .ok_or_else(|| super::corrupt("replacement trial disappeared"))?
            .trial
            .retries = attempt;
        self.states.insert(scope, state);
        self.replacement_effects
            .insert(effect_key, TrialReservation::new(trial));
        self.outboxes
            .get_mut(&effect_key.outbox())
            .ok_or_else(|| super::corrupt("replacement outbox disappeared"))?
            .completed_effects
            .push(effect_key);
        Ok(())
    }

    fn replacement_state(
        &self,
        effect_key: OutboxEffectKey,
        payload: &ReplacementPayload<'_>,
    ) -> Result<(Scope, StateBlob)> {
        let (record, replacement) = self.replacement_intent(effect_key)?;
        let source = self
            .trials
            .get(&effect_key.outbox().trial_id())
            .ok_or_else(|| super::no_trial(effect_key.outbox().trial_id()))?;
        let next_scope = storage::replacement_scope(source.study, TrialId::new(self.next_trial));
        let states = self.lifecycle_states([next_scope]);
        let targets = self.lifecycle_effect_targets(&record.intent.effects);
        let plan = {
            let facts = self.lifecycle_facts(
                effect_key.outbox().trial_id(),
                &states,
                Some(&record),
                &targets,
            )?;
            lifecycle::plan_lifecycle(&facts, LifecycleRequest::CreateReplacement(effect_key))?
        };
        let (planned_trial, planned_number, planned_metadata) = replacement_plan(plan)?;
        validate_replacement_payload(
            &replacement,
            payload.attempt,
            payload.retry_of,
            payload.template,
        )?;
        validate_replacement_source(
            source.study,
            payload.study,
            replacement.retry_of,
            effect_key,
        )?;
        let scope = storage::replacement_scope(payload.study, payload.trial);
        validate_replacement_identity(
            payload.trial,
            payload.number,
            planned_trial,
            planned_number,
            &planned_metadata,
            payload.attempt,
            payload.retry_of,
        )?;
        Ok((scope, planned_metadata))
    }

    fn replacement_intent(
        &self,
        effect_key: OutboxEffectKey,
    ) -> Result<(OutboxRecord, storage::ReplacementSpec)> {
        let record = self
            .outboxes
            .get(&effect_key.outbox())
            .cloned()
            .ok_or_else(|| super::corrupt("replacement references unknown outbox"))?;
        let effect = record
            .intent
            .effects
            .iter()
            .find(|effect| effect.id == effect_key.effect_id())
            .ok_or_else(|| super::corrupt("replacement references unknown effect"))?;
        let OutboxEffect::CreateReplacement(replacement) = &effect.effect else {
            return Err(super::corrupt(
                "replacement op references a non-replacement effect",
            ));
        };
        if record.completed_effects.contains(&effect_key) {
            return Err(super::corrupt("replacement effect was already complete"));
        }
        let replacement = replacement.clone();
        Ok((record, replacement))
    }

    /// Applies a post-terminal, trial-scoped state replacement.
    pub(crate) fn apply_lifecycle_finalized_state(
        &mut self,
        trial: TrialId,
        scope: &Scope,
        blob: &StateBlob,
    ) -> Result<()> {
        let states = self.lifecycle_states([scope.clone()]);
        let request = FinalizedStateRequest::new(trial, scope.clone(), blob.clone());
        let facts = self.lifecycle_facts(trial, &states, None, &[])?;
        let plan = lifecycle::plan_lifecycle(&facts, LifecycleRequest::FinalizedState(&request))?;
        debug_assert!(
            matches!(plan, LifecyclePlan::FinalizedState),
            "the lifecycle planner answers a finalized-state request only with `FinalizedState`"
        );
        self.states.insert(scope.clone(), blob.clone());
        Ok(())
    }

    /// Applies one terminal outcome, including values/error/state and owner
    /// release, as one durable operation.
    pub(crate) fn apply_lifecycle_terminal(
        &mut self,
        trial: TrialId,
        worker: WorkerId,
        epoch: u64,
        outcome: &TerminalOutcomeOp,
        intent: Option<&FinalizationIntent>,
        at: u64,
    ) -> Result<()> {
        let expected_key = OutboxKey::new(trial, worker, epoch);
        let terminal_outcome = TerminalOutcome::from(outcome);
        let (key, study_id, current) = validate_terminal_plan(
            self,
            trial,
            worker,
            epoch,
            &terminal_outcome,
            intent,
            expected_key,
        )?;
        apply_terminal(
            self,
            TerminalApplication {
                trial,
                key,
                study_id,
                current,
                outcome: terminal_outcome,
                intent,
                at,
            },
        )
    }

    /// Commits a prepared trial snapshot and one study-local sequence number.
    pub(crate) fn commit_trial_at(
        &mut self,
        trial: TrialId,
        updated: FrozenTrial,
        seq: u64,
    ) -> Result<()> {
        let study_id = self
            .trials
            .get(&trial)
            .map(|entry| entry.study)
            .ok_or_else(|| super::no_trial(trial))?;
        let entry = self
            .trials
            .get_mut(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
        let study = self
            .studies
            .get_mut(&study_id)
            .ok_or_else(|| super::no_study(study_id))?;
        study.updates.remove(&(entry.seq, trial));
        study.updates.insert((seq, trial));
        entry.trial = updated;
        entry.seq = seq;
        study.seq = seq;
        Ok(())
    }

    /// Applies a `create-trial` op, checking both identities replay derives.
    pub(crate) fn apply_create_trial(
        &mut self,
        study: StudyId,
        id: TrialId,
        number: TrialNumber,
        template: Option<&TrialTemplateRepr>,
        at: u64,
        worker: Option<WorkerId>,
    ) -> Result<()> {
        if id.get() != self.next_trial {
            return Err(super::corrupt(&format!(
                "{id} was recorded where replay derives trial#{}",
                self.next_trial
            )));
        }
        let entry = self
            .studies
            .get_mut(&study)
            .ok_or_else(|| super::corrupt(&format!("{id} belongs to unknown {study}")))?;
        if number.get() != entry.next_number {
            return Err(super::corrupt(&format!(
                "{id} was recorded as {number} where replay derives trial-number#{}",
                entry.next_number
            )));
        }
        let next_number = number
            .get()
            .checked_add(1)
            .ok_or_else(|| super::overflow("trial number"))?;
        let seq = entry
            .seq
            .checked_add(1)
            .ok_or_else(|| super::overflow("sequence"))?;
        let next_trial = id
            .get()
            .checked_add(1)
            .ok_or_else(|| super::overflow("trial id"))?;

        let mut trial = FrozenTrial::new(id, number, study, at);
        if let Some(template) = template {
            // The fixed parameters of an enqueued (or forked) trial are known
            // before sampling; their distributions are not, so they are not
            // recorded here and are not checked for distribution compatibility until a
            // `write_params` supplies them.
            trial.params = record::assignment_from_repr(&template.fixed);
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
    pub(crate) fn apply_params(&mut self, trial: TrialId, params: &[ParamEntry]) -> Result<()> {
        let entry = self
            .trials
            .get_mut(&trial)
            .ok_or_else(|| super::corrupt(&format!("params for unknown {trial}")))?;
        let study = self.studies.get_mut(&entry.study).ok_or_else(|| {
            super::corrupt(&format!("{trial} belongs to unknown {}", entry.study))
        })?;
        let seq = study
            .seq
            .checked_add(1)
            .ok_or_else(|| super::overflow("sequence"))?;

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
    pub(crate) fn edit<F>(&mut self, trial: TrialId, edit: F) -> Result<()>
    where
        F: FnOnce(&mut FrozenTrial),
    {
        let entry = self
            .trials
            .get_mut(&trial)
            .ok_or_else(|| super::corrupt(&format!("a write against unknown {trial}")))?;
        let study = self.studies.get_mut(&entry.study).ok_or_else(|| {
            super::corrupt(&format!("{trial} belongs to unknown {}", entry.study))
        })?;
        let seq = study
            .seq
            .checked_add(1)
            .ok_or_else(|| super::overflow("sequence"))?;
        edit(&mut entry.trial);
        study.updates.remove(&(entry.seq, trial));
        study.updates.insert((seq, trial));
        study.seq = seq;
        entry.seq = seq;
        Ok(())
    }
}

fn validate_replacement_payload(
    replacement: &storage::ReplacementSpec,
    attempt: u32,
    retry_of: Option<TrialId>,
    template: Option<&TrialTemplateRepr>,
) -> Result<()> {
    if replacement.attempt != attempt
        || replacement.retry_of != retry_of
        || template != Some(&TrialTemplateRepr::from(&replacement.template))
    {
        return Err(super::corrupt(
            "replacement payload differs from its intent",
        ));
    }
    Ok(())
}

fn validate_claim_source(
    state: &JournalState,
    trial: TrialId,
    from: TrialState,
) -> Result<(StudyId, FrozenTrial)> {
    let life = state.lifecycle_entry(trial)?;
    let current = state
        .trials
        .get(&trial)
        .ok_or_else(|| super::no_trial(trial))?;
    if current.trial.state != from
        || !matches!(from, TrialState::Waiting | TrialState::Paused)
        || life.owner.is_some()
    {
        return Err(super::corrupt(&format!(
            "claim applied to non-claimable {trial}"
        )));
    }
    Ok((current.study, current.trial.clone()))
}

fn claim_request(
    trial: TrialId,
    from: TrialState,
    worker: WorkerId,
    heartbeat_millis: u64,
    params: &[ParamEntry],
    state: Option<&LifecycleStateWrite>,
) -> ClaimRequest {
    let target = if from == TrialState::Waiting {
        ClaimTarget::Reservation(TrialReservation::new(trial))
    } else {
        ClaimTarget::Paused(trial)
    };
    let request = ClaimRequest::new(target, worker, heartbeat_millis)
        .with_params(JournalState::params_from_repr(params));
    if let Some(state) = state {
        request.with_state(state.scope.clone(), state.blob.clone())
    } else {
        request
    }
}

fn claim_states(
    state: &JournalState,
    write: Option<&LifecycleStateWrite>,
) -> BTreeMap<Scope, StateBlob> {
    write.map_or_else(BTreeMap::new, |write| {
        state.lifecycle_states([write.scope.clone()])
    })
}

fn validate_claim_plan(
    state: &JournalState,
    trial: TrialId,
    request: &ClaimRequest,
    lease: (u64, u64),
    states: &BTreeMap<Scope, StateBlob>,
) -> Result<()> {
    let (epoch, heartbeat_seq) = lease;
    let facts = state.lifecycle_facts(trial, states, None, &[])?;
    let plan = lifecycle::plan_lifecycle(&facts, LifecycleRequest::Claim(request))?;
    let LifecyclePlan::Claim {
        epoch: planned_epoch,
        heartbeat_seq: planned_seq,
        ..
    } = plan
    else {
        return Err(Error::Storage("claim planner returned wrong plan".into()));
    };
    if epoch != planned_epoch || heartbeat_seq != planned_seq {
        return Err(super::corrupt(&format!(
            "claim epoch metadata for {trial} is inconsistent"
        )));
    }
    Ok(())
}

fn apply_claim(state: &mut JournalState, application: ClaimApplication<'_>) -> Result<()> {
    let ClaimApplication {
        trial,
        worker,
        heartbeat_millis,
        lease,
        params,
        write,
        study_id,
        current,
    } = application;
    let study = state
        .studies
        .get(&study_id)
        .ok_or_else(|| super::no_study(study_id))?;
    let next_seq = state.next_seq_for(trial)?;
    let mut updated = current;
    let mut seen = study.seen.clone();
    super::apply_param_entries(&mut updated, &mut seen, params);
    updated.state = TrialState::Running;
    updated.worker = Some(worker);
    updated.heartbeat_millis = Some(heartbeat_millis);
    state
        .studies
        .get_mut(&study_id)
        .ok_or_else(|| super::no_study(study_id))?
        .seen = seen;
    if let Some(write) = write {
        state.states.insert(write.scope.clone(), write.blob.clone());
    }
    let life = state
        .lifecycle
        .get_mut(&trial)
        .ok_or_else(|| super::unsupported("claim"))?;
    life.owner = Some(worker);
    life.epoch = lease.0;
    life.heartbeat_seq = lease.1;
    state.commit_trial_at(trial, updated, next_seq)
}

fn validate_renewal(
    state: &JournalState,
    trial: TrialId,
    worker: WorkerId,
    epoch: u64,
    heartbeat_seq: u64,
) -> Result<FrozenTrial> {
    let life = state.lifecycle_entry(trial)?;
    let current = state
        .trials
        .get(&trial)
        .ok_or_else(|| super::no_trial(trial))?;
    let expected = life
        .heartbeat_seq
        .checked_add(1)
        .ok_or_else(|| super::overflow("heartbeat sequence"))?;
    if current.trial.state != TrialState::Running
        || life.owner != Some(worker)
        || life.epoch != epoch
        || heartbeat_seq != expected
    {
        return Err(super::corrupt(&format!(
            "renew fence for {trial} is inconsistent"
        )));
    }
    Ok(current.trial.clone())
}

fn stale_outbox(
    state: &JournalState,
    trial: TrialId,
    owner: Option<WorkerId>,
    epoch: u64,
) -> Option<OutboxRecord> {
    owner.and_then(|owner| {
        state
            .outboxes
            .get(&OutboxKey::new(trial, owner, epoch))
            .cloned()
    })
}

fn validate_stale_plan(
    state: &JournalState,
    trial: TrialId,
    request: &FailStaleRequest,
    existing: Option<&OutboxRecord>,
    states: &BTreeMap<Scope, StateBlob>,
) -> Result<()> {
    let targets = state.lifecycle_effect_targets(&request.intent.effects);
    let facts = state.lifecycle_facts(trial, states, existing, &targets)?;
    let plan = lifecycle::plan_lifecycle(&facts, LifecycleRequest::FailStale(request))?;
    let planned_key = match plan {
        LifecyclePlan::StaleWon { key } => key,
        LifecyclePlan::StaleRaceLost => {
            return Err(super::corrupt(&format!(
                "stale failure fence for {trial} is inconsistent"
            )));
        }
        _ => return Err(super::corrupt("stale replay planner returned wrong plan")),
    };
    if Some(planned_key.worker()) != request.observation.owner()
        || planned_key.epoch() != request.observation.epoch()
    {
        return Err(super::corrupt(&format!(
            "stale failure key for {trial} is inconsistent"
        )));
    }
    Ok(())
}

fn apply_stale_failure(
    state: &mut JournalState,
    request: &FailStaleRequest,
    intent_present: bool,
    study_id: StudyId,
    current: FrozenTrial,
    at: u64,
) -> Result<()> {
    let trial = request.observation.trial_id();
    let owner = request.observation.owner();
    let epoch = request.observation.epoch();
    let reason = &request.reason;
    let owner = owner.ok_or_else(|| super::corrupt("stale failure has no owner"))?;
    let next_seq = state.next_seq_for(trial)?;
    let mut updated = current;
    updated.error = Some(reason.to_owned());
    updated.state = TrialState::Failed;
    updated.finished_at_millis = Some(at);
    apply_intent_states(state, study_id, intent_present.then_some(&request.intent));
    state
        .lifecycle
        .get_mut(&trial)
        .ok_or_else(|| super::unsupported("fail_stale"))?
        .owner = None;
    state.commit_trial_at(trial, updated, next_seq)?;
    if intent_present {
        let intent = &request.intent;
        let key = OutboxKey::new(trial, owner, epoch);
        state.outboxes.insert(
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

/// A replayed stale failure. The planner always sees an intent (the default
/// when the journal op carried none), while only a carried intent writes its
/// states and an outbox record; both facts come from one `Option`, so they
/// cannot disagree.
pub(super) struct FailStaleReplayRequest {
    request: FailStaleRequest,
    intent_present: bool,
}

impl FailStaleReplayRequest {
    pub(super) fn new(request: FailStaleRequest, intent: Option<&FinalizationIntent>) -> Self {
        Self {
            request: request.with_intent(intent.cloned().unwrap_or_default()),
            intent_present: intent.is_some(),
        }
    }
}

fn apply_intent_states(
    state: &mut JournalState,
    study: StudyId,
    intent: Option<&FinalizationIntent>,
) {
    let Some(intent) = intent else {
        return;
    };
    if let Some(blob) = &intent.sampler_state {
        state.states.insert(Scope::Sampler(study), blob.clone());
    }
    if let Some(blob) = &intent.scheduler_state {
        state.states.insert(Scope::Scheduler(study), blob.clone());
    }
}

fn plan_outbox_advance(
    state: &JournalState,
    record: &OutboxRecord,
    request: &OutboxAdvanceRequest,
    effects: &[OutboxEffectIntent],
) -> Result<(OutboxPhase, bool, StudyId)> {
    let trial = state
        .trials
        .get(&request.key.trial_id())
        .ok_or_else(|| super::no_trial(request.key.trial_id()))?;
    let study_id = trial.study;
    let states = state.lifecycle_states(lifecycle::state_scopes(
        study_id,
        request.sampler_state.as_ref(),
        request.scheduler_state.as_ref(),
    ));
    let targets = state.lifecycle_effect_targets(effects);
    let facts = state.lifecycle_facts(request.key.trial_id(), &states, Some(record), &targets)?;
    let plan = lifecycle::plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(request))?;
    let LifecyclePlan::AdvanceOutbox { phase, changed } = plan else {
        return Err(Error::Storage("outbox planner returned wrong plan".into()));
    };
    Ok((phase, changed, study_id))
}

fn commit_outbox_advance(
    state: &mut JournalState,
    mut record: OutboxRecord,
    request: &OutboxAdvanceRequest,
    phase: OutboxPhase,
    study: StudyId,
) {
    record.append_new_effects(&request.effects);
    apply_outbox_state(
        state,
        &mut record,
        study,
        request.sampler_state.as_ref(),
        request.scheduler_state.as_ref(),
    );
    record.phase = phase;
    state.outboxes.insert(request.key, record);
}

fn apply_outbox_state(
    state: &mut JournalState,
    record: &mut OutboxRecord,
    study: StudyId,
    sampler: Option<&StateBlob>,
    scheduler: Option<&StateBlob>,
) {
    if let Some(blob) = sampler {
        state.states.insert(Scope::Sampler(study), blob.clone());
        record.intent.sampler_state = Some(blob.clone());
    }
    if let Some(blob) = scheduler {
        state.states.insert(Scope::Scheduler(study), blob.clone());
        record.intent.scheduler_state = Some(blob.clone());
    }
}

fn validate_terminal_plan(
    state: &JournalState,
    trial: TrialId,
    worker: WorkerId,
    epoch: u64,
    outcome: &TerminalOutcome,
    intent: Option<&FinalizationIntent>,
    expected: OutboxKey,
) -> Result<(OutboxKey, StudyId, FrozenTrial)> {
    let current = state
        .trials
        .get(&trial)
        .ok_or_else(|| super::no_trial(trial))?;
    let effective_intent = intent.cloned().unwrap_or_default();
    let existing = state.outboxes.get(&expected).cloned();
    let targets = state.lifecycle_effect_targets(&effective_intent.effects);
    let states = state.lifecycle_states(lifecycle::state_scopes(
        current.study,
        effective_intent.sampler_state.as_ref(),
        effective_intent.scheduler_state.as_ref(),
    ));
    let request = TerminalRequest::new(TrialOwnerToken::new(trial, worker, epoch), outcome.clone());
    let facts = state.lifecycle_facts(trial, &states, existing.as_ref(), &targets)?;
    let plan = lifecycle::plan_lifecycle(
        &facts,
        LifecycleRequest::Terminal {
            request: &request,
            intent: &effective_intent,
        },
    )?;
    let LifecyclePlan::Terminal { key } = plan else {
        return Err(Error::Storage(
            "terminal planner returned wrong plan".into(),
        ));
    };
    if key != expected {
        return Err(super::corrupt(&format!(
            "terminal key for {trial} is inconsistent"
        )));
    }
    Ok((key, current.study, current.trial.clone()))
}

fn apply_terminal(state: &mut JournalState, application: TerminalApplication<'_>) -> Result<()> {
    let TerminalApplication {
        trial,
        key,
        study_id,
        current,
        outcome,
        intent,
        at,
    } = application;
    let mut updated = current;
    outcome.apply_to(&mut updated);
    updated.finished_at_millis = Some(at);
    let next_seq = state.next_seq_for(trial)?;
    apply_intent_states(state, study_id, intent);
    state
        .lifecycle
        .get_mut(&trial)
        .ok_or_else(|| super::unsupported("terminal"))?
        .owner = None;
    state.commit_trial_at(trial, updated, next_seq)?;
    if let Some(intent) = intent {
        state.outboxes.insert(
            key,
            OutboxRecord {
                key,
                terminal: outcome,
                phase: OutboxPhase::Initial,
                intent: intent.clone(),
                completed_effects: Vec::new(),
            },
        );
    }
    Ok(())
}

fn validate_replacement_source(
    source_study: StudyId,
    study: StudyId,
    retry_of: Option<TrialId>,
    effect_key: OutboxEffectKey,
) -> Result<()> {
    if source_study != study || retry_of.is_some_and(|id| id != effect_key.outbox().trial_id()) {
        return Err(super::corrupt(
            "replacement source study or lineage is inconsistent",
        ));
    }
    Ok(())
}

fn validate_replacement_identity(
    trial: TrialId,
    number: TrialNumber,
    planned_trial: TrialId,
    planned_number: u64,
    metadata: &StateBlob,
    attempt: u32,
    retry_of: Option<TrialId>,
) -> Result<()> {
    let expected_metadata = StateBlob::new(
        storage::REPLACEMENT_BLOB_KIND,
        storage::REPLACEMENT_BLOB_VERSION,
        serde_json::json!({"attempt": attempt, "retry_of": retry_of}),
    );
    if trial != planned_trial
        || number != TrialNumber::new(planned_number)
        || *metadata != expected_metadata
    {
        return Err(super::corrupt(
            "replacement identity is inconsistent with lifecycle state",
        ));
    }
    Ok(())
}

fn fenced_request_mutation(mutation: &FencedMutationOp) -> FencedMutation {
    match mutation {
        FencedMutationOp::WriteParams { params } => {
            FencedMutation::WriteParams(JournalState::params_from_repr(params))
        }
        FencedMutationOp::Report { step, values } => FencedMutation::Report {
            step: *step,
            values: SafeF64::unwrap_all(values),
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
    }
}

fn fenced_plan(
    facts: &super::LifecycleFacts<'_>,
    request: &FencedMutationRequest,
) -> Result<(bool, Option<u32>)> {
    let plan = lifecycle::plan_lifecycle(facts, LifecycleRequest::Fenced(request))?;
    match plan {
        LifecyclePlan::Fenced {
            pause,
            constraint_arity,
        } => Ok((pause, constraint_arity)),
        _ => Err(Error::Storage("fenced planner returned wrong plan".into())),
    }
}

struct FencedMutationApplication {
    pause: bool,
    state_write: Option<LifecycleStateWrite>,
    seam_state: Option<(Option<StateBlob>, Option<StateBlob>)>,
}

fn apply_fenced_mutation(
    mutation: &FencedMutationOp,
    updated: &mut FrozenTrial,
    seen: &mut BTreeMap<String, Distribution>,
    constraint_arity: Option<u32>,
) -> FencedMutationApplication {
    match mutation {
        FencedMutationOp::WriteParams { params } => {
            super::apply_param_entries(updated, seen, params);
            FencedMutationApplication {
                pause: false,
                state_write: None,
                seam_state: None,
            }
        }
        FencedMutationOp::Report { step, values } => {
            let values = SafeF64::unwrap_all(values);
            if let Some(slot) = updated
                .intermediates
                .iter_mut()
                .find(|item| item.step == *step)
            {
                slot.values = values;
            } else {
                updated
                    .intermediates
                    .push(Intermediate::from((*step, values)));
            }
            FencedMutationApplication {
                pause: false,
                state_write: None,
                seam_state: None,
            }
        }
        FencedMutationOp::SetUserAttr { key, value } => {
            updated.user_attrs.insert(key.clone(), value.clone());
            FencedMutationApplication {
                pause: false,
                state_write: None,
                seam_state: None,
            }
        }
        FencedMutationOp::PutState { state } => FencedMutationApplication {
            pause: false,
            state_write: Some(state.clone()),
            seam_state: None,
        },
        FencedMutationOp::PutConstraints { state, arity } => {
            debug_assert_eq!(
                constraint_arity,
                Some(*arity),
                "the mutation must write the constraint arity the lifecycle planner validated"
            );
            FencedMutationApplication {
                pause: false,
                state_write: Some(state.clone()),
                seam_state: None,
            }
        }
        FencedMutationOp::Pause => {
            updated.state = TrialState::Paused;
            FencedMutationApplication {
                pause: true,
                state_write: None,
                seam_state: None,
            }
        }
        FencedMutationOp::PauseWithState {
            sampler_state,
            scheduler_state,
        } => {
            updated.state = TrialState::Paused;
            FencedMutationApplication {
                pause: true,
                state_write: None,
                seam_state: Some((sampler_state.clone(), scheduler_state.clone())),
            }
        }
    }
}

fn write_fenced_states(
    states: &mut BTreeMap<Scope, StateBlob>,
    study: StudyId,
    state: Option<LifecycleStateWrite>,
    seam_state: Option<(Option<StateBlob>, Option<StateBlob>)>,
) {
    if let Some(state) = state {
        states.insert(state.scope, state.blob);
    }
    if let Some((sampler_state, scheduler_state)) = seam_state {
        if let Some(state) = sampler_state {
            states.insert(Scope::Sampler(study), state);
        }
        if let Some(state) = scheduler_state {
            states.insert(Scope::Scheduler(study), state);
        }
    }
}

fn release_fenced_owner(state: &mut JournalState, trial: TrialId, pause: bool) -> Result<()> {
    if pause {
        state
            .lifecycle
            .get_mut(&trial)
            .ok_or_else(|| super::unsupported("pause"))?
            .owner = None;
    }
    Ok(())
}

fn replacement_plan(plan: LifecyclePlan) -> Result<(TrialId, u64, StateBlob)> {
    match plan {
        LifecyclePlan::CreateReplacement {
            trial,
            number,
            metadata,
        } => Ok((trial, number, metadata)),
        LifecyclePlan::ReplacementExhausted => Err(super::corrupt(
            "replacement budget was exhausted during replay",
        )),
        _ => Err(super::corrupt(
            "replacement replay planner returned wrong plan",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::Assignment;
    use crate::trial::TrialTemplate;
    use std::fmt::Debug;

    fn expect_error<T: Debug>(result: Result<T>) {
        let _error = result.unwrap_err();
    }

    fn state_with_trial(
        trial_state: TrialState,
        owner: Option<WorkerId>,
    ) -> (JournalState, StudyId, TrialId) {
        let study = StudyId::new(1);
        let trial = TrialId::new(1);
        let mut state = JournalState::default();
        state.studies.insert(
            study,
            StudyEntry {
                cfg: StudyConfig::new("apply-test"),
                user_attrs: UserAttrs::new(),
                next_number: 1,
                seq: 0,
                trials: vec![trial],
                updates: BTreeSet::new(),
                seen: BTreeMap::new(),
                constraint_arity: None,
            },
        );
        let mut frozen = FrozenTrial::new(trial, TrialNumber::new(0), study, 0);
        frozen.state = trial_state;
        state.trials.insert(
            trial,
            TrialEntry {
                study,
                seq: 0,
                trial: frozen,
            },
        );
        state.lifecycle.insert(
            trial,
            LifecycleEntry {
                managed: true,
                owner,
                epoch: 3,
                heartbeat_seq: 4,
            },
        );
        (state, study, trial)
    }

    #[test]
    fn claim_source_only_accepts_unowned_waiting_or_paused_trials() {
        for trial_state in [TrialState::Waiting, TrialState::Paused] {
            let (state, study, trial) = state_with_trial(trial_state, None);
            let (actual_study, _) = validate_claim_source(&state, trial, trial_state).unwrap();
            assert_eq!(actual_study, study);
        }

        for trial_state in [
            TrialState::Running,
            TrialState::Complete,
            TrialState::Failed,
        ] {
            let (state, _, trial) = state_with_trial(trial_state, None);
            expect_error(validate_claim_source(&state, trial, trial_state));
        }

        let (state, _, trial) = state_with_trial(TrialState::Waiting, Some(WorkerId::new(8)));
        expect_error(validate_claim_source(&state, trial, TrialState::Waiting));
    }

    #[test]
    fn renewal_requires_the_current_owner_epoch_and_next_heartbeat() {
        let worker = WorkerId::new(8);
        let (state, _, trial) = state_with_trial(TrialState::Running, Some(worker));
        validate_renewal(&state, trial, worker, 3, 5).unwrap();
        expect_error(validate_renewal(&state, trial, WorkerId::new(9), 3, 5));
        expect_error(validate_renewal(&state, trial, worker, 2, 5));
        expect_error(validate_renewal(&state, trial, worker, 3, 4));

        let (state, _, trial) = state_with_trial(TrialState::Paused, None);
        expect_error(validate_renewal(&state, trial, worker, 3, 5));
    }

    #[test]
    fn claim_plan_requires_the_derived_epoch_and_heartbeat_sequence() {
        let (state, _, trial) = state_with_trial(TrialState::Waiting, None);
        let worker = WorkerId::new(8);
        let request = claim_request(trial, TrialState::Waiting, worker, 99, &[], None);
        let states = BTreeMap::new();

        validate_claim_plan(&state, trial, &request, (4, 5), &states).unwrap();
        expect_error(validate_claim_plan(
            &state,
            trial,
            &request,
            (3, 5),
            &states,
        ));
        expect_error(validate_claim_plan(
            &state,
            trial,
            &request,
            (4, 4),
            &states,
        ));
    }

    #[test]
    fn replacement_source_and_identity_must_match_the_outbox_effect() {
        let study = StudyId::new(2);
        let trial = TrialId::new(3);
        let worker = WorkerId::new(4);
        let key = OutboxEffectKey::new(OutboxKey::new(trial, worker, 1), 0);
        validate_replacement_source(study, study, Some(trial), key).unwrap();
        expect_error(validate_replacement_source(
            study,
            StudyId::new(5),
            Some(trial),
            key,
        ));
        expect_error(validate_replacement_source(
            study,
            study,
            Some(TrialId::new(6)),
            key,
        ));

        let replacement = TrialId::new(7);
        let number = 8;
        let attempt = 2;
        let retry_of = Some(trial);
        let metadata = StateBlob::new(
            storage::REPLACEMENT_BLOB_KIND,
            storage::REPLACEMENT_BLOB_VERSION,
            serde_json::json!({"attempt": attempt, "retry_of": retry_of}),
        );
        validate_replacement_identity(
            replacement,
            TrialNumber::new(number),
            replacement,
            number,
            &metadata,
            attempt,
            retry_of,
        )
        .unwrap();
        expect_error(validate_replacement_identity(
            replacement,
            TrialNumber::new(number),
            TrialId::new(9),
            number,
            &metadata,
            attempt,
            retry_of,
        ));
        expect_error(validate_replacement_identity(
            replacement,
            TrialNumber::new(number + 1),
            replacement,
            number,
            &metadata,
            attempt,
            retry_of,
        ));
        let wrong_metadata = StateBlob::new(
            storage::REPLACEMENT_BLOB_KIND,
            storage::REPLACEMENT_BLOB_VERSION,
            serde_json::json!({"attempt": 99, "retry_of": retry_of}),
        );
        expect_error(validate_replacement_identity(
            replacement,
            TrialNumber::new(number),
            replacement,
            number,
            &wrong_metadata,
            attempt,
            retry_of,
        ));
    }

    #[test]
    fn replacement_payload_must_match_attempt_lineage_and_template() {
        let parent = TrialId::new(3);
        let template = TrialTemplate::new_with_parent_and_mutation(parent, Assignment::default());
        let replacement = storage::ReplacementSpec {
            template: template.clone(),
            attempt: 2,
            retry_of: Some(parent),
            max_trials: None,
            restart: None,
        };
        let template_repr = TrialTemplateRepr::from(&template);
        validate_replacement_payload(&replacement, 2, Some(parent), Some(&template_repr)).unwrap();
        expect_error(validate_replacement_payload(
            &replacement,
            1,
            Some(parent),
            Some(&template_repr),
        ));
        expect_error(validate_replacement_payload(
            &replacement,
            2,
            None,
            Some(&template_repr),
        ));
        expect_error(validate_replacement_payload(
            &replacement,
            2,
            Some(parent),
            Some(&TrialTemplateRepr::default()),
        ));
    }
}
