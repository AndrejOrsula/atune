//! journal state replay application.

use super::{
    BTreeMap, BTreeSet, ClaimRequest, ClaimTarget, Error, FailStaleRequest, FencedMutation,
    FencedMutationOp, FencedMutationRequest, FinalizationIntent, FrozenTrial, JournalState,
    JsonF64, LeaseObservation, LifecycleEntry, LifecyclePlan, LifecycleRequest,
    LifecycleStateWrite, OutboxAdvanceRequest, OutboxEffect, OutboxEffectIntent, OutboxEffectKey,
    OutboxKey, OutboxPhase, OutboxRecord, ParamEntry, ParamValue, Result, Scope, StateBlob,
    StudyConfig, StudyEntry, StudyId, TerminalOutcome, TerminalOutcomeOp, TerminalRequest,
    TrialEntry, TrialId, TrialNumber, TrialOwnerToken, TrialReservation, TrialState,
    TrialTemplateRepr, UserAttrs, WorkerId,
};
use crate::attrs;
use crate::storage::journal::record;
use crate::storage::lifecycle;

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
        let life = self.lifecycle_entry(trial)?;
        let current = self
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
            lifecycle::plan_lifecycle(&facts, LifecycleRequest::Claim(&claim))?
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
            return Err(super::corrupt(&format!(
                "claim epoch metadata for {trial} is inconsistent"
            )));
        }
        let study_id = current.study;
        let study = self
            .studies
            .get(&study_id)
            .ok_or_else(|| super::no_study(study_id))?;
        let next_seq = self.next_seq_for(trial)?;
        let mut updated = current.trial.clone();
        let mut seen = study.seen.clone();
        super::apply_param_entries(&mut updated, &mut seen, params);
        updated.state = TrialState::Running;
        updated.worker = Some(worker);
        updated.heartbeat_millis = Some(heartbeat_millis);

        self.studies
            .get_mut(&study_id)
            .ok_or_else(|| super::no_study(study_id))?
            .seen = seen;
        if let Some(state) = state {
            self.states.insert(state.scope.clone(), state.blob.clone());
        }
        let lifecycle = self
            .lifecycle
            .get_mut(&trial)
            .ok_or_else(|| super::unsupported("claim"))?;
        lifecycle.owner = Some(worker);
        lifecycle.epoch = epoch;
        lifecycle.heartbeat_seq = heartbeat_seq;
        self.commit_trial_at(trial, updated, next_seq)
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
        let life = self.lifecycle_entry(trial)?;
        let current = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
        let expected_seq = life
            .heartbeat_seq
            .checked_add(1)
            .ok_or_else(|| super::overflow("heartbeat sequence"))?;
        if current.trial.state != TrialState::Running
            || life.owner != Some(worker)
            || life.epoch != epoch
            || heartbeat_seq != expected_seq
        {
            return Err(super::corrupt(&format!(
                "renew fence for {trial} is inconsistent"
            )));
        }
        let next_seq = self.next_seq_for(trial)?;
        let mut updated = current.trial.clone();
        updated.heartbeat_millis = Some(heartbeat_millis);
        self.lifecycle
            .get_mut(&trial)
            .ok_or_else(|| super::unsupported("renew"))?
            .heartbeat_seq = heartbeat_seq;
        self.commit_trial_at(trial, updated, next_seq)
    }

    /// Applies stale failure only when every observed lease field still
    /// matches and the supplied observation is stale.
    #[expect(
        clippy::too_many_arguments,
        reason = "the replay shape mirrors the full conditional stale observation"
    )]
    pub(crate) fn apply_lifecycle_fail_stale(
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
        let current = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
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
        let observation = LeaseObservation::new(
            trial,
            observed_state,
            owner,
            epoch,
            heartbeat_millis,
            heartbeat_seq,
        );
        let stale_request = FailStaleRequest::new(observation, now_millis, grace_millis, reason)
            .with_intent(effective_intent);
        let plan = {
            let facts = self.lifecycle_facts(trial, &states, existing_outbox.as_ref(), &targets)?;
            lifecycle::plan_lifecycle(&facts, LifecycleRequest::FailStale(&stale_request))?
        };
        let planned_key = match plan {
            LifecyclePlan::StaleWon { key } => key,
            LifecyclePlan::StaleRaceLost => {
                return Err(super::corrupt(&format!(
                    "stale failure fence for {trial} is inconsistent"
                )));
            }
            _ => return Err(super::corrupt("stale replay planner returned wrong plan")),
        };
        if Some(planned_key.worker()) != owner || planned_key.epoch() != epoch {
            return Err(super::corrupt(&format!(
                "stale failure key for {trial} is inconsistent"
            )));
        }
        let owner = owner.ok_or_else(|| super::corrupt("stale failure has no owner"))?;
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
            .ok_or_else(|| super::unsupported("fail_stale"))?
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
    #[expect(
        clippy::too_many_lines,
        reason = "all fenced mutation variants must share one ownership check and one sequence commit"
    )]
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
            let plan =
                lifecycle::plan_lifecycle(&facts, LifecycleRequest::Fenced(&fenced_request))?;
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
            .ok_or_else(|| super::no_study(study_id))?;
        let mut updated = current.trial.clone();
        let mut seen = study.seen.clone();
        let constraint_arity = planned_constraint_arity;
        let mut state_write = None;
        let mut seam_state = None;
        let applied_pause = match mutation {
            FencedMutationOp::WriteParams { params } => {
                super::apply_param_entries(&mut updated, &mut seen, params);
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
            .ok_or_else(|| super::no_study(study_id))?
            .seen = seen;
        self.studies
            .get_mut(&study_id)
            .ok_or_else(|| super::no_study(study_id))?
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
                .ok_or_else(|| super::unsupported("pause"))?
                .owner = None;
        }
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
        let trial = self
            .trials
            .get(&key.trial_id())
            .ok_or_else(|| super::no_trial(key.trial_id()))?;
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
            let plan =
                lifecycle::plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&advance))?;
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
        let source = self
            .trials
            .get(&effect_key.outbox().trial_id())
            .ok_or_else(|| super::no_trial(effect_key.outbox().trial_id()))?;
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
            lifecycle::plan_lifecycle(&facts, LifecycleRequest::CreateReplacement(effect_key))?
        };
        let (planned_trial, planned_number, planned_metadata) = replacement_plan(plan)?;
        if replacement.attempt != attempt
            || replacement.retry_of != retry_of
            || template != Some(&TrialTemplateRepr::from(&replacement.template))
        {
            return Err(super::corrupt(
                "replacement payload differs from its intent",
            ));
        }
        if source.study != study
            || replacement
                .retry_of
                .is_some_and(|retry_source| retry_source != effect_key.outbox().trial_id())
        {
            return Err(super::corrupt(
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
            return Err(super::corrupt(
                "replacement identity is inconsistent with lifecycle state",
            ));
        }
        let state = planned_metadata;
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

    /// Applies a post-terminal, trial-scoped state replacement.
    pub(crate) fn apply_lifecycle_finalized_state(
        &mut self,
        trial: TrialId,
        scope: &Scope,
        blob: &StateBlob,
    ) -> Result<()> {
        let states = self.lifecycle_states([scope.clone()]);
        let request =
            crate::storage::FinalizedStateRequest::new(trial, scope.clone(), blob.clone());
        let facts = self.lifecycle_facts(trial, &states, None, &[])?;
        let plan = lifecycle::plan_lifecycle(&facts, LifecycleRequest::FinalizedState(&request))?;
        debug_assert!(matches!(plan, LifecyclePlan::FinalizedState));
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
        let current = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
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
            lifecycle::plan_lifecycle(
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
            return Err(super::corrupt(&format!(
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
            .ok_or_else(|| super::unsupported("terminal"))?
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
            // recorded here and do not enter the compatibility gate until a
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
