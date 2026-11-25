//! state lifecycle and finalization operations.

use super::{
    AbandonRequest, BTreeMap, ClaimRequest, ClaimTarget, Error, FailStaleRequest, FencedMutation,
    FencedMutationOp, FencedMutationRequest, FinalizationIntent, FinalizationToken,
    FinalizationWriteKind, JournalState, LeaseObservation, LifecycleEffectTarget, LifecycleEntry,
    LifecycleFacts, LifecyclePlan, LifecycleRequest, LifecycleStateWrite, LifecycleTrialFacts, Op,
    OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion, OutboxEffectIntent,
    OutboxEffectKey, OutboxEffectKeyRepr, OutboxKey, OutboxKeyRepr, OutboxPhase, OutboxRecord,
    ParamEntry, ParamValue, ParamValueRepr, RenewRequest, ReplacementOutcome, ReservationOutcome,
    Result, SafeF64, Scope, StateBlob, StudyId, TerminalOutcomeOp, TerminalRequest, TrialId,
    TrialNumber, TrialOwnerToken, TrialReservation, TrialState, TrialTemplateRepr, WorkerId,
};
use crate::storage;
use crate::storage::lifecycle::{ParamWrite, ReserveAndCreateRequest};
use crate::storage::{FinalizedStateRequest, finalization, lifecycle};
use crate::trial::Intermediate;

impl JournalState {
    /// The study of a trial that may still be written to.
    ///
    /// Mirrors `MemStorage`'s `write_trial` preamble: unknown trials are
    /// `NotFound`, finished trials are immutable, and the study's sequence
    /// number must have room to advance.
    pub(crate) fn writable(&self, trial: TrialId, what: &str) -> Result<StudyId> {
        if self.lifecycle.contains_key(&trial) {
            return Err(super::unsupported(what));
        }
        let entry = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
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
    pub(crate) fn reserve_seq(&self, study: StudyId) -> Result<()> {
        let entry = self
            .studies
            .get(&study)
            .ok_or_else(|| super::no_study(study))?;
        entry
            .seq
            .checked_add(1)
            .ok_or_else(|| super::overflow("sequence"))?;
        Ok(())
    }

    /// Returns the managed trial owning a scope, if the scope is one of the
    /// trial-keyed lifecycle scopes.
    pub(crate) fn managed_trial_for_scope(&self, scope: &Scope) -> Option<TrialId> {
        match scope {
            Scope::Trial(trial) if self.lifecycle.contains_key(trial) => Some(*trial),
            Scope::Named(study, name) => {
                let trial = lifecycle::named_trial_scope_id(name)?;
                let entry = self.trials.get(&trial)?;
                (entry.study == *study && self.lifecycle.contains_key(&trial)).then_some(trial)
            }
            Scope::Study(_) | Scope::Sampler(_) | Scope::Scheduler(_) | Scope::Trial(_) => None,
        }
    }

    /// Returns a lifecycle entry, distinguishing raw records from unknown
    /// trials as the public capability contract requires.
    pub(super) fn lifecycle_entry(&self, trial: TrialId) -> Result<LifecycleEntry> {
        if !self.trials.contains_key(&trial) {
            return Err(super::no_trial(trial));
        }
        self.lifecycle
            .get(&trial)
            .copied()
            .filter(|entry| entry.managed)
            .ok_or_else(|| super::unsupported("trial lifecycle operation"))
    }

    /// Tests an owner/epoch token without changing state.
    pub(crate) fn token_matches(&self, token: TrialOwnerToken) -> Result<bool> {
        let life = self.lifecycle_entry(token.trial_id())?;
        let trial = self
            .trials
            .get(&token.trial_id())
            .ok_or_else(|| super::no_trial(token.trial_id()))?;
        Ok(trial.trial.state == TrialState::Running
            && life.owner == Some(token.worker())
            && life.epoch == token.epoch())
    }

    /// Converts public parameter writes into their JSON-safe record form.
    pub(crate) fn params_to_repr(params: &[ParamWrite]) -> Vec<ParamEntry> {
        params
            .iter()
            .map(|param| ParamEntry {
                name: param.name.clone(),
                dist: param.distribution.clone(),
                value: ParamValueRepr::from(param.value),
            })
            .collect()
    }

    /// Converts the journal-safe parameter form back to planner inputs.
    pub(crate) fn params_from_repr(params: &[ParamEntry]) -> Vec<ParamWrite> {
        params
            .iter()
            .map(|entry| ParamWrite {
                name: entry.name.clone(),
                distribution: entry.dist.clone(),
                value: ParamValue::from(entry.value),
            })
            .collect()
    }

    /// Validates and returns the next study-local sequence for a trial.
    pub(crate) fn next_seq_for(&self, trial: TrialId) -> Result<u64> {
        let entry = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
        let study = self
            .studies
            .get(&entry.study)
            .ok_or_else(|| super::no_study(entry.study))?;
        study
            .seq
            .checked_add(1)
            .ok_or_else(|| super::overflow("sequence"))
    }

    pub(crate) fn lifecycle_facts<'a>(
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

    pub(crate) fn lifecycle_states<I>(&self, scopes: I) -> BTreeMap<Scope, StateBlob>
    where
        I: IntoIterator<Item = Scope>,
    {
        scopes
            .into_iter()
            .filter_map(|scope| self.states.get(&scope).cloned().map(|blob| (scope, blob)))
            .collect()
    }

    pub(crate) fn lifecycle_effect_targets(
        &self,
        effects: &[OutboxEffectIntent],
    ) -> Vec<LifecycleEffectTarget> {
        lifecycle::resume_targets(effects, |trial| {
            let entry = self.trials.get(&trial)?;
            Some(LifecycleEffectTarget::new(
                trial,
                entry.study,
                entry.trial.state,
            ))
        })
    }

    // ------------------------------------------------------ lifecycle plans

    /// Plans one atomic lifecycle reservation and creation.
    pub(crate) fn plan_lifecycle_reserve(
        &self,
        request: &ReserveAndCreateRequest,
    ) -> Result<(Option<Op>, ReservationOutcome)> {
        let study = self
            .studies
            .get(&request.study)
            .ok_or_else(|| super::no_study(request.study))?;
        let created = u64::try_from(study.trials.len())
            .map_err(|_| Error::Storage("trial count does not fit in u64".into()))?;
        if request.max_trials.is_some_and(|limit| created >= limit) {
            return Ok((None, ReservationOutcome::Exhausted));
        }
        let number = study.next_number;
        number
            .checked_add(1)
            .ok_or_else(|| super::overflow("trial number"))?;
        study
            .seq
            .checked_add(1)
            .ok_or_else(|| super::overflow("sequence"))?;
        let raw_id = self.next_trial;
        raw_id
            .checked_add(1)
            .ok_or_else(|| super::overflow("trial id"))?;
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
    pub(crate) fn plan_lifecycle_abandon(
        &self,
        request: &AbandonRequest,
    ) -> Result<(Option<Op>, bool)> {
        let trial = request.reservation.trial_id();
        let life = self.lifecycle_entry(trial)?;
        let current = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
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
    pub(crate) fn plan_lifecycle_claim(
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
            let plan = lifecycle::plan_lifecycle(&facts, LifecycleRequest::Claim(&request))?;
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
                state: request
                    .state
                    .map(|(scope, blob)| LifecycleStateWrite { scope, blob }),
            },
            token,
        ))
    }

    /// Plans a heartbeat renewal and its resulting observation.
    pub(crate) fn plan_lifecycle_renew(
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
            .ok_or_else(|| super::unsupported("renew"))?;
        let heartbeat_seq = life
            .heartbeat_seq
            .checked_add(1)
            .ok_or_else(|| super::overflow("heartbeat sequence"))?;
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
    pub(crate) fn plan_lifecycle_fail_stale(
        &self,
        request: &FailStaleRequest,
    ) -> Result<(Option<Op>, bool)> {
        let observation = request.observation;
        let trial = observation.trial_id();
        let current = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
        let existing_outbox = observation
            .owner()
            .and_then(|owner| {
                self.outboxes
                    .get(&OutboxKey::new(trial, owner, observation.epoch()))
            })
            .cloned();
        let targets = self.lifecycle_effect_targets(&request.intent.effects);
        let states = self.lifecycle_states(lifecycle::state_scopes(
            current.study,
            request.intent.sampler_state.as_ref(),
            request.intent.scheduler_state.as_ref(),
        ));
        let plan = {
            let facts = self.lifecycle_facts(trial, &states, existing_outbox.as_ref(), &targets)?;
            lifecycle::plan_lifecycle(&facts, LifecycleRequest::FailStale(request))?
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
    pub(crate) fn plan_lifecycle_fenced(&self, request: FencedMutationRequest) -> Result<Op> {
        self.plan_lifecycle_fenced_with_owner(request, None)
    }

    /// Plans one owner/epoch-fenced mutation under a study-wide finalization
    /// owner when supplied.
    pub(crate) fn plan_lifecycle_fenced_owned(
        &self,
        owner: FinalizationToken,
        request: FencedMutationRequest,
    ) -> Result<Op> {
        self.plan_lifecycle_fenced_with_owner(request, Some(owner))
    }

    pub(crate) fn plan_lifecycle_fenced_with_owner(
        &self,
        request: FencedMutationRequest,
        finalization_owner: Option<FinalizationToken>,
    ) -> Result<Op> {
        let trial = request.token.trial_id();
        let current = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
        lifecycle::validate_fenced_access(finalization_owner, &request.mutation, |owner, kind| {
            super::validate_finalization_access(self, current.study, owner, kind)
        })?;
        let states = self.lifecycle_states(request.mutation.lifecycle_scopes(current.study));
        let facts = self.lifecycle_facts(trial, &states, None, &[])?;
        lifecycle::plan_lifecycle(&facts, LifecycleRequest::Fenced(&request))?;
        let mutation = fenced_op_mutation(request.mutation);
        Ok(Op::LifecycleFenced {
            trial,
            worker: request.token.worker(),
            epoch: request.token.epoch(),
            mutation,
        })
    }

    /// Plans a terminal result and its initial outbox in one journal op.
    pub(crate) fn plan_lifecycle_terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<(Op, OutboxKey)> {
        self.plan_lifecycle_terminal_with_owner(request, intent, None)
    }

    /// Plans a terminal result and its initial outbox under a study-wide
    /// finalization owner when supplied.
    pub(crate) fn plan_lifecycle_terminal_with_intent_owned(
        &self,
        owner: FinalizationToken,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<(Op, OutboxKey)> {
        self.plan_lifecycle_terminal_with_owner(request, intent, Some(owner))
    }

    pub(crate) fn plan_lifecycle_terminal_with_owner(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
        finalization_owner: Option<FinalizationToken>,
    ) -> Result<(Op, OutboxKey)> {
        let trial = request.token.trial_id();
        let current = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
        validate_terminal_access(self, current.study, &intent, finalization_owner)?;
        let expected_key = OutboxKey::from_token(request.token);
        let existing_outbox = self.outboxes.get(&expected_key).cloned();
        let targets = self.lifecycle_effect_targets(&intent.effects);
        let states = self.lifecycle_states(lifecycle::state_scopes(
            current.study,
            intent.sampler_state.as_ref(),
            intent.scheduler_state.as_ref(),
        ));
        let key = {
            let facts = self.lifecycle_facts(trial, &states, existing_outbox.as_ref(), &targets)?;
            terminal_plan_key(&facts, &request, &intent)?
        };
        let outcome = TerminalOutcomeOp::from(request.outcome);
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
    pub(crate) fn plan_outbox_advance(
        &self,
        request: OutboxAdvanceRequest,
    ) -> Result<(Option<Op>, OutboxPhase)> {
        self.plan_outbox_advance_with_owner(request, None)
    }

    /// Plans one outbox phase advance under a study-wide finalization owner
    /// when supplied.
    pub(crate) fn plan_outbox_advance_owned(
        &self,
        owner: FinalizationToken,
        request: OutboxAdvanceRequest,
    ) -> Result<(Option<Op>, OutboxPhase)> {
        self.plan_outbox_advance_with_owner(request, Some(owner))
    }

    pub(crate) fn plan_outbox_advance_with_owner(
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
            .ok_or_else(|| super::no_trial(request.key.trial_id()))?;
        validate_owned_advance_access(self, trial.study, finalization_owner)?;
        let states = self.lifecycle_states(lifecycle::state_scopes(
            trial.study,
            request.sampler_state.as_ref(),
            request.scheduler_state.as_ref(),
        ));
        let targets = self.lifecycle_effect_targets(&request.effects);
        let facts =
            self.lifecycle_facts(request.key.trial_id(), &states, Some(&record), &targets)?;
        let (phase, changed) = advance_plan(&facts, &request)?;
        if !changed {
            return Ok((None, phase));
        }
        validate_advance_write_access(self, trial.study, &request, finalization_owner)?;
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
    pub(crate) fn plan_outbox_effect_complete(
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
    pub(crate) fn plan_outbox_replacement(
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
        let effect = lifecycle::outbox_effect(record, effect_key)?.clone();
        if let Some(reservation) = self.replacement_effects.get(&effect_key) {
            return Ok((None, ReplacementOutcome::AlreadyCreated(*reservation)));
        }
        self.plan_new_replacement(effect_key, record, &effect)
    }

    fn plan_new_replacement(
        &self,
        effect_key: OutboxEffectKey,
        record: &OutboxRecord,
        effect: &OutboxEffectIntent,
    ) -> Result<(Option<Op>, ReplacementOutcome)> {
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
                Some(record),
                &targets,
            )?;
            lifecycle::plan_lifecycle(&facts, LifecycleRequest::CreateReplacement(effect_key))?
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
    pub(crate) fn plan_lifecycle_finalized_state(
        &self,
        request: FinalizedStateRequest,
    ) -> Result<Op> {
        let states = self.lifecycle_states([request.scope.clone()]);
        let facts = self.lifecycle_facts(request.trial, &states, None, &[])?;
        let plan = lifecycle::plan_lifecycle(&facts, LifecycleRequest::FinalizedState(&request))?;
        debug_assert!(
            matches!(plan, LifecyclePlan::FinalizedState),
            "the lifecycle planner answers a finalized-state request only with `FinalizedState`"
        );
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
    pub(crate) fn resolve_outbox_key(&self, repr: OutboxKeyRepr) -> Result<OutboxKey> {
        if let Some(worker) = repr.worker {
            return Ok(OutboxKey::new(repr.trial, worker, repr.epoch));
        }

        let mut match_key = None;
        for record in self.outboxes.values() {
            if record.key.trial_id() == repr.trial
                && record.key.epoch() == repr.epoch
                && match_key.replace(record.key).is_some()
            {
                return Err(super::corrupt(&format!(
                    "legacy outbox key {}/{} is ambiguous",
                    repr.trial, repr.epoch
                )));
            }
        }
        match_key.ok_or_else(|| {
            super::corrupt(&format!(
                "legacy outbox key {}/{} has no durable record",
                repr.trial, repr.epoch
            ))
        })
    }

    pub(crate) fn resolve_outbox_effect_key(
        &self,
        repr: OutboxEffectKeyRepr,
    ) -> Result<OutboxEffectKey> {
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
    /// Replay and live writes share this fold, and replay trusts committed
    /// records: a live write reaches it only after its `plan_*` validation,
    /// and replay does not rerun that validation. The arms check only what
    /// folding needs (known studies and trials, derived identities, counters)
    /// plus an ordinary transition's `from` state and legality, the final-value
    /// count, attribute keys, state-scope owners and lifecycle fences.
    /// `ParamsBatch` skips the planner's compatibility and support checks, and
    /// `ParamsBatch`, `Report`, `SetError` and `Heartbeat` skip its refusal of
    /// finished and lifecycle-managed trials, so a hand-edited or corrupt
    /// journal can carry ops the planner would reject. That is the documented
    /// contract ([`JournalStorage`](crate::storage::JournalStorage)); a new
    /// replay check changes it.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the op cannot be applied — an unknown trial, an
    /// identity that does not match the one replay derives, an overflowing
    /// counter. All of those mean the file is corrupt or was written by
    /// something that ignored the lock, so the honest answer is to refuse the
    /// journal rather than to invent a state.
    #[expect(
        clippy::too_many_lines,
        reason = "the exhaustive journal dispatcher keeps replay ordering explicit"
    )]
    pub(crate) fn apply(&mut self, op: &Op, at: u64, worker: WorkerId) -> Result<()> {
        match op {
            // Replay replaces the whole state with a base (`Log`); as a change
            // to an existing state it has no meaning.
            Op::Base { .. } => Err(Error::Storage(
                "journal: a base record replaces the state; it cannot be applied as a change"
                    .into(),
            )),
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
                self.apply_transition(*trial, *from, *to, at, worker)
            }
            Op::ParamsBatch { trial, params } => self.apply_params(*trial, params),
            Op::Report {
                trial,
                step,
                values,
            } => self.apply_report(*trial, *step, values),
            Op::SetValues { trial, values } => self.apply_values(*trial, values),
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
            Op::PutState { scope, blob } => self.apply_put_state(scope, blob),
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
            } => self.apply_lifecycle_fail_stale_op(
                FailStaleRequest::new(
                    LeaseObservation::new(
                        *trial,
                        *observed_state,
                        *owner,
                        *epoch,
                        *heartbeat_millis,
                        *heartbeat_seq,
                    ),
                    *now_millis,
                    *grace_millis,
                    reason,
                ),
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
            Op::LifecycleFinalizedState { trial, scope, blob } => {
                self.apply_lifecycle_finalized_state(*trial, scope, blob)
            }
            Op::OutboxAdvance {
                key,
                phase,
                sampler_state,
                scheduler_state,
                effects,
            } => self.apply_outbox_advance_op(
                *key,
                *phase,
                sampler_state.as_ref(),
                scheduler_state.as_ref(),
                effects,
            ),
            Op::OutboxEffectComplete { key } => {
                self.apply_outbox_effect_complete(self.resolve_outbox_effect_key(*key)?)
            }
            Op::OutboxReplacement {
                effect,
                study,
                trial,
                number,
                template,
                attempt,
                retry_of,
            } => self.apply_outbox_replacement(
                self.resolve_outbox_effect_key(*effect)?,
                *study,
                *trial,
                *number,
                template.as_ref(),
                *attempt,
                *retry_of,
                at,
            ),
        }
    }

    fn apply_lifecycle_fail_stale_op(
        &mut self,
        request: FailStaleRequest,
        intent: Option<&FinalizationIntent>,
        at: u64,
    ) -> Result<()> {
        self.apply_lifecycle_fail_stale(
            &super::apply::FailStaleReplayRequest::new(request, intent),
            at,
        )
    }

    fn apply_outbox_advance_op(
        &mut self,
        key: OutboxKeyRepr,
        phase: OutboxPhase,
        sampler_state: Option<&StateBlob>,
        scheduler_state: Option<&StateBlob>,
        effects: &[OutboxEffectIntent],
    ) -> Result<()> {
        let key = self.resolve_outbox_key(key)?;
        self.apply_outbox_advance(key, phase, sampler_state, scheduler_state, effects)
    }

    fn apply_transition(
        &mut self,
        trial: TrialId,
        from: TrialState,
        to: TrialState,
        at: u64,
        worker: WorkerId,
    ) -> Result<()> {
        super::validate_replayed_transition(self, trial, from, to)?;
        let finished_at = to.is_finished().then_some(at);
        self.edit(trial, |record| {
            record.state = to;
            if let Some(at) = finished_at {
                record.finished_at_millis = Some(at);
            }
            if to == TrialState::Running {
                // Ownership moves with the transition into `Running`:
                // whoever started (or restarted, after a fail-over)
                // the trial owns it.
                record.worker = Some(worker);
            }
        })
    }

    fn apply_report(&mut self, trial: TrialId, step: u64, values: &[SafeF64]) -> Result<()> {
        let values = SafeF64::unwrap_all(values);
        self.edit(trial, |record| {
            // A repeated step overwrites in place, so the vector never
            // grows twice for one step and an earlier step never moves
            // behind a later one.
            if let Some(slot) = record
                .intermediates
                .iter_mut()
                .find(|existing| existing.step == step)
            {
                slot.values = values;
            } else {
                record
                    .intermediates
                    .push(Intermediate::from((step, values)));
            }
        })
    }

    fn apply_values(&mut self, trial: TrialId, values: &[SafeF64]) -> Result<()> {
        super::validate_replayed_values(self, trial, values.len())?;
        let values = SafeF64::unwrap_all(values);
        self.edit(trial, |record| record.values = Some(values))
    }

    fn apply_put_state(&mut self, scope: &Scope, blob: &StateBlob) -> Result<()> {
        if let Some(trial) = self.managed_trial_for_scope(scope) {
            return Err(super::corrupt(&format!(
                "ordinary put-state was recorded for lifecycle-managed {trial}"
            )));
        }
        super::validate_state_owner(self, scope)?;
        if let Scope::Named(study, _) = scope
            && finalization::is_reserved_finalization_scope(scope, *study)
        {
            finalization::read_finalization_observation(*study, Some(blob))
                .map_err(|error| super::corrupt(&format!("finalization claim state: {error}")))?;
        }
        self.states.insert(scope.clone(), blob.clone());
        Ok(())
    }
}

fn fenced_op_mutation(mutation: FencedMutation) -> FencedMutationOp {
    match mutation {
        FencedMutation::WriteParams(params) => FencedMutationOp::WriteParams {
            params: JournalState::params_to_repr(&params),
        },
        FencedMutation::Report { step, values } => FencedMutationOp::Report {
            step,
            values: SafeF64::wrap_all(&values),
        },
        FencedMutation::SetUserAttr { key, value } => FencedMutationOp::SetUserAttr { key, value },
        FencedMutation::PutState { scope, blob } => FencedMutationOp::PutState {
            state: LifecycleStateWrite { scope, blob },
        },
        FencedMutation::PutConstraints { scope, blob, arity } => FencedMutationOp::PutConstraints {
            state: LifecycleStateWrite { scope, blob },
            arity,
        },
        FencedMutation::Pause => FencedMutationOp::Pause,
        FencedMutation::PauseWithState {
            sampler_state,
            scheduler_state,
        } => FencedMutationOp::PauseWithState {
            sampler_state,
            scheduler_state,
        },
    }
}

fn validate_terminal_access(
    state: &JournalState,
    study: StudyId,
    intent: &FinalizationIntent,
    owner: Option<FinalizationToken>,
) -> Result<()> {
    if owner.is_some() {
        super::validate_finalization_access(state, study, owner, FinalizationWriteKind::Owned)
    } else if intent.sampler_state.is_some() || intent.scheduler_state.is_some() {
        super::validate_finalization_access(
            state,
            study,
            None,
            FinalizationWriteKind::CanonicalStateReplacement,
        )
    } else {
        Ok(())
    }
}

fn terminal_plan_key(
    facts: &LifecycleFacts<'_>,
    request: &TerminalRequest,
    intent: &FinalizationIntent,
) -> Result<OutboxKey> {
    let plan = lifecycle::plan_lifecycle(facts, LifecycleRequest::Terminal { request, intent })?;
    match plan {
        LifecyclePlan::Terminal { key } => Ok(key),
        _ => Err(Error::Storage(
            "terminal planner returned wrong plan".into(),
        )),
    }
}

fn validate_owned_advance_access(
    state: &JournalState,
    study: StudyId,
    owner: Option<FinalizationToken>,
) -> Result<()> {
    if owner.is_some() {
        super::validate_finalization_access(state, study, owner, FinalizationWriteKind::Owned)?;
    }
    Ok(())
}

fn advance_plan(
    facts: &LifecycleFacts<'_>,
    request: &OutboxAdvanceRequest,
) -> Result<(OutboxPhase, bool)> {
    let plan = lifecycle::plan_lifecycle(facts, LifecycleRequest::AdvanceOutbox(request))?;
    match plan {
        LifecyclePlan::AdvanceOutbox { phase, changed } => Ok((phase, changed)),
        _ => Err(Error::Storage("outbox planner returned wrong plan".into())),
    }
}

fn validate_advance_write_access(
    state: &JournalState,
    study: StudyId,
    request: &OutboxAdvanceRequest,
    owner: Option<FinalizationToken>,
) -> Result<()> {
    if owner.is_none() {
        super::validate_finalization_access(state, study, None, super::outbox_write_kind(request))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{FrozenTrial, StudyConfig, StudyEntry, TrialEntry};
    use super::{
        Error, FinalizationIntent, JournalState, Op, StateBlob, StudyId, TrialId, TrialNumber,
        TrialState, WorkerId,
    };
    use crate::attrs::UserAttrs;
    use std::collections::{BTreeMap, BTreeSet};

    fn state_with_trial() -> (JournalState, StudyId, TrialId) {
        let study = StudyId::new(1);
        let trial = TrialId::new(1);
        let mut state = JournalState::default();
        state.studies.insert(
            study,
            StudyEntry {
                cfg: StudyConfig::new("lifecycle-ops-test"),
                user_attrs: UserAttrs::new(),
                next_number: 1,
                seq: 0,
                trials: vec![trial],
                updates: BTreeSet::new(),
                seen: BTreeMap::new(),
                constraint_arity: None,
            },
        );
        state.trials.insert(
            trial,
            TrialEntry {
                study,
                seq: 0,
                trial: FrozenTrial::new(trial, TrialNumber::new(0), study, 0),
            },
        );
        (state, study, trial)
    }

    #[test]
    fn apply_rejects_base_record_as_change() {
        let mut state = JournalState::default();
        let op = Op::Base {
            state: Box::new(state.to_repr()),
        };

        let result = state.apply(&op, 0, WorkerId::new(0));

        assert!(matches!(
            result,
            Err(Error::Storage(message))
                if message == "journal: a base record replaces the state; it cannot be applied as a change"
        ));
    }

    #[test]
    fn transition_into_running_records_worker_without_reassigning_terminal_owner() {
        let (mut state, _, trial) = state_with_trial();
        let worker = WorkerId::new(7);

        state
            .apply_transition(trial, TrialState::Waiting, TrialState::Running, 11, worker)
            .unwrap();
        let running = &state.trials[&trial].trial;
        assert_eq!(running.state, TrialState::Running);
        assert_eq!(running.worker, Some(worker));

        state
            .apply_transition(
                trial,
                TrialState::Running,
                TrialState::Complete,
                12,
                WorkerId::new(8),
            )
            .unwrap();
        let complete = &state.trials[&trial].trial;
        assert_eq!(complete.state, TrialState::Complete);
        assert_eq!(complete.worker, Some(worker));
        assert_eq!(complete.finished_at_millis, Some(12));
    }

    #[test]
    fn canonical_state_replacement_requires_finalization_owner_after_activation() {
        let (mut state, study, _) = state_with_trial();
        state.states.insert(
            super::finalization::reserved_finalization_scope(study),
            StateBlob::new(
                super::finalization::FINALIZATION_BLOB_KIND,
                super::finalization::FINALIZATION_BLOB_VERSION,
                serde_json::json!({"fence": 1, "heartbeat_seq": 1, "held": false}),
            ),
        );

        for intent in [
            FinalizationIntent::new().with_sampler_state(StateBlob::new(
                "sampler",
                1,
                serde_json::json!({"n": 1}),
            )),
            FinalizationIntent::new().with_scheduler_state(StateBlob::new(
                "scheduler",
                1,
                serde_json::json!({"n": 1}),
            )),
        ] {
            assert!(matches!(
                super::validate_terminal_access(&state, study, &intent, None),
                Err(Error::LeaseLost)
            ));
        }
    }
}
