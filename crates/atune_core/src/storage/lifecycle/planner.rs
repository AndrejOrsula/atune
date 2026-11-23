//! The pure lifecycle planner: the bounded facts and requests it consumes,
//! the semantic plans it returns, and the validation that produces them.

#[cfg(test)]
use super::TrialReservation;
use super::{
    ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation, FencedMutationRequest,
    FinalizedStateRequest, LeaseObservation, ParamWrite, TerminalOutcome, TerminalRequest,
    TrialOwnerToken, validation,
};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, WorkerId};
use crate::space::Distribution;
use crate::storage::{
    FinalizationIntent, OutboxAdvanceRequest, OutboxEffect, OutboxEffectIntent, OutboxEffectKey,
    OutboxKey, OutboxPhase, OutboxRecord, Scope, StateBlob,
};
use crate::trial::TrialState;
use crate::{attrs, storage};
use std::collections::{BTreeMap, BTreeSet};

/// The bounded current trial facts needed by the pure lifecycle planner.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifecycleTrialFacts {
    /// The trial identity under consideration.
    pub trial: TrialId,
    /// The owning study.
    pub study: StudyId,
    /// The durable trial state.
    pub state: TrialState,
    /// The lifecycle owner, if one is present.
    pub owner: Option<WorkerId>,
    /// The current owner epoch.
    pub epoch: u64,
    /// The durable heartbeat timestamp.
    pub heartbeat_millis: Option<u64>,
    /// The durable heartbeat sequence.
    pub heartbeat_seq: u64,
    /// Whether the backend has lifecycle metadata for this trial.
    pub managed: bool,
}

impl LifecycleTrialFacts {
    /// Creates a bounded trial fact set.
    #[must_use]
    #[expect(clippy::too_many_arguments, reason = "the fact boundary is explicit")]
    pub const fn new(
        trial: TrialId,
        study: StudyId,
        state: TrialState,
        owner: Option<WorkerId>,
        epoch: u64,
        heartbeat_millis: Option<u64>,
        heartbeat_seq: u64,
        managed: bool,
    ) -> Self {
        Self {
            trial,
            study,
            state,
            owner,
            epoch,
            heartbeat_millis,
            heartbeat_seq,
            managed,
        }
    }
}

/// The bounded facts for one effect's resume target.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifecycleEffectTarget {
    /// The target trial.
    pub trial: TrialId,
    /// The target's owning study.
    pub study: StudyId,
    /// The target's current state.
    pub state: TrialState,
}

impl LifecycleEffectTarget {
    /// Creates one effect target fact.
    #[must_use]
    pub const fn new(trial: TrialId, study: StudyId, state: TrialState) -> Self {
        Self {
            trial,
            study,
            state,
        }
    }
}

/// The resume targets of `effects`, in intent order: one for each
/// [`OutboxEffect::Resume`] whose trial `target` finds. A backend answers
/// `target` from its trial table, so a trial it no longer holds is skipped and
/// left for the planner's own validation.
pub(crate) fn resume_targets(
    effects: &[OutboxEffectIntent],
    mut target: impl FnMut(TrialId) -> Option<LifecycleEffectTarget>,
) -> Vec<LifecycleEffectTarget> {
    effects
        .iter()
        .filter_map(|effect| {
            let OutboxEffect::Resume { trial } = &effect.effect else {
                return None;
            };
            target(*trial)
        })
        .collect()
}

/// The bounded current facts consumed by [`plan_lifecycle`].
///
/// The planner deliberately receives summaries and the state entries relevant
/// to the request, rather than a backend handle or a mutable storage image.
/// Backends gather these facts while holding their lock/transaction, then keep
/// serialization and durable application local.
#[doc(hidden)]
#[derive(Debug)]
pub struct LifecycleFacts<'lifecycle_data> {
    trial: LifecycleTrialFacts,
    objectives: usize,
    constraint_arity: Option<u32>,
    created_trials: u64,
    next_number: u64,
    study_seq: u64,
    next_trial: TrialId,
    seen: &'lifecycle_data BTreeMap<String, Distribution>,
    states: &'lifecycle_data BTreeMap<Scope, StateBlob>,
    outbox: Option<&'lifecycle_data OutboxRecord>,
    effect_targets: &'lifecycle_data [LifecycleEffectTarget],
}

impl<'lifecycle_data> LifecycleFacts<'lifecycle_data> {
    /// Creates bounded facts for one lifecycle planning decision.
    #[must_use]
    #[expect(clippy::too_many_arguments, reason = "the fact boundary is explicit")]
    pub fn new(
        trial: LifecycleTrialFacts,
        objectives: usize,
        constraint_arity: Option<u32>,
        created_trials: u64,
        next_number: u64,
        study_seq: u64,
        next_trial: TrialId,
        seen: &'lifecycle_data BTreeMap<String, Distribution>,
        states: &'lifecycle_data BTreeMap<Scope, StateBlob>,
        outbox: Option<&'lifecycle_data OutboxRecord>,
        effect_targets: &'lifecycle_data [LifecycleEffectTarget],
    ) -> Self {
        Self {
            trial,
            objectives,
            constraint_arity,
            created_trials,
            next_number,
            study_seq,
            next_trial,
            seen,
            states,
            outbox,
            effect_targets,
        }
    }
}

/// One lifecycle request presented to the pure semantic planner.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub enum LifecycleRequest<'request> {
    /// Claim a reservation or paused trial.
    Claim(&'request ClaimRequest),
    /// Apply an owner/epoch-fenced mutation.
    Fenced(&'request FencedMutationRequest),
    /// Commit a terminal outcome and its initial intent.
    Terminal {
        /// The owner-fenced terminal request.
        request: &'request TerminalRequest,
        /// The finalization intent to persist with the terminal outcome.
        intent: &'request FinalizationIntent,
    },
    /// Conditionally win stale-worker failure.
    FailStale(&'request FailStaleRequest),
    /// Advance one outbox phase.
    AdvanceOutbox(&'request OutboxAdvanceRequest),
    /// Create the replacement described by one outbox effect.
    CreateReplacement(OutboxEffectKey),
    /// Replace state on a terminal lifecycle-managed trial.
    FinalizedState(&'request FinalizedStateRequest),
}

/// A validated semantic lifecycle plan.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LifecyclePlan {
    /// Claim plan with the next owner epoch and heartbeat sequence.
    Claim {
        /// The claimed trial.
        trial: TrialId,
        /// The new owner.
        worker: WorkerId,
        /// The new owner epoch.
        epoch: u64,
        /// The new heartbeat sequence.
        heartbeat_seq: u64,
    },
    /// Fenced mutation plan.
    Fenced {
        /// Whether the mutation releases ownership by pausing.
        pause: bool,
        /// The resulting study constraint arity.
        constraint_arity: Option<u32>,
    },
    /// Terminal transition and outbox key plan.
    Terminal {
        /// The durable outbox key.
        key: OutboxKey,
    },
    /// The stale observation did not win the race.
    StaleRaceLost,
    /// The stale observation won and creates this outbox key.
    StaleWon {
        /// The durable outbox key.
        key: OutboxKey,
    },
    /// Outbox phase plan.
    AdvanceOutbox {
        /// The resulting durable phase.
        phase: OutboxPhase,
        /// Whether the backend must persist the supplied payload.
        changed: bool,
    },
    /// Replacement creation is budget-exhausted and consumes nothing.
    ReplacementExhausted,
    /// Replacement creation plan.
    CreateReplacement {
        /// The replacement trial id.
        trial: TrialId,
        /// The replacement's per-study number.
        number: u64,
        /// The typed replacement lineage state to persist.
        metadata: StateBlob,
    },
    /// Finalized state replacement plan.
    FinalizedState,
}

fn scope_belongs_to_trial(scope: &Scope, study: StudyId, trial: TrialId) -> bool {
    match scope {
        Scope::Trial(candidate) => *candidate == trial,
        Scope::Named(candidate_study, name) => {
            *candidate_study == study && validation::named_trial_scope_id(name) == Some(trial)
        }
        Scope::Study(_) | Scope::Sampler(_) | Scope::Scheduler(_) => false,
    }
}

fn is_constraint_scope(scope: &Scope, study: StudyId, trial: TrialId) -> bool {
    matches!(
        scope,
        Scope::Named(candidate_study, name)
            if *candidate_study == study
                && name
                    == &format!("{}{}", validation::CONSTRAINT_SCOPE_PREFIX, trial.get())
    )
}

fn validate_param_batch(seen: &BTreeMap<String, Distribution>, batch: &[ParamWrite]) -> Result<()> {
    let mut in_batch: BTreeMap<&str, &Distribution> = BTreeMap::new();
    for param in batch {
        let ParamWrite {
            name,
            distribution: dist,
            value,
        } = param;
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
    Ok(())
}

fn validate_scope_state(facts: &LifecycleFacts<'_>, scope: &Scope, blob: &StateBlob) -> Result<()> {
    validation::plan_state_replacement(facts.states.get(scope), blob)
}

fn validate_effect(
    facts: &LifecycleFacts<'_>,
    source: TrialId,
    effect: &OutboxEffectIntent,
) -> Result<()> {
    match &effect.effect {
        OutboxEffect::Resume { trial } => {
            let target = facts
                .effect_targets
                .iter()
                .find(|candidate| candidate.trial == *trial)
                .ok_or_else(|| Error::NotFound(format!("{trial}")))?;
            if target.study != facts.trial.study {
                return Err(Error::Conflict(format!(
                    "resume effect {} crosses studies",
                    effect.id
                )));
            }
            if !matches!(target.state, TrialState::Paused | TrialState::Running) {
                return Err(Error::Conflict(format!(
                    "resume effect {} targets {:?}, not a paused trial",
                    effect.id, target.state
                )));
            }
        }
        OutboxEffect::CreateReplacement(replacement) => {
            if replacement
                .retry_of
                .is_some_and(|retry_of| retry_of != source)
            {
                return Err(Error::Conflict(format!(
                    "replacement effect {} does not retry its terminal source",
                    effect.id
                )));
            }
        }
    }
    Ok(())
}

fn validate_intent(
    facts: &LifecycleFacts<'_>,
    source: TrialId,
    intent: &FinalizationIntent,
) -> Result<()> {
    if let Some(state) = &intent.sampler_state {
        validate_scope_state(facts, &Scope::Sampler(facts.trial.study), state)?;
    }
    if let Some(state) = &intent.scheduler_state {
        validate_scope_state(facts, &Scope::Scheduler(facts.trial.study), state)?;
    }
    let mut ids = BTreeSet::new();
    for effect in &intent.effects {
        if !ids.insert(effect.id) {
            return Err(Error::Conflict(format!(
                "outbox effect id {} is duplicated",
                effect.id
            )));
        }
        validate_effect(facts, source, effect)?;
    }
    Ok(())
}

fn validate_terminal_outcome(facts: &LifecycleFacts<'_>, outcome: &TerminalOutcome) -> Result<()> {
    if let TerminalOutcome::Complete(values) | TerminalOutcome::Pruned(Some(values)) = outcome
        && values.len() != facts.objectives
    {
        let state = if matches!(outcome, TerminalOutcome::Complete(_)) {
            "complete"
        } else {
            "pruned"
        };
        return Err(Error::Conflict(format!(
            "terminal {state}: study declares {} objective(s), got {}",
            facts.objectives,
            values.len()
        )));
    }
    Ok(())
}

fn token_matches(facts: &LifecycleFacts<'_>, token: TrialOwnerToken) -> bool {
    facts.trial.managed
        && facts.trial.trial == token.trial_id()
        && facts.trial.state == TrialState::Running
        && facts.trial.owner == Some(token.worker())
        && facts.trial.epoch == token.epoch()
}

fn next_sequence(facts: &LifecycleFacts<'_>) -> Result<u64> {
    facts
        .study_seq
        .checked_add(1)
        .ok_or_else(|| Error::Storage("sequence counter overflowed".into()))
}

fn current_outbox<'a>(facts: &'a LifecycleFacts<'a>, key: OutboxKey) -> Result<&'a OutboxRecord> {
    if facts.trial.trial != key.trial_id() {
        return Err(Error::Conflict(format!(
            "outbox {} does not belong to {}",
            key.trial_id(),
            facts.trial.trial
        )));
    }
    let Some(record) = facts.outbox else {
        if facts.trial.epoch > key.epoch() {
            return Err(Error::LeaseLost);
        }
        return Err(Error::NotFound(format!(
            "outbox {}:{}",
            key.trial_id(),
            key.epoch()
        )));
    };
    if record.key != key {
        return Err(Error::Conflict(format!(
            "outbox facts do not match {}:{}",
            key.trial_id(),
            key.epoch()
        )));
    }
    Ok(record)
}

/// The trial `target` names, if the facts show it unowned in the state a
/// claim of that target requires: `Waiting` for a reservation, `Paused` for
/// a resume.
fn claimable_trial(facts: &LifecycleFacts<'_>, target: ClaimTarget) -> Result<TrialId> {
    if !facts.trial.managed {
        return Err(Error::Unsupported(
            "claim requires the trial lifecycle capability".into(),
        ));
    }
    let (trial, required) = match target {
        ClaimTarget::Reservation(reservation) => (reservation.trial_id(), TrialState::Waiting),
        ClaimTarget::Paused(trial) => (trial, TrialState::Paused),
    };
    if facts.trial.state != required || facts.trial.owner.is_some() {
        return Err(Error::LeaseLost);
    }
    Ok(trial)
}

/// `counter + 1`, or the storage error naming `what` when it overflows.
fn increment(counter: u64, what: &str) -> Result<u64> {
    counter
        .checked_add(1)
        .ok_or_else(|| Error::Storage(format!("{what} counter overflowed")))
}

/// Checks the state a claim writes with its params: a scope of the claimed
/// trial.
fn validate_claim_state(
    facts: &LifecycleFacts<'_>,
    trial: TrialId,
    scope: &Scope,
    blob: &StateBlob,
) -> Result<()> {
    if !scope_belongs_to_trial(scope, facts.trial.study, trial) {
        return Err(Error::Conflict(format!(
            "claim state scope does not belong to {trial}"
        )));
    }
    validate_scope_state(facts, scope, blob)
}

/// The trial's owner, if `observation` still describes the trial exactly and
/// the trial is a running, owned, heartbeating one, so a stale failure may
/// win it.
fn observed_live_running_owner(
    facts: &LifecycleFacts<'_>,
    observation: LeaseObservation,
) -> Option<WorkerId> {
    let unchanged = facts.trial.state == observation.state()
        && facts.trial.owner == observation.owner()
        && facts.trial.epoch == observation.epoch()
        && facts.trial.heartbeat_millis == observation.heartbeat_millis()
        && facts.trial.heartbeat_seq == observation.heartbeat_seq();
    let live = facts.trial.heartbeat_millis.is_some() && facts.trial.state == TrialState::Running;
    facts.trial.owner.filter(|_| unchanged && live)
}

/// Checks what an outbox advance carries: the record's terminal outcome, the
/// seam states and the effects. Returns whether any effect is new.
fn validate_advance_payload(
    facts: &LifecycleFacts<'_>,
    record: &OutboxRecord,
    request: &OutboxAdvanceRequest,
) -> Result<bool> {
    validate_terminal_outcome(facts, &record.terminal)?;
    validate_seam_states(
        facts,
        request.sampler_state.as_ref(),
        request.scheduler_state.as_ref(),
    )?;
    validate_advance_effects(facts, record, &request.effects)
}

/// Checks the effects an outbox advance carries against those `record`
/// already holds: a replayed effect must be unchanged, a new one distinct and
/// valid. Returns whether any effect is new.
fn validate_advance_effects(
    facts: &LifecycleFacts<'_>,
    record: &OutboxRecord,
    effects: &[OutboxEffectIntent],
) -> Result<bool> {
    let mut new_ids = BTreeSet::new();
    let mut added = false;
    for effect in effects {
        if let Some(existing) = record
            .intent
            .effects
            .iter()
            .find(|candidate| candidate.id == effect.id)
        {
            if existing != effect {
                return Err(Error::Conflict(format!(
                    "outbox effect {} differs on replay",
                    effect.id
                )));
            }
        } else if !new_ids.insert(effect.id) {
            return Err(Error::Conflict(format!(
                "outbox effect id {} is duplicated",
                effect.id
            )));
        } else {
            validate_effect(facts, record.key.trial_id(), effect)?;
            added = true;
        }
    }
    Ok(added)
}

/// Whether `request` replays a phase `record` has already passed. An advance
/// from a phase `record` has not reached yet would skip one, and is refused.
fn is_passed_phase(record: &OutboxRecord, request: &OutboxAdvanceRequest) -> Result<bool> {
    if record.phase.is_done() || record.phase > request.phase {
        return Ok(true);
    }
    if record.phase < request.phase {
        return Err(Error::Conflict(format!(
            "outbox {}:{} cannot skip {:?} from {:?}",
            request.key.trial_id(),
            request.key.epoch(),
            request.phase,
            record.phase
        )));
    }
    Ok(false)
}

/// Whether `request` carries a sampler or scheduler state that `record`'s
/// intent does not already hold.
fn seam_states_change(record: &OutboxRecord, request: &OutboxAdvanceRequest) -> bool {
    let changes = |carried: Option<&StateBlob>, held: Option<&StateBlob>| {
        carried.is_some_and(|state| held != Some(state))
    };
    changes(
        request.sampler_state.as_ref(),
        record.intent.sampler_state.as_ref(),
    ) || changes(
        request.scheduler_state.as_ref(),
        record.intent.scheduler_state.as_ref(),
    )
}

/// The phase an advance of `record` reaches: the next one, except that the
/// `Effects` phase waits until every effect, held or newly carried, is
/// complete.
fn next_outbox_phase(record: &OutboxRecord, effects: &[OutboxEffectIntent]) -> Result<OutboxPhase> {
    let next = record
        .phase
        .next()
        .ok_or_else(|| Error::Conflict("a done outbox cannot be advanced".into()))?;
    let all_effects_done = record
        .intent
        .effects
        .iter()
        .chain(effects.iter())
        .all(|effect| record.completed_effects.contains(&effect.key(record.key)));
    if record.phase == OutboxPhase::Effects && !all_effects_done {
        Ok(record.phase)
    } else {
        Ok(next)
    }
}

/// Checks that the counters a new trial advances (its number, the record
/// sequence, its id) have room.
fn reserve_next_trial(facts: &LifecycleFacts<'_>) -> Result<()> {
    increment(facts.next_number, "trial number")?;
    next_sequence(facts)?;
    increment(facts.next_trial.get(), "trial id")?;
    Ok(())
}

/// The effect of `record` that `effect_key` names.
pub(crate) fn outbox_effect(
    record: &OutboxRecord,
    effect_key: OutboxEffectKey,
) -> Result<&OutboxEffectIntent> {
    record
        .intent
        .effects
        .iter()
        .find(|effect| effect.id == effect_key.effect_id())
        .ok_or_else(|| {
            Error::NotFound(format!(
                "outbox effect {}:{}",
                effect_key.outbox().trial_id(),
                effect_key.effect_id()
            ))
        })
}

/// Validates one bounded lifecycle request and returns the backend-neutral
/// semantic plan. The caller must apply the returned plan while retaining the
/// same lock or transaction used to gather `facts`.
#[doc(hidden)]
pub fn plan_lifecycle(
    facts: &LifecycleFacts<'_>,
    request: LifecycleRequest<'_>,
) -> Result<LifecyclePlan> {
    match request {
        LifecycleRequest::Claim(request) => plan_claim(facts, request),
        LifecycleRequest::Fenced(request) => plan_fenced(facts, request),
        LifecycleRequest::Terminal { request, intent } => plan_terminal(facts, request, intent),
        LifecycleRequest::FailStale(request) => plan_fail_stale(facts, request),
        LifecycleRequest::AdvanceOutbox(request) => plan_advance_outbox(facts, request),
        LifecycleRequest::CreateReplacement(effect_key) => {
            plan_create_replacement(facts, effect_key)
        }
        LifecycleRequest::FinalizedState(request) => plan_finalized_state(facts, request),
    }
}

/// Plans a claim of a reservation or paused trial.
fn plan_claim(facts: &LifecycleFacts<'_>, request: &ClaimRequest) -> Result<LifecyclePlan> {
    let trial = claimable_trial(facts, request.target)?;
    validate_param_batch(facts.seen, &request.params)?;
    if let Some((scope, blob)) = &request.state {
        validate_claim_state(facts, trial, scope, blob)?;
    }
    let epoch = increment(facts.trial.epoch, "lease epoch")?;
    let heartbeat_seq = increment(facts.trial.heartbeat_seq, "heartbeat sequence")?;
    next_sequence(facts)?;
    Ok(LifecyclePlan::Claim {
        trial,
        worker: request.worker,
        epoch,
        heartbeat_seq,
    })
}

/// Plans one owner/epoch-fenced mutation.
fn plan_fenced(
    facts: &LifecycleFacts<'_>,
    request: &FencedMutationRequest,
) -> Result<LifecyclePlan> {
    if !facts.trial.managed {
        return Err(Error::Unsupported(
            "fenced mutation requires the trial lifecycle capability".into(),
        ));
    }
    if !token_matches(facts, request.token) {
        return Err(Error::LeaseLost);
    }
    validate_fenced_mutation(facts, &request.mutation)?;
    let pause = matches!(
        request.mutation,
        FencedMutation::Pause | FencedMutation::PauseWithState { .. }
    );
    let constraint_arity = match request.mutation {
        FencedMutation::PutConstraints { arity, .. } => Some(arity),
        _ => facts.constraint_arity,
    };
    next_sequence(facts)?;
    Ok(LifecyclePlan::Fenced {
        pause,
        constraint_arity,
    })
}

/// Checks the payload of one fenced mutation.
fn validate_fenced_mutation(facts: &LifecycleFacts<'_>, mutation: &FencedMutation) -> Result<()> {
    match mutation {
        FencedMutation::WriteParams(batch) => validate_param_batch(facts.seen, batch),
        FencedMutation::SetUserAttr { key, .. } => attrs::validate_user_attr_key(key),
        FencedMutation::PutState { scope, blob } => validate_fenced_state(facts, scope, blob),
        FencedMutation::PutConstraints { scope, blob, arity } => {
            validate_fenced_constraints(facts, scope, blob, *arity)
        }
        FencedMutation::PauseWithState {
            sampler_state,
            scheduler_state,
        } => validate_seam_states(facts, sampler_state.as_ref(), scheduler_state.as_ref()),
        FencedMutation::Report { .. } | FencedMutation::Pause => Ok(()),
    }
}

/// Checks a fenced state write: a scope of the token's trial other than its
/// constraint scope, which only an exact-arity mutation may write.
fn validate_fenced_state(
    facts: &LifecycleFacts<'_>,
    scope: &Scope,
    blob: &StateBlob,
) -> Result<()> {
    if !scope_belongs_to_trial(scope, facts.trial.study, facts.trial.trial) {
        return Err(Error::Conflict(format!(
            "fenced state scope does not belong to {}",
            facts.trial.trial
        )));
    }
    if is_constraint_scope(scope, facts.trial.study, facts.trial.trial) {
        return Err(Error::Conflict(
            "constraint state requires an exact-arity mutation".into(),
        ));
    }
    validate_scope_state(facts, scope, blob)
}

/// Checks a fenced constraint write: the token's trial's constraint scope,
/// at the arity the study already fixed, if it fixed one.
fn validate_fenced_constraints(
    facts: &LifecycleFacts<'_>,
    scope: &Scope,
    blob: &StateBlob,
    arity: u32,
) -> Result<()> {
    if !is_constraint_scope(scope, facts.trial.study, facts.trial.trial) {
        return Err(Error::Conflict(format!(
            "constraint state scope does not belong to {}",
            facts.trial.trial
        )));
    }
    if let Some(expected) = facts.constraint_arity
        && expected != arity
    {
        return Err(Error::Conflict(format!(
            "study constraint arity is {expected}, got {arity}"
        )));
    }
    validate_scope_state(facts, scope, blob)
}

/// Checks the study seam (sampler and scheduler) states a request carries.
fn validate_seam_states(
    facts: &LifecycleFacts<'_>,
    sampler_state: Option<&StateBlob>,
    scheduler_state: Option<&StateBlob>,
) -> Result<()> {
    if let Some(state) = sampler_state {
        validate_scope_state(facts, &Scope::Sampler(facts.trial.study), state)?;
    }
    if let Some(state) = scheduler_state {
        validate_scope_state(facts, &Scope::Scheduler(facts.trial.study), state)?;
    }
    Ok(())
}

/// Plans a terminal outcome with its initial finalization intent.
fn plan_terminal(
    facts: &LifecycleFacts<'_>,
    request: &TerminalRequest,
    intent: &FinalizationIntent,
) -> Result<LifecyclePlan> {
    if !facts.trial.managed {
        return Err(Error::Unsupported(
            "terminal transition requires the trial lifecycle capability".into(),
        ));
    }
    if !token_matches(facts, request.token) {
        return Err(Error::LeaseLost);
    }
    validate_terminal_outcome(facts, &request.outcome)?;
    validate_intent(facts, facts.trial.trial, intent)?;
    let key = OutboxKey::from_token(request.token);
    if facts.outbox.is_some_and(|record| record.key == key) {
        return Err(Error::Conflict(format!(
            "outbox {}:{} already exists",
            key.trial_id(),
            key.epoch()
        )));
    }
    next_sequence(facts)?;
    Ok(LifecyclePlan::Terminal { key })
}

/// Plans a conditional stale-worker failure.
fn plan_fail_stale(
    facts: &LifecycleFacts<'_>,
    request: &FailStaleRequest,
) -> Result<LifecyclePlan> {
    if !facts.trial.managed {
        return Err(Error::Unsupported(
            "stale failure requires the trial lifecycle capability".into(),
        ));
    }
    let observation = request.observation;
    if facts.trial.trial != observation.trial_id() {
        return Err(Error::Conflict(format!(
            "stale observation {} does not match {}",
            observation.trial_id(),
            facts.trial.trial
        )));
    }
    let Some(owner) = observed_live_running_owner(facts, observation) else {
        return Ok(LifecyclePlan::StaleRaceLost);
    };
    validate_intent(facts, facts.trial.trial, &request.intent)?;
    let key = OutboxKey::new(facts.trial.trial, owner, observation.epoch());
    if facts.outbox.is_some_and(|record| record.key == key) {
        return Err(Error::Conflict(format!(
            "stale-failure outbox {}:{} already exists",
            key.trial_id(),
            key.epoch()
        )));
    }
    next_sequence(facts)?;
    Ok(LifecyclePlan::StaleWon { key })
}

/// Plans the advance of one outbox phase.
fn plan_advance_outbox(
    facts: &LifecycleFacts<'_>,
    request: &OutboxAdvanceRequest,
) -> Result<LifecyclePlan> {
    let key = request.key;
    let record = current_outbox(facts, key)?;
    // Replays of an already-passed phase deliberately precede every
    // payload/state/effect validation.
    if is_passed_phase(record, request)? {
        return Ok(LifecyclePlan::AdvanceOutbox {
            phase: record.phase,
            changed: false,
        });
    }
    let added = validate_advance_payload(facts, record, request)?;
    let phase = next_outbox_phase(record, &request.effects)?;
    Ok(LifecyclePlan::AdvanceOutbox {
        phase,
        changed: added || seam_states_change(record, request) || phase != record.phase,
    })
}

/// Plans the replacement one outbox effect describes.
fn plan_create_replacement(
    facts: &LifecycleFacts<'_>,
    effect_key: OutboxEffectKey,
) -> Result<LifecyclePlan> {
    let record = current_outbox(facts, effect_key.outbox())?;
    let effect = outbox_effect(record, effect_key)?;
    let OutboxEffect::CreateReplacement(replacement) = &effect.effect else {
        return Err(Error::Conflict(
            "outbox effect is not replacement creation".into(),
        ));
    };
    if record.completed_effects.contains(&effect_key) {
        return Err(Error::Storage(format!(
            "outbox replacement effect {}:{} is complete without a result",
            effect_key.outbox().trial_id(),
            effect_key.effect_id()
        )));
    }
    validate_effect(facts, effect_key.outbox().trial_id(), effect)?;
    if replacement
        .max_trials
        .is_some_and(|limit| facts.created_trials >= limit)
    {
        return Ok(LifecyclePlan::ReplacementExhausted);
    }
    let (number, trial) = (facts.next_number, facts.next_trial);
    reserve_next_trial(facts)?;
    let metadata = StateBlob::new(
        storage::REPLACEMENT_BLOB_KIND,
        storage::REPLACEMENT_BLOB_VERSION,
        serde_json::json!({
            "attempt": replacement.attempt,
            "retry_of": replacement.retry_of,
        }),
    );
    let scope = storage::replacement_scope(facts.trial.study, trial);
    validate_scope_state(facts, &scope, &metadata)?;
    // `record.phase` is deliberately not checked. Fail-over
    // writes a callback-free outbox and creates its replacement from
    // `Initial` (`storage/failover.rs`), while the live driver executes
    // effects only from its `Effects` arm (`study/handle/terminal.rs`).
    // Requiring `Effects` here would make fail-over depend on
    // `advance_outbox`, a capability a backend may leave unsupported.
    Ok(LifecyclePlan::CreateReplacement {
        trial,
        number,
        metadata,
    })
}

/// Plans a state replacement on a terminal lifecycle-managed trial.
fn plan_finalized_state(
    facts: &LifecycleFacts<'_>,
    request: &FinalizedStateRequest,
) -> Result<LifecyclePlan> {
    if facts.trial.trial != request.trial {
        return Err(Error::Conflict(format!(
            "finalized state trial {} does not match {}",
            request.trial, facts.trial.trial
        )));
    }
    if !facts.trial.managed {
        return Err(Error::Unsupported(
            "put_finalized_state requires the trial lifecycle capability".into(),
        ));
    }
    if !facts.trial.state.is_finished() {
        return Err(Error::Conflict(format!(
            "finalized state requires a terminal trial, got {:?}",
            facts.trial.state
        )));
    }
    if !scope_belongs_to_trial(&request.scope, facts.trial.study, request.trial) {
        return Err(Error::Conflict(format!(
            "finalized state scope does not belong to {}",
            request.trial
        )));
    }
    if is_constraint_scope(&request.scope, facts.trial.study, request.trial) {
        return Err(Error::Conflict(
            "constraint state requires an exact-arity mutation".into(),
        ));
    }
    validate_scope_state(facts, &request.scope, &request.blob)?;
    Ok(LifecyclePlan::FinalizedState)
}

#[cfg(test)]
mod planner_tests {
    use super::{
        ClaimRequest, ClaimTarget, LifecycleFacts, LifecyclePlan, LifecycleRequest,
        LifecycleTrialFacts, TrialReservation,
    };
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, WorkerId};
    use crate::space::Distribution;
    use crate::storage::{
        FailStaleRequest, FinalizationIntent, LeaseObservation, OutboxAdvanceRequest,
        OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPhase, OutboxRecord, ReplacementSpec,
        Scope, StateBlob, TerminalRequest, TrialOwnerToken,
    };
    use crate::trial::{TrialState, TrialTemplate};
    use std::collections::BTreeMap;
    use std::slice;

    #[test]
    fn planner_rejects_incompatible_claim_state() {
        let study = StudyId::new(3);
        let trial = TrialId::new(7);
        let scope = Scope::Trial(trial);
        let existing = StateBlob::new("checkpoint", 1, serde_json::json!({"refs": {}}));
        let replacement = StateBlob::new("other", 1, serde_json::json!({}));
        let mut states = BTreeMap::new();
        states.insert(scope.clone(), existing);
        let seen = BTreeMap::new();
        let facts = LifecycleFacts::new(
            LifecycleTrialFacts::new(trial, study, TrialState::Waiting, None, 0, None, 0, true),
            1,
            None,
            0,
            0,
            0,
            trial,
            &seen,
            &states,
            None,
            &[],
        );
        let request = ClaimRequest::new(
            ClaimTarget::Reservation(TrialReservation::new(trial)),
            WorkerId::new(11),
            1,
        )
        .with_state(scope, replacement);
        let result = super::plan_lifecycle(&facts, LifecycleRequest::Claim(&request));
        assert!(matches!(result, Err(Error::Incompatible { .. })));
    }

    #[test]
    fn planner_keeps_new_effect_pending_in_effects_phase() {
        let study = StudyId::new(3);
        let trial = TrialId::new(7);
        let key = OutboxKey::new(trial, WorkerId::new(11), 1);
        let effect = OutboxEffectIntent::new_with_replacement(
            4,
            ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
        );
        let record = OutboxRecord {
            key,
            terminal: super::TerminalOutcome::Failed("stale".into()),
            phase: OutboxPhase::Effects,
            intent: FinalizationIntent::default(),
            completed_effects: Vec::new(),
        };
        let seen = BTreeMap::new();
        let states = BTreeMap::new();
        let facts = LifecycleFacts::new(
            LifecycleTrialFacts::new(trial, study, TrialState::Failed, None, 1, None, 0, true),
            1,
            None,
            1,
            8,
            1,
            TrialId::new(8),
            &seen,
            &states,
            Some(&record),
            &[],
        );
        let request = OutboxAdvanceRequest::new(key, OutboxPhase::Effects).with_effect(effect);
        let result = super::plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&request))
            .expect("new effects stay pending");
        assert_eq!(
            result,
            LifecyclePlan::AdvanceOutbox {
                phase: OutboxPhase::Effects,
                changed: true,
            }
        );
    }

    #[test]
    fn planner_rejects_malformed_complete_payload_but_done_replay_is_a_noop() {
        let study = StudyId::new(3);
        let trial = TrialId::new(7);
        let key = OutboxKey::new(trial, WorkerId::new(11), 1);
        let record = OutboxRecord {
            key,
            terminal: super::TerminalOutcome::Complete(Vec::new()),
            phase: OutboxPhase::Initial,
            intent: FinalizationIntent::default(),
            completed_effects: Vec::new(),
        };
        let seen = BTreeMap::new();
        let states = BTreeMap::new();
        let facts = LifecycleFacts::new(
            LifecycleTrialFacts::new(trial, study, TrialState::Complete, None, 1, None, 0, true),
            1,
            None,
            1,
            8,
            1,
            TrialId::new(8),
            &seen,
            &states,
            Some(&record),
            &[],
        );
        let request = OutboxAdvanceRequest::new(key, OutboxPhase::Initial);
        assert!(matches!(
            super::plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&request)),
            Err(Error::Conflict(_))
        ));

        let done_record = OutboxRecord {
            phase: OutboxPhase::Done,
            ..record.clone()
        };
        let facts = LifecycleFacts::new(
            facts.trial,
            facts.objectives,
            facts.constraint_arity,
            facts.created_trials,
            facts.next_number,
            facts.study_seq,
            facts.next_trial,
            facts.seen,
            facts.states,
            Some(&done_record),
            facts.effect_targets,
        );
        assert_eq!(
            super::plan_lifecycle(
                &facts,
                LifecycleRequest::AdvanceOutbox(
                    &OutboxAdvanceRequest::new(key, OutboxPhase::Done,)
                ),
            )
            .expect("done replay is a no-op"),
            LifecyclePlan::AdvanceOutbox {
                phase: OutboxPhase::Done,
                changed: false,
            }
        );
    }

    #[test]
    fn planner_rejects_completed_nonreplacement_effect_as_conflict() {
        let study = StudyId::new(3);
        let trial = TrialId::new(7);
        let key = OutboxKey::new(trial, WorkerId::new(11), 1);
        let effect = OutboxEffectIntent::new_with_resume(4, trial);
        let record = OutboxRecord {
            key,
            terminal: super::TerminalOutcome::Failed("done".into()),
            phase: OutboxPhase::Initial,
            intent: FinalizationIntent::new().with_effect(effect.clone()),
            completed_effects: vec![effect.key(key)],
        };
        let seen = BTreeMap::new();
        let states = BTreeMap::new();
        let facts = LifecycleFacts::new(
            LifecycleTrialFacts::new(trial, study, TrialState::Failed, None, 1, None, 0, true),
            1,
            None,
            1,
            8,
            1,
            TrialId::new(8),
            &seen,
            &states,
            Some(&record),
            &[],
        );

        assert!(matches!(
            super::plan_lifecycle(
                &facts,
                LifecycleRequest::CreateReplacement(OutboxEffectKey::new(key, effect.id())),
            ),
            Err(Error::Conflict(_))
        ));
    }

    const STUDY: StudyId = StudyId::new(3);
    const TRIAL: TrialId = TrialId::new(7);
    const OWNER: WorkerId = WorkerId::new(11);

    /// Facts about `trial` with no seen params, no states and one objective.
    fn facts<'a>(
        trial: LifecycleTrialFacts,
        created_trials: u64,
        outbox: Option<&'a OutboxRecord>,
        empty: &'a (BTreeMap<String, Distribution>, BTreeMap<Scope, StateBlob>),
    ) -> LifecycleFacts<'a> {
        LifecycleFacts::new(
            trial,
            1,
            None,
            created_trials,
            8,
            1,
            TrialId::new(8),
            &empty.0,
            &empty.1,
            outbox,
            &[],
        )
    }

    /// `TRIAL` running under `OWNER` at epoch 1, heartbeating at 5 ms, seq 2.
    fn running() -> LifecycleTrialFacts {
        LifecycleTrialFacts::new(
            TRIAL,
            STUDY,
            TrialState::Running,
            Some(OWNER),
            1,
            Some(5),
            2,
            true,
        )
    }

    /// A failed outbox of `TRIAL` at `OWNER`'s epoch 1, in `phase`, holding
    /// `effects` with none complete.
    fn failed_outbox(phase: OutboxPhase, effects: &[OutboxEffectIntent]) -> OutboxRecord {
        OutboxRecord {
            key: OutboxKey::new(TRIAL, OWNER, 1),
            terminal: super::TerminalOutcome::Failed("stale".into()),
            phase,
            intent: effects
                .iter()
                .cloned()
                .fold(FinalizationIntent::new(), FinalizationIntent::with_effect),
            completed_effects: Vec::new(),
        }
    }

    fn replacement_effect(id: u32, max_trials: Option<u64>) -> OutboxEffectIntent {
        OutboxEffectIntent::new_with_replacement(
            id,
            ReplacementSpec::new(TrialTemplate::default(), 1, Some(TRIAL))
                .with_max_trials(max_trials),
        )
    }

    fn failed() -> LifecycleTrialFacts {
        LifecycleTrialFacts::new(TRIAL, STUDY, TrialState::Failed, None, 1, None, 0, true)
    }

    #[test]
    fn a_claim_needs_an_unowned_trial_in_the_claimed_state() {
        let empty = Default::default();
        let request = ClaimRequest::new(
            ClaimTarget::Reservation(TrialReservation::new(TRIAL)),
            OWNER,
            1,
        );
        for (state, owner) in [
            (TrialState::Waiting, Some(OWNER)),
            (TrialState::Paused, None),
        ] {
            let trial = LifecycleTrialFacts::new(TRIAL, STUDY, state, owner, 0, None, 0, true);
            assert!(
                matches!(
                    super::plan_lifecycle(
                        &facts(trial, 0, None, &empty),
                        LifecycleRequest::Claim(&request)
                    ),
                    Err(Error::LeaseLost)
                ),
                "{state:?} owned by {owner:?}"
            );
        }
    }

    #[test]
    fn a_stale_failure_loses_the_race_to_a_renewed_heartbeat() {
        let empty = Default::default();
        let renewed = LeaseObservation::new(TRIAL, TrialState::Running, Some(OWNER), 1, Some(5), 1);
        let request = FailStaleRequest::new(renewed, 10, 5, "stale");
        assert_eq!(
            super::plan_lifecycle(
                &facts(running(), 0, None, &empty),
                LifecycleRequest::FailStale(&request)
            )
            .unwrap(),
            LifecyclePlan::StaleRaceLost
        );
    }

    #[test]
    fn a_stale_failure_loses_the_race_to_a_trial_that_is_not_live() {
        let empty = Default::default();
        for (state, heartbeat_millis) in
            [(TrialState::Running, None), (TrialState::Paused, Some(5))]
        {
            let trial = LifecycleTrialFacts::new(
                TRIAL,
                STUDY,
                state,
                Some(OWNER),
                1,
                heartbeat_millis,
                2,
                true,
            );
            let unchanged =
                LeaseObservation::new(TRIAL, state, Some(OWNER), 1, heartbeat_millis, 2);
            let request = FailStaleRequest::new(unchanged, 10, 5, "stale");
            assert_eq!(
                super::plan_lifecycle(
                    &facts(trial, 0, None, &empty),
                    LifecycleRequest::FailStale(&request)
                )
                .unwrap(),
                LifecyclePlan::StaleRaceLost,
                "{state:?} heartbeating at {heartbeat_millis:?}"
            );
        }
    }

    #[test]
    fn a_stale_failure_refuses_an_outbox_that_already_exists() {
        let empty = Default::default();
        let record = failed_outbox(OutboxPhase::Initial, &[]);
        let observed =
            LeaseObservation::new(TRIAL, TrialState::Running, Some(OWNER), 1, Some(5), 2);
        let request = FailStaleRequest::new(observed, 10, 5, "stale");
        assert!(matches!(
            super::plan_lifecycle(
                &facts(running(), 0, Some(&record), &empty),
                LifecycleRequest::FailStale(&request)
            ),
            Err(Error::Conflict(message)) if message.contains("already exists")
        ));
    }

    #[test]
    fn a_terminal_transition_refuses_an_outbox_that_already_exists() {
        let empty = Default::default();
        let record = failed_outbox(OutboxPhase::Initial, &[]);
        let request = TerminalRequest::new(
            TrialOwnerToken::new(TRIAL, OWNER, 1),
            super::TerminalOutcome::Failed("boom".into()),
        );
        let intent = FinalizationIntent::new();
        assert!(matches!(
            super::plan_lifecycle(
                &facts(running(), 0, Some(&record), &empty),
                LifecycleRequest::Terminal {
                    request: &request,
                    intent: &intent
                }
            ),
            Err(Error::Conflict(message)) if message.contains("already exists")
        ));
    }

    #[test]
    fn replaying_held_effects_in_the_effects_phase_changes_nothing() {
        let empty = Default::default();
        let held = [replacement_effect(4, None), replacement_effect(5, None)];
        let record = failed_outbox(OutboxPhase::Effects, &held);
        for request in [
            OutboxAdvanceRequest::new(record.key, OutboxPhase::Effects),
            OutboxAdvanceRequest::new(record.key, OutboxPhase::Effects)
                .with_effects(held.iter().cloned()),
        ] {
            assert_eq!(
                super::plan_lifecycle(
                    &facts(failed(), 1, Some(&record), &empty),
                    LifecycleRequest::AdvanceOutbox(&request)
                )
                .unwrap(),
                LifecyclePlan::AdvanceOutbox {
                    phase: OutboxPhase::Effects,
                    changed: false,
                },
                "{request:?}"
            );
        }
    }

    #[test]
    fn a_new_seam_state_in_the_effects_phase_is_a_change() {
        let empty = Default::default();
        let held = [replacement_effect(4, None)];
        let record = failed_outbox(OutboxPhase::Effects, &held);
        let state = StateBlob::new("seam", 1, serde_json::json!({}));
        for request in [
            OutboxAdvanceRequest::new(record.key, OutboxPhase::Effects)
                .with_sampler_state(state.clone()),
            OutboxAdvanceRequest::new(record.key, OutboxPhase::Effects).with_scheduler_state(state),
        ] {
            assert_eq!(
                super::plan_lifecycle(
                    &facts(failed(), 1, Some(&record), &empty),
                    LifecycleRequest::AdvanceOutbox(&request)
                )
                .unwrap(),
                LifecyclePlan::AdvanceOutbox {
                    phase: OutboxPhase::Effects,
                    changed: true,
                },
                "{request:?}"
            );
        }
    }

    #[test]
    fn a_replacement_at_its_trial_limit_is_exhausted() {
        let empty = Default::default();
        let effect = replacement_effect(4, Some(2));
        let record = failed_outbox(OutboxPhase::Effects, slice::from_ref(&effect));
        let create =
            LifecycleRequest::CreateReplacement(OutboxEffectKey::new(record.key, effect.id()));
        assert_eq!(
            super::plan_lifecycle(&facts(failed(), 2, Some(&record), &empty), create).unwrap(),
            LifecyclePlan::ReplacementExhausted
        );
        assert!(matches!(
            super::plan_lifecycle(&facts(failed(), 1, Some(&record), &empty), create).unwrap(),
            LifecyclePlan::CreateReplacement { .. }
        ));
    }
}
