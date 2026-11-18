//! The pure lifecycle planner: the bounded facts and requests it consumes,
//! the semantic plans it returns, and the validation that produces them.

#[cfg(test)]
use super::TrialReservation;
use super::{
    ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation, FencedMutationRequest,
    FinalizedStateRequest, ParamWrite, TerminalOutcome, TerminalRequest, TrialOwnerToken,
    validation,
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

/// Validates one bounded lifecycle request and returns the backend-neutral
/// semantic plan. The caller must apply the returned plan while retaining the
/// same lock or transaction used to gather `facts`.
#[doc(hidden)]
#[expect(
    clippy::too_many_lines,
    reason = "one bounded planner owns lifecycle semantics"
)]
pub fn plan_lifecycle(
    facts: &LifecycleFacts<'_>,
    request: LifecycleRequest<'_>,
) -> Result<LifecyclePlan> {
    match request {
        LifecycleRequest::Claim(request) => {
            let trial = match request.target {
                ClaimTarget::Reservation(reservation) => reservation.trial_id(),
                ClaimTarget::Paused(trial) => trial,
            };
            if !facts.trial.managed {
                return Err(Error::Unsupported(
                    "claim requires the trial lifecycle capability".into(),
                ));
            }
            let required = match request.target {
                ClaimTarget::Reservation(_) => TrialState::Waiting,
                ClaimTarget::Paused(_) => TrialState::Paused,
            };
            if facts.trial.state != required || facts.trial.owner.is_some() {
                return Err(Error::LeaseLost);
            }
            validate_param_batch(facts.seen, &request.params)?;
            if let Some((scope, blob)) = &request.state {
                if !scope_belongs_to_trial(scope, facts.trial.study, trial) {
                    return Err(Error::Conflict(format!(
                        "claim state scope does not belong to {trial}"
                    )));
                }
                validate_scope_state(facts, scope, blob)?;
            }
            let epoch = facts
                .trial
                .epoch
                .checked_add(1)
                .ok_or_else(|| Error::Storage("lease epoch counter overflowed".into()))?;
            let heartbeat_seq =
                facts.trial.heartbeat_seq.checked_add(1).ok_or_else(|| {
                    Error::Storage("heartbeat sequence counter overflowed".into())
                })?;
            next_sequence(facts)?;
            Ok(LifecyclePlan::Claim {
                trial,
                worker: request.worker,
                epoch,
                heartbeat_seq,
            })
        }
        LifecycleRequest::Fenced(request) => {
            if !facts.trial.managed {
                return Err(Error::Unsupported(
                    "fenced mutation requires the trial lifecycle capability".into(),
                ));
            }
            if !token_matches(facts, request.token) {
                return Err(Error::LeaseLost);
            }
            let mut constraint_arity = facts.constraint_arity;
            let pause = match &request.mutation {
                FencedMutation::WriteParams(batch) => {
                    validate_param_batch(facts.seen, batch)?;
                    false
                }
                FencedMutation::Report { .. } => false,
                FencedMutation::SetUserAttr { key, .. } => {
                    attrs::validate_user_attr_key(key)?;
                    false
                }
                FencedMutation::PutState { scope, blob } => {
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
                    validate_scope_state(facts, scope, blob)?;
                    false
                }
                FencedMutation::PutConstraints { scope, blob, arity } => {
                    if !is_constraint_scope(scope, facts.trial.study, facts.trial.trial) {
                        return Err(Error::Conflict(format!(
                            "constraint state scope does not belong to {}",
                            facts.trial.trial
                        )));
                    }
                    if let Some(expected) = constraint_arity
                        && expected != *arity
                    {
                        return Err(Error::Conflict(format!(
                            "study constraint arity is {expected}, got {arity}"
                        )));
                    }
                    validate_scope_state(facts, scope, blob)?;
                    constraint_arity = Some(*arity);
                    false
                }
                FencedMutation::Pause => true,
                FencedMutation::PauseWithState {
                    sampler_state,
                    scheduler_state,
                } => {
                    if let Some(state) = sampler_state {
                        validate_scope_state(facts, &Scope::Sampler(facts.trial.study), state)?;
                    }
                    if let Some(state) = scheduler_state {
                        validate_scope_state(facts, &Scope::Scheduler(facts.trial.study), state)?;
                    }
                    true
                }
            };
            next_sequence(facts)?;
            Ok(LifecyclePlan::Fenced {
                pause,
                constraint_arity,
            })
        }
        LifecycleRequest::Terminal { request, intent } => {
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
        LifecycleRequest::FailStale(request) => {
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
            let matches = facts.trial.state == observation.state()
                && facts.trial.owner == observation.owner()
                && facts.trial.epoch == observation.epoch()
                && facts.trial.heartbeat_millis == observation.heartbeat_millis()
                && facts.trial.heartbeat_seq == observation.heartbeat_seq();
            if !matches
                || facts.trial.heartbeat_millis.is_none()
                || facts.trial.state != TrialState::Running
                || facts.trial.owner.is_none()
            {
                return Ok(LifecyclePlan::StaleRaceLost);
            }
            validate_intent(facts, facts.trial.trial, &request.intent)?;
            let owner = facts.trial.owner.ok_or_else(|| {
                Error::Storage(format!(
                    "stale failure for {} has no owner",
                    facts.trial.trial
                ))
            })?;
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
        LifecycleRequest::AdvanceOutbox(request) => {
            let key = request.key;
            let record = current_outbox(facts, key)?;
            // Replays of an already-passed phase deliberately precede every
            // payload/state/effect validation.
            if record.phase.is_done() || record.phase > request.phase {
                return Ok(LifecyclePlan::AdvanceOutbox {
                    phase: record.phase,
                    changed: false,
                });
            }
            if record.phase < request.phase {
                return Err(Error::Conflict(format!(
                    "outbox {}:{} cannot skip {:?} from {:?}",
                    key.trial_id(),
                    key.epoch(),
                    request.phase,
                    record.phase
                )));
            }
            validate_terminal_outcome(facts, &record.terminal)?;
            if let Some(state) = &request.sampler_state {
                validate_scope_state(facts, &Scope::Sampler(facts.trial.study), state)?;
            }
            if let Some(state) = &request.scheduler_state {
                validate_scope_state(facts, &Scope::Scheduler(facts.trial.study), state)?;
            }
            let existing_ids: BTreeSet<_> = record
                .intent
                .effects
                .iter()
                .map(|effect| effect.id)
                .collect();
            let mut new_ids = BTreeSet::new();
            let mut added = false;
            for effect in &request.effects {
                if existing_ids.contains(&effect.id) {
                    let existing = record
                        .intent
                        .effects
                        .iter()
                        .find(|candidate| candidate.id == effect.id)
                        .ok_or_else(|| {
                            Error::Conflict(format!(
                                "outbox effect {} is not recoverable",
                                effect.id
                            ))
                        })?;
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
                    validate_effect(facts, key.trial_id(), effect)?;
                    added = true;
                }
            }
            let sampler_changed = request
                .sampler_state
                .as_ref()
                .is_some_and(|state| record.intent.sampler_state.as_ref() != Some(state));
            let scheduler_changed = request
                .scheduler_state
                .as_ref()
                .is_some_and(|state| record.intent.scheduler_state.as_ref() != Some(state));
            let next = record
                .phase
                .next()
                .ok_or_else(|| Error::Conflict("a done outbox cannot be advanced".into()))?;
            let all_effects_done = record
                .intent
                .effects
                .iter()
                .chain(request.effects.iter())
                .all(|effect| record.completed_effects.contains(&effect.key(record.key)));
            let phase = if record.phase == OutboxPhase::Effects && !all_effects_done {
                record.phase
            } else {
                next
            };
            Ok(LifecyclePlan::AdvanceOutbox {
                phase,
                changed: added || sampler_changed || scheduler_changed || phase != record.phase,
            })
        }
        LifecycleRequest::CreateReplacement(effect_key) => {
            let record = current_outbox(facts, effect_key.outbox())?;
            let effect = record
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
                })?;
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
            let number = facts.next_number;
            number
                .checked_add(1)
                .ok_or_else(|| Error::Storage("trial number counter overflowed".into()))?;
            next_sequence(facts)?;
            let trial = facts.next_trial;
            trial
                .get()
                .checked_add(1)
                .ok_or_else(|| Error::Storage("trial id counter overflowed".into()))?;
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
        LifecycleRequest::FinalizedState(request) => {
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
    }
}

#[cfg(test)]
mod planner_tests {
    use super::{
        ClaimRequest, ClaimTarget, LifecycleFacts, LifecyclePlan, LifecycleRequest,
        LifecycleTrialFacts, TrialReservation, plan_lifecycle,
    };
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, WorkerId};
    use crate::storage::{
        FinalizationIntent, OutboxAdvanceRequest, OutboxEffectIntent, OutboxEffectKey, OutboxKey,
        OutboxPhase, OutboxRecord, ReplacementSpec, Scope, StateBlob,
    };
    use crate::trial::{TrialState, TrialTemplate};
    use std::collections::BTreeMap;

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
        let result = plan_lifecycle(&facts, LifecycleRequest::Claim(&request));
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
        let result = plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&request))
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
            plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&request)),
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
            plan_lifecycle(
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
            plan_lifecycle(
                &facts,
                LifecycleRequest::CreateReplacement(OutboxEffectKey::new(key, effect.id())),
            ),
            Err(Error::Conflict(_))
        ));
    }
}
