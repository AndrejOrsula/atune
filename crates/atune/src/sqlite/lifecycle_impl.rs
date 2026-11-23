//! `SQLite` trial-lifecycle trait implementation.

use super::lifecycle::TrialStateRow;
use super::{
    AbandonRequest, ClaimRequest, Clock, Error, FailStaleRequest, FencedMutationRequest,
    FinalizationAcquireRequest, FinalizationIntent, FinalizationObservation, FinalizationToken,
    FinalizationWriteKind, FinalizedStateRequest, LeaseObservation, LifecyclePlan,
    LifecycleRequest, OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion, OutboxKey,
    OutboxPage, OutboxPageRequest, OutboxPhase, OutboxRecord, RenewRequest, ReplacementOutcome,
    ReservationOutcome, ReserveAndCreateRequest, Result, Scope, SqliteStorage, StateBlob, StudyId,
    TerminalOutcome, TerminalRequest, TrialId, TrialLifecycleStorage, TrialLock, TrialOwnerToken,
    TrialReservation, TrialState, WorkerId, encode, lifecycle, outbox,
};
use atune_core::space::Distribution;
use atune_core::storage::lifecycle::{LifecycleEffectTarget, state_scopes};
use atune_core::storage::{OutboxEffectKey, ReplacementSpec};
use atune_core::telemetry::OperationId;
use core::ops::Deref;
use rusqlite::{Connection, OptionalExtension};
use std::collections::BTreeMap;

impl TrialLifecycleStorage for SqliteStorage {
    fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
        self.read(|tx| {
            super::study_row(tx, study)?;
            let claim = super::finalization_blob(tx, study)?;
            super::read_finalization_observation(study, claim.as_ref())
        })
    }

    fn acquire_finalization(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<FinalizationToken> {
        self.write(|tx| {
            super::study_row(tx, request.study)?;
            let current = super::finalization_blob(tx, request.study)?;
            let (replacement, token) = super::plan_finalization_acquire(current.as_ref(), request)?;
            let data = encode::to_json("finalization claim state", &replacement.data)?;
            super::put_state_row(
                tx,
                &super::finalization_scope(request.study),
                &replacement,
                &data,
            )?;
            Ok(token)
        })
    }

    fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
        self.write(|tx| {
            super::study_row(tx, token.study())?;
            let current = super::finalization_blob(tx, token.study())?;
            let (replacement, observation) =
                super::plan_finalization_renew(current.as_ref(), token)?;
            let data = encode::to_json("finalization claim state", &replacement.data)?;
            super::put_state_row(
                tx,
                &super::finalization_scope(token.study()),
                &replacement,
                &data,
            )?;
            Ok(observation)
        })
    }

    fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
        self.write(|tx| {
            super::study_row(tx, token.study())?;
            let current = super::finalization_blob(tx, token.study())?;
            let (replacement, ()) = super::plan_finalization_release(current.as_ref(), token)?;
            let data = encode::to_json("finalization claim state", &replacement.data)?;
            super::put_state_row(
                tx,
                &super::finalization_scope(token.study()),
                &replacement,
                &data,
            )
        })
    }

    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        let now = self.options.clock.now_millis();
        self.write(|tx| {
            super::reserve_lifecycle_trial_tx(
                tx,
                request.study,
                request.max_trials,
                request.template.as_ref(),
                0,
                now,
            )
        })
    }

    fn abandon(&self, request: AbandonRequest) -> Result<bool> {
        let trial = request.reservation.trial_id();
        let finished_at = self.options.clock.now_millis();
        self.write(|tx| {
            let lifecycle = super::lifecycle_entry(tx, trial, "abandon")?;
            let current = super::trial_state_row(tx, trial)?;
            if current.state != TrialState::Waiting || lifecycle.owner.is_some() {
                return Ok(false);
            }

            let changed = tx
                .execute(
                    "UPDATE trial SET state = 'failed', error = ?1,
                            finished_at_millis = ?2
                     WHERE id = ?3 AND state = 'waiting'
                       AND EXISTS (
                           SELECT 1 FROM trial_lifecycle
                           WHERE trial = ?3 AND owner IS NULL
                       )",
                    rusqlite::params![
                        request.reason,
                        encode::to_i64(finished_at),
                        encode::to_i64(trial.get())
                    ],
                )
                .map_err(|err| encode::sql("abandoning a lifecycle reservation", &err))?;
            if changed == 0 {
                return Ok(false);
            }
            let lock = TrialLock {
                study: current.study,
                row: super::study_row(tx, current.study)?,
            };
            super::touch(tx, trial, &lock)?;
            Ok(true)
        })
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        self.read(|tx| {
            let current = super::trial_state_row(tx, trial)?;
            let lifecycle = lifecycle::lifecycle_row(tx, trial)?;
            Ok(LeaseObservation::new(
                trial,
                current.state,
                lifecycle.and_then(|row| row.owner),
                lifecycle.map_or(0, |row| row.epoch),
                current.heartbeat_millis,
                lifecycle.map_or(0, |row| row.heartbeat_seq),
            ))
        })
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        self.write(|tx| lifecycle::claim_tx(tx, &request))
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        self.write(|tx| renew_in(tx, request))
    }

    /// Renews every request in one write transaction, one commit for the
    /// batch. Each request runs under its own savepoint, so a refused
    /// renewal leaves no write behind and the others still commit.
    fn renew_batch(&self, requests: &[RenewRequest]) -> Result<Vec<Result<LeaseObservation>>> {
        self.write(|tx| {
            requests
                .iter()
                .map(|request| savepointed(tx, || renew_in(tx, *request)))
                .collect()
        })
    }

    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
        // Caller timestamps prove the observation stayed unchanged; SQLite's
        // clock supplies only the durable terminal timestamp.
        let finished_at = self.options.clock.now_millis();
        self.write(|tx| fail_stale_tx(tx, request, finished_at))
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        lifecycle::validate_fenced_mutation(&request.mutation)?;
        self.write(|tx| super::fenced_mutate_tx(tx, request, None))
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
        self.write(|tx| {
            lifecycle::terminal_with_intent_tx(
                tx,
                || self.options.clock.now_millis(),
                request,
                intent,
                None,
            )
        })
    }

    fn terminal_with_intent_owned(
        &self,
        owner: FinalizationToken,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        let finished_at = self.options.clock.now_millis();
        self.write(|tx| {
            lifecycle::terminal_with_intent_tx(tx, || finished_at, request, intent, Some(owner))
        })
    }

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        self.write(|tx| lifecycle::advance_outbox_legacy_tx(tx, &request))
    }

    fn advance_outbox_owned(
        &self,
        owner: FinalizationToken,
        request: OutboxAdvanceRequest,
        _operation: OperationId,
    ) -> Result<OutboxPhase> {
        self.write(|tx| super::advance_outbox_tx(tx, &request, Some(owner)))
    }

    fn mutate_owned(&self, owner: FinalizationToken, request: FencedMutationRequest) -> Result<()> {
        self.write(|tx| super::fenced_mutate_tx(tx, request, Some(owner)))
    }

    fn get_outbox(&self, key: OutboxKey) -> Result<Option<OutboxRecord>> {
        self.read(|tx| outbox::outbox_record(tx, key))
    }

    fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
        // One ordered scan of whole rows, not a key scan plus one read per
        // key.
        self.read(|tx| list_outbox_tx(tx))
    }

    fn list_outbox_page(&self, request: OutboxPageRequest) -> Result<OutboxPage> {
        self.read(|tx| super::list_outbox_page_tx(tx, &request))
    }

    fn complete_outbox_effect(&self, request: OutboxEffectCompletion) -> Result<()> {
        self.write(|tx| {
            let Some(mut record) = outbox::outbox_record(tx, request.key.outbox())? else {
                return Err(outbox::missing_outbox(tx, request.key.outbox())?);
            };
            let effect = super::find_effect(&record, request.key)?;
            if record.completed_effects.contains(&request.key) {
                return Ok(());
            }
            if matches!(effect.effect, OutboxEffect::CreateReplacement(_)) {
                let found: Option<i64> = tx
                    .query_row(
                        "SELECT replacement_trial FROM outbox_replacement
                         WHERE trial = ?1 AND worker = ?2 AND epoch = ?3 AND effect = ?4",
                        rusqlite::params![
                            encode::to_i64(request.key.outbox().trial_id().get()),
                            encode::to_i64(request.key.outbox().worker().get()),
                            encode::to_i64(request.key.outbox().epoch()),
                            i64::from(request.key.effect_id()),
                        ],
                        |row| row.get(0),
                    )
                    .optional()
                    .map_err(|err| encode::sql("checking replacement effect completion", &err))?;
                if found.is_none() {
                    return Err(Error::Conflict(
                        "replacement effect must be completed by create_replacement".into(),
                    ));
                }
            }
            record.completed_effects.push(request.key);
            outbox::update_outbox(tx, &record)
        })
    }

    fn create_replacement(&self, effect_key: OutboxEffectKey) -> Result<ReplacementOutcome> {
        let now = self.options.clock.now_millis();
        self.write(|tx| create_replacement_tx(tx, effect_key, now))
    }

    fn put_finalized_state(&self, request: FinalizedStateRequest) -> Result<()> {
        self.write(|tx| {
            let current = super::trial_state_row(tx, request.trial)?;
            let states = super::lifecycle_states(tx, [request.scope.clone()])?;
            let seen = super::lifecycle_seen(tx, current.study, &[])?;
            let facts = super::lifecycle_facts(tx, request.trial, &seen, &states, None, &[])?;
            let plan = super::plan_lifecycle(&facts, LifecycleRequest::FinalizedState(&request))?;
            debug_assert!(
                matches!(plan, LifecyclePlan::FinalizedState),
                "the lifecycle planner answers a finalized-state request only with `FinalizedState`"
            );
            let data = encode::to_json("a finalized state blob", &request.blob.data)?;
            super::put_state_row(tx, &request.scope, &request.blob, &data)
        })
    }
}

type RawOutboxRecord = (OutboxKey, String, String, String, String);

/// One ordered scan of whole rows, not a key scan plus one read per key.
fn list_outbox_tx<C: Deref<Target = Connection>>(tx: &C) -> Result<Vec<OutboxRecord>> {
    read_outbox_rows(tx)?
        .into_iter()
        .map(|(key, phase, terminal, intent, completed_effects)| {
            outbox::decode_outbox_record(key, &phase, &terminal, &intent, &completed_effects)
        })
        .collect()
}

fn read_outbox_rows<C: Deref<Target = Connection>>(tx: &C) -> Result<Vec<RawOutboxRecord>> {
    let mut statement = tx
        .prepare(
            "SELECT trial, worker, epoch, phase, terminal, intent, completed_effects
             FROM outbox ORDER BY trial ASC, worker ASC, epoch ASC",
        )
        .map_err(|err| encode::sql("listing finalization outboxes", &err))?;
    statement
        .query_map([], raw_outbox_record_from_row)
        .map_err(|err| encode::sql("listing finalization outbox rows", &err))?
        .collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|err| encode::sql("reading finalization outbox rows", &err))
}

fn raw_outbox_record_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<RawOutboxRecord> {
    let key = OutboxKey::new(
        TrialId::new(encode::to_u64(row.get::<_, i64>(0)?)),
        WorkerId::new(encode::to_u64(row.get::<_, i64>(1)?)),
        encode::to_u64(row.get::<_, i64>(2)?),
    );
    Ok((
        key,
        row.get::<_, String>(3)?,
        row.get::<_, String>(4)?,
        row.get::<_, String>(5)?,
        row.get::<_, String>(6)?,
    ))
}

struct PlannedReplacement {
    record: OutboxRecord,
    study: StudyId,
    trial: TrialId,
    metadata: StateBlob,
    replacement: ReplacementSpec,
}

fn existing_replacement<C: Deref<Target = Connection>>(
    tx: &C,
    effect_key: OutboxEffectKey,
) -> Result<Option<TrialReservation>> {
    let existing: Option<i64> = tx
        .query_row(
            "SELECT replacement_trial FROM outbox_replacement
             WHERE trial = ?1 AND worker = ?2 AND epoch = ?3 AND effect = ?4",
            rusqlite::params![
                encode::to_i64(effect_key.outbox().trial_id().get()),
                encode::to_i64(effect_key.outbox().worker().get()),
                encode::to_i64(effect_key.outbox().epoch()),
                i64::from(effect_key.effect_id()),
            ],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| encode::sql("reading replacement effect idempotency", &err))?;
    Ok(existing.map(|trial| TrialReservation::new(TrialId::new(encode::to_u64(trial)))))
}

struct ReplacementContext {
    record: OutboxRecord,
    study: StudyId,
    states: BTreeMap<Scope, StateBlob>,
    targets: Vec<LifecycleEffectTarget>,
    seen: BTreeMap<String, Distribution>,
    effect: OutboxEffect,
}

fn replacement_record_and_effect<C: Deref<Target = Connection>>(
    tx: &C,
    effect_key: OutboxEffectKey,
) -> Result<(OutboxRecord, OutboxEffect)> {
    let Some(record) = outbox::outbox_record(tx, effect_key.outbox())? else {
        return Err(outbox::missing_outbox(tx, effect_key.outbox())?);
    };
    let effect = super::find_effect(&record, effect_key)?.clone().effect;
    Ok((record, effect))
}

fn replacement_context<C: Deref<Target = Connection>>(
    tx: &C,
    effect_key: OutboxEffectKey,
    record: OutboxRecord,
    effect: OutboxEffect,
) -> Result<ReplacementContext> {
    let source = super::trial_state_row(tx, effect_key.outbox().trial_id())?;
    let next_trial = TrialId::new(super::next_trial_id(tx)?);
    let next_scope = super::replacement_scope(source.study, next_trial);
    Ok(ReplacementContext {
        states: super::lifecycle_states(tx, [next_scope])?,
        targets: super::lifecycle_effect_targets(tx, &record.intent.effects)?,
        seen: super::lifecycle_seen(tx, source.study, &[])?,
        record,
        study: source.study,
        effect,
    })
}

fn validate_replacement_number<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    number: u64,
) -> Result<()> {
    if super::study_row(tx, study)?.next_number != number {
        return Err(Error::Storage(
            "sqlite: replacement number disagrees with lifecycle plan".into(),
        ));
    }
    Ok(())
}

fn plan_replacement<C: Deref<Target = Connection>>(
    tx: &C,
    effect_key: OutboxEffectKey,
    record: OutboxRecord,
    effect: OutboxEffect,
) -> Result<Option<PlannedReplacement>> {
    let context = replacement_context(tx, effect_key, record, effect)?;
    let facts = super::lifecycle_facts(
        tx,
        effect_key.outbox().trial_id(),
        &context.seen,
        &context.states,
        Some(&context.record),
        &context.targets,
    )?;
    let plan = super::plan_lifecycle(&facts, LifecycleRequest::CreateReplacement(effect_key))?;
    match plan {
        LifecyclePlan::ReplacementExhausted => Ok(None),
        LifecyclePlan::CreateReplacement {
            trial,
            number,
            metadata,
        } => {
            let OutboxEffect::CreateReplacement(replacement) = context.effect else {
                return Err(Error::Storage(
                    "replacement planner accepted a non-replacement effect".into(),
                ));
            };
            validate_replacement_number(tx, context.study, number)?;
            Ok(Some(PlannedReplacement {
                record: context.record,
                study: context.study,
                trial,
                metadata,
                replacement,
            }))
        }
        _ => Err(Error::Storage(
            "replacement planner returned wrong plan".into(),
        )),
    }
}

fn persist_replacement<C: Deref<Target = Connection>>(
    tx: &C,
    effect_key: OutboxEffectKey,
    mut planned: PlannedReplacement,
    now: u64,
) -> Result<ReplacementOutcome> {
    let outcome = super::reserve_lifecycle_trial_tx(
        tx,
        planned.study,
        planned.replacement.max_trials,
        Some(&planned.replacement.template),
        planned.replacement.attempt,
        now,
    )?;
    let ReservationOutcome::Created(reservation) = outcome else {
        return Ok(ReplacementOutcome::Exhausted);
    };
    if reservation.trial_id() != planned.trial {
        return Err(Error::Storage(
            "sqlite: replacement identity disagrees with lifecycle plan".into(),
        ));
    }
    store_replacement(
        tx,
        effect_key,
        &mut planned.record,
        planned.study,
        &planned.metadata,
        reservation,
    )?;
    Ok(ReplacementOutcome::Created(reservation))
}

fn store_replacement<C: Deref<Target = Connection>>(
    tx: &C,
    effect_key: OutboxEffectKey,
    record: &mut OutboxRecord,
    study: StudyId,
    metadata: &StateBlob,
    reservation: TrialReservation,
) -> Result<()> {
    let scope = super::replacement_scope(study, reservation.trial_id());
    let data = encode::to_json("replacement metadata", &metadata.data)?;
    super::put_state_row(tx, &scope, metadata, &data)?;
    record_replacement_id(tx, effect_key, reservation)?;
    if !record.completed_effects.contains(&effect_key) {
        record.completed_effects.push(effect_key);
        outbox::update_outbox(tx, record)?;
    }
    Ok(())
}

fn record_replacement_id<C: Deref<Target = Connection>>(
    tx: &C,
    effect_key: OutboxEffectKey,
    reservation: TrialReservation,
) -> Result<()> {
    tx.execute(
        "INSERT INTO outbox_replacement
            (trial, worker, epoch, effect, replacement_trial)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        rusqlite::params![
            encode::to_i64(effect_key.outbox().trial_id().get()),
            encode::to_i64(effect_key.outbox().worker().get()),
            encode::to_i64(effect_key.outbox().epoch()),
            i64::from(effect_key.effect_id()),
            encode::to_i64(reservation.trial_id().get()),
        ],
    )
    .map_err(|err| encode::sql("recording replacement effect idempotency", &err))?;
    Ok(())
}

fn create_replacement_tx<C: Deref<Target = Connection>>(
    tx: &C,
    effect_key: OutboxEffectKey,
    now: u64,
) -> Result<ReplacementOutcome> {
    let (record, effect) = replacement_record_and_effect(tx, effect_key)?;
    if let Some(reservation) = existing_replacement(tx, effect_key)? {
        return Ok(ReplacementOutcome::AlreadyCreated(reservation));
    }
    let Some(planned) = plan_replacement(tx, effect_key, record, effect)? else {
        return Ok(ReplacementOutcome::Exhausted);
    };
    persist_replacement(tx, effect_key, planned, now)
}

type StaleContext = (
    TrialStateRow,
    Vec<LifecycleEffectTarget>,
    BTreeMap<Scope, StateBlob>,
    BTreeMap<String, Distribution>,
    Option<OutboxRecord>,
);

fn stale_context<C: Deref<Target = Connection>>(
    tx: &C,
    observation: LeaseObservation,
    intent: &FinalizationIntent,
) -> Result<StaleContext> {
    let trial = observation.trial_id();
    let current = super::trial_state_row(tx, trial)?;
    let targets = super::lifecycle_effect_targets(tx, &intent.effects)?;
    let states = super::lifecycle_states(
        tx,
        state_scopes(
            current.study,
            intent.sampler_state.as_ref(),
            intent.scheduler_state.as_ref(),
        ),
    )?;
    let seen = super::lifecycle_seen(tx, current.study, &[])?;
    let existing_outbox = observation
        .owner()
        .map(|owner| OutboxKey::new(trial, owner, observation.epoch()))
        .map(|key| outbox::outbox_record(tx, key))
        .transpose()?
        .flatten();
    Ok((current, targets, states, seen, existing_outbox))
}

fn resolve_stale_plan<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    intent: &FinalizationIntent,
    plan: &LifecyclePlan,
) -> Result<Option<OutboxKey>> {
    match plan {
        // A stale observation that lost its race is a successful
        // no-op, even after finalization ownership activates.
        // Check the canonical-state fence only for the winner,
        // before any terminal/outbox mutation can publish.
        LifecyclePlan::StaleRaceLost => Ok(None),
        LifecyclePlan::StaleWon { key } => {
            if intent.sampler_state.is_some() || intent.scheduler_state.is_some() {
                super::validate_finalization_write(
                    tx,
                    study,
                    None,
                    FinalizationWriteKind::CanonicalState,
                )?;
            }
            Ok(Some(*key))
        }
        _ => Err(Error::Storage("stale planner returned wrong plan".into())),
    }
}

fn plan_stale_failure<C: Deref<Target = Connection>>(
    tx: &C,
    observation: LeaseObservation,
    reason: &str,
    intent: &FinalizationIntent,
    now_millis: u64,
    grace_millis: u64,
) -> Result<Option<(TrialStateRow, OutboxKey)>> {
    let (current, targets, states, seen, existing_outbox) = stale_context(tx, observation, intent)?;
    let request = FailStaleRequest::new(observation, now_millis, grace_millis, reason.to_owned())
        .with_intent(intent.clone());
    let facts = super::lifecycle_facts(
        tx,
        observation.trial_id(),
        &seen,
        &states,
        existing_outbox.as_ref(),
        &targets,
    )?;
    let plan = super::plan_lifecycle(&facts, LifecycleRequest::FailStale(&request))?;
    Ok(resolve_stale_plan(tx, current.study, intent, &plan)?.map(|key| (current, key)))
}

fn mark_stale_trial<C: Deref<Target = Connection>>(
    tx: &C,
    observation: LeaseObservation,
    reason: &str,
    finished_at: u64,
) -> Result<bool> {
    let heartbeat = observation
        .heartbeat_millis()
        .ok_or_else(|| Error::Storage("sqlite: stale failure has no heartbeat".into()))?;
    let changed = tx
        .execute(
            "UPDATE trial SET state = 'failed', error = ?1,
                    finished_at_millis = ?2
             WHERE id = ?3 AND state = ?4 AND heartbeat_millis = ?5",
            rusqlite::params![
                reason,
                encode::to_i64(finished_at),
                encode::to_i64(observation.trial_id().get()),
                observation.state().as_str(),
                encode::to_i64(heartbeat),
            ],
        )
        .map_err(|err| encode::sql("failing a stale lifecycle trial", &err))?;
    Ok(changed != 0)
}

fn publish_stale_failure<C: Deref<Target = Connection>>(
    tx: &C,
    observation: LeaseObservation,
    study: StudyId,
    key: OutboxKey,
    reason: String,
    intent: FinalizationIntent,
) -> Result<()> {
    put_stale_state(tx, study, intent.sampler_state.as_ref(), true)?;
    put_stale_state(tx, study, intent.scheduler_state.as_ref(), false)?;
    let trial = observation.trial_id();
    let lock = TrialLock {
        study,
        row: super::study_row(tx, study)?,
    };
    super::touch(tx, trial, &lock)?;
    outbox::insert_outbox(
        tx,
        &OutboxRecord {
            key,
            terminal: TerminalOutcome::Failed(reason),
            phase: OutboxPhase::Initial,
            intent,
            completed_effects: Vec::new(),
        },
    )
}

fn put_stale_state<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    state: Option<&StateBlob>,
    sampler: bool,
) -> Result<()> {
    if let Some(state) = state {
        let (description, scope) = if sampler {
            ("a stale-failure sampler state", Scope::Sampler(study))
        } else {
            ("a stale-failure scheduler state", Scope::Scheduler(study))
        };
        let data = encode::to_json(description, &state.data)?;
        super::put_state_row(tx, &scope, state, &data)?;
    }
    Ok(())
}

fn fail_stale_tx<C: Deref<Target = Connection>>(
    tx: &C,
    request: FailStaleRequest,
    finished_at: u64,
) -> Result<bool> {
    // `now_millis` and `grace_millis` are caller proof metadata. The
    // canonical sweeper proves that this complete observation stayed
    // unchanged over its local interval; SQLite must not compare that
    // clock with the owner's heartbeat clock. Its own clock is used only
    // for the durable terminal timestamp below.
    let FailStaleRequest {
        observation,
        reason,
        intent,
        now_millis,
        grace_millis,
        ..
    } = request;
    let Some((current, key)) =
        plan_stale_failure(tx, observation, &reason, &intent, now_millis, grace_millis)?
    else {
        return Ok(false);
    };
    if !mark_stale_trial(tx, observation, &reason, finished_at)? {
        return Ok(false);
    }
    lifecycle::clear_lifecycle_owner(
        tx,
        observation.trial_id(),
        key.worker(),
        observation.epoch(),
        Some(observation.heartbeat_seq()),
        "clearing a stale lifecycle owner",
    )?;
    publish_stale_failure(tx, observation, current.study, key, reason, intent)?;
    Ok(true)
}

/// One owner's heartbeat renewal inside the caller's write transaction.
fn renew_in<C: Deref<Target = Connection>>(
    tx: &C,
    request: RenewRequest,
) -> Result<LeaseObservation> {
    let (study, next_heartbeat_seq) = next_heartbeat(tx, request.token)?;
    record_heartbeat(tx, request, next_heartbeat_seq)?;
    let lock = TrialLock {
        study,
        row: super::study_row(tx, study)?,
    };
    super::touch(tx, request.token.trial_id(), &lock)?;
    Ok(LeaseObservation::new(
        request.token.trial_id(),
        TrialState::Running,
        Some(request.token.worker()),
        request.token.epoch(),
        Some(request.heartbeat_millis),
        next_heartbeat_seq,
    ))
}

/// The study of `token`'s trial and the heartbeat sequence its renewal
/// records, refusing a token that no longer owns the trial.
fn next_heartbeat<C: Deref<Target = Connection>>(
    tx: &C,
    token: TrialOwnerToken,
) -> Result<(StudyId, u64)> {
    if !super::token_matches(tx, token)? {
        return Err(Error::LeaseLost);
    }
    let current = super::trial_state_row(tx, token.trial_id())?;
    let lifecycle = super::lifecycle_entry(tx, token.trial_id(), "renew")?;
    let next_heartbeat_seq = lifecycle
        .heartbeat_seq
        .checked_add(1)
        .ok_or_else(|| encode::overflow("heartbeat sequence"))?;
    Ok((current.study, next_heartbeat_seq))
}

/// Writes `request`'s heartbeat and `next_heartbeat_seq` for its owner,
/// refusing an owner the rows no longer name.
fn record_heartbeat<C: Deref<Target = Connection>>(
    tx: &C,
    request: RenewRequest,
    next_heartbeat_seq: u64,
) -> Result<()> {
    let changed = tx
        .execute(
            "UPDATE trial SET heartbeat_millis = ?1
             WHERE id = ?2 AND state = 'running'
               AND EXISTS (
                   SELECT 1 FROM trial_lifecycle
                   WHERE trial = ?2 AND owner = ?3 AND epoch = ?4
               )",
            rusqlite::params![
                encode::to_i64(request.heartbeat_millis),
                encode::to_i64(request.token.trial_id().get()),
                encode::to_i64(request.token.worker().get()),
                encode::to_i64(request.token.epoch()),
            ],
        )
        .map_err(|err| encode::sql("renewing a lifecycle heartbeat", &err))?;
    if changed == 0 {
        return Err(Error::LeaseLost);
    }
    let metadata_changed = tx
        .execute(
            "UPDATE trial_lifecycle SET heartbeat_seq = ?1
             WHERE trial = ?2 AND owner = ?3 AND epoch = ?4",
            rusqlite::params![
                encode::to_i64(next_heartbeat_seq),
                encode::to_i64(request.token.trial_id().get()),
                encode::to_i64(request.token.worker().get()),
                encode::to_i64(request.token.epoch()),
            ],
        )
        .map_err(|err| encode::sql("recording a renewed heartbeat", &err))?;
    if metadata_changed == 0 {
        return Err(Error::LeaseLost);
    }
    Ok(())
}

/// Runs `op` under a savepoint of `tx`, rolling back what it wrote when it
/// fails. The inner result is `op`'s answer; the outer one a savepoint fault.
fn savepointed<C: Deref<Target = Connection>, T>(
    tx: &C,
    op: impl FnOnce() -> Result<T>,
) -> Result<Result<T>> {
    tx.execute_batch("SAVEPOINT atune_renew")
        .map_err(|err| encode::sql("opening a renewal savepoint", &err))?;
    let answer = op();
    let close = if answer.is_ok() {
        "RELEASE atune_renew"
    } else {
        "ROLLBACK TO atune_renew; RELEASE atune_renew"
    };
    tx.execute_batch(close)
        .map_err(|err| encode::sql("closing a renewal savepoint", &err))?;
    Ok(answer)
}
