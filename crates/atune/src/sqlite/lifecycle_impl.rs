//! `SQLite` trial-lifecycle trait implementation.

use super::{
    AbandonRequest, BTreeMap, ClaimRequest, ClaimTarget, Clock, Error, FailStaleRequest,
    FencedMutation, FencedMutationRequest, FinalizationAcquireRequest, FinalizationIntent,
    FinalizationObservation, FinalizationToken, FinalizationWriteKind, FinalizedStateRequest,
    LeaseObservation, LifecyclePlan, LifecycleRequest, OutboxAdvanceRequest, OutboxEffect,
    OutboxEffectCompletion, OutboxKey, OutboxPage, OutboxPageRequest, OutboxPhase, OutboxRecord,
    RenewRequest, ReplacementOutcome, ReservationOutcome, ReserveAndCreateRequest, Result, Scope,
    SqliteStorage, StudyId, TerminalOutcome, TerminalRequest, TrialId, TrialLifecycleStorage,
    TrialLock, TrialOwnerToken, TrialReservation, TrialState, WorkerId, advance_outbox_tx,
    fenced_mutate_tx, fenced_params, finalization_blob, finalization_scope, find_effect,
    lifecycle_effect_targets, lifecycle_entry, lifecycle_facts, lifecycle_seen, lifecycle_states,
    list_outbox_page_tx, next_trial_id, plan_finalization_acquire, plan_finalization_release,
    plan_finalization_renew, plan_lifecycle, put_constraints, put_param_batch, put_report,
    put_state_row, put_values, read_finalization_observation, replacement_scope,
    reserve_lifecycle_trial_tx, study_row, terminal_with_intent_tx, token_matches, touch,
    trial_state_row, validate_finalization_write,
};
use super::{encode, lifecycle, outbox};
use atune_core::storage::OutboxEffectKey;
use core::ops::Deref;
use rusqlite::{Connection, OptionalExtension};

impl TrialLifecycleStorage for SqliteStorage {
    fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
        self.read(|tx| {
            study_row(tx, study)?;
            let claim = finalization_blob(tx, study)?;
            read_finalization_observation(study, claim.as_ref())
        })
    }

    fn acquire_finalization(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<FinalizationToken> {
        self.write(|tx| {
            study_row(tx, request.study)?;
            let current = finalization_blob(tx, request.study)?;
            let (replacement, token) = plan_finalization_acquire(current.as_ref(), request)?;
            let data = encode::to_json("finalization claim state", &replacement.data)?;
            put_state_row(tx, &finalization_scope(request.study), &replacement, &data)?;
            Ok(token)
        })
    }

    fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
        self.write(|tx| {
            study_row(tx, token.study())?;
            let current = finalization_blob(tx, token.study())?;
            let (replacement, observation) = plan_finalization_renew(current.as_ref(), token)?;
            let data = encode::to_json("finalization claim state", &replacement.data)?;
            put_state_row(tx, &finalization_scope(token.study()), &replacement, &data)?;
            Ok(observation)
        })
    }

    fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
        self.write(|tx| {
            study_row(tx, token.study())?;
            let current = finalization_blob(tx, token.study())?;
            let (replacement, ()) = plan_finalization_release(current.as_ref(), token)?;
            let data = encode::to_json("finalization claim state", &replacement.data)?;
            put_state_row(tx, &finalization_scope(token.study()), &replacement, &data)
        })
    }

    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        let now = self.options.clock.now_millis();
        self.write(|tx| {
            reserve_lifecycle_trial_tx(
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
            let lifecycle = lifecycle_entry(tx, trial, "abandon")?;
            let current = trial_state_row(tx, trial)?;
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
                row: study_row(tx, current.study)?,
            };
            touch(tx, trial, &lock)?;
            Ok(true)
        })
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        self.read(|tx| {
            let current = trial_state_row(tx, trial)?;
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
        let trial = match request.target {
            ClaimTarget::Reservation(reservation) => reservation.trial_id(),
            ClaimTarget::Paused(trial) => trial,
        };
        self.write(|tx| {
            let current = trial_state_row(tx, trial)?;
            let expected = match request.target {
                ClaimTarget::Reservation(_) => TrialState::Waiting,
                ClaimTarget::Paused(_) => TrialState::Paused,
            };
            let states = if let Some((scope, _)) = request.state.as_ref() {
                lifecycle_states(tx, [scope.clone()])?
            } else {
                BTreeMap::new()
            };
            let seen = lifecycle_seen(tx, current.study, &request.params)?;
            let (next_epoch, next_heartbeat_seq) = {
                let facts = lifecycle_facts(tx, trial, &seen, &states, None, &[])?;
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
            let state_data = request
                .state
                .as_ref()
                .map(|(_, blob)| encode::to_json("a lifecycle state blob", &blob.data))
                .transpose()?;

            put_param_batch(
                tx,
                current.study,
                trial,
                request
                    .params
                    .iter()
                    .map(|param| (&param.name, &param.distribution, &param.value)),
            )?;
            if let Some((scope, blob)) = &request.state {
                put_state_row(
                    tx,
                    scope,
                    blob,
                    state_data.as_deref().ok_or_else(|| {
                        Error::Storage("sqlite: missing lifecycle state encoding".into())
                    })?,
                )?;
            }

            let changed = tx
                .execute(
                    "UPDATE trial SET state = 'running', worker = ?1,
                            heartbeat_millis = ?2
                     WHERE id = ?3 AND state = ?4
                       AND EXISTS (
                           SELECT 1 FROM trial_lifecycle
                           WHERE trial = ?3 AND owner IS NULL
                       )",
                    rusqlite::params![
                        encode::to_i64(request.worker.get()),
                        encode::to_i64(request.heartbeat_millis),
                        encode::to_i64(trial.get()),
                        expected.as_str(),
                    ],
                )
                .map_err(|err| encode::sql("claiming a lifecycle trial", &err))?;
            if changed == 0 {
                return Err(Error::LeaseLost);
            }
            let metadata_changed = tx
                .execute(
                    "UPDATE trial_lifecycle
                     SET owner = ?1, epoch = ?2, heartbeat_seq = ?3
                     WHERE trial = ?4 AND owner IS NULL",
                    rusqlite::params![
                        encode::to_i64(request.worker.get()),
                        encode::to_i64(next_epoch),
                        encode::to_i64(next_heartbeat_seq),
                        encode::to_i64(trial.get()),
                    ],
                )
                .map_err(|err| encode::sql("recording the lifecycle claim", &err))?;
            if metadata_changed == 0 {
                return Err(Error::LeaseLost);
            }
            let lock = TrialLock {
                study: current.study,
                row: study_row(tx, current.study)?,
            };
            touch(tx, trial, &lock)?;

            Ok(TrialOwnerToken::new(trial, request.worker, next_epoch))
        })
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

    #[expect(
        clippy::too_many_lines,
        reason = "one transaction owns stale-failure planning and application"
    )]
    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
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
        let trial = observation.trial_id();
        let finished_at = self.options.clock.now_millis();
        self.write(|tx| {
            let current = trial_state_row(tx, trial)?;
            let targets = lifecycle_effect_targets(tx, &intent.effects)?;
            let mut scopes = Vec::new();
            if intent.sampler_state.is_some() {
                scopes.push(Scope::Sampler(current.study));
            }
            if intent.scheduler_state.is_some() {
                scopes.push(Scope::Scheduler(current.study));
            }
            let states = lifecycle_states(tx, scopes)?;
            let seen = lifecycle_seen(tx, current.study, &[])?;
            let existing_key = observation
                .owner()
                .map(|owner| OutboxKey::new(trial, owner, observation.epoch()));
            let existing_outbox = existing_key
                .map(|key| outbox::outbox_record(tx, key))
                .transpose()?
                .flatten();
            let stale_request =
                FailStaleRequest::new(observation, now_millis, grace_millis, reason.clone())
                    .with_intent(intent.clone());
            let plan = {
                let facts = lifecycle_facts(
                    tx,
                    trial,
                    &seen,
                    &states,
                    existing_outbox.as_ref(),
                    &targets,
                )?;
                plan_lifecycle(&facts, LifecycleRequest::FailStale(&stale_request))?
            };
            let key = match plan {
                LifecyclePlan::StaleRaceLost => return Ok(false),
                LifecyclePlan::StaleWon { key } => {
                    // A stale observation that lost its race is a successful
                    // no-op, even after finalization ownership activates.
                    // Check the canonical-state fence only for the winner,
                    // before any terminal/outbox mutation can publish.
                    if intent.sampler_state.is_some() || intent.scheduler_state.is_some() {
                        validate_finalization_write(
                            tx,
                            current.study,
                            None,
                            FinalizationWriteKind::CanonicalState,
                        )?;
                    }
                    key
                }
                _ => return Err(Error::Storage("stale planner returned wrong plan".into())),
            };
            let heartbeat = observation
                .heartbeat_millis()
                .ok_or_else(|| Error::Storage("sqlite: stale failure has no heartbeat".into()))?;
            let owner = key.worker();
            let changed = tx
                .execute(
                    "UPDATE trial SET state = 'failed', error = ?1,
                            finished_at_millis = ?2
                     WHERE id = ?3 AND state = ?4 AND heartbeat_millis = ?5",
                    rusqlite::params![
                        &reason,
                        encode::to_i64(finished_at),
                        encode::to_i64(trial.get()),
                        observation.state().as_str(),
                        encode::to_i64(heartbeat),
                    ],
                )
                .map_err(|err| encode::sql("failing a stale lifecycle trial", &err))?;
            if changed == 0 {
                return Ok(false);
            }
            let metadata_changed = tx
                .execute(
                    "UPDATE trial_lifecycle SET owner = NULL
                     WHERE trial = ?1 AND owner = ?2 AND epoch = ?3 AND heartbeat_seq = ?4",
                    rusqlite::params![
                        encode::to_i64(trial.get()),
                        encode::to_i64(owner.get()),
                        encode::to_i64(observation.epoch()),
                        encode::to_i64(observation.heartbeat_seq()),
                    ],
                )
                .map_err(|err| encode::sql("clearing a stale lifecycle owner", &err))?;
            if metadata_changed == 0 {
                return Err(Error::LeaseLost);
            }
            if let Some(state) = &intent.sampler_state {
                let data = encode::to_json("a stale-failure sampler state", &state.data)?;
                put_state_row(tx, &Scope::Sampler(current.study), state, &data)?;
            }
            if let Some(state) = &intent.scheduler_state {
                let data = encode::to_json("a stale-failure scheduler state", &state.data)?;
                put_state_row(tx, &Scope::Scheduler(current.study), state, &data)?;
            }
            let lock = TrialLock {
                study: current.study,
                row: study_row(tx, current.study)?,
            };
            touch(tx, trial, &lock)?;
            outbox::insert_outbox(
                tx,
                &OutboxRecord {
                    key,
                    terminal: TerminalOutcome::Failed(reason),
                    phase: OutboxPhase::Initial,
                    intent,
                    completed_effects: Vec::new(),
                },
            )?;
            Ok(true)
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "all mutation variants must share one SQLite owner check and transaction"
    )]
    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        lifecycle::validate_fenced_mutation(&request.mutation)?;
        self.write(|tx| {
            let trial = request.token.trial_id();
            let current = trial_state_row(tx, trial)?;
            if matches!(
                &request.mutation,
                FencedMutation::PauseWithState {
                    sampler_state: Some(_),
                    ..
                } | FencedMutation::PauseWithState {
                    scheduler_state: Some(_),
                    ..
                }
            ) {
                validate_finalization_write(
                    tx,
                    current.study,
                    None,
                    FinalizationWriteKind::CanonicalState,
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
                _ => {
                    return Err(Error::Unsupported(
                        "unsupported fenced mutation for SQLite storage".to_owned(),
                    ));
                }
            };
            let states = lifecycle_states(tx, scopes)?;
            let seen = lifecycle_seen(tx, current.study, fenced_params(&request.mutation))?;
            let (planned_pause, planned_constraint_arity) = {
                let facts = lifecycle_facts(tx, trial, &seen, &states, None, &[])?;
                let plan = plan_lifecycle(&facts, LifecycleRequest::Fenced(&request))?;
                let LifecyclePlan::Fenced {
                    pause,
                    constraint_arity,
                } = plan
                else {
                    return Err(Error::Storage("fenced planner returned wrong plan".into()));
                };
                (pause, constraint_arity)
            };

            let applied_pause = match request.mutation {
                FencedMutation::WriteParams(batch) => {
                    put_param_batch(
                        tx,
                        current.study,
                        trial,
                        batch
                            .iter()
                            .map(|param| (&param.name, &param.distribution, &param.value)),
                    )?;
                    false
                }
                FencedMutation::Report { step, values } => {
                    put_report(tx, trial, step, &values)?;
                    false
                }
                FencedMutation::SetUserAttr { key, value } => {
                    lifecycle::put_trial_user_attr(tx, trial, &key, value)?;
                    false
                }
                FencedMutation::PutState { scope, blob } => {
                    let data = encode::to_json("a lifecycle state blob", &blob.data)?;
                    put_state_row(tx, &scope, &blob, &data)?;
                    false
                }
                FencedMutation::PutConstraints { scope, blob, arity } => {
                    debug_assert_eq!(planned_constraint_arity, Some(arity));
                    put_constraints(tx, current.study, &scope, &blob, arity)?;
                    false
                }
                FencedMutation::Pause => {
                    let changed = tx
                        .execute(
                            "UPDATE trial SET state = 'paused'
                             WHERE id = ?1 AND state = 'running'
                               AND EXISTS (
                                   SELECT 1 FROM trial_lifecycle
                                   WHERE trial = ?1 AND owner = ?2 AND epoch = ?3
                               )",
                            rusqlite::params![
                                encode::to_i64(trial.get()),
                                encode::to_i64(request.token.worker().get()),
                                encode::to_i64(request.token.epoch()),
                            ],
                        )
                        .map_err(|err| encode::sql("pausing a lifecycle trial", &err))?;
                    if changed == 0 {
                        return Err(Error::LeaseLost);
                    }
                    let metadata_changed = tx
                        .execute(
                            "UPDATE trial_lifecycle SET owner = NULL
                             WHERE trial = ?1 AND owner = ?2 AND epoch = ?3",
                            rusqlite::params![
                                encode::to_i64(trial.get()),
                                encode::to_i64(request.token.worker().get()),
                                encode::to_i64(request.token.epoch()),
                            ],
                        )
                        .map_err(|err| encode::sql("clearing a paused lifecycle owner", &err))?;
                    if metadata_changed == 0 {
                        return Err(Error::LeaseLost);
                    }
                    true
                }
                FencedMutation::PauseWithState {
                    sampler_state,
                    scheduler_state,
                } => {
                    if let Some(state) = sampler_state {
                        let data = encode::to_json("a pause sampler state", &state.data)?;
                        put_state_row(tx, &Scope::Sampler(current.study), &state, &data)?;
                    }
                    if let Some(state) = scheduler_state {
                        let data = encode::to_json("a pause scheduler state", &state.data)?;
                        put_state_row(tx, &Scope::Scheduler(current.study), &state, &data)?;
                    }
                    let changed = tx
                        .execute(
                            "UPDATE trial SET state = 'paused'
                             WHERE id = ?1 AND state = 'running'
                               AND EXISTS (
                                   SELECT 1 FROM trial_lifecycle
                                   WHERE trial = ?1 AND owner = ?2 AND epoch = ?3
                               )",
                            rusqlite::params![
                                encode::to_i64(trial.get()),
                                encode::to_i64(request.token.worker().get()),
                                encode::to_i64(request.token.epoch()),
                            ],
                        )
                        .map_err(|err| encode::sql("pausing a lifecycle trial with state", &err))?;
                    if changed == 0 {
                        return Err(Error::LeaseLost);
                    }
                    let metadata_changed = tx
                        .execute(
                            "UPDATE trial_lifecycle SET owner = NULL
                             WHERE trial = ?1 AND owner = ?2 AND epoch = ?3",
                            rusqlite::params![
                                encode::to_i64(trial.get()),
                                encode::to_i64(request.token.worker().get()),
                                encode::to_i64(request.token.epoch()),
                            ],
                        )
                        .map_err(|err| encode::sql("clearing a paused lifecycle owner", &err))?;
                    if metadata_changed == 0 {
                        return Err(Error::LeaseLost);
                    }
                    true
                }
                _ => {
                    return Err(Error::Unsupported(
                        "unsupported fenced mutation for SQLite storage".to_owned(),
                    ));
                }
            };
            debug_assert_eq!(planned_pause, applied_pause);

            let lock = TrialLock {
                study: current.study,
                row: study_row(tx, current.study)?,
            };
            touch(tx, trial, &lock)
        })
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        self.terminal_with_intent(request, FinalizationIntent::default())
            .map(|_| ())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "terminal state, owner release, seam state, and outbox intent commit in one transaction"
    )]
    fn terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        self.write(|tx| {
            let trial = request.token.trial_id();
            let current = trial_state_row(tx, trial)?;
            if intent.sampler_state.is_some() || intent.scheduler_state.is_some() {
                validate_finalization_write(
                    tx,
                    current.study,
                    None,
                    FinalizationWriteKind::CanonicalState,
                )?;
            }
            let key = OutboxKey::from_token(request.token);
            let existing_outbox = outbox::outbox_record(tx, key)?;
            let targets = lifecycle_effect_targets(tx, &intent.effects)?;
            let mut scopes = Vec::new();
            if intent.sampler_state.is_some() {
                scopes.push(Scope::Sampler(current.study));
            }
            if intent.scheduler_state.is_some() {
                scopes.push(Scope::Scheduler(current.study));
            }
            let states = lifecycle_states(tx, scopes)?;
            let seen = lifecycle_seen(tx, current.study, &[])?;
            {
                let facts = lifecycle_facts(
                    tx,
                    trial,
                    &seen,
                    &states,
                    existing_outbox.as_ref(),
                    &targets,
                )?;
                let _ = plan_lifecycle(
                    &facts,
                    LifecycleRequest::Terminal {
                        request: &request,
                        intent: &intent,
                    },
                )?;
            }
            if let TerminalOutcome::Complete(values) = &request.outcome {
                put_values(tx, trial, values)?;
            }

            if let Some(state) = &intent.sampler_state {
                let data = encode::to_json("a terminal sampler state", &state.data)?;
                put_state_row(tx, &Scope::Sampler(current.study), state, &data)?;
            }
            if let Some(state) = &intent.scheduler_state {
                let data = encode::to_json("a terminal scheduler state", &state.data)?;
                put_state_row(tx, &Scope::Scheduler(current.study), state, &data)?;
            }

            let finished_at = self.options.clock.now_millis();
            let changed = match &request.outcome {
                TerminalOutcome::Complete(_) => tx.execute(
                    "UPDATE trial SET state = 'complete', finished_at_millis = ?1
                         WHERE id = ?2 AND state = 'running'
                           AND EXISTS (
                               SELECT 1 FROM trial_lifecycle
                               WHERE trial = ?2 AND owner = ?3 AND epoch = ?4
                           )",
                    rusqlite::params![
                        encode::to_i64(finished_at),
                        encode::to_i64(trial.get()),
                        encode::to_i64(request.token.worker().get()),
                        encode::to_i64(request.token.epoch()),
                    ],
                ),
                TerminalOutcome::Pruned => tx.execute(
                    "UPDATE trial SET state = 'pruned', finished_at_millis = ?1
                         WHERE id = ?2 AND state = 'running'
                           AND EXISTS (
                               SELECT 1 FROM trial_lifecycle
                               WHERE trial = ?2 AND owner = ?3 AND epoch = ?4
                           )",
                    rusqlite::params![
                        encode::to_i64(finished_at),
                        encode::to_i64(trial.get()),
                        encode::to_i64(request.token.worker().get()),
                        encode::to_i64(request.token.epoch()),
                    ],
                ),
                TerminalOutcome::Failed(reason) => tx.execute(
                    "UPDATE trial SET state = 'failed', error = ?1,
                                finished_at_millis = ?2
                         WHERE id = ?3 AND state = 'running'
                           AND EXISTS (
                               SELECT 1 FROM trial_lifecycle
                               WHERE trial = ?3 AND owner = ?4 AND epoch = ?5
                           )",
                    rusqlite::params![
                        reason,
                        encode::to_i64(finished_at),
                        encode::to_i64(trial.get()),
                        encode::to_i64(request.token.worker().get()),
                        encode::to_i64(request.token.epoch()),
                    ],
                ),
            }
            .map_err(|err| encode::sql("committing a lifecycle terminal state", &err))?;
            if changed == 0 {
                return Err(Error::LeaseLost);
            }
            let metadata_changed = tx
                .execute(
                    "UPDATE trial_lifecycle SET owner = NULL
                     WHERE trial = ?1 AND owner = ?2 AND epoch = ?3",
                    rusqlite::params![
                        encode::to_i64(trial.get()),
                        encode::to_i64(request.token.worker().get()),
                        encode::to_i64(request.token.epoch()),
                    ],
                )
                .map_err(|err| encode::sql("clearing a terminal lifecycle owner", &err))?;
            if metadata_changed == 0 {
                return Err(Error::LeaseLost);
            }
            let lock = TrialLock {
                study: current.study,
                row: study_row(tx, current.study)?,
            };
            touch(tx, trial, &lock)?;
            outbox::insert_outbox(
                tx,
                &OutboxRecord {
                    key,
                    terminal: request.outcome,
                    phase: OutboxPhase::Initial,
                    intent,
                    completed_effects: Vec::new(),
                },
            )?;
            Ok(key)
        })
    }

    fn terminal_with_intent_owned(
        &self,
        owner: FinalizationToken,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        let finished_at = self.options.clock.now_millis();
        self.write(|tx| terminal_with_intent_tx(tx, finished_at, request, intent, Some(owner)))
    }

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        self.write(|tx| {
            let Some(record) = outbox::outbox_record(tx, request.key)? else {
                return Err(outbox::missing_outbox(tx, request.key)?);
            };
            let trial = trial_state_row(tx, request.key.trial_id())?;
            // Replaying an already-passed or done phase is a legacy-safe
            // no-op.  Ownership activation must not turn that replay into a
            // failure because it publishes nothing.  The owned counterpart
            // validates its explicit token in `advance_outbox_tx`.
            if record.phase.is_done() || record.phase > request.phase {
                return Ok(record.phase);
            }
            if request.sampler_state.is_some()
                || request.scheduler_state.is_some()
                || matches!(request.phase, OutboxPhase::Initial | OutboxPhase::Sampler)
            {
                let kind = if request.sampler_state.is_some() || request.scheduler_state.is_some() {
                    FinalizationWriteKind::CanonicalState
                } else {
                    FinalizationWriteKind::InitialSamplerAdvance
                };
                validate_finalization_write(tx, trial.study, None, kind)?;
            }
            let mut scopes = Vec::new();
            if request.sampler_state.is_some() {
                scopes.push(Scope::Sampler(trial.study));
            }
            if request.scheduler_state.is_some() {
                scopes.push(Scope::Scheduler(trial.study));
            }
            let states = lifecycle_states(tx, scopes)?;
            let targets = lifecycle_effect_targets(tx, &request.effects)?;
            let seen = lifecycle_seen(tx, trial.study, &[])?;
            let (phase, changed) = {
                let facts = lifecycle_facts(
                    tx,
                    request.key.trial_id(),
                    &seen,
                    &states,
                    Some(&record),
                    &targets,
                )?;
                let plan = plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&request))?;
                let LifecyclePlan::AdvanceOutbox { phase, changed } = plan else {
                    return Err(Error::Storage("outbox planner returned wrong plan".into()));
                };
                (phase, changed)
            };
            if !changed {
                return Ok(record.phase);
            }
            let mut record = record;
            if let Some(state) = &request.sampler_state {
                let data = encode::to_json("a finalization sampler state", &state.data)?;
                put_state_row(tx, &Scope::Sampler(trial.study), state, &data)?;
                record.intent.sampler_state = Some(state.clone());
            }
            if let Some(state) = &request.scheduler_state {
                let data = encode::to_json("a finalization scheduler state", &state.data)?;
                put_state_row(tx, &Scope::Scheduler(trial.study), state, &data)?;
                record.intent.scheduler_state = Some(state.clone());
            }
            for effect in &request.effects {
                if !record
                    .intent
                    .effects
                    .iter()
                    .any(|candidate| candidate.id == effect.id)
                {
                    record.intent.effects.push(effect.clone());
                }
            }
            record.phase = phase;
            outbox::update_outbox(tx, &record)?;
            Ok(record.phase)
        })
    }

    fn advance_outbox_owned(
        &self,
        owner: FinalizationToken,
        request: OutboxAdvanceRequest,
        _operation: atune_core::telemetry::OperationId,
    ) -> Result<OutboxPhase> {
        self.write(|tx| advance_outbox_tx(tx, &request, Some(owner)))
    }

    fn mutate_owned(&self, owner: FinalizationToken, request: FencedMutationRequest) -> Result<()> {
        self.write(|tx| fenced_mutate_tx(tx, request, Some(owner)))
    }

    fn get_outbox(&self, key: OutboxKey) -> Result<Option<OutboxRecord>> {
        self.read(|tx| outbox::outbox_record(tx, key))
    }

    fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
        // One ordered scan of whole rows, not a key scan plus one read per
        // key.
        self.read(|tx| {
            let mut statement = tx
                .prepare(
                    "SELECT trial, worker, epoch, phase, terminal, intent, completed_effects
                     FROM outbox ORDER BY trial ASC, worker ASC, epoch ASC",
                )
                .map_err(|err| encode::sql("listing finalization outboxes", &err))?;
            let rows = statement
                .query_map([], |row| {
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
                })
                .map_err(|err| encode::sql("listing finalization outbox rows", &err))?
                .collect::<rusqlite::Result<Vec<_>>>()
                .map_err(|err| encode::sql("reading finalization outbox rows", &err))?;
            rows.into_iter()
                .map(|(key, phase, terminal, intent, completed_effects)| {
                    outbox::decode_outbox_record(
                        key,
                        &phase,
                        &terminal,
                        &intent,
                        &completed_effects,
                    )
                })
                .collect()
        })
    }

    fn list_outbox_page(&self, request: OutboxPageRequest) -> Result<OutboxPage> {
        self.read(|tx| list_outbox_page_tx(tx, &request))
    }

    fn complete_outbox_effect(&self, request: OutboxEffectCompletion) -> Result<()> {
        self.write(|tx| {
            let Some(mut record) = outbox::outbox_record(tx, request.key.outbox())? else {
                return Err(outbox::missing_outbox(tx, request.key.outbox())?);
            };
            let effect = find_effect(&record, request.key)?;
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

    #[expect(
        clippy::too_many_lines,
        reason = "one transaction owns replacement planning and application"
    )]
    fn create_replacement(&self, effect_key: OutboxEffectKey) -> Result<ReplacementOutcome> {
        let now = self.options.clock.now_millis();
        self.write(|tx| {
            let Some(mut record) = outbox::outbox_record(tx, effect_key.outbox())? else {
                return Err(outbox::missing_outbox(tx, effect_key.outbox())?);
            };
            let effect = find_effect(&record, effect_key)?.clone();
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
            if let Some(trial) = existing {
                return Ok(ReplacementOutcome::AlreadyCreated(TrialReservation::new(
                    TrialId::new(encode::to_u64(trial)),
                )));
            }
            let source = trial_state_row(tx, effect_key.outbox().trial_id())?;
            let next_scope = replacement_scope(source.study, TrialId::new(next_trial_id(tx)?));
            let states = lifecycle_states(tx, [next_scope])?;
            let targets = lifecycle_effect_targets(tx, &record.intent.effects)?;
            let seen = lifecycle_seen(tx, source.study, &[])?;
            let plan = {
                let facts = lifecycle_facts(
                    tx,
                    effect_key.outbox().trial_id(),
                    &seen,
                    &states,
                    Some(&record),
                    &targets,
                )?;
                plan_lifecycle(&facts, LifecycleRequest::CreateReplacement(effect_key))?
            };
            let (planned_trial, planned_number, planned_metadata) = match plan {
                LifecyclePlan::ReplacementExhausted => return Ok(ReplacementOutcome::Exhausted),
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
            let OutboxEffect::CreateReplacement(replacement) = effect.effect else {
                return Err(Error::Storage(
                    "replacement planner accepted a non-replacement effect".into(),
                ));
            };
            let replacement_state = planned_metadata;
            if study_row(tx, source.study)?.next_number != planned_number {
                return Err(Error::Storage(
                    "sqlite: replacement number disagrees with lifecycle plan".into(),
                ));
            }
            let outcome = reserve_lifecycle_trial_tx(
                tx,
                source.study,
                replacement.max_trials,
                Some(&replacement.template),
                replacement.attempt,
                now,
            )?;
            let ReservationOutcome::Created(reservation) = outcome else {
                return Ok(ReplacementOutcome::Exhausted);
            };
            if reservation.trial_id() != planned_trial {
                return Err(Error::Storage(
                    "sqlite: replacement identity disagrees with lifecycle plan".into(),
                ));
            }
            let replacement_scope = replacement_scope(source.study, reservation.trial_id());
            let data = encode::to_json("replacement metadata", &replacement_state.data)?;
            put_state_row(tx, &replacement_scope, &replacement_state, &data)?;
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
            if !record.completed_effects.contains(&effect_key) {
                record.completed_effects.push(effect_key);
                outbox::update_outbox(tx, &record)?;
            }
            Ok(ReplacementOutcome::Created(reservation))
        })
    }

    fn put_finalized_state(&self, request: FinalizedStateRequest) -> Result<()> {
        self.write(|tx| {
            let current = trial_state_row(tx, request.trial)?;
            let states = lifecycle_states(tx, [request.scope.clone()])?;
            let seen = lifecycle_seen(tx, current.study, &[])?;
            let facts = lifecycle_facts(tx, request.trial, &seen, &states, None, &[])?;
            let plan = plan_lifecycle(&facts, LifecycleRequest::FinalizedState(&request))?;
            debug_assert!(matches!(plan, LifecyclePlan::FinalizedState));
            let data = encode::to_json("a finalized state blob", &request.blob.data)?;
            put_state_row(tx, &request.scope, &request.blob, &data)
        })
    }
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
        row: study_row(tx, study)?,
    };
    touch(tx, request.token.trial_id(), &lock)?;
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
    if !token_matches(tx, token)? {
        return Err(Error::LeaseLost);
    }
    let current = trial_state_row(tx, token.trial_id())?;
    let lifecycle = lifecycle_entry(tx, token.trial_id(), "renew")?;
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
