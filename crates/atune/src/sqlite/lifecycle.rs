//! The trial-lifecycle transactions: ownership rows, the facts the core
//! planner decides over, and the reserve, claim, fenced-mutation, terminal,
//! outbox-advance and abandon transactions that apply its plans.

use super::{
    TrialLock, bump_seq, encode, outbox, put_param, put_values, recorded_distribution, study_row,
    touch, unsupported,
};
use atune_core::attrs::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::finalization::FinalizationWriteKind;
use atune_core::storage::lifecycle::{
    LifecycleEffectTarget, LifecycleFacts, LifecyclePlan, LifecycleRequest, LifecycleTrialFacts,
};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest,
    FinalizationIntent, FinalizationToken, OutboxAdvanceRequest, OutboxEffect, OutboxEffectIntent,
    OutboxKey, OutboxPhase, OutboxRecord, ParamWrite, ReservationOutcome, Scope, StateBlob,
    TerminalOutcome, TerminalRequest, TrialOwnerToken, TrialReservation, finalization,
    lifecycle as core_lifecycle,
};
use atune_core::trial::{TrialState, TrialTemplate};
use rusqlite::{Connection, OptionalExtension};
use std::collections::BTreeMap;
use std::ops::Deref;

/// The private ownership metadata for one lifecycle-managed trial.
#[derive(Debug, Clone, Copy)]
pub(super) struct LifecycleRow {
    pub(super) owner: Option<WorkerId>,
    pub(super) epoch: u64,
    pub(super) heartbeat_seq: u64,
}

/// The trial columns lifecycle operations need without assembling a public
/// [`FrozenTrial`] snapshot.
#[derive(Debug, Clone, Copy)]
pub(super) struct TrialStateRow {
    pub(super) study: StudyId,
    pub(super) state: TrialState,
    pub(super) heartbeat_millis: Option<u64>,
}

pub(super) fn trial_state_row<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
) -> Result<TrialStateRow> {
    let row: Option<(i64, String, Option<i64>)> = tx
        .query_row(
            "SELECT study, state, heartbeat_millis FROM trial WHERE id = ?1",
            [encode::to_i64(trial.get())],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(|err| encode::sql("reading a trial for lifecycle", &err))?;
    let (study, state, heartbeat_millis) = row.ok_or_else(|| encode::no_trial(trial))?;
    Ok(TrialStateRow {
        study: StudyId::new(encode::to_u64(study)),
        state: encode::state_from_text(&state)?,
        heartbeat_millis: heartbeat_millis.map(encode::to_u64),
    })
}

pub(super) fn lifecycle_row<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
) -> Result<Option<LifecycleRow>> {
    let row: Option<(Option<i64>, i64, i64)> = tx
        .query_row(
            "SELECT owner, epoch, heartbeat_seq FROM trial_lifecycle WHERE trial = ?1",
            [encode::to_i64(trial.get())],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(|err| encode::sql("reading trial lifecycle metadata", &err))?;
    Ok(row.map(|(owner, epoch, heartbeat_seq)| LifecycleRow {
        owner: owner.map(|raw| WorkerId::new(encode::to_u64(raw))),
        epoch: encode::to_u64(epoch),
        heartbeat_seq: encode::to_u64(heartbeat_seq),
    }))
}

pub(super) fn lifecycle_entry<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    what: &str,
) -> Result<LifecycleRow> {
    if let Some(row) = lifecycle_row(tx, trial)? {
        return Ok(row);
    }
    // Distinguish an unknown trial from a real raw CRUD trial.  This mirrors
    // the memory backend and keeps lifecycle callers from treating a missing
    // identity as a lease race.
    let _ = trial_state_row(tx, trial)?;
    Err(unsupported(what))
}

/// Loads only the state headers named by one lifecycle request.
pub(super) fn lifecycle_states<C: Deref<Target = Connection>, I>(
    tx: &C,
    scopes: I,
) -> Result<BTreeMap<Scope, StateBlob>>
where
    I: IntoIterator<Item = Scope>,
{
    let mut states = BTreeMap::new();
    for scope in scopes {
        let (kind, owner, name) = encode::scope_key(&scope);
        let found: Option<(String, i64)> = tx
            .query_row(
                "SELECT kind, version FROM state
                 WHERE scope = ?1 AND owner = ?2 AND name = ?3",
                rusqlite::params![kind, owner, name],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(|err| encode::sql("reading lifecycle state schema", &err))?;
        if let Some((kind, raw_version)) = found {
            let version = u32::try_from(raw_version).map_err(|_| {
                Error::Storage(format!(
                    "sqlite: lifecycle state version {raw_version} is not a u32"
                ))
            })?;
            states.insert(
                scope,
                StateBlob::new(kind, version, serde_json::Value::Null),
            );
        }
    }
    Ok(states)
}

/// Reads one complete state blob while the caller owns the transaction.
pub(super) fn state_blob<C: Deref<Target = Connection>>(
    tx: &C,
    scope: &Scope,
    what: &str,
) -> Result<Option<StateBlob>> {
    let (scope_kind, owner, name) = encode::scope_key(scope);
    let found: Option<(String, i64, String)> = tx
        .query_row(
            "SELECT kind, version, data FROM state
             WHERE scope = ?1 AND owner = ?2 AND name = ?3",
            rusqlite::params![scope_kind, owner, name],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(|err| encode::sql(&format!("reading {what}"), &err))?;
    found
        .map(|(kind, raw_version, data)| {
            let version = u32::try_from(raw_version).map_err(|_| {
                Error::Storage(format!("sqlite: {what} version {raw_version} is not a u32"))
            })?;
            Ok(StateBlob::new(
                kind,
                version,
                encode::from_json(what, &data)?,
            ))
        })
        .transpose()
}

/// Reads the reserved study-wide finalization claim, if activated.
pub(super) fn finalization_blob<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
) -> Result<Option<StateBlob>> {
    state_blob(
        tx,
        &finalization::finalization_scope(study),
        "finalization claim state",
    )
}

/// Validates a lifecycle write against the study-wide finalization claim.
pub(super) fn validate_finalization_write<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    owner: Option<FinalizationToken>,
    kind: FinalizationWriteKind,
) -> Result<()> {
    let claim = finalization_blob(tx, study)?;
    finalization::validate_guarded_access(claim.as_ref(), study, owner, kind)
}

/// Loads the recorded study-wide distributions of the parameters one
/// lifecycle step writes.
///
/// The planner reads these facts only to validate a parameter batch (a
/// claim's initial parameters or a fenced `WriteParams`), and only for the
/// names in that batch. Loading exactly those names, through one prepared
/// point lookup per step, makes the cost proportional to the batch rather than
/// a rescan of every parameter the study ever recorded; a step that writes no
/// parameters reads none. A recorded distribution never changes once written
/// (`INSERT OR IGNORE`), so the facts the planner sees are unchanged.
pub(super) fn lifecycle_seen<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    params: &[ParamWrite],
) -> Result<BTreeMap<String, Distribution>> {
    let mut seen = BTreeMap::new();
    if params.is_empty() {
        return Ok(seen);
    }
    let mut statement = tx
        .prepare("SELECT dist FROM study_param WHERE study = ?1 AND name = ?2")
        .map_err(|err| encode::sql("preparing lifecycle distributions", &err))?;
    for param in params {
        let name = &param.name;
        if seen.contains_key(name) {
            continue;
        }
        let raw: Option<String> = statement
            .query_row(
                rusqlite::params![encode::to_i64(study.get()), name],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| encode::sql("reading a lifecycle distribution", &err))?;
        if let Some(raw) = raw {
            seen.insert(
                name.clone(),
                encode::from_json(&format!("the recorded distribution of `{name}`"), &raw)?,
            );
        }
    }
    Ok(seen)
}

/// The parameters a fenced mutation writes, which are the only names its
/// planning reads distributions for.
pub(super) fn fenced_params(mutation: &FencedMutation) -> &[ParamWrite] {
    match mutation {
        FencedMutation::WriteParams(batch) => batch,
        _ => &[],
    }
}

/// Rejects future mutation variants before `SQLite` opens a write transaction.
pub(super) fn validate_fenced_mutation(mutation: &FencedMutation) -> Result<()> {
    match mutation {
        FencedMutation::WriteParams(_)
        | FencedMutation::Report { .. }
        | FencedMutation::SetUserAttr { .. }
        | FencedMutation::PutState { .. }
        | FencedMutation::PutConstraints { .. }
        | FencedMutation::Pause
        | FencedMutation::PauseWithState { .. } => Ok(()),
        _ => Err(Error::Unsupported(
            "unsupported fenced mutation for SQLite storage".to_owned(),
        )),
    }
}

/// Returns the next storage-global trial id used by lifecycle planning.
pub(super) fn next_trial_id<C: Deref<Target = Connection>>(tx: &C) -> Result<u64> {
    let raw: i64 = tx
        .query_row("SELECT coalesce(max(id) + 1, 0) FROM trial", [], |row| {
            row.get(0)
        })
        .map_err(|err| encode::sql("reading the next lifecycle trial id", &err))?;
    Ok(encode::to_u64(raw))
}

/// Reads the bounded facts shared by all `SQLite` lifecycle decisions.
pub(super) fn lifecycle_facts<'a, C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    seen: &'a BTreeMap<String, Distribution>,
    states: &'a BTreeMap<Scope, StateBlob>,
    outbox: Option<&'a OutboxRecord>,
    effect_targets: &'a [LifecycleEffectTarget],
) -> Result<LifecycleFacts<'a>> {
    let current = trial_state_row(tx, trial)?;
    let lifecycle = lifecycle_row(tx, trial)?;
    let managed = lifecycle.is_some();
    let row = study_row(tx, current.study)?;
    Ok(LifecycleFacts::new(
        LifecycleTrialFacts::new(
            trial,
            current.study,
            current.state,
            lifecycle.as_ref().and_then(|row| row.owner),
            lifecycle.as_ref().map_or(0, |row| row.epoch),
            current.heartbeat_millis,
            lifecycle.as_ref().map_or(0, |row| row.heartbeat_seq),
            managed,
        ),
        row.objectives,
        study_constraint_arity(tx, current.study)?,
        row.next_number,
        row.next_number,
        row.seq,
        TrialId::new(next_trial_id(tx)?),
        seen,
        states,
        outbox,
        effect_targets,
    ))
}

/// Loads resume-target facts without loading unrelated trial state.
pub(super) fn lifecycle_effect_targets<C: Deref<Target = Connection>>(
    tx: &C,
    effects: &[OutboxEffectIntent],
) -> Result<Vec<LifecycleEffectTarget>> {
    let mut targets = Vec::new();
    for effect in effects {
        let OutboxEffect::Resume { trial } = effect.effect else {
            continue;
        };
        let row: Option<(i64, String)> = tx
            .query_row(
                "SELECT study, state FROM trial WHERE id = ?1",
                [encode::to_i64(trial.get())],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(|err| encode::sql("reading a resume effect target", &err))?;
        if let Some((study, state)) = row {
            targets.push(LifecycleEffectTarget::new(
                trial,
                StudyId::new(encode::to_u64(study)),
                encode::state_from_text(&state)?,
            ));
        }
    }
    Ok(targets)
}

pub(super) fn token_matches<C: Deref<Target = Connection>>(
    tx: &C,
    token: TrialOwnerToken,
) -> Result<bool> {
    let trial = trial_state_row(tx, token.trial_id())?;
    let lifecycle = lifecycle_entry(tx, token.trial_id(), "owner token")?;
    Ok(trial.state == TrialState::Running
        && lifecycle.owner == Some(token.worker())
        && lifecycle.epoch == token.epoch())
}

pub(super) fn study_constraint_arity<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
) -> Result<Option<u32>> {
    let raw: Option<i64> = tx
        .query_row(
            "SELECT constraint_arity FROM study_lifecycle WHERE study = ?1",
            [encode::to_i64(study.get())],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| encode::sql("reading the study constraint arity", &err))?;
    raw.map(|raw| {
        u32::try_from(raw).map_err(|_| {
            Error::Storage(format!(
                "sqlite: study {study} records invalid constraint arity {raw}"
            ))
        })
    })
    .transpose()
}

pub(super) fn accept_study_constraint_arity<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    arity: u32,
) -> Result<()> {
    if let Some(expected) = study_constraint_arity(tx, study)? {
        if expected != arity {
            return Err(Error::Conflict(format!(
                "study constraint arity is {expected}, got {arity}"
            )));
        }
        return Ok(());
    }

    tx.execute(
        "INSERT INTO study_lifecycle(study, constraint_arity) VALUES (?1, ?2)",
        rusqlite::params![
            encode::to_i64(study.get()),
            encode::to_i64(u64::from(arity))
        ],
    )
    .map_err(|err| encode::sql("recording the study constraint arity", &err))?;
    Ok(())
}

pub(super) fn put_constraints<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    scope: &Scope,
    blob: &StateBlob,
    arity: u32,
) -> Result<()> {
    let data = encode::to_json("a lifecycle constraint blob", &blob.data)?;
    accept_study_constraint_arity(tx, study, arity)?;
    put_state_row(tx, scope, blob, &data)
}

pub(super) fn managed_trial_for_scope<C: Deref<Target = Connection>>(
    tx: &C,
    scope: &Scope,
) -> Result<Option<TrialId>> {
    match scope {
        Scope::Trial(trial) => lifecycle_row(tx, *trial).map(|row| row.map(|_| *trial)),
        Scope::Named(study, name) => {
            let Some(trial) = core_lifecycle::named_trial_scope_id(name) else {
                return Ok(None);
            };
            let candidate: Option<i64> = tx
                .query_row(
                    "SELECT study FROM trial WHERE id = ?1",
                    [encode::to_i64(trial.get())],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| encode::sql("reading a named state trial", &err))?;
            if candidate.map(encode::to_u64) != Some(study.get()) {
                return Ok(None);
            }
            lifecycle_row(tx, trial).map(|row| row.map(|_| trial))
        }
        Scope::Study(_) | Scope::Sampler(_) | Scope::Scheduler(_) => Ok(None),
    }
}

pub(super) fn put_state_row<C: Deref<Target = Connection>>(
    tx: &C,
    scope: &Scope,
    blob: &StateBlob,
    data: &str,
) -> Result<()> {
    let (kind, owner, name) = encode::scope_key(scope);
    tx.execute(
        "INSERT INTO state(scope, owner, name, kind, version, data)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT(scope, owner, name) DO UPDATE SET
             kind = excluded.kind, version = excluded.version, data = excluded.data",
        rusqlite::params![kind, owner, name, blob.kind, blob.version, data],
    )
    .map_err(|err| encode::sql("writing a state blob", &err))?;
    Ok(())
}

pub(super) fn reserve_lifecycle_trial_tx<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    max_trials: Option<u64>,
    template: Option<&TrialTemplate>,
    attempt: u32,
    now: u64,
) -> Result<ReservationOutcome> {
    let row = study_row(tx, study)?;
    // All creation paths allocate contiguous numbers and advance next_number
    // in the same transaction. Trial rows are never deleted, so this existing
    // counter is also the durable cardinality (including failed reservations).
    // COUNT(*) walked every study trial on each lifecycle operation.
    let created = row.next_number;
    if max_trials.is_some_and(|limit| created >= limit) {
        return Ok(ReservationOutcome::Exhausted);
    }

    let number = row.next_number;
    let next_number = number
        .checked_add(1)
        .ok_or_else(|| encode::overflow("trial number"))?;
    let seq = bump_seq(tx, study, row.seq)?;
    tx.execute(
        "INSERT INTO trial(study, number, state, seq, created_at_millis, retries, worker, parent)
         VALUES (?1, ?2, 'waiting', ?3, ?4, ?5, ?6, ?7)",
        rusqlite::params![
            encode::to_i64(study.get()),
            encode::to_i64(number),
            encode::to_i64(seq),
            encode::to_i64(now),
            i64::from(attempt),
            Option::<i64>::None,
            template
                .and_then(|template| template.parent)
                .map(|parent| encode::to_i64(parent.get())),
        ],
    )
    .map_err(|err| encode::sql("creating a lifecycle trial", &err))?;
    let trial = TrialId::new(encode::to_u64(tx.last_insert_rowid()));

    if let Some(template) = template {
        for (name, value) in &template.fixed {
            put_param(tx, trial, name, *value, None)?;
        }
    }
    tx.execute(
        "UPDATE study SET next_number = ?1 WHERE id = ?2",
        [encode::to_i64(next_number), encode::to_i64(study.get())],
    )
    .map_err(|err| encode::sql("advancing the lifecycle trial counter", &err))?;
    tx.execute(
        "INSERT INTO trial_lifecycle(trial, owner, epoch, heartbeat_seq)
         VALUES (?1, NULL, 0, 0)",
        [encode::to_i64(trial.get())],
    )
    .map_err(|err| encode::sql("recording lifecycle metadata", &err))?;

    Ok(ReservationOutcome::Created(TrialReservation::new(trial)))
}

pub(super) fn validate_param_batch<'a, C, I>(tx: &C, study: StudyId, batch: I) -> Result<()>
where
    C: Deref<Target = Connection>,
    I: IntoIterator<Item = (&'a String, &'a Distribution, &'a ParamValue)>,
{
    let mut in_batch: BTreeMap<&str, &Distribution> = BTreeMap::new();
    for (name, dist, value) in batch {
        dist.validate()?;
        let recorded = recorded_distribution(tx, study, name)?;
        let previous = recorded
            .as_ref()
            .or_else(|| in_batch.get(name.as_str()).copied());
        if let Some(previous) = previous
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

pub(super) fn put_param_batch<'a, C, I>(
    tx: &C,
    study: StudyId,
    trial: TrialId,
    batch: I,
) -> Result<()>
where
    C: Deref<Target = Connection>,
    I: IntoIterator<Item = (&'a String, &'a Distribution, &'a ParamValue)>,
{
    for (name, dist, value) in batch {
        put_param(tx, trial, name, *value, Some(dist))?;
        tx.execute(
            "INSERT OR IGNORE INTO study_param(study, name, dist) VALUES (?1, ?2, ?3)",
            rusqlite::params![
                encode::to_i64(study.get()),
                name,
                encode::to_json(&format!("the distribution of `{name}`"), dist)?
            ],
        )
        .map_err(|err| encode::sql("recording a distribution", &err))?;
    }
    Ok(())
}

/// Writes or replaces one report without applying the raw-storage ownership
/// check or emitting a trial sequence delta.
pub(super) fn put_report<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    step: u64,
    values: &[f64],
) -> Result<()> {
    let id = encode::to_i64(trial.get());
    let existing: Option<i64> = tx
        .query_row(
            "SELECT ord FROM trial_report WHERE trial = ?1 AND step = ?2",
            [id, encode::to_i64(step)],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| encode::sql("looking a report step up", &err))?;
    let ord = if let Some(ord) = existing {
        tx.execute(
            "DELETE FROM trial_report_value WHERE trial = ?1 AND ord = ?2",
            [id, ord],
        )
        .map_err(|err| encode::sql("clearing a report's values", &err))?;
        ord
    } else {
        let ord: i64 = tx
            .query_row(
                "SELECT coalesce(max(ord) + 1, 0) FROM trial_report WHERE trial = ?1",
                [id],
                |row| row.get(0),
            )
            .map_err(|err| encode::sql("choosing a report ordinal", &err))?;
        tx.execute(
            "INSERT INTO trial_report(trial, ord, step) VALUES (?1, ?2, ?3)",
            [id, ord, encode::to_i64(step)],
        )
        .map_err(|err| encode::sql("writing a report", &err))?;
        ord
    };
    for (index, value) in values.iter().enumerate() {
        let (real, tag) = encode::split_f64(*value);
        tx.execute(
            "INSERT INTO trial_report_value(trial, ord, idx, value, tag)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![id, ord, i64::try_from(index).unwrap_or(i64::MAX), real, tag],
        )
        .map_err(|err| encode::sql("writing a report value", &err))?;
    }
    Ok(())
}

/// Inserts or replaces one trial user attribute without applying ownership or
/// sequence checks; callers keep those checks in their enclosing transaction.
pub(super) fn put_trial_user_attr<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    key: &str,
    value: serde_json::Value,
) -> Result<()> {
    let raw: String = tx
        .query_row(
            "SELECT user_attrs FROM trial WHERE id = ?1",
            [encode::to_i64(trial.get())],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| encode::sql("reading trial user attributes", &err))?
        .ok_or_else(|| encode::no_trial(trial))?;
    let mut attrs: UserAttrs = encode::from_json("trial user attributes", &raw)?;
    attrs.insert(key.to_owned(), value);
    let encoded = encode::to_json("trial user attributes", &attrs)?;
    tx.execute(
        "UPDATE trial SET user_attrs = ?1 WHERE id = ?2",
        rusqlite::params![encoded, encode::to_i64(trial.get())],
    )
    .map_err(|err| encode::sql("writing trial user attributes", &err))?;
    Ok(())
}

/// Applies one owner-fenced mutation inside the caller's transaction.
#[expect(
    clippy::too_many_lines,
    reason = "all fenced mutation variants share one transaction and planner"
)]
pub(super) fn fenced_mutate_tx<C: Deref<Target = Connection>>(
    tx: &C,
    request: FencedMutationRequest,
    finalization_owner: Option<FinalizationToken>,
) -> Result<()> {
    validate_fenced_mutation(&request.mutation)?;
    let trial = request.token.trial_id();
    let current = trial_state_row(tx, trial)?;
    let canonical_state = matches!(
        &request.mutation,
        FencedMutation::PauseWithState {
            sampler_state: Some(_),
            ..
        } | FencedMutation::PauseWithState {
            scheduler_state: Some(_),
            ..
        }
    );
    if finalization_owner.is_some() || canonical_state {
        validate_finalization_write(
            tx,
            current.study,
            finalization_owner,
            FinalizationWriteKind::Mutation,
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
        let plan = core_lifecycle::plan_lifecycle(&facts, LifecycleRequest::Fenced(&request))?;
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
            put_trial_user_attr(tx, trial, &key, value)?;
            false
        }
        FencedMutation::PutState { scope, blob } => {
            let data = encode::to_json("a lifecycle state blob", &blob.data)?;
            put_state_row(tx, &scope, &blob, &data)?;
            false
        }
        FencedMutation::PutConstraints { scope, blob, arity } => {
            debug_assert_eq!(
                planned_constraint_arity,
                Some(arity),
                "the mutation must write the constraint arity the lifecycle planner validated"
            );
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
    debug_assert_eq!(
        planned_pause, applied_pause,
        "the lifecycle planner and this backend's mutation must agree on whether the commit pauses the trial"
    );

    let lock = TrialLock {
        study: current.study,
        row: study_row(tx, current.study)?,
    };
    touch(tx, trial, &lock)
}

/// Validates the terminal plan before any writes.
fn validate_terminal<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    request: &TerminalRequest,
    intent: &FinalizationIntent,
    finalization_owner: Option<FinalizationToken>,
) -> Result<()> {
    let trial = request.token.trial_id();
    let scopes = terminal_scopes(study, intent);
    if finalization_owner.is_some() || !scopes.is_empty() {
        validate_finalization_write(
            tx,
            study,
            finalization_owner,
            FinalizationWriteKind::Terminal,
        )?;
    }
    let key = OutboxKey::from_token(request.token);
    let existing_outbox = outbox::outbox_record(tx, key)?;
    let targets = lifecycle_effect_targets(tx, &intent.effects)?;
    let states = lifecycle_states(tx, scopes)?;
    let seen = lifecycle_seen(tx, study, &[])?;
    let facts = lifecycle_facts(
        tx,
        trial,
        &seen,
        &states,
        existing_outbox.as_ref(),
        &targets,
    )?;
    core_lifecycle::plan_lifecycle(&facts, LifecycleRequest::Terminal { request, intent }).map(drop)
}

/// The canonical state scopes a terminal intent replaces.
fn terminal_scopes(study: StudyId, intent: &FinalizationIntent) -> Vec<Scope> {
    [
        intent.sampler_state.as_ref().map(|_| Scope::Sampler(study)),
        intent
            .scheduler_state
            .as_ref()
            .map(|_| Scope::Scheduler(study)),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// Writes the objective vector a complete or value-bearing pruned terminal
/// carries; other outcomes write none.
fn put_terminal_values<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    outcome: &TerminalOutcome,
) -> Result<()> {
    match outcome {
        TerminalOutcome::Complete(values) | TerminalOutcome::Pruned(Some(values)) => {
            put_values(tx, trial, values)
        }
        TerminalOutcome::Pruned(None) | TerminalOutcome::Failed(_) => Ok(()),
    }
}

fn put_terminal_states<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    intent: &FinalizationIntent,
) -> Result<()> {
    if let Some(state) = &intent.sampler_state {
        let data = encode::to_json("a terminal sampler state", &state.data)?;
        put_state_row(tx, &Scope::Sampler(study), state, &data)?;
    }
    if let Some(state) = &intent.scheduler_state {
        let data = encode::to_json("a terminal scheduler state", &state.data)?;
        put_state_row(tx, &Scope::Scheduler(study), state, &data)?;
    }

    Ok(())
}

fn put_terminal_state<C: Deref<Target = Connection>>(
    tx: &C,
    finished_at: u64,
    request: &TerminalRequest,
) -> Result<()> {
    let trial = request.token.trial_id();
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
        TerminalOutcome::Pruned(_) => tx.execute(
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
    Ok(())
}

fn release_terminal_owner<C: Deref<Target = Connection>>(
    tx: &C,
    token: TrialOwnerToken,
) -> Result<()> {
    let metadata_changed = tx
        .execute(
            "UPDATE trial_lifecycle SET owner = NULL
             WHERE trial = ?1 AND owner = ?2 AND epoch = ?3",
            rusqlite::params![
                encode::to_i64(token.trial_id().get()),
                encode::to_i64(token.worker().get()),
                encode::to_i64(token.epoch()),
            ],
        )
        .map_err(|err| encode::sql("clearing a terminal lifecycle owner", &err))?;
    if metadata_changed == 0 {
        return Err(Error::LeaseLost);
    }
    Ok(())
}

/// Commits one terminal result and its initial outbox intent in one transaction.
pub(super) fn terminal_with_intent_tx<C: Deref<Target = Connection>>(
    tx: &C,
    finished_at: impl FnOnce() -> u64,
    request: TerminalRequest,
    intent: FinalizationIntent,
    finalization_owner: Option<FinalizationToken>,
) -> Result<OutboxKey> {
    let trial = request.token.trial_id();
    let current = trial_state_row(tx, trial)?;
    validate_terminal(tx, current.study, &request, &intent, finalization_owner)?;
    put_terminal_values(tx, trial, &request.outcome)?;
    put_terminal_states(tx, current.study, &intent)?;
    put_terminal_state(tx, finished_at(), &request)?;
    release_terminal_owner(tx, request.token)?;
    let lock = TrialLock {
        study: current.study,
        row: study_row(tx, current.study)?,
    };
    touch(tx, trial, &lock)?;
    outbox::insert_outbox(
        tx,
        &OutboxRecord {
            key: OutboxKey::from_token(request.token),
            terminal: request.outcome,
            phase: OutboxPhase::Initial,
            intent,
            completed_effects: Vec::new(),
        },
    )?;
    Ok(OutboxKey::from_token(request.token))
}

/// Advances one outbox phase inside the caller's transaction.
pub(super) fn advance_outbox_tx<C: Deref<Target = Connection>>(
    tx: &C,
    request: &OutboxAdvanceRequest,
    finalization_owner: Option<FinalizationToken>,
) -> Result<OutboxPhase> {
    let Some(record) = outbox::outbox_record(tx, request.key)? else {
        return Err(outbox::missing_outbox(tx, request.key)?);
    };
    let trial = trial_state_row(tx, request.key.trial_id())?;
    // An already-passed phase is an idempotent no-op.  Legacy callers must
    // still be able to replay it after finalization ownership activates,
    // because it publishes no phase, state, or effect change.  An explicitly
    // owned replay remains fenced even when it is a no-op.
    if record.phase.is_done() || record.phase > request.phase {
        if let Some(owner) = finalization_owner {
            validate_finalization_write(
                tx,
                trial.study,
                Some(owner),
                FinalizationWriteKind::OutboxAdvance,
            )?;
        }
        return Ok(record.phase);
    }
    if finalization_owner.is_some()
        || request.sampler_state.is_some()
        || request.scheduler_state.is_some()
        || matches!(request.phase, OutboxPhase::Initial | OutboxPhase::Sampler)
    {
        let kind = if finalization_owner.is_some()
            || request.sampler_state.is_some()
            || request.scheduler_state.is_some()
        {
            FinalizationWriteKind::OutboxAdvance
        } else {
            FinalizationWriteKind::InitialSamplerAdvance
        };
        validate_finalization_write(tx, trial.study, finalization_owner, kind)?;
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
        let plan =
            core_lifecycle::plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(request))?;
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
}

/// Claims one lifecycle reservation inside the caller's transaction.
pub(super) fn claim_tx<C: Deref<Target = Connection>>(
    tx: &C,
    request: &ClaimRequest,
) -> Result<TrialOwnerToken> {
    let trial = match request.target {
        ClaimTarget::Reservation(reservation) => reservation.trial_id(),
        ClaimTarget::Paused(trial) => trial,
    };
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
        let plan = core_lifecycle::plan_lifecycle(&facts, LifecycleRequest::Claim(request))?;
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
            state_data
                .as_deref()
                .ok_or_else(|| Error::Storage("sqlite: missing lifecycle state encoding".into()))?,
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
}

/// Abandons an unclaimed lifecycle reservation inside the caller's transaction.
pub(super) fn abandon_tx<C: Deref<Target = Connection>>(
    tx: &C,
    request: &AbandonRequest,
    finished_at: u64,
) -> Result<bool> {
    let trial = request.reservation.trial_id();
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
}
