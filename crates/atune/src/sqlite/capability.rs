use atune_core::attrs::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::study::{Direction, StudyConfig};
use atune_core::trial::TrialState;
use rusqlite::{Connection, OptionalExtension};
use std::ops::Deref;

use super::{encode, lifecycle};
use atune_core::attrs;

/// A study's mutable bookkeeping, read under the write lock.
pub(super) struct StudyRow {
    /// The change-log head.
    pub(super) seq: u64,
    /// The next trial number to hand out.
    pub(super) next_number: u64,
    /// How many objectives the study declares.
    pub(super) objectives: usize,
}

/// Reads a study's bookkeeping row.
pub(super) fn study_row<C: Deref<Target = Connection>>(tx: &C, study: StudyId) -> Result<StudyRow> {
    let (seq, next_number, objectives) = tx
        .query_row(
            "SELECT seq, next_number, objectives FROM study WHERE id = ?1",
            [encode::to_i64(study.get())],
            |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            },
        )
        .optional()
        .map_err(|err| encode::sql("reading a study", &err))?
        .ok_or_else(|| encode::no_study(study))?;
    Ok(StudyRow {
        seq: encode::to_u64(seq),
        next_number: encode::to_u64(next_number),
        objectives: usize::try_from(objectives).map_err(|_| {
            Error::Storage(format!(
                "sqlite: {study} records {objectives} as its objective count"
            ))
        })?,
    })
}

/// Advances a study's change-log head by one, returning the new value.
pub(super) fn bump_seq<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    current: u64,
) -> Result<u64> {
    let next = current
        .checked_add(1)
        .ok_or_else(|| encode::overflow("sequence"))?;
    tx.execute(
        "UPDATE study SET seq = ?1 WHERE id = ?2",
        [encode::to_i64(next), encode::to_i64(study.get())],
    )
    .map_err(|err| encode::sql("advancing the study sequence", &err))?;
    Ok(next)
}

/// What a write against a trial needs to know before it may proceed.
pub(super) struct TrialLock {
    /// The owning study.
    pub(super) study: StudyId,
    /// The study's bookkeeping row.
    pub(super) row: StudyRow,
}

/// Loads a trial for writing, refusing a finished one.
///
/// Finished trials are immutable — that is the invariant every write method
/// shares, so it is checked in exactly one place.
pub(super) fn lock_trial<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    what: &str,
) -> Result<TrialLock> {
    let (study, state) = trial_for_write(tx, trial)?;
    if lifecycle::lifecycle_row(tx, trial)?.is_some() {
        return Err(unsupported(what));
    }
    if state.is_finished() {
        return Err(Error::Conflict(format!(
            "{what}: {trial} is {state:?} and finished trials are immutable"
        )));
    }
    let study = StudyId::new(encode::to_u64(study));
    Ok(TrialLock {
        study,
        row: study_row(tx, study)?,
    })
}

fn trial_for_write<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
) -> Result<(i64, TrialState)> {
    let (study, state): (i64, String) = tx
        .query_row(
            "SELECT study, state FROM trial WHERE id = ?1",
            [encode::to_i64(trial.get())],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()
        .map_err(|err| encode::sql("reading a trial", &err))?
        .ok_or_else(|| encode::no_trial(trial))?;
    Ok((study, encode::state_from_text(&state)?))
}

/// Stamps a trial as changed: one new sequence number, one delta.
pub(super) fn touch<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    lock: &TrialLock,
) -> Result<()> {
    let seq = bump_seq(tx, lock.study, lock.row.seq)?;
    tx.execute(
        "UPDATE trial SET seq = ?1 WHERE id = ?2",
        [encode::to_i64(seq), encode::to_i64(trial.get())],
    )
    .map_err(|err| encode::sql("stamping a trial", &err))?;
    Ok(())
}

/// Writes a trial's objective values, replacing whatever was there.
pub(super) fn put_values<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    values: &[f64],
) -> Result<()> {
    tx.execute(
        "DELETE FROM trial_value WHERE trial = ?1",
        [encode::to_i64(trial.get())],
    )
    .map_err(|err| encode::sql("clearing objective values", &err))?;
    for (index, value) in values.iter().enumerate() {
        let (real, tag) = encode::split_f64(*value);
        tx.execute(
            "INSERT INTO trial_value(trial, idx, value, tag) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![
                encode::to_i64(trial.get()),
                i64::try_from(index).unwrap_or(i64::MAX),
                real,
                tag
            ],
        )
        .map_err(|err| encode::sql("writing an objective value", &err))?;
    }
    Ok(())
}

/// Writes one parameter row, replacing any previous binding of that name.
pub(super) fn put_param<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    name: &str,
    value: ParamValue,
    dist: Option<&Distribution>,
) -> Result<()> {
    let (kind, num, num_tag, int_value) = encode::param_columns(&value);
    // A categorical's *label* is what a person reading the table wants; the
    // index alone is meaningless without the distribution beside it.
    let label = match (dist, value) {
        (Some(Distribution::Cat { choices }), ParamValue::Cat(index)) => {
            choices.label(index).map(str::to_owned)
        }
        _ => None,
    };
    let dist = dist
        .map(|dist| encode::to_json(&format!("the distribution of `{name}`"), dist))
        .transpose()?;
    tx.execute(
        "INSERT INTO trial_param(trial, name, kind, num, num_tag, int_value, label, dist)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
         ON CONFLICT(trial, name) DO UPDATE SET
             kind = excluded.kind, num = excluded.num, num_tag = excluded.num_tag,
             int_value = excluded.int_value, label = excluded.label, dist = excluded.dist",
        rusqlite::params![
            encode::to_i64(trial.get()),
            name,
            kind,
            num,
            num_tag,
            int_value,
            label,
            dist
        ],
    )
    .map_err(|err| encode::sql("writing a parameter", &err))?;
    Ok(())
}

/// The study-wide distribution the compatibility gate compares against.
pub(super) fn recorded_distribution<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    name: &str,
) -> Result<Option<Distribution>> {
    let raw: Option<String> = tx
        .query_row(
            "SELECT dist FROM study_param WHERE study = ?1 AND name = ?2",
            rusqlite::params![encode::to_i64(study.get()), name],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| encode::sql("reading the recorded distribution", &err))?;
    raw.map(|raw| encode::from_json(&format!("the recorded distribution of `{name}`"), &raw))
        .transpose()
}

pub(super) fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("{what} requires the trial lifecycle capability"))
}

/// Reads, updates and writes back the JSON `user_attrs` column of `table`
/// for row `id` inside the caller's transaction.
pub(super) fn put_user_attr_tx<C, F>(
    tx: &C,
    table: &'static str,
    id: i64,
    entity: &'static str,
    key: &str,
    value: serde_json::Value,
    missing: F,
) -> Result<()>
where
    C: Deref<Target = Connection>,
    F: FnOnce() -> Error,
{
    let select_sql = format!("SELECT user_attrs FROM {table} WHERE id = ?1");
    let read_context = format!("reading {entity} user attributes");
    let json_context = format!("{entity} user attributes");
    let write_context = format!("writing {entity} user attributes");
    let update_sql = format!("UPDATE {table} SET user_attrs = ?1 WHERE id = ?2");
    let raw: String = tx
        .query_row(&select_sql, [id], |row| row.get(0))
        .optional()
        .map_err(|err| encode::sql(&read_context, &err))?
        .ok_or_else(missing)?;
    let mut attrs: UserAttrs = encode::from_json(&json_context, &raw)?;
    attrs.insert(key.to_owned(), value);
    let encoded = encode::to_json(&json_context, &attrs)?;
    tx.execute(&update_sql, rusqlite::params![encoded, id])
        .map_err(|err| encode::sql(&write_context, &err))?;
    Ok(())
}

/// Writes one study user attribute inside the caller's transaction.
pub(super) fn set_study_user_attr_tx<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    key: &str,
    value: serde_json::Value,
) -> Result<()> {
    attrs::validate_user_attr_key(key)?;
    put_user_attr_tx(
        tx,
        "study",
        encode::to_i64(study.get()),
        "study",
        key,
        value,
        || encode::no_study(study),
    )
}

/// Inserts one already-validated study while the caller owns the write lock.
pub(super) fn insert_study<C: Deref<Target = Connection>>(
    tx: &C,
    cfg: &StudyConfig,
) -> Result<StudyId> {
    let directions = cfg
        .directions()
        .iter()
        .copied()
        .map(Direction::as_str)
        .collect::<Vec<_>>()
        .join(",");
    let objectives = i64::try_from(cfg.directions().len())
        .map_err(|_| Error::InvalidSpace("absurdly many objectives".to_owned()))?;
    let config = encode::to_json("the study configuration", cfg)?;

    tx.execute(
        "INSERT INTO study(name, seed, directions, objectives, config, next_number, seq)
         VALUES (?1, ?2, ?3, ?4, ?5, 0, 0)",
        rusqlite::params![
            cfg.name(),
            encode::to_i64(cfg.seed()),
            directions,
            objectives,
            config
        ],
    )
    .map_err(|err| encode::sql("creating a study", &err))?;
    Ok(StudyId::new(encode::to_u64(tx.last_insert_rowid())))
}
