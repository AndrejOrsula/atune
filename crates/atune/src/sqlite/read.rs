//! Assembling [`FrozenTrial`]s out of the five tables a trial is spread over.
//!
//! A trial's snapshot is a join, and the shape of that join is the difference
//! between a backend that scales and one that does not: reading *n* trials must
//! cost a fixed number of statements, not `5n`. Both entry points here —
//! [`load_trial`] for one trial and [`load_deltas`] for a whole sync — run the
//! same five queries, differing only in the sub-select that names the trials
//! they are interested in.

use super::encode;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::space::Distribution;
use atune_core::storage::Cursor;
use atune_core::trial::{FrozenTrial, Intermediate, TrialDelta};
use rusqlite::{Connection, Row, ToSql};
use std::collections::BTreeMap;

/// The trial columns, in the order [`base_from_row`] reads them.
const TRIAL_COLUMNS: &str = "id, study, number, state, seq, created_at_millis, \
     finished_at_millis, heartbeat_millis, retries, error, worker, parent, user_attrs";

/// The sub-select naming exactly one trial, bound to `?1`.
const ONE_TRIAL: &str = "?1";
/// The sub-select naming every trial of a study after a sequence bound.
const AFTER_CURSOR: &str = "SELECT id FROM trial WHERE study = ?1 AND seq > ?2";
/// [`AFTER_CURSOR`], stopped after the `?3` oldest changes.
///
/// The `ORDER BY` is what makes the bound *the next page* rather than an
/// arbitrary subset, and it costs nothing: `trial_by_study_seq` already orders
/// the rows this way, so `SQLite` walks the index and stops.
const AFTER_CURSOR_LIMITED: &str =
    "SELECT id FROM trial WHERE study = ?1 AND seq > ?2 ORDER BY seq ASC LIMIT ?3";

/// One trial's snapshot.
pub(super) fn load_trial(conn: &Connection, trial: TrialId) -> Result<FrozenTrial> {
    let id = encode::to_i64(trial.get());
    let mut trials = base_rows(conn, ONE_TRIAL, rusqlite::params![id])?;
    if trials.is_empty() {
        return Err(encode::no_trial(trial));
    }
    fill(conn, &mut trials, ONE_TRIAL, rusqlite::params![id])?;
    trials
        .into_values()
        .next()
        .map(|(_, trial)| trial)
        .ok_or_else(|| encode::no_trial(trial))
}

/// Every trial of `study` whose last change is strictly after `cursor`.
pub(super) fn load_deltas(
    conn: &Connection,
    study: StudyId,
    cursor: Cursor,
) -> Result<Vec<TrialDelta>> {
    let args = rusqlite::params![encode::to_i64(study.get()), encode::seq_bound(cursor.get())];
    deltas_matching(conn, AFTER_CURSOR, args)
}

/// The `max_trials` oldest of those deltas, and whether more are waiting behind
/// them. `max_trials == 0` is the whole feed, exactly as [`load_deltas`].
///
/// The bound is a `LIMIT` rather than a truncation of the full read because the
/// cost this exists to avoid is the *read*: a caller paging a dense study must
/// not pay for the whole study once per page.
pub(super) fn load_deltas_limited(
    conn: &Connection,
    study: StudyId,
    cursor: Cursor,
    max_trials: usize,
) -> Result<(Vec<TrialDelta>, bool)> {
    let study_id = encode::to_i64(study.get());
    let args = rusqlite::params![
        study_id,
        encode::seq_bound(cursor.get()),
        row_limit(max_trials)
    ];
    let deltas = deltas_matching(conn, AFTER_CURSOR_LIMITED, args)?;

    // A full page and a truncated one are indistinguishable by length, and the
    // difference is the caller's whole reason to come back — so ask, instead of
    // guessing and sending them after a page that does not exist.
    let more = match deltas.last() {
        Some(last) if deltas.len() == max_trials => conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM trial WHERE study = ?1 AND seq > ?2)",
                rusqlite::params![study_id, encode::seq_bound(last.seq)],
                |row| row.get::<_, bool>(0),
            )
            .map_err(|err| encode::sql("checking for a further sync page", &err))?,
        _ => false,
    };
    Ok((deltas, more))
}

/// The deltas of whichever trials `filter` names, coalesced and ordered.
fn deltas_matching(
    conn: &Connection,
    filter: &str,
    args: &[&dyn ToSql],
) -> Result<Vec<TrialDelta>> {
    let mut trials = base_rows(conn, filter, args)?;
    if trials.is_empty() {
        return Ok(Vec::new());
    }
    fill(conn, &mut trials, filter, args)?;

    // A delta is a whole-trial snapshot, so at most one per trial can be
    // outstanding; ordering by sequence is what makes the fold order-independent.
    let mut deltas: Vec<TrialDelta> = trials
        .into_values()
        .map(|(seq, trial)| TrialDelta::new(seq, trial))
        .collect();
    deltas.sort_unstable_by_key(|delta| delta.seq);
    Ok(deltas)
}

/// The `LIMIT` argument for `max_trials`.
///
/// `SQLite` reads a negative limit as no limit at all, which is how the
/// unbounded `max_trials == 0` shares one query with the bounded case instead
/// of needing a second one.
fn row_limit(max_trials: usize) -> i64 {
    if max_trials == 0 {
        -1
    } else {
        i64::try_from(max_trials).unwrap_or(i64::MAX)
    }
}

/// The `trial` rows themselves, keyed by identity and carrying their sequence.
fn base_rows(
    conn: &Connection,
    filter: &str,
    args: &[&dyn ToSql],
) -> Result<BTreeMap<TrialId, (u64, FrozenTrial)>> {
    let query = format!("SELECT {TRIAL_COLUMNS} FROM trial WHERE id IN ({filter})");
    let mut statement = conn
        .prepare(&query)
        .map_err(|err| encode::sql("preparing the trial read", &err))?;
    let rows = statement
        .query_map(args, base_from_row)
        .map_err(|err| encode::sql("reading trials", &err))?;

    let mut trials = BTreeMap::new();
    for row in rows {
        let (seq, trial) = row.map_err(|err| encode::sql("reading a trial row", &err))??;
        trials.insert(trial.id, (seq, trial));
    }
    Ok(trials)
}

/// Runs the four child-table queries and folds them onto the base rows.
fn fill(
    conn: &Connection,
    trials: &mut BTreeMap<TrialId, (u64, FrozenTrial)>,
    filter: &str,
    args: &[&dyn ToSql],
) -> Result<()> {
    load_params(conn, trials, filter, args)?;
    load_values(conn, trials, filter, args)?;
    load_reports(conn, trials, filter, args)
}

/// Reads a trial row into a snapshot with empty collections, plus its sequence.
fn base_from_row(row: &Row<'_>) -> rusqlite::Result<Result<(u64, FrozenTrial)>> {
    let identity = base_trial_identity(row)?;
    let status = base_trial_status(row)?;

    Ok(decode_base_trial(identity, status))
}

type BaseTrialIdentity = (i64, i64, i64, String, i64, i64);
type BaseTrialStatus = (
    Option<i64>,
    Option<i64>,
    i64,
    Option<String>,
    Option<i64>,
    Option<i64>,
    String,
);

fn base_trial_identity(row: &Row<'_>) -> rusqlite::Result<BaseTrialIdentity> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
    ))
}

fn base_trial_status(row: &Row<'_>) -> rusqlite::Result<BaseTrialStatus> {
    Ok((
        row.get(6)?,
        row.get(7)?,
        row.get(8)?,
        row.get(9)?,
        row.get(10)?,
        row.get(11)?,
        row.get(12)?,
    ))
}

fn decode_base_trial(
    (id, study, number, state, seq, created): BaseTrialIdentity,
    (finished, heartbeat, retries, error, worker, parent, user_attrs): BaseTrialStatus,
) -> Result<(u64, FrozenTrial)> {
    let mut trial = FrozenTrial::new(
        TrialId::new(encode::to_u64(id)),
        TrialNumber::new(encode::to_u64(number)),
        StudyId::new(encode::to_u64(study)),
        encode::to_u64(created),
    );
    trial.state = encode::state_from_text(&state)?;
    trial.finished_at_millis = finished.map(encode::to_u64);
    trial.heartbeat_millis = heartbeat.map(encode::to_u64);
    trial.retries = u32::try_from(retries)
        .map_err(|_| Error::Storage(format!("sqlite: trial {id} has {retries} retries")))?;
    trial.error = error;
    trial.worker = worker.map(|raw| WorkerId::new(encode::to_u64(raw)));
    trial.parent = parent.map(|raw| TrialId::new(encode::to_u64(raw)));
    trial.user_attrs = encode::from_json("trial user attributes", &user_attrs)?;
    Ok((encode::to_u64(seq), trial))
}

/// Looks a trial up, treating an unknown identity as a corrupt child row.
fn trial_mut<'a>(
    trials: &'a mut BTreeMap<TrialId, (u64, FrozenTrial)>,
    raw: i64,
    table: &str,
) -> Result<&'a mut FrozenTrial> {
    let id = TrialId::new(encode::to_u64(raw));
    trials
        .get_mut(&id)
        .map(|(_, trial)| trial)
        .ok_or_else(|| Error::Storage(format!("sqlite: {table} references unknown {id}")))
}

fn load_params(
    conn: &Connection,
    trials: &mut BTreeMap<TrialId, (u64, FrozenTrial)>,
    filter: &str,
    args: &[&dyn ToSql],
) -> Result<()> {
    let query = format!(
        "SELECT trial, name, kind, num, num_tag, int_value, dist FROM trial_param \
         WHERE trial IN ({filter}) ORDER BY trial, name"
    );
    let mut statement = conn
        .prepare(&query)
        .map_err(|err| encode::sql("preparing the parameter read", &err))?;
    let rows = statement
        .query_map(args, raw_param_row_from_sql)
        .map_err(|err| encode::sql("reading parameters", &err))?;

    for row in rows {
        load_param_row(row, trials)?;
    }
    Ok(())
}

fn raw_param_row_from_sql(row: &Row<'_>) -> rusqlite::Result<RawParamRow> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
        row.get(6)?,
    ))
}

type RawParamRow = (
    i64,
    String,
    String,
    Option<f64>,
    Option<String>,
    Option<i64>,
    Option<String>,
);

fn load_param_row(
    row: rusqlite::Result<RawParamRow>,
    trials: &mut BTreeMap<TrialId, (u64, FrozenTrial)>,
) -> Result<()> {
    let (raw, name, kind, num, num_tag, int_value, dist) =
        row.map_err(|err| encode::sql("reading a parameter row", &err))?;
    let value = encode::param_from_columns(&name, &kind, num, num_tag.as_deref(), int_value)?;
    let trial = trial_mut(trials, raw, "trial_param")?;
    if let Some(dist) = dist {
        let dist: Distribution =
            encode::from_json(&format!("the distribution of `{name}`"), &dist)?;
        trial.distributions.insert(name.clone(), dist);
    }
    trial.params.insert(name, value);
    Ok(())
}

fn load_values(
    conn: &Connection,
    trials: &mut BTreeMap<TrialId, (u64, FrozenTrial)>,
    filter: &str,
    args: &[&dyn ToSql],
) -> Result<()> {
    let query = format!(
        "SELECT trial, value, tag FROM trial_value WHERE trial IN ({filter}) ORDER BY trial, idx"
    );
    let mut statement = conn
        .prepare(&query)
        .map_err(|err| encode::sql("preparing the objective read", &err))?;
    let rows = statement
        .query_map(args, |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, Option<f64>>(1)?,
                row.get::<_, Option<String>>(2)?,
            ))
        })
        .map_err(|err| encode::sql("reading objective values", &err))?;

    for row in rows {
        load_value_row(row, trials)?;
    }
    Ok(())
}

fn load_value_row(
    row: rusqlite::Result<(i64, Option<f64>, Option<String>)>,
    trials: &mut BTreeMap<TrialId, (u64, FrozenTrial)>,
) -> Result<()> {
    let (raw, value, tag) = row.map_err(|err| encode::sql("reading an objective row", &err))?;
    let value = encode::join_f64("an objective value", value, tag.as_deref())?;
    trial_mut(trials, raw, "trial_value")?
        .values
        .get_or_insert_default()
        .push(value);
    Ok(())
}

fn load_reports(
    conn: &Connection,
    trials: &mut BTreeMap<TrialId, (u64, FrozenTrial)>,
    filter: &str,
    args: &[&dyn ToSql],
) -> Result<()> {
    load_report_rows(conn, trials, filter, args)?;
    load_report_values(conn, trials, filter, args)
}

fn load_report_rows(
    conn: &Connection,
    trials: &mut BTreeMap<TrialId, (u64, FrozenTrial)>,
    filter: &str,
    args: &[&dyn ToSql],
) -> Result<()> {
    // The reports themselves first: a report with an *empty* value list is a
    // legal observation, and it exists only as a row in this table.
    let query = format!(
        "SELECT trial, step FROM trial_report WHERE trial IN ({filter}) ORDER BY trial, ord"
    );
    let mut statement = conn
        .prepare(&query)
        .map_err(|err| encode::sql("preparing the report read", &err))?;
    let rows = statement
        .query_map(args, |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?))
        })
        .map_err(|err| encode::sql("reading reports", &err))?;
    // `ORDER BY ord` is acceptance order, which is the order the contract keeps
    // (`Storage::report`): a never-seen step is appended even when it is
    // numerically earlier than one already recorded.
    for row in rows {
        let (raw, step) = row.map_err(|err| encode::sql("reading a report row", &err))?;
        trial_mut(trials, raw, "trial_report")?
            .intermediates
            .push(Intermediate {
                step: encode::to_u64(step),
                values: Vec::new(),
            });
    }
    Ok(())
}

fn load_report_values(
    conn: &Connection,
    trials: &mut BTreeMap<TrialId, (u64, FrozenTrial)>,
    filter: &str,
    args: &[&dyn ToSql],
) -> Result<()> {
    let query = format!(
        "SELECT trial, ord, value, tag FROM trial_report_value WHERE trial IN ({filter}) \
         ORDER BY trial, ord, idx"
    );
    let mut statement = conn
        .prepare(&query)
        .map_err(|err| encode::sql("preparing the report-value read", &err))?;
    let rows = statement
        .query_map(args, |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, Option<f64>>(2)?,
                row.get::<_, Option<String>>(3)?,
            ))
        })
        .map_err(|err| encode::sql("reading report values", &err))?;
    for row in rows {
        append_report_value(trials, row)?;
    }
    Ok(())
}

fn append_report_value(
    trials: &mut BTreeMap<TrialId, (u64, FrozenTrial)>,
    row: rusqlite::Result<(i64, i64, Option<f64>, Option<String>)>,
) -> Result<()> {
    let (raw, ord, value, tag) =
        row.map_err(|err| encode::sql("reading a report-value row", &err))?;
    let value = encode::join_f64("an intermediate value", value, tag.as_deref())?;
    // Every trial in the map arrived with an empty `intermediates`, filled
    // above in `ord` order, so the acceptance ordinal *is* the index.
    let index = usize::try_from(ord)
        .map_err(|_| Error::Storage(format!("sqlite: report ordinal {ord} is out of range")))?;
    trial_mut(trials, raw, "trial_report_value")?
        .intermediates
        .get_mut(index)
        .ok_or_else(|| Error::Storage(format!("sqlite: report ordinal {ord} has no report row")))?
        .values
        .push(value);
    Ok(())
}
