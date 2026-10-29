use atune_core::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::study::StudyConfig;
use atune_core::trial::FrozenTrial;
use rusqlite::{Connection, params};
use std::path::Path;

use crate::output::OutputPlan;

use super::super::ExportTrial;
use super::super::mapping;
use super::encoding;
use super::schema;

/// The single study's id in the RDB (Optuna ids are 1-based).
const STUDY_ID: i64 = 1;

/// Writes the whole database for a study's `config` and prepared `trials`.
///
/// The storage-free half (a caller that already holds the trials — a test, or a
/// caller assembling them from elsewhere — uses it directly). Everything runs in
/// **one transaction**: either the file is a complete Optuna study or it is not
/// written at all.
#[cfg(test)]
pub(super) fn write_rdb(
    path: &Path,
    config: &StudyConfig,
    user_attrs: &UserAttrs,
    trials: &[ExportTrial<'_>],
) -> Result<()> {
    write_rdb_with_provenance(path, None, config, user_attrs, trials)
}

/// Validates and stages an RDB export before opening `SQLite` on the temporary
/// path. The connection is closed before the staged artifact is published.
pub(super) fn write_rdb_with_provenance(
    path: &Path,
    protected: Option<Vec<std::path::PathBuf>>,
    config: &StudyConfig,
    user_attrs: &UserAttrs,
    trials: &[ExportTrial<'_>],
) -> Result<()> {
    super::super::validate_export_attrs(user_attrs, trials)?;
    validate_intermediate_steps(trials)?;
    let plan = OutputPlan::try_new(protected, &[path])?;
    let staged = plan.stage(path)?;

    let mut conn =
        Connection::open(staged.path()).map_err(|err| sql("opening the database", &err))?;
    let tx = conn
        .transaction()
        .map_err(|err| sql("beginning the transaction", &err))?;

    schema::create(&tx)?;

    // The single study.
    tx.execute(
        "INSERT INTO studies (study_id, study_name) VALUES (?1, ?2)",
        params![STUDY_ID, config.name()],
    )
    .map_err(|err| sql("inserting the study", &err))?;

    write_directions(&tx, config)?;
    write_study_user_attrs(&tx, config, user_attrs)?;
    write_trials(&tx, config, trials)?;

    tx.commit()
        .map_err(|err| sql("committing the export", &err))?;
    // SQLite must release its path and file handles before the staged file is
    // atomically renamed to the requested destination.
    drop(conn);
    staged.publish()
}

/// One `study_directions` row per objective, direction stored as its enum name.
fn write_directions(tx: &rusqlite::Transaction<'_>, config: &StudyConfig) -> Result<()> {
    let mut stmt = tx
        .prepare(
            "INSERT INTO study_directions \
             (study_direction_id, direction, study_id, objective) VALUES (?1, ?2, ?3, ?4)",
        )
        .map_err(|err| sql("preparing study_directions", &err))?;
    for (index, direction) in config.directions().iter().enumerate() {
        let objective = encoding::index_to_i64(index);
        stmt.execute(params![
            objective + 1,
            encoding::direction_name(*direction),
            STUDY_ID,
            objective
        ])
        .map_err(|err| sql("inserting a study direction", &err))?;
    }
    Ok(())
}

/// The study-level `atune:` provenance, flattened exactly as the journal does.
fn write_study_user_attrs(
    tx: &rusqlite::Transaction<'_>,
    config: &StudyConfig,
    user_attrs: &UserAttrs,
) -> Result<()> {
    let mut stmt = tx
        .prepare(
            "INSERT INTO study_user_attributes \
             (study_user_attribute_id, study_id, \"key\", value_json) VALUES (?1, ?2, ?3, ?4)",
        )
        .map_err(|err| sql("preparing study_user_attributes", &err))?;
    for (index, (key, value)) in super::super::study_user_attrs(config, user_attrs)
        .into_iter()
        .enumerate()
    {
        let value_json = value.to_line();
        stmt.execute(params![
            encoding::index_to_i64(index) + 1,
            STUDY_ID,
            key,
            value_json
        ])
        .map_err(|err| sql("inserting a study user attribute", &err))?;
    }
    Ok(())
}

/// Every trial and its child rows (params, values, intermediates, user attrs).
///
/// The six statements are prepared once and reused across trials; they borrow
/// `tx` immutably and are dropped when this function returns, before the commit.
/// The child-row ids are 1-based running counters across the whole study.
fn write_trials(
    tx: &rusqlite::Transaction<'_>,
    config: &StudyConfig,
    trials: &[ExportTrial<'_>],
) -> Result<()> {
    let mut trial_stmt = tx
        .prepare(
            "INSERT INTO trials \
             (trial_id, number, study_id, state, datetime_start, datetime_complete) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )
        .map_err(|err| sql("preparing trials", &err))?;
    let mut param_stmt = tx
        .prepare(
            "INSERT INTO trial_params \
             (param_id, trial_id, param_name, param_value, distribution_json) \
             VALUES (?1, ?2, ?3, ?4, ?5)",
        )
        .map_err(|err| sql("preparing trial_params", &err))?;
    let mut value_stmt = tx
        .prepare(
            "INSERT INTO trial_values (trial_value_id, trial_id, objective, value, value_type) \
             VALUES (?1, ?2, ?3, ?4, ?5)",
        )
        .map_err(|err| sql("preparing trial_values", &err))?;
    let mut inter_stmt = tx
        .prepare(
            "INSERT INTO trial_intermediate_values \
             (trial_intermediate_value_id, trial_id, step, intermediate_value, \
             intermediate_value_type) VALUES (?1, ?2, ?3, ?4, ?5)",
        )
        .map_err(|err| sql("preparing trial_intermediate_values", &err))?;
    let mut user_stmt = tx
        .prepare(
            "INSERT INTO trial_user_attributes \
             (trial_user_attribute_id, trial_id, \"key\", value_json) VALUES (?1, ?2, ?3, ?4)",
        )
        .map_err(|err| sql("preparing trial_user_attributes", &err))?;

    let mut system_stmt = tx
        .prepare(
            "INSERT INTO trial_system_attributes \
             (trial_system_attribute_id, trial_id, \"key\", value_json) VALUES (?1, ?2, ?3, ?4)",
        )
        .map_err(|err| sql("preparing trial_system_attributes", &err))?;
    let mut system_id = 0_i64;

    let mut param_id = 0_i64;
    let mut value_id = 0_i64;
    let mut inter_id = 0_i64;
    let mut user_id = 0_i64;

    for (index, export) in trials.iter().enumerate() {
        let trial = export.trial;
        let trial_id = encoding::index_to_i64(index) + 1;
        let started = encoding::rdb_datetime(trial.created_at_millis);
        let completed = encoding::complete_datetime(trial);
        // A trial whose objective vector contains a `NaN` cannot be a loadable
        // COMPLETE/PRUNED Optuna trial (Optuna's `trial_values` has no `NaN`
        // variant); it is exported as `FAIL` with no value rows, its real state
        // kept in `atune:` attrs — exactly Optuna's own `tell` semantics.
        let degraded = super::super::nan_objective_degrade(trial);
        let state = if degraded.is_some() {
            "FAIL"
        } else {
            encoding::state_name(trial.state)
        };

        trial_stmt
            .execute(params![
                trial_id,
                encoding::trial_number_to_i64(trial.number.get()),
                STUDY_ID,
                state,
                started,
                completed
            ])
            .map_err(|err| sql("inserting a trial", &err))?;

        write_params(&mut param_stmt, &mut param_id, trial_id, trial)?;
        // A degraded trial writes no `trial_values` row (its objective is `NaN`).
        if degraded.is_none() {
            write_values(&mut value_stmt, &mut value_id, trial_id, trial)?;
        }
        write_intermediates(&mut inter_stmt, &mut inter_id, trial_id, trial)?;
        write_trial_user_attrs(&mut user_stmt, &mut user_id, trial_id, config, export)?;
        for (key, value) in super::super::trial_system_attrs(trial) {
            system_id += 1;
            system_stmt
                .execute(params![system_id, trial_id, key, value.to_line()])
                .map_err(|err| sql("inserting a trial system attribute", &err))?;
        }
    }
    Ok(())
}

/// A trial's `trial_params` rows (`next_id` is the running 1-based `param_id`).
///
/// Same drop rule as the journal: a param with no matching recorded distribution
/// cannot be reconstructed by Optuna and is skipped rather than mis-encoded.
fn write_params(
    stmt: &mut rusqlite::Statement<'_>,
    next_id: &mut i64,
    trial_id: i64,
    trial: &FrozenTrial,
) -> Result<()> {
    for (name, param) in &trial.params {
        let Some(dist) = trial.distributions.get(name) else {
            continue;
        };
        let Some(internal) = mapping::internal_repr(dist, param) else {
            continue;
        };
        *next_id += 1;
        let distribution = mapping::distribution_json(dist);
        stmt.execute(params![*next_id, trial_id, name, internal, distribution])
            .map_err(|err| sql("inserting a trial param", &err))?;
    }
    Ok(())
}

/// A trial's `trial_values` rows — one per objective, non-finite (`±inf`) via
/// `value_type`.
///
/// A pruned trial contributes its last intermediate through `objective_value`; a
/// running/waiting/failed trial has no value and writes no row. A `NaN`-objective
/// trial never reaches here — [`write_trials`] degrades it to `FAIL` first (see
/// [`super::super::nan_objective_degrade`]).
fn write_values(
    stmt: &mut rusqlite::Statement<'_>,
    next_id: &mut i64,
    trial_id: i64,
    trial: &FrozenTrial,
) -> Result<()> {
    let Some(values) = trial.objective_value() else {
        return Ok(());
    };
    for (objective, &raw) in values.iter().enumerate() {
        *next_id += 1;
        let (value, value_type) = encoding::value_and_type(raw);
        stmt.execute(params![
            *next_id,
            trial_id,
            encoding::index_to_i64(objective),
            value,
            value_type
        ])
        .map_err(|err| sql("inserting a trial value", &err))?;
    }
    Ok(())
}

/// A trial's `trial_intermediate_values` rows: objective-0's curve only (Optuna
/// has no multi-objective intermediates), matching the journal export.
fn write_intermediates(
    stmt: &mut rusqlite::Statement<'_>,
    next_id: &mut i64,
    trial_id: i64,
    trial: &FrozenTrial,
) -> Result<()> {
    for (step, values) in &trial.intermediates {
        let Some(&first) = values.first() else {
            continue;
        };
        *next_id += 1;
        let (value, value_type) = encoding::intermediate_value_and_type(first);
        stmt.execute(params![
            *next_id,
            trial_id,
            encoding::intermediate_step_to_i64(*step)?,
            value,
            value_type
        ])
        .map_err(|err| sql("inserting an intermediate value", &err))?;
    }
    Ok(())
}

/// Checks every intermediate step that will be written before creating a staged
/// artifact. `SQLite`'s INTEGER and Optuna's step field are signed 64-bit values.
fn validate_intermediate_steps(trials: &[ExportTrial<'_>]) -> Result<()> {
    for export in trials {
        for (step, values) in &export.trial.intermediates {
            if !values.is_empty() {
                encoding::intermediate_step_to_i64(*step)?;
            }
        }
    }
    Ok(())
}

/// A trial's `trial_user_attributes` rows: the typed side-tables, flattened by
/// the journal's own [`super::super::trial_user_attrs`] mapping, `value_json` = `json.dumps`.
fn write_trial_user_attrs(
    stmt: &mut rusqlite::Statement<'_>,
    next_id: &mut i64,
    trial_id: i64,
    config: &StudyConfig,
    export: &ExportTrial<'_>,
) -> Result<()> {
    for (key, value) in super::super::trial_user_attrs(config, export) {
        *next_id += 1;
        let value_json = value.to_line();
        stmt.execute(params![*next_id, trial_id, key, value_json])
            .map_err(|err| sql("inserting a trial user attribute", &err))?;
    }
    Ok(())
}

/// Wraps a `rusqlite` failure as the crate's storage error.
pub(super) fn sql(what: &str, err: &rusqlite::Error) -> Error {
    Error::Storage(format!("optuna rdb export: {what}: {err}"))
}
