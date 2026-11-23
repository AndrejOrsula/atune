use atune_core::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::study::StudyConfig;
use atune_core::trial::FrozenTrial;
use rusqlite::{Connection, params};
use std::path::Path;

use crate::output::{OutputPlan, StagedOutput};

use super::super::{ExportTrial, mapping};
use super::{encoding, schema};
use rusqlite::{Statement, Transaction};
use std::path::PathBuf;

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
    protected: Option<Vec<PathBuf>>,
    config: &StudyConfig,
    user_attrs: &UserAttrs,
    trials: &[ExportTrial<'_>],
) -> Result<()> {
    super::super::validate_export_attrs(user_attrs, trials)?;
    validate_intermediate_steps(trials)?;
    let plan = OutputPlan::try_new(protected, &[path])?;
    let staged = plan.stage(path)?;

    write_staged_rdb(staged, config, user_attrs, trials)
}

fn write_staged_rdb(
    staged: StagedOutput,
    config: &StudyConfig,
    user_attrs: &UserAttrs,
    trials: &[ExportTrial<'_>],
) -> Result<()> {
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
fn write_directions(tx: &Transaction<'_>, config: &StudyConfig) -> Result<()> {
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
    tx: &Transaction<'_>,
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

/// Every trial and its child rows (params, values, intermediates, user and
/// system attrs). The child-row ids are 1-based running counters across the
/// whole study.
fn write_trials(
    tx: &Transaction<'_>,
    config: &StudyConfig,
    trials: &[ExportTrial<'_>],
) -> Result<()> {
    let mut rows = TrialRows::prepare(tx)?;
    for (index, export) in trials.iter().enumerate() {
        rows.write(encoding::index_to_i64(index) + 1, config, export)?;
    }
    Ok(())
}

/// One child table's prepared insert and the last 1-based id it allocated.
struct ChildRows<'tx> {
    stmt: Statement<'tx>,
    last_id: i64,
}

impl<'tx> ChildRows<'tx> {
    fn prepare(tx: &'tx Transaction<'_>, insert: &str, what: &str) -> Result<Self> {
        let stmt = tx.prepare(insert).map_err(|err| sql(what, &err))?;
        Ok(Self { stmt, last_id: 0 })
    }

    /// Allocates the next row id.
    fn next_id(&mut self) -> i64 {
        self.last_id += 1;
        self.last_id
    }
}

/// The six per-trial inserts, prepared once and reused across trials; they
/// borrow `tx` immutably and are dropped before the commit.
struct TrialRows<'tx> {
    trials: Statement<'tx>,
    params: ChildRows<'tx>,
    values: ChildRows<'tx>,
    intermediates: ChildRows<'tx>,
    user_attrs: ChildRows<'tx>,
    system_attrs: ChildRows<'tx>,
}

impl<'tx> TrialRows<'tx> {
    fn prepare(tx: &'tx Transaction<'_>) -> Result<Self> {
        Ok(Self {
            trials: tx
                .prepare(
                    "INSERT INTO trials \
                     (trial_id, number, study_id, state, datetime_start, datetime_complete) \
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )
                .map_err(|err| sql("preparing trials", &err))?,
            params: ChildRows::prepare(
                tx,
                "INSERT INTO trial_params \
                 (param_id, trial_id, param_name, param_value, distribution_json) \
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                "preparing trial_params",
            )?,
            values: ChildRows::prepare(
                tx,
                "INSERT INTO trial_values (trial_value_id, trial_id, objective, value, value_type) \
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                "preparing trial_values",
            )?,
            intermediates: ChildRows::prepare(
                tx,
                "INSERT INTO trial_intermediate_values \
                 (trial_intermediate_value_id, trial_id, step, intermediate_value, \
                 intermediate_value_type) VALUES (?1, ?2, ?3, ?4, ?5)",
                "preparing trial_intermediate_values",
            )?,
            user_attrs: ChildRows::prepare(
                tx,
                "INSERT INTO trial_user_attributes \
                 (trial_user_attribute_id, trial_id, \"key\", value_json) VALUES (?1, ?2, ?3, ?4)",
                "preparing trial_user_attributes",
            )?,
            system_attrs: ChildRows::prepare(
                tx,
                "INSERT INTO trial_system_attributes \
                 (trial_system_attribute_id, trial_id, \"key\", value_json) VALUES (?1, ?2, ?3, ?4)",
                "preparing trial_system_attributes",
            )?,
        })
    }

    /// One trial's row, then its child rows.
    ///
    /// A trial whose objective vector contains a `NaN` cannot be a loadable
    /// COMPLETE/PRUNED Optuna trial (Optuna's `trial_values` has no `NaN`
    /// variant); [`mapping::exported_state`] writes it as `FAIL` and
    /// [`mapping::exported_objective`] gives it no value rows, its real state
    /// kept in `atune:` attrs — exactly Optuna's own `tell` semantics.
    fn write(
        &mut self,
        trial_id: i64,
        config: &StudyConfig,
        export: &ExportTrial<'_>,
    ) -> Result<()> {
        let trial = export.trial;
        self.trials
            .execute(params![
                trial_id,
                encoding::trial_number_to_i64(trial.number.get()),
                STUDY_ID,
                encoding::state_name(mapping::exported_state(trial)),
                encoding::rdb_datetime(trial.created_at_millis),
                encoding::complete_datetime(trial)
            ])
            .map_err(|err| sql("inserting a trial", &err))?;
        write_params(&mut self.params, trial_id, trial)?;
        write_values(&mut self.values, trial_id, trial)?;
        write_intermediates(&mut self.intermediates, trial_id, trial)?;
        write_trial_user_attrs(&mut self.user_attrs, trial_id, config, export)?;
        write_trial_system_attrs(&mut self.system_attrs, trial_id, trial)
    }
}

/// A trial's `trial_params` rows, the params [`mapping::exported_params`]
/// keeps (the journal's drop rule).
fn write_params(rows: &mut ChildRows<'_>, trial_id: i64, trial: &FrozenTrial) -> Result<()> {
    for (name, dist, internal) in mapping::exported_params(trial) {
        let id = rows.next_id();
        let distribution = mapping::distribution_json(dist);
        rows.stmt
            .execute(params![id, trial_id, name, internal, distribution])
            .map_err(|err| sql("inserting a trial param", &err))?;
    }
    Ok(())
}

/// A trial's `trial_values` rows — one per objective of
/// [`mapping::exported_objective`], non-finite (`±inf`) via `value_type`.
///
/// A pruned trial contributes its last intermediate; a running, waiting,
/// failed or `NaN`-degraded trial has no value and writes no row.
fn write_values(rows: &mut ChildRows<'_>, trial_id: i64, trial: &FrozenTrial) -> Result<()> {
    let Some(values) = mapping::exported_objective(trial) else {
        return Ok(());
    };
    for (objective, &raw) in values.iter().enumerate() {
        let id = rows.next_id();
        let (value, value_type) = encoding::value_and_type(raw);
        rows.stmt
            .execute(params![
                id,
                trial_id,
                encoding::index_to_i64(objective),
                value,
                value_type
            ])
            .map_err(|err| sql("inserting a trial value", &err))?;
    }
    Ok(())
}

/// A trial's `trial_intermediate_values` rows: [`mapping::exported_intermediates`],
/// objective 0's curve, matching the journal export.
fn write_intermediates(rows: &mut ChildRows<'_>, trial_id: i64, trial: &FrozenTrial) -> Result<()> {
    for (step, first) in mapping::exported_intermediates(&trial.intermediates) {
        let id = rows.next_id();
        let step = encoding::intermediate_step_to_i64(step)?;
        let (value, value_type) = encoding::intermediate_value_and_type(first);
        rows.stmt
            .execute(params![id, trial_id, step, value, value_type])
            .map_err(|err| sql("inserting an intermediate value", &err))?;
    }
    Ok(())
}

/// Checks every intermediate step that will be written before creating a staged
/// artifact. `SQLite`'s INTEGER and Optuna's step field are signed 64-bit values.
fn validate_intermediate_steps(trials: &[ExportTrial<'_>]) -> Result<()> {
    for export in trials {
        for (step, _) in mapping::exported_intermediates(&export.trial.intermediates) {
            encoding::intermediate_step_to_i64(step)?;
        }
    }
    Ok(())
}

/// A trial's `trial_user_attributes` rows: the typed side-tables, flattened by
/// the journal's own [`super::super::trial_user_attrs`] mapping, `value_json` = `json.dumps`.
fn write_trial_user_attrs(
    rows: &mut ChildRows<'_>,
    trial_id: i64,
    config: &StudyConfig,
    export: &ExportTrial<'_>,
) -> Result<()> {
    for (key, value) in super::super::trial_user_attrs(config, export) {
        let id = rows.next_id();
        let value_json = value.to_line();
        rows.stmt
            .execute(params![id, trial_id, key, value_json])
            .map_err(|err| sql("inserting a trial user attribute", &err))?;
    }
    Ok(())
}

/// A trial's `trial_system_attributes` rows: Optuna's canonical constraints,
/// as the journal writes them.
fn write_trial_system_attrs(
    rows: &mut ChildRows<'_>,
    trial_id: i64,
    trial: &FrozenTrial,
) -> Result<()> {
    for (key, value) in super::super::trial_system_attrs(trial) {
        let id = rows.next_id();
        rows.stmt
            .execute(params![id, trial_id, key, value.to_line()])
            .map_err(|err| sql("inserting a trial system attribute", &err))?;
    }
    Ok(())
}

/// Wraps a `rusqlite` failure as the crate's storage error.
pub(super) fn sql(what: &str, err: &rusqlite::Error) -> Error {
    Error::Storage(format!("optuna rdb export: {what}: {err}"))
}
