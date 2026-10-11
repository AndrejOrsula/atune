//! Optuna **RDB-sqlite** interop — the export half of `optuna-compat`'s second
//! format (decisions /).
//!
//! Where [`export_study`](super::export_study) writes Optuna's append-only
//! *journal* file, [`export_study_rdb`] writes Optuna's other on-disk form: the
//! **relational** database that
//! [`optuna.storages.RDBStorage`](https://optuna.readthedocs.io) reads and writes
//! over a `sqlite:///…` URL. That is the store `optuna-dashboard <file.db>` and
//! `optuna.load_study(storage="sqlite:///<file.db>")` open directly — so an atune
//! study drops into the whole Optuna viz/analysis stack with zero atune GUI code,
//! now over the format most Optuna users actually have on disk.
//!
//! ```no_run
//! use atune::optuna_compat;
//! use atune::study::Study;
//! # fn demo(study: &Study) -> Result<(), Box<dyn std::error::Error>> {
//! optuna_compat::export_study_rdb(study, std::path::Path::new("study.db"))?;
//! // $ optuna-dashboard sqlite:///study.db
//! # Ok(())
//! # }
//! ```
//!
//! # The schema is Optuna's, byte-for-byte
//!
//! The 13 tables below are **mirrored from what Optuna 5.0.0 actually writes**,
//! not invented (a hard rule — the DDL was dumped off a
//! real Optuna sqlite study and reproduced here so Optuna's own loader accepts the
//! file):
//!
//! `alembic_version`, `version_info`, `studies`, `study_directions`,
//! `study_user_attributes`, `study_system_attributes`, `trials`, `trial_params`,
//! `trial_values`, `trial_intermediate_values`, `trial_user_attributes`,
//! `trial_system_attributes`, `trial_heartbeats`.
//!
//! Two version stamps are what make Optuna load the file without trying to
//! migrate it: `version_info.schema_version = 12` / `library_version = '5.0.0'`,
//! and `alembic_version.version_num = 'v3.2.0.a'` — again copied from Optuna
//! 5.0.0's own output. Bump these only against a freshly
//! dumped newer Optuna.
//!
//! # The exact mapping
//!
//! Everything load-bearing is **shared with the journal export** rather than
//! re-derived — the two writers cannot drift because they call the same helpers:
//!
//! - **Distributions** — [`distribution_json`](super::mapping::distribution_json)
//!   builds the very string the journal stores, here written verbatim (unescaped)
//!   into `trial_params.distribution_json`.
//! - **A param's internal value** — [`internal_repr`](super::mapping::internal_repr)
//!   is Optuna's `param_value_internal` float: `Float`→identity, `Int`→`as f64`,
//!   `Cat`→choice index, `Bool`→`0.0`/`1.0`. It lands in `trial_params.param_value`.
//! - **Directions / states** — the enum *names* Optuna's RDB stores are derived
//!   from [`direction_code`](super::mapping::direction_code) /
//!   [`state_code`](super::mapping::state_code) so the RDB name, the journal
//!   integer and the `Paused → RUNNING` decision have a single source of truth.
//! - **Study and trial user attrs plus generated `atune:` attrs** — flattened by the *same*
//!   [`study_user_attrs`](super::study_user_attrs) /
//!   [`trial_user_attrs`](super::trial_user_attrs) the journal uses, their JSON
//!   values rendered by the same writer, into `study_user_attributes` /
//!   `trial_user_attributes` (`value_json` is `json.dumps(value)`, so a string
//!   attr is stored quoted). Each replicate's constraint vector stays in its
//!   fan payload; canonical constraints use `trial_system_attributes.constraints`.
//!
//! RDB-specific encodings:
//!
//! - **IDs are 1-based.** `studies.study_id = 1`; `trials.trial_id` counts from 1
//!   globally; `trials.number` is the 0-based per-study ordinal (they coincide for
//!   a single-study file but are kept distinct on purpose). `study_direction_id`,
//!   `param_id`, `trial_value_id`, `trial_intermediate_value_id` and
//!   `trial_user_attribute_id` are 1-based running counters, exactly as Optuna's
//!   ORM allocates them.
//! - **Datetimes** use Optuna's naive UTC RDB shape `YYYY-MM-DD HH:MM:SS.ffffff`:
//!   a **space** separator and six-digit micros; the journal uses `T` and
//!   `+00:00`. A
//!   `0`/absent millis is written `NULL` (an unfinished trial has a `NULL`
//!   `datetime_complete`).
//! - **Non-finite objective/intermediate values travel in a `value_type`
//!   column**, not the float column: `±inf` on both (see [`value_and_type`] /
//!   [`intermediate_value_and_type`]), and `NaN` **only** on intermediates,
//!   through Optuna's native `NAN` variant. A `NaN` *objective* has no Optuna
//!   representation and is handled as a lossy corner (below).
//!
//! # What is *not* written
//!
//! - **`study_system_attributes` is empty.** Trial system attributes carry only
//!   the canonical `constraints` list; foreign sampler state is not exported.
//! - **`trial_heartbeats` is empty** (its table still exists): heartbeats are a
//!   live-worker concern, meaningless in a point-in-time export.
//! - The per-seed **fan**, a failed trial's **error**, retry/worker/parent — all
//!   land in `trial_user_attributes` under `atune:` keys, exactly as the journal
//!   flattens them; nothing atune records is silently dropped.
//!
//! # Lossy corners (recorded, never silent)
//!
//! - **A `NaN` objective is exported as `FAIL`.** Optuna's `trial_values` table
//!   has no `NaN` variant and its loader asserts a `FINITE` value is non-`NULL`,
//!   so a `(NULL, 'FINITE')` row would make the *whole* study unloadable. A trial
//!   whose aggregate objective is `NaN` (a diverged fan) is therefore written
//!   with `state = 'FAIL'` and **no** `trial_values` row — exactly what Optuna's
//!   own `tell` does with a `NaN` objective — and the real state is preserved in
//!   the `atune:original_state` / `atune:objective_not_finite` user attrs (see
//!   [`nan_objective_degrade`]). A `NaN` **intermediate** is not lossy: it uses
//!   Optuna's native `NAN` variant and loads back as `nan`.
use std::path::Path;

use atune_core::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::seed_protocol::ReplicateFan;
use atune_core::study::{Direction, Study, StudyConfig, StudyReader};
use atune_core::trial::{FrozenTrial, TrialState};
use rusqlite::{Connection, params};

use crate::output::OutputPlan;

use super::datetime::millis_to_iso8601;
use super::json::Json;
use super::mapping::{direction_code, distribution_json, internal_repr, state_code};
use super::{
    ExportTrial, study_user_attrs, trial_system_attrs, trial_user_attrs, validate_export_attrs,
};

/// The single study's id in the RDB (Optuna ids are 1-based).
const STUDY_ID: i64 = 1;
/// Optuna 5.0.0's `version_info.schema_version` (read off its own output).
const OPTUNA_SCHEMA_VERSION: i64 = 12;
/// Optuna 5.0.0's `version_info.library_version`.
const OPTUNA_LIBRARY_VERSION: &str = "5.0.0";
/// Optuna 5.0.0's `alembic_version.version_num` (its Alembic migration head).
const OPTUNA_ALEMBIC_VERSION: &str = "v3.2.0.a";

/// The exact Optuna 5.0.0 RDB schema, transcribed from a dumped real study.
///
/// Tables are created referenced-first (so the foreign keys name existing tables)
/// and the two indexes last; the column types, `UNIQUE`/`CHECK` constraints and
/// the quoted reserved word `"key"` are reproduced verbatim from the dump so a
/// `sqlite_master`/`PRAGMA table_info` comparison against Optuna's own file
/// matches. Optuna does **not** enable foreign-key enforcement, and neither does
/// this writer; the `FOREIGN KEY` clauses are schema fidelity, and the data this
/// writer emits is referentially consistent regardless.
const SCHEMA: &str = r#"
CREATE TABLE alembic_version (
	version_num VARCHAR(32) NOT NULL,
	CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num)
);
CREATE TABLE version_info (
	version_info_id INTEGER NOT NULL,
	schema_version INTEGER,
	library_version VARCHAR(256),
	PRIMARY KEY (version_info_id),
	CHECK (version_info_id=1)
);
CREATE TABLE studies (
	study_id INTEGER NOT NULL,
	study_name VARCHAR(512) NOT NULL,
	PRIMARY KEY (study_id)
);
CREATE TABLE study_directions (
	study_direction_id INTEGER NOT NULL,
	direction VARCHAR(8) NOT NULL,
	study_id INTEGER NOT NULL,
	objective INTEGER NOT NULL,
	PRIMARY KEY (study_direction_id),
	UNIQUE (study_id, objective),
	FOREIGN KEY(study_id) REFERENCES studies (study_id)
);
CREATE TABLE study_system_attributes (
	study_system_attribute_id INTEGER NOT NULL,
	study_id INTEGER,
	"key" VARCHAR(512),
	value_json TEXT,
	PRIMARY KEY (study_system_attribute_id),
	UNIQUE (study_id, "key"),
	FOREIGN KEY(study_id) REFERENCES studies (study_id)
);
CREATE TABLE study_user_attributes (
	study_user_attribute_id INTEGER NOT NULL,
	study_id INTEGER,
	"key" VARCHAR(512),
	value_json TEXT,
	PRIMARY KEY (study_user_attribute_id),
	UNIQUE (study_id, "key"),
	FOREIGN KEY(study_id) REFERENCES studies (study_id)
);
CREATE TABLE trials (
	trial_id INTEGER NOT NULL,
	number INTEGER,
	study_id INTEGER,
	state VARCHAR(8) NOT NULL,
	datetime_start DATETIME,
	datetime_complete DATETIME,
	PRIMARY KEY (trial_id),
	FOREIGN KEY(study_id) REFERENCES studies (study_id)
);
CREATE TABLE trial_params (
	param_id INTEGER NOT NULL,
	trial_id INTEGER,
	param_name VARCHAR(512),
	param_value FLOAT,
	distribution_json TEXT,
	PRIMARY KEY (param_id),
	UNIQUE (trial_id, param_name),
	FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
);
CREATE TABLE trial_values (
	trial_value_id INTEGER NOT NULL,
	trial_id INTEGER NOT NULL,
	objective INTEGER NOT NULL,
	value FLOAT,
	value_type VARCHAR(7) NOT NULL,
	PRIMARY KEY (trial_value_id),
	UNIQUE (trial_id, objective),
	FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
);
CREATE TABLE trial_intermediate_values (
	trial_intermediate_value_id INTEGER NOT NULL,
	trial_id INTEGER NOT NULL,
	step INTEGER NOT NULL,
	intermediate_value FLOAT,
	intermediate_value_type VARCHAR(7) NOT NULL,
	PRIMARY KEY (trial_intermediate_value_id),
	UNIQUE (trial_id, step),
	FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
);
CREATE TABLE trial_user_attributes (
	trial_user_attribute_id INTEGER NOT NULL,
	trial_id INTEGER,
	"key" VARCHAR(512),
	value_json TEXT,
	PRIMARY KEY (trial_user_attribute_id),
	UNIQUE (trial_id, "key"),
	FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
);
CREATE TABLE trial_system_attributes (
	trial_system_attribute_id INTEGER NOT NULL,
	trial_id INTEGER,
	"key" VARCHAR(512),
	value_json TEXT,
	PRIMARY KEY (trial_system_attribute_id),
	UNIQUE (trial_id, "key"),
	FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
);
CREATE TABLE trial_heartbeats (
	trial_heartbeat_id INTEGER NOT NULL,
	trial_id INTEGER NOT NULL,
	heartbeat DATETIME NOT NULL,
	PRIMARY KEY (trial_heartbeat_id),
	UNIQUE (trial_id),
	FOREIGN KEY(trial_id) REFERENCES trials (trial_id)
);
CREATE UNIQUE INDEX ix_studies_study_name ON studies (study_name);
CREATE INDEX ix_trials_study_id ON trials (study_id);
"#;

/// Reads a study through its handle and writes it as an Optuna RDB-sqlite file.
///
/// The RDB counterpart of [`export_study`](super::export_study): it takes one
/// canonical hydrated study snapshot for the trials and each trial's per-seed
/// fan, then writes a fresh sqlite database Optuna's `RDBStorage` opens
/// directly. `path` is **replaced** if it exists (the same truncate-on-write
/// contract `--optuna <file>` has), because Optuna's loader expects to own the
/// schema and `CREATE TABLE` would fail against a populated file.
///
/// # Errors
///
/// [`Error::Storage`] on a backend read fault, on any sqlite error while creating
/// the schema or inserting a row, or if an existing file at `path` cannot be
/// replaced; [`Error::NotFound`] if the study or a trial vanished mid-export.
pub fn export_study_rdb(study: &Study, path: &Path) -> Result<()> {
    let config = study.config();
    let user_attrs = study.user_attrs()?;
    let snapshot = study.snapshot()?;
    let view = snapshot.view();

    // `all()` is already ordered by trial number; collect owned snapshots so the
    // fans can be fetched and then borrowed by the writer (mirrors `export_study`).
    let trials: Vec<FrozenTrial> = view.all().cloned().collect();
    let fans: Vec<Option<ReplicateFan>> = trials
        .iter()
        .map(|trial| snapshot.trial_fan(trial.id).cloned())
        .collect();
    let exports: Vec<ExportTrial<'_>> = trials
        .iter()
        .zip(fans.iter())
        .map(|(trial, fan)| ExportTrial::new(trial, fan.as_ref()))
        .collect();

    write_rdb_with_provenance(path, study.backing_paths(), config, &user_attrs, &exports)
}

/// Reads a non-recovering [`StudyReader`] and writes the observer snapshot to
/// an Optuna RDB-sqlite database. The source backend is queried only; the
/// destination is the explicitly requested export file.
///
/// # Errors
///
/// [`Error::Storage`] on a source read fault, or while replacing/writing the
/// destination database.
pub fn export_reader_rdb(reader: &StudyReader, path: &Path) -> Result<()> {
    let config = reader.config();
    let user_attrs = reader.user_attrs()?;
    let snapshot = reader.snapshot();
    let trials: Vec<FrozenTrial> = snapshot.view().all().cloned().collect();
    let fans: Vec<Option<ReplicateFan>> = trials
        .iter()
        .map(|trial| snapshot.trial_fan(trial.id).cloned())
        .collect();
    let exports: Vec<ExportTrial<'_>> = trials
        .iter()
        .zip(fans.iter())
        .map(|(trial, fan)| ExportTrial::new(trial, fan.as_ref()))
        .collect();

    write_rdb_with_provenance(path, reader.backing_paths(), config, &user_attrs, &exports)
}

/// Writes the whole database for a study's `config` and prepared `trials`.
///
/// The storage-free half (a caller that already holds the trials — a test, or a
/// caller assembling them from elsewhere — uses it directly). Everything runs in
/// **one transaction**: either the file is a complete Optuna study or it is not
/// written at all.
#[cfg(test)]
fn write_rdb(
    path: &Path,
    config: &StudyConfig,
    user_attrs: &UserAttrs,
    trials: &[ExportTrial<'_>],
) -> Result<()> {
    write_rdb_with_provenance(path, None, config, user_attrs, trials)
}

/// Validates and stages an RDB export before opening `SQLite` on the temporary
/// path. The connection is closed before the staged artifact is published.
fn write_rdb_with_provenance(
    path: &Path,
    protected: Option<Vec<std::path::PathBuf>>,
    config: &StudyConfig,
    user_attrs: &UserAttrs,
    trials: &[ExportTrial<'_>],
) -> Result<()> {
    validate_export_attrs(user_attrs, trials)?;
    validate_intermediate_steps(trials)?;
    let plan = OutputPlan::new(protected, &[path])?;
    let staged = plan.stage(path)?;

    let mut conn =
        Connection::open(staged.path()).map_err(|err| sql("opening the database", &err))?;
    let tx = conn
        .transaction()
        .map_err(|err| sql("beginning the transaction", &err))?;

    tx.execute_batch(SCHEMA)
        .map_err(|err| sql("creating the schema", &err))?;

    // The version stamps Optuna's loader checks before deciding not to migrate.
    tx.execute(
        "INSERT INTO version_info (version_info_id, schema_version, library_version) \
         VALUES (1, ?1, ?2)",
        params![OPTUNA_SCHEMA_VERSION, OPTUNA_LIBRARY_VERSION],
    )
    .map_err(|err| sql("stamping version_info", &err))?;
    tx.execute(
        "INSERT INTO alembic_version (version_num) VALUES (?1)",
        params![OPTUNA_ALEMBIC_VERSION],
    )
    .map_err(|err| sql("stamping alembic_version", &err))?;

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
        let objective = index_to_i64(index);
        stmt.execute(params![
            objective + 1,
            direction_name(*direction),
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
    for (index, (key, value)) in study_user_attrs(config, user_attrs).into_iter().enumerate() {
        let value_json = value.to_line();
        stmt.execute(params![index_to_i64(index) + 1, STUDY_ID, key, value_json])
            .map_err(|err| sql("inserting a study user attribute", &err))?;
    }
    Ok(())
}

/// Every trial and its child rows (params, values, intermediates, user attrs).
///
/// The five statements are prepared once and reused across trials; they borrow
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
        let trial_id = index_to_i64(index) + 1;
        let started = rdb_datetime(trial.created_at_millis);
        let completed = complete_datetime(trial);
        // A trial whose objective vector contains a `NaN` cannot be a loadable
        // COMPLETE/PRUNED Optuna trial (Optuna's `trial_values` has no `NaN`
        // variant); it is exported as `FAIL` with no value rows, its real state
        // kept in `atune:` attrs — exactly Optuna's own `tell` semantics.
        let degraded = nan_objective_degrade(trial);
        let state = if degraded.is_some() {
            "FAIL"
        } else {
            state_name(trial.state)
        };

        trial_stmt
            .execute(params![
                trial_id,
                trial_number_to_i64(trial.number.get()),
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
        for (key, value) in trial_system_attrs(trial) {
            system_id += 1;
            system_stmt
                .execute(params![system_id, trial_id, key, value.to_line()])
                .map_err(|err| sql("inserting a trial system attribute", &err))?;
        }
        if let Some(original_state) = degraded {
            write_degradation_attrs(&mut user_stmt, &mut user_id, trial_id, original_state)?;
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
        let Some(internal) = internal_repr(dist, param) else {
            continue;
        };
        *next_id += 1;
        let distribution = distribution_json(dist);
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
/// [`nan_objective_degrade`]).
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
        let (value, value_type) = value_and_type(raw);
        stmt.execute(params![
            *next_id,
            trial_id,
            index_to_i64(objective),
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
        let (value, value_type) = intermediate_value_and_type(first);
        stmt.execute(params![
            *next_id,
            trial_id,
            intermediate_step_to_i64(*step)?,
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
                intermediate_step_to_i64(*step)?;
            }
        }
    }
    Ok(())
}

/// A trial's `trial_user_attributes` rows: the typed side-tables, flattened by
/// the journal's own [`trial_user_attrs`] mapping, `value_json` = `json.dumps`.
fn write_trial_user_attrs(
    stmt: &mut rusqlite::Statement<'_>,
    next_id: &mut i64,
    trial_id: i64,
    config: &StudyConfig,
    export: &ExportTrial<'_>,
) -> Result<()> {
    for (key, value) in trial_user_attrs(config, export) {
        *next_id += 1;
        let value_json = value.to_line();
        stmt.execute(params![*next_id, trial_id, key, value_json])
            .map_err(|err| sql("inserting a trial user attribute", &err))?;
    }
    Ok(())
}

/// Records the degradation of a `NaN`-objective trial (exported as `FAIL` by
/// [`nan_objective_degrade`]) in two `atune:` trial user attrs, so the loss of
/// the real state is machine-readable rather than silent: `atune:original_state`
/// (the real `"complete"`/`"pruned"`) and `atune:objective_not_finite` (`true`).
///
/// `value_json` is `json.dumps(value)`, so the string is stored quoted and the
/// boolean as the bare `true` — the same encoding the rest of this writer uses.
fn write_degradation_attrs(
    stmt: &mut rusqlite::Statement<'_>,
    next_id: &mut i64,
    trial_id: i64,
    original_state: &str,
) -> Result<()> {
    let attrs = [
        ("atune:original_state", Json::Str(original_state.to_owned())),
        ("atune:objective_not_finite", Json::Bool(true)),
    ];
    for (key, value) in attrs {
        *next_id += 1;
        let value_json = value.to_line();
        stmt.execute(params![*next_id, trial_id, key, value_json])
            .map_err(|err| sql("inserting a degradation attr", &err))?;
    }
    Ok(())
}

/// Optuna's `StudyDirection` **name** (the RDB stores the name, not the int).
///
/// Derived from [`direction_code`] so the RDB name and the journal integer share
/// one source of truth and cannot drift (`MINIMIZE = 1`, `MAXIMIZE = 2`).
fn direction_name(direction: Direction) -> &'static str {
    match direction_code(direction) {
        1 => "MINIMIZE",
        _ => "MAXIMIZE",
    }
}

/// Optuna's `TrialState` **name** for the RDB `state` column.
///
/// Derived from [`state_code`] so the integer identity — including the
/// `Paused → RUNNING` decision atune makes there — is the single source of truth.
fn state_name(state: TrialState) -> &'static str {
    match state_code(state) {
        1 => "COMPLETE",
        2 => "PRUNED",
        3 => "FAIL",
        4 => "WAITING",
        _ => "RUNNING",
    }
}

/// Splits one **objective** value into Optuna's `(value, value_type)` RDB pair.
///
/// Optuna cannot store `±inf` in the float column, so it moves the sign into a
/// `value_type` string and writes `NULL`:
///
/// | value | `value` | `value_type` |
/// |---|---|---|
/// | `+inf` | `NULL` | `INF_POS` |
/// | `-inf` | `NULL` | `INF_NEG` |
/// | anything finite | the number | `FINITE` |
///
/// **There is no `NaN` arm, and none is needed.** Optuna's `trial_values` table
/// has no `NaN` variant, and its loader asserts a `FINITE` value is non-`NULL`
/// (`TrialValueModel.stored_repr_to_value`) — a `(NULL, 'FINITE')` row makes the
/// *whole* study unloadable. A `NaN` objective (a diverged atune fan) is
/// therefore never written by this encoder: [`write_trials`] detects it via
/// [`nan_objective_degrade`] and exports the trial as `FAIL` with **no**
/// `trial_values` row, exactly as Optuna's own `tell` does with a `NaN`
/// objective. This encoder only ever sees finite or `±inf` values.
fn value_and_type(value: f64) -> (Option<f64>, &'static str) {
    if value.is_infinite() {
        if value.is_sign_positive() {
            (None, "INF_POS")
        } else {
            (None, "INF_NEG")
        }
    } else {
        (Some(value), "FINITE")
    }
}

/// Splits one **intermediate** value into Optuna's
/// `(value, intermediate_value_type)` RDB pair.
///
/// The intermediate table is richer than the objective table: it has a native
/// `NAN` variant, so a `NaN` intermediate is stored **losslessly** (unlike a
/// `NaN` objective, which has no representation — see [`value_and_type`]):
///
/// | value | `value` | `intermediate_value_type` |
/// |---|---|---|
/// | `NaN` | `NULL` | `NAN` |
/// | `+inf` | `NULL` | `INF_POS` |
/// | `-inf` | `NULL` | `INF_NEG` |
/// | anything finite | the number | `FINITE` |
///
/// Mirrors Optuna 5.0.0's
/// `TrialIntermediateValueModel.intermediate_value_to_stored_repr` (its `NAN`
/// variant is `4`), which maps `math.isnan(v)` → `(None, NAN)` and reads it back
/// as `float('nan')`.
fn intermediate_value_and_type(value: f64) -> (Option<f64>, &'static str) {
    if value.is_nan() {
        (None, "NAN")
    } else if value.is_infinite() {
        if value.is_sign_positive() {
            (None, "INF_POS")
        } else {
            (None, "INF_NEG")
        }
    } else {
        (Some(value), "FINITE")
    }
}

/// The real state label of a trial whose objective vector contains a `NaN`, or
/// `None` when the trial exports normally.
///
/// A `NaN` objective cannot be represented in Optuna's `trial_values` table (see
/// [`value_and_type`]); Optuna's own `tell` marks such a trial `FAIL` rather than
/// writing a value. This writer does the same — [`write_trials`] exports the
/// trial as `FAIL` with no value row and records the degradation in
/// `atune:original_state` / `atune:objective_not_finite`. Only `Complete` and
/// `Pruned` trials have an objective vector, so the label is `"complete"` or
/// `"pruned"`.
fn nan_objective_degrade(trial: &FrozenTrial) -> Option<&'static str> {
    let values = trial.objective_value()?;
    if values.iter().any(|value| value.is_nan()) {
        Some(match trial.state {
            TrialState::Pruned => "pruned",
            _ => "complete",
        })
    } else {
        None
    }
}

/// Formats epoch millis as Optuna's RDB datetime, or `NULL` for `0`/absent.
///
/// Optuna's RDB uses a **space** separator (`YYYY-MM-DD HH:MM:SS.ffffff`) where
/// the journal uses `T`; the calendar math is reused from
/// [`millis_to_iso8601`](super::datetime::millis_to_iso8601) with the separator
/// swapped, so there is one datetime implementation. A `0` millis (absent under a
/// frozen test clock) becomes `NULL`, matching an unset Optuna datetime.
fn rdb_datetime(millis: u64) -> Option<String> {
    if millis == 0 {
        None
    } else {
        Some(millis_to_iso8601(millis).replacen('T', " ", 1))
    }
}

/// A finished trial's `datetime_complete`, else `NULL`.
fn complete_datetime(trial: &FrozenTrial) -> Option<String> {
    if trial.state.is_finished() {
        rdb_datetime(trial.finished_at_millis.unwrap_or(0))
    } else {
        None
    }
}

/// A `usize` position as the `i64` a 1-based RDB id column takes.
///
/// Positions (objective/direction/trial ordinals) are far below `i64::MAX`;
/// saturating rather than panicking keeps a pathologically large study from
/// aborting the export.
fn index_to_i64(index: usize) -> i64 {
    i64::try_from(index).unwrap_or(i64::MAX)
}

/// A trial number as the `i64` sqlite stores. Trial numbering is bounded by
/// the number of trials in a realizable study.
fn trial_number_to_i64(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// An intermediate step as the `i64` `SQLite` and Optuna store, refusing values
/// that cannot be represented exactly.
fn intermediate_step_to_i64(step: u64) -> Result<i64> {
    i64::try_from(step).map_err(|_| {
        Error::Storage(format!(
            "optuna rdb export: intermediate step {step} exceeds SQLite INTEGER range"
        ))
    })
}

/// Wraps a `rusqlite` failure as the crate's storage error.
fn sql(what: &str, err: &rusqlite::Error) -> Error {
    Error::Storage(format!("optuna rdb export: {what}: {err}"))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::panic,
    clippy::too_many_lines,
    reason = "tests may panic, compare exact constants, and read back many columns"
)]
mod tests {
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use atune_core::UserAttrs;
    use atune_core::clock::ManualClock;
    use atune_core::space::{Distribution, ParamValue, Scale};
    use atune_core::storage::MemStorage;
    use atune_core::study::{Direction, Study, StudyConfig};
    use atune_core::trial::FrozenTrial;
    use rusqlite::Connection;
    use serde_json::Value;

    use super::{ExportTrial, export_study_rdb, write_rdb};

    /// 2021-01-01T00:00:00Z in millis — a fixed, nonzero clock so datetimes are
    /// deterministic and never `NULL`.
    const FIXED_MILLIS: u64 = 1_609_459_200_000;

    /// A unique temp path per call (no `tempfile` dev-dependency needed here).
    fn temp_db(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("atune_rdb_{tag}_{}_{n}.db", std::process::id()))
    }

    /// A study on a `MemStorage` with a fixed clock (real, nonzero timestamps).
    fn study(cfg: StudyConfig) -> Study {
        let storage = Arc::new(MemStorage::with_clock(Arc::new(ManualClock::new(
            FIXED_MILLIS,
        ))));
        Study::builder().storage(storage).create(cfg).unwrap()
    }

    /// A public Study report path with exactly the requested intermediate steps.
    fn study_with_intermediate_steps(name: &str, steps: &[u64]) -> Study {
        let s = study(
            StudyConfig::new(name)
                .with_directions([Direction::Minimize])
                .unwrap(),
        );
        let mut ctx = s.ask().unwrap().unwrap();
        for &step in steps {
            ctx.report(step, &[0.5]).unwrap();
        }
        s.tell(ctx, 1.0.into()).unwrap();
        s
    }

    /// Builds a single-objective study covering every distribution kind, with a
    /// complete/intermediate trial, a pruned trial and a failed trial.
    fn single_objective() -> Study {
        let s = study(
            StudyConfig::new("rdb-single")
                .with_seed(7)
                .with_directions([Direction::Minimize])
                .unwrap(),
        );
        // #0 complete, all four kinds, an intermediate curve.
        let mut ctx = s.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
        let _ = ctx.suggest_int("units", 1..=512, Scale::Linear).unwrap();
        let _ = ctx.suggest_cat("opt", &["adam", "sgd"]).unwrap();
        let _ = ctx.suggest_bool("norm").unwrap();
        ctx.report(10, &[0.8]).unwrap();
        ctx.report(20, &[0.5]).unwrap();
        s.tell(ctx, 0.42.into()).unwrap();
        // #1 pruned: value is the last intermediate.
        let mut ctx = s.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
        ctx.report(10, &[0.9]).unwrap();
        ctx.report(20, &[0.55]).unwrap();
        s.tell_pruned(ctx).unwrap();
        // #2 failed, with an error.
        let mut ctx = s.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
        s.tell_failed(ctx, "diverged: nan loss").unwrap();
        s
    }

    /// A trial's params as their Optuna *external* representation — categorical by
    /// label, bool as a JSON boolean, numerics as numbers (what Optuna reads back).
    fn external_params(trial: &FrozenTrial) -> Value {
        let mut map = serde_json::Map::new();
        for (name, value) in &trial.params {
            let json = match value {
                ParamValue::F64(v) => serde_json::json!(v),
                ParamValue::I64(v) => serde_json::json!(v),
                ParamValue::Bool(b) => serde_json::json!(b),
                ParamValue::Cat(index) => match trial.distributions.get(name) {
                    Some(Distribution::Cat { choices }) => {
                        serde_json::json!(choices.label(*index).unwrap())
                    }
                    _ => panic!("categorical param without a Cat distribution"),
                },
            };
            map.insert(name.clone(), json);
        }
        Value::Object(map)
    }

    /// A MINIMIZE+MAXIMIZE study with a categorical, an intermediate curve, and a
    /// trial whose two objective values are `+inf` / `-inf`.
    fn multi_objective() -> Study {
        let s = study(
            StudyConfig::new("rdb-multi")
                .with_seed(1)
                .with_directions([Direction::Minimize, Direction::Maximize])
                .unwrap()
                .with_metric_names(["loss", "reward"])
                .unwrap(),
        );
        // #0 complete, categorical param + objective-0 intermediate curve.
        let mut ctx = s.ask().unwrap().unwrap();
        let _ = ctx.suggest_cat("opt", &["adam", "sgd", "rmsprop"]).unwrap();
        ctx.report(10, &[0.3]).unwrap();
        ctx.report(20, &[0.5]).unwrap();
        s.tell(ctx, vec![1.0, 2.0].into()).unwrap();
        // #1 complete, non-finite objectives (+inf on obj0, -inf on obj1).
        let ctx = s.ask().unwrap().unwrap();
        s.tell(ctx, vec![f64::INFINITY, f64::NEG_INFINITY].into())
            .unwrap();
        s
    }

    /// A single-objective study with the two `NaN` shapes: #0 has a `NaN`
    /// **objective** (must export as `FAIL` with no value row), #1 has a finite
    /// objective but a `NaN` **intermediate** on its curve (must use Optuna's
    /// native `NAN` variant while staying `COMPLETE`).
    fn nan_study() -> Study {
        let s = study(
            StudyConfig::new("rdb-nan")
                .with_seed(3)
                .with_directions([Direction::Minimize])
                .unwrap(),
        );
        // #0: a NaN objective — unrepresentable in Optuna's `trial_values`.
        let mut ctx = s.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
        s.tell(ctx, f64::NAN.into()).unwrap();
        // #1: a finite objective, but a NaN intermediate at step 10.
        let mut ctx = s.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
        ctx.report(10, &[f64::NAN]).unwrap();
        ctx.report(20, &[0.5]).unwrap();
        s.tell(ctx, 0.5.into()).unwrap();
        s
    }

    #[test]
    fn rdb_intermediate_step_i64_max_is_preserved() {
        let path = temp_db("step_i64_max");
        let study = study_with_intermediate_steps("step-i64-max", &[i64::MAX as u64]);

        export_study_rdb(&study, &path).unwrap();
        let conn = Connection::open(&path).unwrap();
        let step: i64 = conn
            .query_row("SELECT step FROM trial_intermediate_values", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(step, i64::MAX);

        drop(conn);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rdb_intermediate_steps_above_i64_max_refuse_without_publishing() {
        for (tag, step) in [
            ("step_i64_max_plus_one", i64::MAX as u64 + 1),
            ("step_u64_max", u64::MAX),
        ] {
            let study = study_with_intermediate_steps(tag, &[step]);

            let new_path = temp_db(&format!("{tag}_new"));
            let error = export_study_rdb(&study, &new_path).unwrap_err();
            assert!(
                matches!(&error, atune_core::Error::Storage(reason)
                    if reason.contains("intermediate step")
                        && reason.contains(&step.to_string())),
                "step {step} must return an explicit representability error: {error}"
            );
            assert!(
                !new_path.exists(),
                "step {step} must be refused without creating an output: {error}"
            );

            let existing_path = temp_db(&format!("{tag}_existing"));
            let original = b"preserve existing RDB output";
            std::fs::write(&existing_path, original).unwrap();
            let error = export_study_rdb(&study, &existing_path).unwrap_err();
            assert_eq!(
                std::fs::read(&existing_path).unwrap(),
                original,
                "step {step} refusal must preserve the existing output: {error}"
            );

            let _ = std::fs::remove_file(new_path);
            let _ = std::fs::remove_file(existing_path);
        }
    }

    #[test]
    fn rdb_intermediate_step_clamp_collision_refuses_and_preserves_output() {
        let path = temp_db("step_clamp_collision");
        let original = b"preserve existing RDB output";
        std::fs::write(&path, original).unwrap();
        let study = study_with_intermediate_steps(
            "step-clamp-collision",
            &[i64::MAX as u64, i64::MAX as u64 + 1],
        );

        let error = export_study_rdb(&study, &path).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("intermediate step 9223372036854775808"),
            "collision must be refused as an invalid intermediate step: {error}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), original);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn schema_and_version_stamps_match_optuna() {
        let path = temp_db("schema");
        export_study_rdb(&single_objective(), &path).unwrap();
        let conn = Connection::open(&path).unwrap();

        // Every table Optuna 5.0.0 writes is present.
        let mut tables: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type = 'table'")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        tables.sort();
        for expected in [
            "alembic_version",
            "studies",
            "study_directions",
            "study_system_attributes",
            "study_user_attributes",
            "trial_heartbeats",
            "trial_intermediate_values",
            "trial_params",
            "trial_system_attributes",
            "trial_user_attributes",
            "trial_values",
            "trials",
            "version_info",
        ] {
            assert!(
                tables.contains(&expected.to_owned()),
                "missing table {expected}"
            );
        }

        // The two indexes Optuna declares.
        let indexes: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE 'ix_%'")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert!(indexes.contains(&"ix_studies_study_name".to_owned()));
        assert!(indexes.contains(&"ix_trials_study_id".to_owned()));

        // Key columns of the trials table.
        let cols: Vec<String> = conn
            .prepare("SELECT name FROM pragma_table_info('trials')")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        for expected in [
            "trial_id",
            "number",
            "study_id",
            "state",
            "datetime_start",
            "datetime_complete",
        ] {
            assert!(
                cols.contains(&expected.to_owned()),
                "trials missing column {expected}"
            );
        }

        // The version stamps Optuna checks.
        let (schema_version, library_version): (i64, String) = conn
            .query_row(
                "SELECT schema_version, library_version FROM version_info WHERE version_info_id = 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(schema_version, 12);
        assert_eq!(library_version, "5.0.0");
        let alembic: String = conn
            .query_row("SELECT version_num FROM alembic_version", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(alembic, "v3.2.0.a");

        // studies is 1-based; datetimes use the space separator.
        let (study_id, name): (i64, String) = conn
            .query_row("SELECT study_id, study_name FROM studies", [], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .unwrap();
        assert_eq!(study_id, 1);
        assert_eq!(name, "rdb-single");
        let start: String = conn
            .query_row(
                "SELECT datetime_start FROM trials WHERE number = 0",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(start, "2021-01-01 00:00:00.000000");

        // The pruned trial's value is its last intermediate (Optuna's rule).
        let pruned_value: f64 = conn
            .query_row(
                "SELECT v.value FROM trial_values v JOIN trials t ON t.trial_id = v.trial_id \
                 WHERE t.number = 1 AND v.objective = 0",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(pruned_value, 0.55);
        // States are stored as names.
        let states: Vec<String> = conn
            .prepare("SELECT state FROM trials ORDER BY number")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(states, ["COMPLETE", "PRUNED", "FAIL"]);
        // The failed trial keeps its error under an `atune:` user attr.
        let error: String = conn
            .query_row(
                "SELECT a.value_json FROM trial_user_attributes a \
                 JOIN trials t ON t.trial_id = a.trial_id \
                 WHERE t.number = 2 AND a.\"key\" = 'atune:error'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(error, "\"diverged: nan loss\"");

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn rdb_preserves_user_json_and_rejects_reserved_collisions() {
        let s = study(StudyConfig::new("rdb-attrs"));
        s.set_user_attr(
            "dataset",
            serde_json::json!({"sha": "abc", "folds": [1, 2]}),
        )
        .unwrap();
        let mut ctx = s.ask().unwrap().unwrap();
        ctx.set_user_attr("note", serde_json::json!([true, null, 3]))
            .unwrap();
        s.tell(ctx, 1.0.into()).unwrap();

        let path = temp_db("attrs");
        export_study_rdb(&s, &path).unwrap();
        let conn = Connection::open(&path).unwrap();
        let study_json: String = conn
            .query_row(
                "SELECT value_json FROM study_user_attributes WHERE \"key\" = 'dataset'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let trial_json: String = conn
            .query_row(
                "SELECT value_json FROM trial_user_attributes WHERE \"key\" = 'note'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&study_json).unwrap(),
            serde_json::json!({"sha": "abc", "folds": [1, 2]})
        );
        assert_eq!(
            serde_json::from_str::<Value>(&trial_json).unwrap(),
            serde_json::json!([true, null, 3])
        );
        drop(conn);
        let _ = std::fs::remove_file(path);

        let mut forged = FrozenTrial::new(
            atune_core::id::TrialId::new(1),
            atune_core::id::TrialNumber::new(0),
            atune_core::id::StudyId::new(0),
            0,
        );
        forged
            .user_attrs
            .insert("atune:error".into(), serde_json::json!("spoofed"));
        let path = temp_db("attrs-collision");
        let config = StudyConfig::new("collision");
        let error = write_rdb(
            &path,
            &config,
            &UserAttrs::new(),
            &[ExportTrial::new(&forged, None)],
        )
        .unwrap_err();
        assert!(matches!(error, atune_core::Error::Conflict(_)));
        assert!(
            !path.exists(),
            "validation must happen before destination creation"
        );
    }

    #[test]
    fn invalid_attrs_leave_existing_rdb_output_intact() {
        let path = temp_db("attrs-existing");
        let original = b"keep this database";
        std::fs::write(&path, original).unwrap();

        let mut forged = FrozenTrial::new(
            atune_core::id::TrialId::new(1),
            atune_core::id::TrialNumber::new(0),
            atune_core::id::StudyId::new(0),
            0,
        );
        forged
            .user_attrs
            .insert("atune:invalid".into(), serde_json::json!(true));
        let config = StudyConfig::new("collision-existing");
        let error = write_rdb(
            &path,
            &config,
            &UserAttrs::new(),
            &[ExportTrial::new(&forged, None)],
        )
        .unwrap_err();
        assert!(matches!(error, atune_core::Error::Conflict(_)));
        assert_eq!(std::fs::read(&path).unwrap(), original);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn value_and_enum_encoding() {
        let path = temp_db("encoding");
        export_study_rdb(&multi_objective(), &path).unwrap();
        let conn = Connection::open(&path).unwrap();

        // Directions are stored as names, one row per objective.
        let directions: Vec<(i64, String)> = conn
            .prepare("SELECT objective, direction FROM study_directions ORDER BY objective")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            directions,
            [(0, "MINIMIZE".to_owned()), (1, "MAXIMIZE".to_owned())]
        );

        // A categorical param: internal value = choice index, distribution json
        // is the shared Optuna document.
        let (param_value, dist_json): (f64, String) = conn
            .query_row(
                "SELECT param_value, distribution_json FROM trial_params WHERE param_name = 'opt'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(
            param_value.fract(),
            0.0,
            "categorical internal repr is an index"
        );
        let doc: Value = serde_json::from_str(&dist_json).unwrap();
        assert_eq!(doc["name"], "CategoricalDistribution");
        assert_eq!(
            doc["attributes"]["choices"],
            serde_json::json!(["adam", "sgd", "rmsprop"])
        );

        // Objective-0 intermediate curve.
        let curve: Vec<(i64, f64, String)> = conn
            .prepare(
                "SELECT step, intermediate_value, intermediate_value_type \
                 FROM trial_intermediate_values ORDER BY step",
            )
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            curve,
            [
                (10, 0.3, "FINITE".to_owned()),
                (20, 0.5, "FINITE".to_owned())
            ]
        );

        // The non-finite trial: +inf → (NULL, INF_POS), -inf → (NULL, INF_NEG).
        let nonfinite: Vec<(i64, Option<f64>, String)> = conn
            .prepare(
                "SELECT v.objective, v.value, v.value_type FROM trial_values v \
                 JOIN trials t ON t.trial_id = v.trial_id WHERE t.number = 1 ORDER BY v.objective",
            )
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            nonfinite,
            [
                (0, None, "INF_POS".to_owned()),
                (1, None, "INF_NEG".to_owned())
            ]
        );

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn canonical_constraints_are_system_attrs_and_rdb_times_stay_naive_utc() {
        let study = single_objective();
        let mut ctx = study.ask().unwrap().unwrap();
        ctx.record_constraints(&[-1.5, 0.25]).unwrap();
        study.tell(ctx, 0.1.into()).unwrap();
        let path = temp_db("constraints");
        export_study_rdb(&study, &path).unwrap();
        let conn = Connection::open(&path).unwrap();
        let rows: Vec<(String, String)> = conn
            .prepare("SELECT key, value_json FROM trial_system_attributes ORDER BY trial_id")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(rows, vec![("constraints".into(), "[-1.5,0.25]".into())]);
        let legacy: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM trial_user_attributes WHERE key='atune:constraints'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(legacy, 0);
        assert_eq!(
            super::rdb_datetime(FIXED_MILLIS),
            Some("2021-01-01 00:00:00.000000".into())
        );
        drop(conn);
        std::fs::remove_file(&path).unwrap();
    }

    /// Requires the same pinned interpreter as the CLI round-trip gate.
    fn pinned_python() -> std::ffi::OsString {
        let python = std::env::var_os("ATUNE_OPTUNA_PYTHON").unwrap_or_else(|| "python3".into());
        let output = Command::new(&python)
            .args(["-c", "import optuna; assert optuna.__version__ == '5.0.0', optuna.__version__; print(optuna.__version__)"])
            .output().expect("run pinned Optuna interpreter");
        assert!(
            output.status.success(),
            "Optuna 5.0.0 required: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "5.0.0");
        python
    }

    #[test]
    #[ignore = "requires Optuna 5.0.0 from .github/release/python-interop-requirements.txt; set ATUNE_OPTUNA_PYTHON"]
    fn real_optuna_loads_the_export() {
        let path = temp_db("optuna");
        let study = single_objective();
        export_study_rdb(&study, &path).unwrap();

        // The atune-side truth for trial #0, to spot-check Optuna against.
        let view = study.view().unwrap();
        let trial0 = view.all().find(|t| t.number.get() == 0).unwrap();
        let expected_params = external_params(trial0);

        // Load the file with real Optuna and dump what it read back.
        let script = r#"
import optuna, json, sys, os
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
url = "sqlite:///" + os.path.abspath(sys.argv[1])
study = optuna.load_study(study_name="rdb-single", storage=url)
trials = study.get_trials(deepcopy=False)
def value(t):
    try:
        return t.value
    except Exception:
        return None
spot = next(t for t in trials if t.number == 0)
print(json.dumps({
    "version": optuna.__version__,
    "name": study.study_name,
    "directions": [d.name for d in study.directions],
    "n_trials": len(trials),
    "spot_params": spot.params,
    "spot_value": value(spot),
    "spot_state": spot.state.name,
}))
"#;
        let output = Command::new(pinned_python())
            .arg("-c")
            .arg(script)
            .arg(&path)
            .output()
            .expect("run python3");
        assert!(
            output.status.success(),
            "python failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let dump: Value = serde_json::from_slice(&output.stdout).expect("python JSON");
        eprintln!(
            "optuna {} loaded study {} ({} trials)",
            dump["version"], dump["name"], dump["n_trials"]
        );
        assert_eq!(dump["name"], "rdb-single");
        assert_eq!(dump["directions"], serde_json::json!(["MINIMIZE"]));
        assert_eq!(dump["n_trials"], 3);
        assert_eq!(dump["spot_state"], "COMPLETE");
        assert_eq!(dump["spot_value"], 0.42);
        // Every param round-trips through the RDB by external repr (categorical by
        // label, bool as a Python bool, numerics as numbers).
        assert_eq!(dump["spot_params"], expected_params);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn nan_objective_degrades_to_fail_and_nan_intermediate_uses_native_variant() {
        // FIX A + FIX B regression guard, read off the emitted rows.
        let path = temp_db("nan");
        export_study_rdb(&nan_study(), &path).unwrap();
        let conn = Connection::open(&path).unwrap();

        // FIX A: the NaN-objective trial (#0) is FAIL with no `trial_values` row.
        let state0: String = conn
            .query_row("SELECT state FROM trials WHERE number = 0", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(state0, "FAIL", "a NaN objective must export as FAIL");
        let value_rows: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM trial_values v JOIN trials t ON t.trial_id = v.trial_id \
                 WHERE t.number = 0",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(value_rows, 0, "a NaN objective writes no trial_values row");
        // The degradation is recorded, not silent: the real state + a flag.
        let original: String = conn
            .query_row(
                "SELECT a.value_json FROM trial_user_attributes a \
                 JOIN trials t ON t.trial_id = a.trial_id \
                 WHERE t.number = 0 AND a.\"key\" = 'atune:original_state'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(original, "\"complete\"");
        let flag: String = conn
            .query_row(
                "SELECT a.value_json FROM trial_user_attributes a \
                 JOIN trials t ON t.trial_id = a.trial_id \
                 WHERE t.number = 0 AND a.\"key\" = 'atune:objective_not_finite'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(flag, "true");

        // FIX B: the NaN intermediate (#1, step 10) uses the native NAN variant
        // with a NULL float column; #1 itself stays COMPLETE (finite objective).
        let (value, value_type): (Option<f64>, String) = conn
            .query_row(
                "SELECT i.intermediate_value, i.intermediate_value_type \
                 FROM trial_intermediate_values i JOIN trials t ON t.trial_id = i.trial_id \
                 WHERE t.number = 1 AND i.step = 10",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(value_type, "NAN");
        assert_eq!(
            value, None,
            "a NaN intermediate stores NULL in the float column"
        );
        let state1: String = conn
            .query_row("SELECT state FROM trials WHERE number = 1", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(state1, "COMPLETE");

        std::fs::remove_file(&path).ok();
    }

    #[test]
    #[ignore = "requires Optuna 5.0.0 from .github/release/python-interop-requirements.txt; set ATUNE_OPTUNA_PYTHON"]
    fn real_optuna_loads_the_nan_exports() {
        // The true oracle for FIX A + FIX B: before the fix, `get_trials()` on
        // either NaN export raised `AssertionError` and the whole study was
        // unloadable. Now it must succeed, reading the NaN intermediate as `nan`.
        let path = temp_db("optuna_nan");
        export_study_rdb(&nan_study(), &path).unwrap();

        let script = r#"
import optuna, json, sys, os, math
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
url = "sqlite:///" + os.path.abspath(sys.argv[1])
study = optuna.load_study(study_name="rdb-nan", storage=url)
trials = study.get_trials(deepcopy=False)  # raised AssertionError before the fix
by_num = {t.number: t for t in trials}
t0, t1 = by_num[0], by_num[1]
print(json.dumps({
    "n_trials": len(trials),
    "t0_state": t0.state.name,
    "t0_values_is_none": t0.values is None,
    "t0_original_state": t0.user_attrs.get("atune:original_state"),
    "t0_not_finite": t0.user_attrs.get("atune:objective_not_finite"),
    "t1_state": t1.state.name,
    "t1_inter_10_is_nan": math.isnan(t1.intermediate_values[10]),
}))
"#;
        let output = Command::new(pinned_python())
            .arg("-c")
            .arg(script)
            .arg(&path)
            .output()
            .expect("run python3");
        assert!(
            output.status.success(),
            "python failed (an AssertionError means the loader rejected the export): {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let dump: Value = serde_json::from_slice(&output.stdout).expect("python JSON");
        assert_eq!(dump["n_trials"], 2);
        assert_eq!(dump["t0_state"], "FAIL");
        assert_eq!(dump["t0_values_is_none"], true);
        assert_eq!(dump["t0_original_state"], "complete");
        assert_eq!(dump["t0_not_finite"], true);
        assert_eq!(dump["t1_state"], "COMPLETE");
        assert_eq!(
            dump["t1_inter_10_is_nan"], true,
            "the NaN intermediate must read back as nan"
        );

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn re_export_truncates_and_replaces_an_existing_file() {
        // Exercises the `path.exists()` → `remove_file` truncate branch: a second
        // export to the same path must fully replace the first study, not merge
        // with or fail against it.
        let path = temp_db("reexport");
        export_study_rdb(&single_objective(), &path).unwrap(); // "rdb-single", 3 trials
        assert!(path.exists());
        export_study_rdb(&multi_objective(), &path).unwrap(); // "rdb-multi", 2 trials

        let conn = Connection::open(&path).unwrap();
        // Still a valid Optuna store: the version stamps are present.
        let (schema_version, library_version): (i64, String) = conn
            .query_row(
                "SELECT schema_version, library_version FROM version_info WHERE version_info_id = 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(schema_version, 12);
        assert_eq!(library_version, "5.0.0");
        // The second study fully replaced the first (name + trial count).
        let name: String = conn
            .query_row("SELECT study_name FROM studies", [], |row| row.get(0))
            .unwrap();
        assert_eq!(name, "rdb-multi");
        let n_trials: i64 = conn
            .query_row("SELECT COUNT(*) FROM trials", [], |row| row.get(0))
            .unwrap();
        assert_eq!(
            n_trials, 2,
            "the re-export replaced the 3-trial study with the 2-trial one"
        );

        std::fs::remove_file(&path).ok();
    }
}
