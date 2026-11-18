//! The Optuna 5.0.0 RDB schema and the version stamps its loader checks.

use atune_core::error::Result;
use rusqlite::params;

use super::writer;
use rusqlite::Transaction;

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

/// Creates the schema in `tx` and stamps the versions Optuna reads back.
pub(super) fn create(tx: &Transaction<'_>) -> Result<()> {
    tx.execute_batch(SCHEMA)
        .map_err(|err| writer::sql("creating the schema", &err))?;

    // The version stamps Optuna's loader checks before deciding not to migrate.
    tx.execute(
        "INSERT INTO version_info (version_info_id, schema_version, library_version) \
         VALUES (1, ?1, ?2)",
        params![OPTUNA_SCHEMA_VERSION, OPTUNA_LIBRARY_VERSION],
    )
    .map_err(|err| writer::sql("stamping version_info", &err))?;
    tx.execute(
        "INSERT INTO alembic_version (version_num) VALUES (?1)",
        params![OPTUNA_ALEMBIC_VERSION],
    )
    .map_err(|err| writer::sql("stamping alembic_version", &err))?;
    Ok(())
}
