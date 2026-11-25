//! The on-disk schema, its version, and the forward-migration ladder.
//!
//! The version lives in **two** places on purpose. `PRAGMA user_version` is the
//! machine-readable one — it is a single 32-bit word in the database header, so
//! it can be read without knowing anything about the tables, which is exactly
//! what [`SqliteStorage::schema_version`](super::SqliteStorage::schema_version)
//! needs in order to refuse a file it does not understand. The `atune_meta`
//! table mirrors it for a human with a `sqlite3` prompt, together with the
//! `atune` version that created the file.
//!
//! # Migrating
//!
//! [`MIGRATIONS`] is a ladder: entry *n* takes a database at version *n − 1* to
//! version *n*, and a fresh file starts at version `0` (`SQLite`'s default
//! `user_version`), so creating a database and upgrading one are the same code
//! path. Adding a version means appending one entry — never editing an existing
//! one, because an existing entry has already run on somebody's file.
//!
//! Version `0` means "fresh" only when the file also holds no tables: a
//! version-0 file with tables is another program's database and is refused
//! See [`refuse_foreign`].

use super::encode;
use atune_core::error::{Error, Result};
use atune_core::id::{TrialId, WorkerId};
use atune_core::storage::{FinalizationIntent, OutboxEffect, OutboxEffectKey, OutboxKey};
use core::fmt::Display;
use rusqlite::{Connection, Transaction, TransactionBehavior};
use serde_json::Value;

/// The schema version this build writes and understands.
///
/// A database stamped with a **higher** version is refused by
/// [`SqliteStorage::try_new`](super::SqliteStorage::try_new) rather than misread; a
/// lower one is migrated forward in place.
pub const SCHEMA_VERSION: u32 = 8;

/// Version 1 — the initial schema.
///
/// Notes that are load-bearing rather than stylistic:
///
/// - every table is `STRICT`, so a float can never be silently stored as text
///   and an id can never be silently stored as a blob;
/// - `u64` values (ids, ordinals, millisecond stamps, `step`) are stored in
///   `SQLite`'s *signed* 64-bit `INTEGER` with the same bit pattern. Every value
///   a real study produces is far below `2^63` and reads identically in SQL;
/// - a float is `REAL` — an IEEE-754 double, bit-exact — except for the two
///   values a `REAL` column provably cannot hold (see [`super::encode`]), which
///   move to the companion `*_tag` column;
/// - `trial.parent` deliberately carries **no** foreign key: a fork reference
///   is recorded verbatim and never resolved (`Storage::create_trial`).
const V1: &str = "
CREATE TABLE atune_meta (
    key   TEXT NOT NULL PRIMARY KEY,
    value TEXT NOT NULL
) STRICT;

CREATE TABLE study (
    id          INTEGER PRIMARY KEY,
    name        TEXT    NOT NULL,
    seed        INTEGER NOT NULL,
    directions  TEXT    NOT NULL,
    objectives  INTEGER NOT NULL,
    config      TEXT    NOT NULL,
    next_number INTEGER NOT NULL,
    seq         INTEGER NOT NULL
) STRICT;

CREATE TABLE trial (
    id                 INTEGER PRIMARY KEY,
    study              INTEGER NOT NULL REFERENCES study(id),
    number             INTEGER NOT NULL,
    state              TEXT    NOT NULL,
    seq                INTEGER NOT NULL,
    created_at_millis  INTEGER NOT NULL,
    finished_at_millis INTEGER,
    heartbeat_millis   INTEGER,
    retries            INTEGER NOT NULL DEFAULT 0,
    error              TEXT,
    worker             INTEGER,
    parent             INTEGER,
    UNIQUE (study, number)
) STRICT;

CREATE INDEX trial_by_study_seq ON trial (study, seq);

CREATE TABLE trial_param (
    trial     INTEGER NOT NULL REFERENCES trial(id),
    name      TEXT    NOT NULL,
    kind      TEXT    NOT NULL,
    num       REAL,
    num_tag   TEXT,
    int_value INTEGER,
    label     TEXT,
    dist      TEXT,
    PRIMARY KEY (trial, name)
) STRICT;

CREATE TABLE trial_value (
    trial INTEGER NOT NULL REFERENCES trial(id),
    idx   INTEGER NOT NULL,
    value REAL,
    tag   TEXT,
    PRIMARY KEY (trial, idx),
    CHECK ((value IS NULL) <> (tag IS NULL))
) STRICT;

CREATE TABLE trial_report (
    trial INTEGER NOT NULL REFERENCES trial(id),
    ord   INTEGER NOT NULL,
    step  INTEGER NOT NULL,
    PRIMARY KEY (trial, ord)
) STRICT;

-- `Storage::report` looks a step up on every call to decide whether it
-- overwrites an entry or appends one. Without this index that lookup is a scan
-- of the trial's whole report table, so writing a learning curve of n points
-- costs O(n^2) — and an RL learning curve is exactly the long case. UNIQUE
-- rather than a plain index because it is also the invariant: a step appears at
-- most once per trial.
CREATE UNIQUE INDEX trial_report_by_step ON trial_report (trial, step);

CREATE TABLE trial_report_value (
    trial INTEGER NOT NULL,
    ord   INTEGER NOT NULL,
    idx   INTEGER NOT NULL,
    value REAL,
    tag   TEXT,
    PRIMARY KEY (trial, ord, idx),
    CHECK ((value IS NULL) <> (tag IS NULL))
) STRICT;

CREATE TABLE study_param (
    study INTEGER NOT NULL REFERENCES study(id),
    name  TEXT    NOT NULL,
    dist  TEXT    NOT NULL,
    PRIMARY KEY (study, name)
) STRICT;

CREATE TABLE state (
    scope   TEXT    NOT NULL,
    owner   INTEGER NOT NULL,
    name    TEXT    NOT NULL,
    kind    TEXT    NOT NULL,
    version INTEGER NOT NULL,
    data    TEXT    NOT NULL,
    PRIMARY KEY (scope, owner, name)
) STRICT;

CREATE VIEW trial_overview AS
SELECT
    t.id                 AS trial,
    t.study              AS study,
    s.name               AS study_name,
    t.number             AS number,
    t.state              AS state,
    v.value              AS value,
    v.tag                AS value_tag,
    t.created_at_millis  AS created_at_millis,
    t.finished_at_millis AS finished_at_millis,
    t.worker             AS worker,
    t.parent             AS parent,
    t.error              AS error
FROM trial t
JOIN study s ON s.id = t.study
LEFT JOIN trial_value v ON v.trial = t.id AND v.idx = 0;
";

/// Version 2 — private trial-lifecycle ownership metadata.
///
/// A row exists only for a trial created through the lifecycle capability.
/// Raw CRUD trials therefore remain raw, while the owner, epoch and heartbeat
/// sequence never reuse the public `trial` columns.  `owner IS NULL` means the
/// lifecycle trial is currently unowned (waiting, paused, or terminal).
const V2: &str = "
CREATE TABLE trial_lifecycle (
    trial         INTEGER NOT NULL PRIMARY KEY REFERENCES trial(id),
    owner         INTEGER,
    epoch         INTEGER NOT NULL,
    heartbeat_seq INTEGER NOT NULL
) STRICT;
";

/// Version 3 — private study-lifecycle metadata.
///
/// The constraint arity is a study invariant, not a property of one trial.
/// Keeping it in its own table makes the addition explicit and leaves the v1
/// study columns with their original meanings.
const V3: &str = "
CREATE TABLE study_lifecycle (
    study            INTEGER NOT NULL PRIMARY KEY REFERENCES study(id),
    constraint_arity INTEGER NOT NULL
) STRICT;
";

/// Version 4 — durable terminal-finalization outbox state.
///
/// The complete intent and replay cursor live in one row so a phase advance,
/// callback seam-state replacement and newly discovered effects commit
/// together. Replacement creation has a second table because the effect key
/// must remain an idempotency key even after the caller crashes between trial
/// creation and receiving the result.
const V4: &str = "
CREATE TABLE outbox (
    trial             INTEGER NOT NULL REFERENCES trial(id),
    epoch             INTEGER NOT NULL,
    phase             TEXT    NOT NULL,
    terminal          TEXT    NOT NULL,
    intent            TEXT    NOT NULL,
    completed_effects TEXT    NOT NULL,
    PRIMARY KEY (trial, epoch)
) STRICT;

CREATE TABLE outbox_replacement (
    trial             INTEGER NOT NULL,
    epoch             INTEGER NOT NULL,
    effect            INTEGER NOT NULL,
    replacement_trial INTEGER NOT NULL REFERENCES trial(id),
    PRIMARY KEY (trial, epoch, effect),
    FOREIGN KEY (trial, epoch) REFERENCES outbox(trial, epoch)
) STRICT;

CREATE INDEX outbox_by_phase ON outbox (phase, trial, epoch);
";

/// Version 5 — staging for the exact terminal owner identity.
///
/// The column is nullable only in this staging schema. It is deliberately not
/// backfilled from `trial.worker`: that column is mutable current-trial state,
/// not proof of the worker that owns an older terminal epoch. V6 either copies
/// an explicit worker or rejects the legacy row.
const V5: &str = "
ALTER TABLE outbox ADD COLUMN worker INTEGER;
";

/// Version 6 — exact terminal owner identity on outbox and replacement rows.
///
/// V4/V5 keyed both tables by `(trial, epoch)`, which is narrower than the
/// core identity. Rebuild both tables so the worker is non-null and part of
/// every primary key, foreign key and lookup index. Legacy rows are copied
/// only when their worker is already explicit. A worker-less replacement is
/// accepted only when its old `(trial, epoch)` parent has exactly one owner;
/// missing or multiple parents fail the transaction instead of being guessed.
/// Before these statements run, [`normalize_v5_completed_effects`] rewrites
/// legacy nested effect keys with an omitted worker to that explicit row owner
/// and rejects every conflicting or malformed nested identity.
const V6: &str = "
DROP INDEX IF EXISTS outbox_by_phase;

ALTER TABLE outbox_replacement RENAME TO outbox_replacement_legacy;
ALTER TABLE outbox RENAME TO outbox_legacy;

CREATE TABLE outbox (
    trial             INTEGER NOT NULL REFERENCES trial(id),
    worker            INTEGER NOT NULL,
    epoch             INTEGER NOT NULL,
    phase             TEXT    NOT NULL,
    terminal          TEXT    NOT NULL,
    intent            TEXT    NOT NULL,
    completed_effects TEXT    NOT NULL,
    PRIMARY KEY (trial, worker, epoch)
) STRICT;

CREATE TABLE outbox_replacement (
    trial             INTEGER NOT NULL,
    worker            INTEGER NOT NULL,
    epoch             INTEGER NOT NULL,
    effect            INTEGER NOT NULL,
    replacement_trial INTEGER NOT NULL REFERENCES trial(id),
    PRIMARY KEY (trial, worker, epoch, effect),
    FOREIGN KEY (trial, worker, epoch)
        REFERENCES outbox(trial, worker, epoch)
) STRICT;

-- A NULL worker is not ownership evidence. Use a named check so the
-- migration error identifies the rejected legacy condition.
CREATE TABLE outbox_legacy_owner_check (
    trial  INTEGER NOT NULL,
    worker INTEGER
        CONSTRAINT legacy_outbox_worker_is_present CHECK (worker IS NOT NULL)
) STRICT;

INSERT INTO outbox_legacy_owner_check(trial, worker)
SELECT trial, worker FROM outbox_legacy;

-- The old replacement key omitted worker. Exactly one old parent is required
-- before that key can be widened to the new triple identity.
CREATE TABLE outbox_replacement_legacy_check (
    trial        INTEGER NOT NULL,
    epoch        INTEGER NOT NULL,
    effect       INTEGER NOT NULL,
    parent_count INTEGER NOT NULL
        CONSTRAINT legacy_outbox_parent_is_unambiguous CHECK (parent_count = 1)
) STRICT;

INSERT INTO outbox_replacement_legacy_check(trial, epoch, effect, parent_count)
SELECT r.trial, r.epoch, r.effect, count(o.trial)
FROM outbox_replacement_legacy AS r
LEFT JOIN outbox_legacy AS o
    ON o.trial = r.trial AND o.epoch = r.epoch
GROUP BY r.trial, r.epoch, r.effect;

INSERT INTO outbox
    (trial, worker, epoch, phase, terminal, intent, completed_effects)
SELECT trial, worker, epoch, phase, terminal, intent, completed_effects
FROM outbox_legacy;

INSERT INTO outbox_replacement
    (trial, worker, epoch, effect, replacement_trial)
SELECT r.trial, o.worker, r.epoch, r.effect, r.replacement_trial
FROM outbox_replacement_legacy AS r
JOIN outbox_legacy AS o
    ON o.trial = r.trial AND o.epoch = r.epoch;

DROP TABLE outbox_replacement_legacy_check;
DROP TABLE outbox_legacy_owner_check;
DROP TABLE outbox_replacement_legacy;
DROP TABLE outbox_legacy;

CREATE INDEX outbox_by_phase ON outbox (phase, trial, worker, epoch);
";

/// Version 7 — portable study/trial user-attribute maps.
///
/// Existing databases receive empty JSON objects. The columns stay non-null so
/// every reader sees one representation and never has to guess whether NULL
/// means old data, no attrs, or corruption. The DDL is emitted conditionally by
/// [`migrate_user_attrs`] because a legacy version stamp can coexist with one
/// or both columns after an interrupted or previously attempted upgrade.
const V7: &str = "
-- user_attrs columns are added conditionally by migrate_user_attrs.
";

/// Version 8 — retained objective vectors for pruned terminals.
///
/// No table changes: `trial_value` already stores objective vectors. The stamp
/// fences out v7 readers/writers, which discard pruned values, before a v8
/// terminal can commit its values and outbox together. The private outbox adds
/// `PrunedWithValueBits`, retaining legacy terminals while encoding pruned floats
/// as IEEE-754 bits (including non-finite values). Existing v7 rows need no
/// rewrite; values lost by earlier builds cannot be recovered by migration.
const V8: &str = "-- Pruned terminals may now own trial_value rows.\n";

/// The migration ladder: `(target version, the statements that reach it)`.
///
/// Entry *n* is applied to a database currently at version *n − 1*. Append,
/// never edit.
const MIGRATIONS: [(u32, &str); 8] = [
    (1, V1),
    (2, V2),
    (3, V3),
    (4, V4),
    (5, V5),
    (6, V6),
    (7, V7),
    (8, V8),
];

fn legacy_completed_effect_error(key: OutboxKey, detail: impl Display) -> Error {
    Error::Storage(format!(
        "sqlite: legacy outbox {}:{}:{} has invalid completed_effects: {detail}",
        key.trial_id(),
        key.worker(),
        key.epoch()
    ))
}

fn require_legacy_replacement_row(
    tx: &Transaction<'_>,
    key: OutboxKey,
    index: usize,
    effect_id: u32,
) -> Result<()> {
    let has_ledger_row: i64 = tx
        .query_row(
            "SELECT EXISTS (
                 SELECT 1 FROM outbox_replacement
                 WHERE trial = ?1 AND epoch = ?2 AND effect = ?3
             )",
            rusqlite::params![
                encode::to_i64(key.trial_id().get()),
                encode::to_i64(key.epoch()),
                i64::from(effect_id),
            ],
            |row| row.get(0),
        )
        .map_err(|err| {
            legacy_completed_effect_error(
                key,
                format!("checking the legacy replacement ledger for entry {index}: {err}"),
            )
        })?;
    if has_ledger_row == 0 {
        return Err(legacy_completed_effect_error(
            key,
            format!(
                "completed replacement effect {effect_id} has no matching legacy \
                 outbox_replacement row"
            ),
        ));
    }
    Ok(())
}

fn legacy_nested_object(
    key: OutboxKey,
    index: usize,
    entry: &Value,
) -> Result<&serde_json::Map<String, Value>> {
    let object = entry.as_object().ok_or_else(|| {
        legacy_completed_effect_error(key, format!("entry {index} is not an object"))
    })?;
    if object.len() != 2 || !object.contains_key("outbox") || !object.contains_key("effect") {
        return Err(legacy_completed_effect_error(
            key,
            format!("entry {index} must contain exactly outbox and effect"),
        ));
    }
    object["outbox"].as_object().ok_or_else(|| {
        legacy_completed_effect_error(key, format!("entry {index} outbox is not an object"))
    })
}

fn validate_legacy_entry_shape(key: OutboxKey, index: usize, entry: &Value) -> Result<bool> {
    let nested = legacy_nested_object(key, index, entry)?;
    let has_worker = nested.contains_key("worker");
    let expected_fields = if has_worker { 3 } else { 2 };
    if nested.len() != expected_fields
        || !nested.contains_key("trial")
        || !nested.contains_key("epoch")
    {
        return Err(legacy_completed_effect_error(
            key,
            format!("entry {index} outbox must contain exactly trial, epoch, and optional worker"),
        ));
    }
    Ok(has_worker)
}

fn decode_legacy_effect_key(
    key: OutboxKey,
    index: usize,
    entry: &Value,
    has_worker: bool,
) -> Result<OutboxEffectKey> {
    let legacy: OutboxEffectKey = serde_json::from_value(entry.clone())
        .map_err(|err| legacy_completed_effect_error(key, format!("entry {index}: {err}")))?;
    let nested = legacy.outbox();
    if nested.trial_id() != key.trial_id() || nested.epoch() != key.epoch() {
        return Err(legacy_completed_effect_error(
            key,
            format!(
                "entry {index} identifies {}:{} instead of {}:{}",
                nested.trial_id(),
                nested.epoch(),
                key.trial_id(),
                key.epoch()
            ),
        ));
    }
    if has_worker && nested.worker() != key.worker() {
        return Err(legacy_completed_effect_error(
            key,
            format!(
                "entry {index} identifies worker {} instead of {}",
                nested.worker(),
                key.worker()
            ),
        ));
    }
    Ok(legacy)
}

fn validate_legacy_intent_effect(
    tx: &Transaction<'_>,
    key: OutboxKey,
    intent: &FinalizationIntent,
    index: usize,
    effect_key: OutboxEffectKey,
) -> Result<()> {
    let intent_effect = intent
        .effects
        .iter()
        .find(|effect| effect.id() == effect_key.effect_id())
        .ok_or_else(|| {
            legacy_completed_effect_error(
                key,
                format!(
                    "entry {index} effect {} is absent from the finalization intent",
                    effect_key.effect_id()
                ),
            )
        })?;
    if matches!(&intent_effect.effect, OutboxEffect::CreateReplacement(_)) {
        require_legacy_replacement_row(tx, key, index, effect_key.effect_id())?;
    }
    Ok(())
}

fn normalize_completed_entry(
    tx: &Transaction<'_>,
    key: OutboxKey,
    intent: &FinalizationIntent,
    index: usize,
    entry: &Value,
) -> Result<OutboxEffectKey> {
    let has_worker = validate_legacy_entry_shape(key, index, entry)?;
    let effect_key = decode_legacy_effect_key(key, index, entry, has_worker)?;
    validate_legacy_intent_effect(tx, key, intent, index, effect_key)?;
    Ok(OutboxEffectKey::new(key, effect_key.effect_id()))
}

fn normalize_completed_effects(
    tx: &Transaction<'_>,
    key: OutboxKey,
    intent_text: &str,
    completed_text: &str,
) -> Result<String> {
    let intent: FinalizationIntent = serde_json::from_str(intent_text)
        .map_err(|err| legacy_completed_effect_error(key, format!("invalid intent: {err}")))?;
    let value: Value = serde_json::from_str(completed_text)
        .map_err(|err| legacy_completed_effect_error(key, err))?;
    let entries = value.as_array().ok_or_else(|| {
        legacy_completed_effect_error(key, "expected a JSON array of effect keys")
    })?;
    let mut normalized = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        normalized.push(normalize_completed_entry(tx, key, &intent, index, entry)?);
    }
    serde_json::to_string(&normalized)
        .map_err(|err| legacy_completed_effect_error(key, format!("normalizing keys: {err}")))
}

/// Canonicalizes V5's nested completed-effect identities before V6 copies the
/// rows. The nullable SQL worker remains the sole ownership evidence: NULL rows
/// are left for V6's named ownership check to reject, never inferred from the
/// mutable trial row.
fn normalize_v5_completed_effects(tx: &Transaction<'_>) -> Result<()> {
    let rows = read_v5_outbox_rows(tx)?;
    let updates = normalized_v5_outbox_updates(tx, rows)?;
    write_v5_outbox_updates(tx, updates)
}

type V5OutboxRow = (i64, Option<i64>, i64, String, String);
type V5OutboxUpdate = (i64, i64, i64, String);

fn read_v5_outbox_rows(tx: &Transaction<'_>) -> Result<Vec<V5OutboxRow>> {
    let mut statement = tx
        .prepare(
            "SELECT trial, worker, epoch, intent, completed_effects
             FROM outbox ORDER BY trial, worker, epoch",
        )
        .map_err(|err| {
            Error::Storage(format!(
                "sqlite: reading V5 outbox rows for completed-effect normalization: {err}"
            ))
        })?;
    statement
        .query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, Option<i64>>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
            ))
        })
        .map_err(|err| {
            Error::Storage(format!(
                "sqlite: selecting V5 outbox rows for completed-effect normalization: {err}"
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|err| {
            Error::Storage(format!(
                "sqlite: decoding V5 outbox rows for completed-effect normalization: {err}"
            ))
        })
}

fn normalized_v5_outbox_updates(
    tx: &Transaction<'_>,
    rows: Vec<V5OutboxRow>,
) -> Result<Vec<V5OutboxUpdate>> {
    let mut updates = Vec::with_capacity(rows.len());
    for (trial, worker, epoch, intent, completed) in rows {
        let Some(worker) = worker else {
            continue;
        };
        let key = OutboxKey::new(
            TrialId::new(encode::to_u64(trial)),
            WorkerId::new(encode::to_u64(worker)),
            encode::to_u64(epoch),
        );
        updates.push((
            trial,
            worker,
            epoch,
            normalize_completed_effects(tx, key, &intent, &completed)?,
        ));
    }
    Ok(updates)
}

fn write_v5_outbox_updates(tx: &Transaction<'_>, updates: Vec<V5OutboxUpdate>) -> Result<()> {
    for (trial, worker, epoch, completed) in updates {
        let changed = tx
            .execute(
                "UPDATE outbox SET completed_effects = ?1
                 WHERE trial = ?2 AND worker = ?3 AND epoch = ?4",
                rusqlite::params![completed, trial, worker, epoch],
            )
            .map_err(|err| {
                Error::Storage(format!(
                    "sqlite: writing normalized V5 completed-effect keys: {err}"
                ))
            })?;
        if changed != 1 {
            return Err(Error::Storage(format!(
                "sqlite: V5 outbox {trial}:{worker}:{epoch} matched {changed} rows while writing \
                 normalized completed-effect keys"
            )));
        }
    }
    Ok(())
}

/// Returns whether one of the fixed schema tables already has `user_attrs`.
fn table_has_user_attrs(tx: &Transaction<'_>, table: &str) -> Result<bool> {
    let mut statement = tx
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(|err| Error::Storage(format!("sqlite: inspecting {table} columns: {err}")))?;
    let mut rows = statement
        .query([])
        .map_err(|err| Error::Storage(format!("sqlite: reading {table} columns: {err}")))?;
    while let Some(row) = rows
        .next()
        .map_err(|err| Error::Storage(format!("sqlite: reading {table} columns: {err}")))?
    {
        let name: String = row
            .get(1)
            .map_err(|err| Error::Storage(format!("sqlite: decoding {table} columns: {err}")))?;
        if name == "user_attrs" {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Adds the V7 columns that are absent, preserving columns from a partial or
/// previously attempted V7 upgrade and defaulting every legacy row to `{}`.
fn migrate_user_attrs(tx: &Transaction<'_>) -> Result<()> {
    for table in ["study", "trial"] {
        if table_has_user_attrs(tx, table)? {
            continue;
        }
        tx.execute(
            &format!("ALTER TABLE {table} ADD COLUMN user_attrs TEXT NOT NULL DEFAULT '{{}}'"),
            [],
        )
        .map_err(|err| Error::Storage(format!("sqlite: adding user_attrs to {table}: {err}")))?;
    }
    Ok(())
}

/// Reads a connection's schema version.
///
/// A fresh database reports `0`, which is `SQLite`'s default and this ladder's
/// "nothing has been created yet".
pub(super) fn version_of(conn: &Connection) -> Result<u32> {
    let raw: i64 = conn
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .map_err(|err| Error::Storage(format!("sqlite: reading the schema version: {err}")))?;
    u32::try_from(raw).map_err(|_| {
        Error::Storage(format!(
            "sqlite: the file's schema version ({raw}) is not a version this build could ever \
             have written (expected 0..={SCHEMA_VERSION}); refusing to guess at its contents"
        ))
    })
}

/// Refuses a schema newer than the reader/writer supports.
///
/// Refusing is the point: a v2 database read through v1's tables would silently
/// produce wrong answers, which is the one outcome a storage backend must never
/// have.
pub(super) fn check_supported_version(found: u32, supported: u32) -> Result<()> {
    if found <= supported {
        return Ok(());
    }
    Err(Error::Storage(format!(
        "sqlite: database schema version {found} is newer than this build understands \
         (version {supported}); upgrade atune rather than risk misreading the study"
    )))
}

/// Refuses a database that is at `user_version` 0 but already holds schema
/// objects — another program's file, not a fresh one.
///
/// `user_version` 0 alone does not mean "empty": it is `SQLite`'s default, and
/// every database atune did not write carries it, an Optuna RDB included. A
/// file atune created never looks like this, because every rung stamps the
/// version in the same transaction that creates its tables. So version 0 plus
/// any object outside `SQLite`'s own `sqlite_*` namespace is foreign data, and
/// it is refused as [`Error::Incompatible`] before anything is written —
/// migrating atune's schema in beside the foreign tables would silently turn
/// the user's file into a hybrid neither program owns.
///
/// One statement reads the version and the objects, so both come from the
/// same snapshot. Read-only: callers run it before the WAL switch, which would
/// otherwise rewrite the file header of a rollback-journal database.
pub(super) fn refuse_foreign(conn: &Connection) -> Result<()> {
    let (version, objects, names): (i64, i64, Option<String>) = conn
        .query_row(
            r"SELECT
                (SELECT user_version FROM pragma_user_version),
                (SELECT count(*) FROM sqlite_master
                    WHERE name NOT LIKE 'sqlite\_%' ESCAPE '\'),
                (SELECT group_concat(name, ', ') FROM (
                    SELECT name FROM sqlite_master
                    WHERE type = 'table' AND name NOT LIKE 'sqlite\_%' ESCAPE '\'
                    ORDER BY name LIMIT 5))",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .map_err(|err| encode::sql("inspecting the database for foreign tables", &err))?;
    if version != 0 || objects == 0 {
        return Ok(());
    }
    let path = conn
        .path()
        .filter(|path| !path.is_empty())
        .unwrap_or(":memory:");
    let names = names.map_or_else(String::new, |names| format!(" (tables: {names})"));
    Err(Error::Incompatible {
        param: "<sqlite database>".into(),
        reason: format!(
            "sqlite {path}: the file carries no atune schema version but already holds \
             {objects} schema object(s){names}, so it belongs to another program (an Optuna \
             RDB, for instance); atune refuses it rather than write its tables beside them. \
             Pass a new `.db` path for an atune study, or move an Optuna study across with \
             `atune import` from an Optuna journal (docs/howto/optuna-interop.md)"
        ),
    })
}

/// Brings a connection up to [`SCHEMA_VERSION`], creating the schema if the
/// database is empty.
///
/// # The version read is *inside* the transaction that acts on it
///
/// It has to be. Reading `PRAGMA user_version` first and then opening a
/// transaction per rung is a TOCTOU race, and it is not a theoretical one: *N*
/// workers launched at once against a study path that does not exist yet all
/// observe version `0`, all decide to build the schema, and every handle but
/// one fails on `CREATE TABLE atune_meta`. Measured before this was fixed:
/// 106 of 200 concurrent first opens.
///
/// So the ladder decision happens under the write lock — `BEGIN IMMEDIATE`, then
/// **re-read** the version, then skip every rung the version already covers. The
/// loser of the race wakes up to a database at [`SCHEMA_VERSION`], finds nothing
/// to do, and commits an empty transaction.
///
/// An up-to-date database takes **no** lock and performs **no** write, which is
/// what lets a `chmod 444` study file be opened at all.
pub(super) fn migrate(conn: &mut Connection) -> Result<()> {
    let found = version_of(conn)?;
    check_supported_version(found, SCHEMA_VERSION)?;
    if found == SCHEMA_VERSION {
        // Nothing to do — and nothing written. Every open after the first takes
        // this path, so reopening a study is a pure read.
        return Ok(());
    }

    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|err| {
            Error::Storage(format!(
                "sqlite: this database is at schema version {found} and must be migrated to \
                 {SCHEMA_VERSION} before it can be opened, but the migration could not take the \
                 write lock: {err}"
            ))
        })?;

    climb_ladder(&tx)?;
    tx.commit()
        .map_err(|err| Error::Storage(format!("sqlite: committing the schema migration: {err}")))
}

/// The part of [`migrate`] that runs under the write lock: re-reads the
/// version, refuses a foreign file, and applies every rung the version does not
/// already cover. Returning an error drops `tx`, which rolls back.
fn climb_ladder(tx: &Transaction<'_>) -> Result<()> {
    // The read the decision is actually made from: between the read in
    // `migrate` and the lock it took, another handle may have built the whole
    // schema.
    let found = version_of(tx)?;
    check_supported_version(found, SCHEMA_VERSION)?;
    // Under the write lock too, so the decision that the file is empty is made
    // from the same read that the ladder acts on.
    refuse_foreign(tx)?;

    let mut applied = false;
    let unapplied_migrations = MIGRATIONS.into_iter().filter(|&(target, _)| target > found);
    for (target, statements) in unapplied_migrations {
        apply_rung(tx, target, statements)?;
        applied = true;
    }

    if applied {
        // Only when a rung actually ran, and only inside its transaction: this
        // used to be an unconditional write on *every* open, which made a
        // read-only study file impossible to open at all.
        tx.execute(
            "INSERT OR IGNORE INTO atune_meta(key, value) VALUES ('created_by', ?1)",
            [concat!("atune ", env!("CARGO_PKG_VERSION"))],
        )
        .map_err(|err| Error::Storage(format!("sqlite: stamping the writer: {err}")))?;
    }
    Ok(())
}

/// Runs one rung of [`MIGRATIONS`] inside the migration's transaction: the
/// rung's data rewrite, its DDL and its version stamp land together or not at
/// all.
fn apply_rung(tx: &Transaction<'_>, target: u32, statements: &str) -> Result<()> {
    let failed = |err: &dyn Display| {
        Error::Storage(format!(
            "sqlite: migrating the schema to version {target}: {err}"
        ))
    };
    match target {
        6 => normalize_v5_completed_effects(tx).map_err(|err| failed(&err))?,
        7 => migrate_user_attrs(tx).map_err(|err| failed(&err))?,
        _ => {}
    }
    // The version bump rides inside the same transaction, so an interrupted
    // upgrade never leaves a half-built schema claiming to be finished.
    tx.execute_batch(&format!("{statements}\nPRAGMA user_version = {target};"))
        .map_err(|err| failed(&err))?;
    tx.execute(
        "INSERT INTO atune_meta(key, value) VALUES ('schema_version', ?1)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        [target.to_string()],
    )
    .map_err(|err| Error::Storage(format!("sqlite: stamping the schema version: {err}")))?;
    Ok(())
}

/// Checks that a connection's schema is exactly the one this build reads,
/// without writing anything.
///
/// The read-only twin of [`migrate`]: a read-only handle may not migrate, so an
/// older database is a clean typed error naming the way out rather than a
/// mysterious "no such table" from the first query.
pub(super) fn check_readable(conn: &Connection) -> Result<()> {
    let found = version_of(conn)?;
    check_supported_version(found, SCHEMA_VERSION)?;
    // A foreign file is not "an older atune database"; telling the reader to
    // reopen it writable would steer them into the refusal `migrate` gives.
    refuse_foreign(conn)?;
    if found < SCHEMA_VERSION {
        return Err(Error::Storage(format!(
            "sqlite: this database is at schema version {found} and must be migrated to \
             {SCHEMA_VERSION} before it can be read, which a read-only handle may not do; \
             open it with `SqliteStorage::try_new` (write access required)"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        decode_legacy_effect_key, legacy_nested_object, read_v5_outbox_rows,
        validate_legacy_entry_shape,
    };
    use atune_core::id::{TrialId, WorkerId};
    use atune_core::storage::{OutboxEffectKey, OutboxKey};
    use rusqlite::Connection;
    use serde_json::json;

    fn legacy_key() -> OutboxKey {
        OutboxKey::new(TrialId::new(1), WorkerId::new(7), 4)
    }

    #[test]
    fn rejects_each_invalid_outer_legacy_key_shape() {
        let key = legacy_key();
        let valid_outbox = json!({ "trial": 1, "epoch": 4 });

        for entry in [
            json!({ "outbox": valid_outbox, "effect": 3, "extra": true }),
            json!({ "outbox": valid_outbox, "extra": true }),
            json!({ "extra": true, "effect": 3 }),
        ] {
            assert!(legacy_nested_object(key, 0, &entry).is_err(), "{entry}");
        }
    }

    #[test]
    fn rejects_each_invalid_nested_legacy_key_shape() {
        let key = legacy_key();

        for entry in [
            json!({ "outbox": { "trial": 1, "epoch": 4, "extra": true }, "effect": 3 }),
            json!({ "outbox": { "epoch": 4, "extra": true }, "effect": 3 }),
            json!({ "outbox": { "trial": 1, "extra": true }, "effect": 3 }),
        ] {
            assert!(
                validate_legacy_entry_shape(key, 0, &entry).is_err(),
                "{entry}"
            );
        }
    }

    #[test]
    fn rejects_each_mismatched_legacy_key_identity() {
        let key = legacy_key();

        for entry in [
            json!({ "outbox": { "trial": 2, "worker": 7, "epoch": 4 }, "effect": 3 }),
            json!({ "outbox": { "trial": 1, "worker": 7, "epoch": 5 }, "effect": 3 }),
        ] {
            assert!(
                decode_legacy_effect_key(key, 0, &entry, true).is_err(),
                "{entry}"
            );
        }

        let entry = json!({ "outbox": { "trial": 1, "worker": 8, "epoch": 4 }, "effect": 3 });
        let decoded: OutboxEffectKey = serde_json::from_value(entry.clone()).unwrap();
        assert_ne!(decoded.outbox().worker(), key.worker());
        assert!(
            decode_legacy_effect_key(key, 0, &entry, true).is_err(),
            "{entry}"
        );
    }

    #[test]
    fn reads_v5_outbox_rows_in_key_order() {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE outbox (
                 trial INTEGER,
                 worker INTEGER,
                 epoch INTEGER,
                 intent TEXT,
                 completed_effects TEXT
             );
             INSERT INTO outbox VALUES
                 (2, NULL, 1, 'intent-2', 'completed-2'),
                 (1, 9, 2, 'intent-1b', 'completed-1b'),
                 (1, 3, 4, 'intent-1a', 'completed-1a');",
        )
        .unwrap();

        let rows = read_v5_outbox_rows(&conn.transaction().unwrap()).unwrap();

        assert_eq!(
            rows,
            vec![
                (
                    1,
                    Some(3),
                    4,
                    "intent-1a".to_owned(),
                    "completed-1a".to_owned()
                ),
                (
                    1,
                    Some(9),
                    2,
                    "intent-1b".to_owned(),
                    "completed-1b".to_owned()
                ),
                (2, None, 1, "intent-2".to_owned(), "completed-2".to_owned()),
            ]
        );
    }

    #[test]
    fn reports_v5_outbox_prepare_failure() {
        let mut conn = Connection::open_in_memory().unwrap();
        let error = read_v5_outbox_rows(&conn.transaction().unwrap()).unwrap_err();

        let message = error.to_string();
        assert!(
            message.contains("sqlite: reading V5 outbox rows for completed-effect normalization"),
            "unexpected preparation error: {message}"
        );
        assert!(message.contains("no such table: outbox"), "{message}");
    }

    #[test]
    fn reports_v5_outbox_row_decode_failure() {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE outbox (
                 trial,
                 worker,
                 epoch,
                 intent,
                 completed_effects
             );
             INSERT INTO outbox VALUES ('not-an-integer', NULL, 1, 'intent', '[]');",
        )
        .unwrap();

        let error = read_v5_outbox_rows(&conn.transaction().unwrap()).unwrap_err();

        let message = error.to_string();
        assert!(
            message.contains("sqlite: decoding V5 outbox rows for completed-effect normalization"),
            "unexpected row decoding error: {message}"
        );
        assert!(message.contains("Invalid column type"), "{message}");
    }
}
