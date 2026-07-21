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

use atune_core::error::{Error, Result};
use rusqlite::{Connection, TransactionBehavior};

/// The schema version this build writes and understands.
///
/// A database stamped with a **higher** version is refused by
/// [`SqliteStorage::open`](super::SqliteStorage::open) rather than misread; a
/// lower one is migrated forward in place.
pub const SCHEMA_VERSION: u32 = 1;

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
const V1: &str = r"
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

/// The migration ladder: `(target version, the statements that reach it)`.
///
/// Entry *n* is applied to a database currently at version *n − 1*. Append,
/// never edit.
const MIGRATIONS: [(u32, &str); 1] = [(SCHEMA_VERSION, V1)];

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

/// "This file was written by a newer atune."
///
/// Refusing is the point: a v2 database read through v1's tables would silently
/// produce wrong answers, which is the one outcome a storage backend must never
/// have.
fn too_new(found: u32) -> Error {
    Error::Storage(format!(
        "sqlite: database schema version {found} is newer than this build understands \
         (version {SCHEMA_VERSION}); upgrade atune rather than risk misreading the study"
    ))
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
    if found > SCHEMA_VERSION {
        return Err(too_new(found));
    }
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

    // The read the decision is actually made from: between the read above and
    // the lock we just took, another handle may have built the whole schema.
    let found = version_of(&tx)?;
    if found > SCHEMA_VERSION {
        return Err(too_new(found));
    }

    let mut applied = false;
    for (target, statements) in MIGRATIONS {
        if target <= found {
            continue;
        }
        // The version bump rides inside the same transaction, so an interrupted
        // upgrade never leaves a half-built schema claiming to be finished.
        tx.execute_batch(&format!("{statements}\nPRAGMA user_version = {target};"))
            .map_err(|err| {
                Error::Storage(format!(
                    "sqlite: migrating the schema to version {target}: {err}"
                ))
            })?;
        tx.execute(
            "INSERT INTO atune_meta(key, value) VALUES ('schema_version', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [target.to_string()],
        )
        .map_err(|err| Error::Storage(format!("sqlite: stamping the schema version: {err}")))?;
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

    tx.commit()
        .map_err(|err| Error::Storage(format!("sqlite: committing the schema migration: {err}")))
}

/// Checks that a connection's schema is exactly the one this build reads,
/// without writing anything.
///
/// The read-only twin of [`migrate`]: a read-only handle may not migrate, so an
/// older database is a clean typed error naming the way out rather than a
/// mysterious "no such table" from the first query.
pub(super) fn check_readable(conn: &Connection) -> Result<()> {
    let found = version_of(conn)?;
    if found > SCHEMA_VERSION {
        return Err(too_new(found));
    }
    if found < SCHEMA_VERSION {
        return Err(Error::Storage(format!(
            "sqlite: this database is at schema version {found} and must be migrated to \
             {SCHEMA_VERSION} before it can be read, which a read-only handle may not do; \
             open it with `SqliteStorage::open` (write access required)"
        )));
    }
    Ok(())
}
