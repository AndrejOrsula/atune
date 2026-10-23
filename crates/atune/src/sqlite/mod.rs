//! The `SQLite` [`Storage`] backend — see [`SqliteStorage`].
//!
//! # Where it lives, and why
//!
//! In the **facade**, behind the `sqlite` feature — not in `atune_core`, for
//! exactly the reason CMA-ES is not: `rusqlite`
//! with the `bundled` feature compiles the `SQLite` amalgamation from C source
//! through `cc`, which is by a wide margin the heaviest edge in the graph and
//! could never build for `wasm32-unknown-unknown`. Keeping it here means
//! `atune_core` never gains a `rusqlite` edge *in any feature combination*, so
//! the wasm gate stays green by construction rather than by inspection.
//!
//! `bundled` is not a convenience: it means a build needs a C compiler but
//! **no system libsqlite3**, so every machine in a cluster runs the identical
//! `SQLite` and a study file cannot become unreadable because a node shipped an
//! older library.
//!
//! # Which backend to reach for
//!
//! | | [`MemStorage`](atune_core::storage::MemStorage) | [`JournalStorage`](atune_core::storage::JournalStorage) | [`SqliteStorage`] |
//! |---|---|---|---|
//! | Survives the process | no | yes | yes |
//! | Many workers | threads | **processes, on a shared filesystem** | **processes, one host** |
//! | Reads | a lock | replay the log | indexed SQL |
//! | Ad-hoc queries | none | `grep` | **`SELECT`** |
//!
//! The journal is the HPC path (a SLURM array against one file on NFS, where a
//! database's locking would be exactly the wrong tool). This is the
//! **many-worker single-host, long-study, tooling-query** path ([choosing
//! one](https://andrejorsula.github.io/atune/latest/concepts/storage/)):
//! reads stay cheap as a study grows past the
//! point where replaying an append-only log does not, and the study is a
//! database anything can query.
//!
//! ```
//! use atune::prelude::*;
//! use atune::storage::SqliteStorage;
//!
//! let storage = SqliteStorage::in_memory()?;
//! let study = storage.create_study(StudyConfig::new("demo").with_seed(7))?;
//! let trial = storage.create_trial(study, None)?;
//!
//! assert!(storage.try_transition(trial.id, TrialState::Waiting, TrialState::Running)?);
//! storage.set_values(trial.id, &[0.25])?;
//! assert!(storage.try_transition(trial.id, TrialState::Running, TrialState::Complete)?);
//!
//! assert_eq!(storage.get_trial(trial.id)?.objective_value(), Some(&[0.25][..]));
//! # Ok::<(), atune::Error>(())
//! ```
//!
//! # The schema, and querying it by hand
//!
//! Tables: `study`, `trial`, `trial_param`, `trial_value`, `trial_report`,
//! `trial_report_value`, `study_param` (the study-wide distribution
//! compatibility gate), `state` (typed [`StateBlob`] side-channels) and
//! `atune_meta`, plus the private lifecycle tables `trial_lifecycle`,
//! `study_lifecycle`, `outbox` and `outbox_replacement` (trial ownership and
//! the terminal-finalization outbox), which are not a query surface. A trial is
//! a row per parameter and a row per objective value
//! rather than one opaque blob, which is the whole point of choosing a database
//! over the journal: the questions a person actually asks are one `SELECT`.
//!
//! ```sql
//! -- the ten best completed trials of a minimizing study
//! SELECT number, value FROM trial_overview
//!   WHERE study_name = 'my-study' AND state = 'complete' AND value IS NOT NULL
//!   ORDER BY value ASC LIMIT 10;
//!
//! -- what a trial was actually evaluated at
//! SELECT name, kind, coalesce(num, int_value, num_tag) AS value, label
//!   FROM trial_param WHERE trial = 42 ORDER BY name;
//!
//! -- the learning curve a scheduler pruned on (first objective)
//! SELECT r.step, coalesce(v.value, v.tag) AS value FROM trial_report r
//!   JOIN trial_report_value v ON v.trial = r.trial AND v.ord = r.ord
//!   WHERE r.trial = 42 AND v.idx = 0 ORDER BY r.ord;
//! ```
//!
//! The `trial_overview` view joins a trial to its study and its first objective
//! value, which is the shape a dashboard wants.
//!
//! **`AND value IS NOT NULL` is not decoration.** A `NULL` `value` means the
//! companion `value_tag` column holds the real number (next section), and
//! `SQLite` sorts `NULL` *first* under `ASC` — so an ordering that does not
//! exclude it reports a diverged `NaN` trial as the study's best. Every query
//! that **orders or compares** `value` must exclude the tagged rows; a query
//! that merely *displays* a value should read `coalesce(value, value_tag)`
//! instead, exactly as the learning-curve query above does. The same holds for
//! `trial_value.value`, `trial_report_value.value` and `trial_param.num`.
//!
//! # Floats
//!
//! A `REAL` column is an IEEE-754 double and round-trips every finite value —
//! and both infinities — **bit for bit**; the tests measure that rather than
//! assume it, over a 20 000-value bit-pattern sweep. Two values a `REAL` column
//! provably cannot carry travel in a companion tag column instead, with the
//! `REAL` left `NULL`:
//!
//! | Value | `value` | `tag` | Why |
//! |---|---|---|---|
//! | anything finite, `±inf` | the number | `NULL` | `REAL` is exact |
//! | `NaN` | `NULL` | `'NaN'` | `SQLite` stores a bound `NaN` as `NULL` |
//! | `-0.0` | `NULL` | `'-0'` | `SQLite`'s store-a-whole-float-as-an-integer optimization drops the sign |
//!
//! This matters because a diverged RL trial reporting `NaN` is a real
//! observation the model must keep (`Storage::report` stores values verbatim),
//! and because the journal once shipped a bug where floats came back 1 ULP off.
//!
//! **What that costs a query.** A `NULL` in a `value`/`num` column is never
//! "no value" — it always means the tag column beside it holds the real one.
//! So `ORDER BY value`, `MIN(value)`, `value < x` and every other *ordering or
//! comparison* must carry `AND value IS NOT NULL`, because `SQLite` sorts
//! `NULL` first under `ASC` and would otherwise crown a `NaN` trial the best of
//! the study. Reading a value for *display* wants `coalesce(value, tag)`.
//!
//! **The one exception**, stated because it is a choice rather than an
//! accident: a `NaN`'s *payload and sign bit* are not preserved — every `NaN`
//! reads back as `f64::NAN`. The journal backend behaves identically (it writes
//! the JSON string `"NaN"`), no atune API can observe a payload, and two
//! interchangeable backends are worth more than a bit pattern nothing reads.
//! Everything that is not a `NaN` round-trips bit for bit.
//!
//! # Concurrency
//!
//! Workers coordinate only through storage, so the two invariants that decide
//! whether that is safe are implemented in SQL rather than in the process:
//!
//! - **Contiguous, race-safe trial numbers.** Every mutation runs inside a
//!   `BEGIN IMMEDIATE` transaction, which takes `SQLite`'s write lock *up front*.
//!   `create_trial` therefore reads `study.next_number`, writes the trial and
//!   bumps the counter with no window in between — there is no application-side
//!   counter and no `AUTOINCREMENT` that could leave a gap. *N* processes
//!   creating *M* trials each observe exactly `0..N*M`, once each.
//! - **A lost race is `Ok(false)`.** `try_transition` ends in a conditional
//!   `UPDATE trial SET state = ? WHERE id = ? AND state = ?`, and the affected
//!   **row count** is the boolean. Exactly one of *N* contenders sees `1`.
//!
//! The connection opens in **WAL** mode (readers never block the writer, which
//! is what makes `atune top` and a dashboard free) with a **5 s
//! `busy_timeout`** ([`SqliteOptions::busy_timeout_millis`]), so a worker that
//! meets the write lock *waits* instead of failing. `SQLITE_BUSY` therefore
//! never surfaces as a lost race; if the timeout is genuinely exceeded it is an
//! [`Error::Storage`], which is what it is.
//!
//! **Opening is itself contended, and that is the case that matters.** The
//! headline shape here is *N* workers launched at once against a study path
//! that does not exist yet, so *N* handles race to create one file. Two things
//! make that safe, and neither is free:
//!
//! - the busy handler is installed **before** any statement that can meet a
//!   lock, and the rollback-journal → WAL conversion — which needs an exclusive
//!   lock and for which `SQLite` does *not* reliably call the busy handler — is
//!   retried by hand against the same deadline, accepting immediately if another
//!   handle got there first;
//! - the migration ladder reads `PRAGMA user_version` **inside** the
//!   `BEGIN IMMEDIATE` transaction that applies it, so of *N* handles that all
//!   saw an empty file, exactly one builds the schema and the rest see the
//!   finished version and do nothing.
//!
//! WAL is a shared-memory protocol and does **not** work over NFS — that is the
//! journal backend's job, and the reason both exist.
//!
//! # Schema versioning
//!
//! The version lives in `PRAGMA user_version` (mirrored into `atune_meta` for a
//! human). [`open`](SqliteStorage::open) migrates an older database forward in
//! place and **refuses** a newer one with a message naming both versions —
//! never a silent misparse, which for a storage backend is the one unacceptable
//! failure. [`SqliteStorage::schema_version`] answers the question without
//! opening the study.
//!
//! An **up-to-date** database is opened with no write at all: the ladder takes
//! no lock, stamps nothing, and does not touch `atune_meta`. That is what lets
//! [`open_read_only`](SqliteStorage::open_read_only) — and, on a `chmod 444`
//! study file, even [`open`](SqliteStorage::open) — read a study the process
//! cannot write, the same way [`JournalStorage::open_read_only`] serves
//! `atune best`/`trials`/`export`. A read-only *directory* is a different
//! matter and remains the journal backend's case: see
//! [`open_read_only`](SqliteStorage::open_read_only) for why `SQLite` itself
//! forbids it.
//!
//! [`JournalStorage::open_read_only`]: atune_core::storage::JournalStorage::open_read_only

mod connection;
mod crud;
mod encode;
mod lifecycle;
mod lifecycle_impl;
mod outbox;
#[cfg(test)]
mod paging_tests;
mod read;
mod schema;
mod snapshot;
#[cfg(test)]
mod tests;

pub use schema::SCHEMA_VERSION;

use atune_core::attrs::{UserAttrs, validate_user_attr_key};
use atune_core::clock::{Clock, SystemClock};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::finalization::{
    FinalizationWriteKind, finalization_scope, is_reserved_finalization_scope,
    plan_finalization_acquire, plan_finalization_release, plan_finalization_renew,
    read_finalization_observation, validate_guarded_access,
};
use atune_core::storage::lifecycle::{LifecyclePlan, LifecycleRequest, plan_lifecycle};
use atune_core::storage::{
    AbandonRequest, AtomicImportStorage, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest,
    FencedMutation, FencedMutationRequest, FinalizationAcquireRequest, FinalizationIntent,
    FinalizationObservation, FinalizationToken, FinalizedStateRequest, ImportBatch,
    ImportBatchResult, LeaseObservation, OutboxAdvanceRequest, OutboxEffect,
    OutboxEffectCompletion, OutboxKey, OutboxPage, OutboxPageRequest, OutboxPhase, OutboxRecord,
    RenewRequest, ReplacementOutcome, ReservationOutcome, ReserveAndCreateRequest, Scope,
    SnapshotRequest, StateBlob, Storage, StorageSnapshot, StudyCatalog, StudyCreateOutcome,
    StudyLoadOutcome, StudySummary, SyncPage, TerminalOutcome, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken, TrialReservation, apply_import_batch,
    replacement_scope,
};
use atune_core::study::{Direction, StudyConfig};
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use connection::{is_read_only_fault, read_only_flags, select_wal, sqlite_backing_paths};
use encode::{
    from_json, no_study, no_trial, overflow, param_columns, scope_key, split_f64, sql,
    state_from_text, to_i64, to_json, to_u64,
};
use lifecycle::{
    abandon_tx, advance_outbox_tx, claim_tx, fenced_mutate_tx, fenced_params, finalization_blob,
    lifecycle_effect_targets, lifecycle_entry, lifecycle_facts, lifecycle_row, lifecycle_seen,
    lifecycle_states, managed_trial_for_scope, next_trial_id, put_constraints, put_param_batch,
    put_report, put_state_row, put_trial_user_attr, reserve_lifecycle_trial_tx,
    terminal_with_intent_tx, token_matches, trial_state_row, validate_finalization_write,
    validate_param_batch,
};
use outbox::{
    find_effect, insert_outbox, list_outbox_page_tx, missing_outbox, outbox_record, update_outbox,
};
use rusqlite::{Connection, OptionalExtension, Savepoint, Transaction, TransactionBehavior};
use snapshot::read_snapshot_tx;
use std::collections::BTreeMap;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

/// How long a worker waits for `SQLite`'s write lock before giving up.
pub const DEFAULT_BUSY_TIMEOUT_MILLIS: u64 = 5_000;

/// The largest busy timeout `SQLite` can be given: it takes a 32-bit
/// millisecond count, so this is `i32::MAX` ms — about 24.8 days.
///
/// [`SqliteOptions::busy_timeout_millis`] clamps to this rather than panicking
/// on the conversion, which is what the underlying binding does.
pub const MAX_BUSY_TIMEOUT_MILLIS: u64 = i32::MAX as u64;

/// Knobs for [`SqliteStorage`].
#[derive(Debug, Clone)]
pub struct SqliteOptions {
    /// This handle's worker identity, stamped onto the trials it owns.
    worker: WorkerId,
    /// The clock `created_at_millis` and `finished_at_millis` come from.
    clock: Arc<dyn Clock>,
    /// How long to wait for the write lock.
    busy_timeout_millis: u64,
}

impl Default for SqliteOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl SqliteOptions {
    /// The defaults: worker `0`, the system clock and a 5 s busy timeout.
    #[must_use]
    pub fn new() -> Self {
        Self {
            worker: WorkerId::new(0),
            clock: Arc::new(SystemClock::new()),
            busy_timeout_millis: DEFAULT_BUSY_TIMEOUT_MILLIS,
        }
    }

    /// Names this handle among the study's workers.
    ///
    /// Two workers sharing a database should not share an id: it is what
    /// [`FrozenTrial::worker`] names, and therefore what tells a human which
    /// process is sitting on a trial that stopped heartbeating.
    #[must_use]
    pub const fn worker(mut self, worker: WorkerId) -> Self {
        self.worker = worker;
        self
    }

    /// Uses `clock` for the two timestamps the [`Storage`] trait has no
    /// parameter for.
    ///
    /// [`heartbeat`](Storage::heartbeat)'s stamp always comes from the caller;
    /// storage never substitutes a reading of its own.
    #[must_use]
    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// How long a worker waits for the write lock before reporting a fault.
    ///
    /// This is what turns lock contention into *waiting* rather than into
    /// spurious failures: with several workers on one host, a `create_trial`
    /// that arrives while another worker holds the write lock blocks here.
    /// Raise it for a heavily contended study; `0` disables the wait and makes
    /// contention an immediate error.
    ///
    /// **Ceiling.** `SQLite` takes the timeout as a 32-bit millisecond count,
    /// so anything above [`MAX_BUSY_TIMEOUT_MILLIS`] (`i32::MAX`, about 24.8
    /// days) is clamped to it rather than rejected or — as the underlying
    /// binding would do — panicking. A study that waits 24 days for a lock has
    /// a different problem.
    #[must_use]
    pub const fn busy_timeout_millis(mut self, millis: u64) -> Self {
        self.busy_timeout_millis = millis;
        self
    }

    /// The busy timeout as a duration `SQLite` can actually accept.
    ///
    /// Clamped to [`MAX_BUSY_TIMEOUT_MILLIS`]: `rusqlite`'s
    /// `Connection::busy_timeout` converts to `i32` with an `expect`, so an
    /// unclamped value would abort the caller's thread from a library path.
    fn busy_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.busy_timeout_millis.min(MAX_BUSY_TIMEOUT_MILLIS))
    }
}

/// A [`Storage`] backend over a single `SQLite` database.
///
/// See the [module documentation](self) for the schema, the float
/// representation, the concurrency model and the migration story.
///
/// # Model
///
/// One connection behind a `Mutex` (a `rusqlite::Connection` is `Send` but not
/// `Sync`), so a handle is shareable across the threads of one process; several
/// *processes* each open their own handle on the same file and coordinate
/// through `SQLite`'s locks. Every mutation is one `BEGIN IMMEDIATE` transaction
/// that validates before it writes, so a rejected call leaves the database
/// exactly as it was — atomicity comes from the transaction, not from care.
#[derive(Debug)]
pub struct SqliteStorage {
    /// Absolute source and fixed sidecar provenance, captured at opening.
    backing_paths: Vec<PathBuf>,
    /// Serializes all operations, including a multi-call import transaction.
    ///
    /// The connection mutex protects one `SQLite` handle. This second mutex
    /// protects the transaction boundary: an import temporarily releases the
    /// connection mutex between savepoints so its isolated view can call the
    /// core interpreter, but no ordinary operation may interleave then.
    operation_gate: Mutex<()>,
    /// The connection. `Mutex` rather than `RwLock` because even a read needs
    /// `&mut Connection` to open its snapshot transaction.
    conn: Mutex<Connection>,
    /// The database's path; `None` for an in-memory database.
    path: Option<PathBuf>,
    /// The knobs this handle was opened with.
    options: SqliteOptions,
    /// Whether the connection was opened `SQLITE_OPEN_READONLY`, in which case
    /// every mutation is refused here rather than by `SQLite`.
    read_only: bool,
}

impl SqliteStorage {
    fn read_only_write_error(&self) -> Error {
        Error::Storage(format!(
            "sqlite {}: this handle was opened read-only and cannot write; \
             reopen it with `SqliteStorage::open`",
            self.path
                .as_deref()
                .unwrap_or_else(|| Path::new(":memory:"))
                .display()
        ))
    }

    /// Opens (creating if necessary) the database at `path`.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file cannot be opened, if its schema version
    /// is **newer** than this build understands (it is refused, never guessed
    /// at), or if migrating it forward fails.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::with_options(path, SqliteOptions::new())
    }

    /// Opens the database at `path` with explicit options.
    ///
    /// # Errors
    ///
    /// As [`open`](SqliteStorage::open).
    pub fn with_options(path: impl AsRef<Path>, options: SqliteOptions) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let conn = Connection::open(&path)
            .map_err(|err| sql(&format!("opening the database at {}", path.display()), &err))?;
        Self::prepare(conn, Some(path), options)
    }

    /// Opens the database at `path` for **read-only** queries.
    ///
    /// This is the path a pure reader — a dashboard, `atune best`, `atune
    /// trials`, anything that only inspects a study — should take, and it is the
    /// twin of [`JournalStorage::open_read_only`]. Unlike
    /// [`open`](SqliteStorage::open) it **neither creates the file nor writes to
    /// it**: no `CREATE`, no journal-mode switch, no migration, so it succeeds on
    /// a `chmod 444` study file.
    ///
    /// # The one thing it cannot do
    ///
    /// Reading a **WAL** database — which every atune study file is — requires
    /// `SQLite` to create the `-shm` shared-memory file, *even for a read-only
    /// connection*. That is a `SQLite` protocol requirement, not an atune
    /// choice: WAL readers and the writer coordinate through that file. So the
    /// enclosing **directory** must be writable even though the database itself
    /// need not be. A study on a genuinely read-only mount is the journal
    /// backend's case, not this one; the failure is reported with that
    /// explanation rather than as a bare "attempt to write a readonly database".
    ///
    /// The returned handle serves every *read* of the [`Storage`] trait —
    /// [`study_config`](Storage::study_config), [`sync`](Storage::sync),
    /// [`get_trial`](Storage::get_trial), [`get_state`](Storage::get_state). A
    /// *mutating* call fails with [`Error::Storage`] naming the handle as
    /// read-only. This is an inherent method, not part of the frozen [`Storage`]
    /// trait.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file does not exist or cannot be read, or if
    /// its schema version is not the one this build reads: a **newer** version
    /// is refused (as [`open`](SqliteStorage::open) refuses it) and an **older**
    /// one is reported as needing a migration this handle may not perform —
    /// reopen it writable.
    ///
    /// [`JournalStorage::open_read_only`]: atune_core::storage::JournalStorage::open_read_only
    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_read_only_with(path, SqliteOptions::new())
    }

    /// Opens the database at `path` read-only with explicit options.
    ///
    /// Only [`busy_timeout_millis`](SqliteOptions::busy_timeout_millis) has any
    /// effect: a read-only handle writes nothing, so it stamps no worker and
    /// reads no clock.
    ///
    /// # Errors
    ///
    /// As [`open_read_only`](SqliteStorage::open_read_only).
    pub fn open_read_only_with(path: impl AsRef<Path>, options: SqliteOptions) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let conn = Connection::open_with_flags(&path, read_only_flags()).map_err(|err| {
            sql(
                &format!("opening the database at {} read-only", path.display()),
                &err,
            )
        })?;
        // The busy handler first, exactly as in `prepare`: a reader still meets
        // the writer's lock, it just never takes one of its own.
        conn.busy_timeout(options.busy_timeout())
            .map_err(|err| sql("setting the busy timeout", &err))?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")
            .map_err(|err| sql("applying the connection pragmas", &err))?;
        // Probe before anything else, so the one obscure failure a read-only
        // open can produce names its cause. See the doc above: a WAL reader
        // still needs `SQLite` to create the `-shm` side file, so an unwritable
        // *directory* fails here — with SQLITE_READONLY from whatever statement
        // ran first, which explains nothing.
        conn.query_row("PRAGMA user_version", [], |row| row.get::<_, i64>(0))
            .map_err(|err| {
                if is_read_only_fault(&err) {
                    Error::Storage(format!(
                        "sqlite: {} could not be opened for reading: a WAL database needs SQLite \
                         to create its `-shm` side file even for a read-only connection, so the \
                         enclosing directory must be writable (a SQLite protocol requirement, not \
                         an atune one); use JournalStorage for a read-only filesystem: {err}",
                        path.display()
                    ))
                } else {
                    sql(&format!("reading {}", path.display()), &err)
                }
            })?;
        // Deliberately no journal-mode switch and no migration: both write.
        schema::check_readable(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            backing_paths: sqlite_backing_paths(Some(&path))?,
            operation_gate: Mutex::new(()),
            path: Some(path),
            options,
            read_only: true,
        })
    }

    /// An ephemeral database that lives only as long as the handle.
    ///
    /// Useful for tests and for a study that wants SQL query shape without a
    /// file. It is a single connection, so it is shareable across threads but
    /// invisible to other processes — and, being memory-backed, it cannot use
    /// WAL (`SQLite` reports the journal mode as `memory`).
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the database cannot be created.
    pub fn in_memory() -> Result<Self> {
        Self::in_memory_with(SqliteOptions::new())
    }

    /// An ephemeral database with explicit options.
    ///
    /// # Errors
    ///
    /// As [`in_memory`](SqliteStorage::in_memory).
    pub fn in_memory_with(options: SqliteOptions) -> Result<Self> {
        let conn = Connection::open_in_memory()
            .map_err(|err| sql("opening an in-memory database", &err))?;
        Self::prepare(conn, None, options)
    }

    /// The schema version stamped on the database at `path`.
    ///
    /// `Ok(None)` if there is no file there. `Ok(Some(0))` means the file
    /// exists but carries no atune schema yet. This is the way to ask "was this
    /// written by a newer atune?" **without** opening the study — which
    /// [`open`](SqliteStorage::open) would refuse to do.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file exists but cannot be opened or read.
    pub fn schema_version(path: impl AsRef<Path>) -> Result<Option<u32>> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok(None);
        }
        // Genuinely read-only, which is what the doc promises: asking a file its
        // version must never create it, migrate it, or need write access to it.
        let conn = Connection::open_with_flags(path, read_only_flags())
            .map_err(|err| sql(&format!("opening {} read-only", path.display()), &err))?;
        schema::version_of(&conn).map(Some)
    }

    /// The database's path, or `None` for an in-memory database.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Whether this handle was opened read-only
    /// ([`open_read_only`](SqliteStorage::open_read_only)), in which case every
    /// mutating [`Storage`] call fails.
    #[must_use]
    pub const fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// This handle's worker identity.
    #[must_use]
    pub const fn worker(&self) -> WorkerId {
        self.options.worker
    }

    /// The journal mode `SQLite` actually settled on (`wal` for a file, `memory`
    /// for an in-memory database).
    ///
    /// Worth asserting in an operational check: WAL is what lets a dashboard
    /// read a study while workers write it.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] on a backend fault.
    pub fn journal_mode(&self) -> Result<String> {
        let _operation = self.operation_lock()?;
        let conn = self.lock()?;
        conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .map_err(|err| sql("reading the journal mode", &err))
    }

    // ------------------------------------------------------------ internals

    /// Applies the pragmas and the migration ladder to a fresh connection.
    fn prepare(conn: Connection, path: Option<PathBuf>, options: SqliteOptions) -> Result<Self> {
        // The busy handler goes on FIRST, before any statement that can meet a
        // lock. It used to be installed after the journal-mode switch, and *N*
        // workers opening one not-yet-existing study then lost most of their
        // opens to an immediate `SQLITE_BUSY` — the backend's own headline use
        // case, broken by two lines being in the wrong order.
        let mut conn = conn;
        conn.busy_timeout(options.busy_timeout())
            .map_err(|err| sql("setting the busy timeout", &err))?;
        // NORMAL is the standard WAL pairing: a commit does not fsync, but the
        // database can only lose the tail of the very last transactions on a
        // *power* loss, never on a process crash — and a killed worker is the
        // failure this backend actually meets. Neither pragma takes a lock.
        conn.execute_batch("PRAGMA synchronous = NORMAL; PRAGMA foreign_keys = ON;")
            .map_err(|err| sql("applying the connection pragmas", &err))?;
        select_wal(&conn, path.as_deref(), options.busy_timeout())?;
        schema::migrate(&mut conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            backing_paths: sqlite_backing_paths(path.as_deref())?,
            operation_gate: Mutex::new(()),
            path,
            options,
            read_only: false,
        })
    }

    /// Takes the connection, reporting poisoning as a storage fault.
    fn lock(&self) -> Result<MutexGuard<'_, Connection>> {
        self.conn.lock().map_err(|_| {
            Error::Storage(format!(
                "sqlite {}: connection lock poisoned",
                self.path
                    .as_deref()
                    .unwrap_or_else(|| Path::new(":memory:"))
                    .display()
            ))
        })
    }

    /// Takes the operation gate, reporting poisoning as a storage fault.
    fn operation_lock(&self) -> Result<MutexGuard<'_, ()>> {
        self.operation_gate.lock().map_err(|_| {
            Error::Storage(format!(
                "sqlite {}: operation lock poisoned",
                self.path
                    .as_deref()
                    .unwrap_or_else(|| Path::new(":memory:"))
                    .display()
            ))
        })
    }

    /// Runs a mutation inside one `BEGIN IMMEDIATE` transaction.
    ///
    /// `IMMEDIATE` takes the write lock at `BEGIN` rather than at the first
    /// write, which is what makes read-then-write sequences (the trial-number
    /// counter, the state check before a transition) atomic against every other
    /// worker. A body that returns `Err` never reaches the commit, so the
    /// transaction rolls back and nothing was written.
    fn write<T>(&self, op: impl FnOnce(&Transaction<'_>) -> Result<T>) -> Result<T> {
        let _operation = self.operation_lock()?;
        if self.read_only {
            return Err(self.read_only_write_error());
        }
        let mut guard = self.lock()?;
        let tx = guard
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| sql("starting a write transaction", &err))?;
        let value = op(&tx)?;
        tx.commit()
            .map_err(|err| sql("committing a write transaction", &err))?;
        Ok(value)
    }

    /// Runs a read inside one deferred transaction, so a snapshot spread over
    /// several tables is consistent.
    fn read<T>(&self, op: impl FnOnce(&Transaction<'_>) -> Result<T>) -> Result<T> {
        let _operation = self.operation_lock()?;
        let mut guard = self.lock()?;
        let tx = guard
            .transaction_with_behavior(TransactionBehavior::Deferred)
            .map_err(|err| sql("starting a read transaction", &err))?;
        let value = op(&tx)?;
        tx.commit()
            .map_err(|err| sql("finishing a read transaction", &err))?;
        Ok(value)
    }

    /// Publishes one fully staged import under one outer `SQLite` transaction.
    ///
    /// The core interpreter intentionally calls a `Storage` object one
    /// operation at a time. `SqliteImportView` turns those calls into
    /// savepoints on this manually opened outer transaction, so every existing
    /// SQL helper remains reusable without ambient thread-local state.
    ///
    /// An error from the final `COMMIT` is [`Error::OutcomeUncertain`]: `SQLite`
    /// may report one after the transaction became durable, so the batch may
    /// have been published.
    fn import_batch_transaction(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
        if self.read_only {
            return Err(self.read_only_write_error());
        }
        let _operation = self.operation_lock()?;
        {
            let guard = self.lock()?;
            guard
                .execute_batch("BEGIN IMMEDIATE")
                .map_err(|err| sql("starting an atomic import transaction", &err))?;
        }
        let transaction = OpenImportTransaction {
            storage: self,
            open: true,
        };

        let result = {
            let view = SqliteImportView { storage: self };
            apply_import_batch(&view, batch)
        };
        #[cfg(test)]
        assert!(
            !tests::PANIC_INSIDE_IMPORT.with(|armed| armed.replace(false)),
            "injected panic inside an atomic import"
        );
        let guard = self.lock()?;
        transaction.disarm();
        match result {
            Ok(value) => match guard.execute_batch("COMMIT") {
                Ok(()) => Ok(value),
                Err(err) => {
                    // A commit error may be reported after SQLite has made
                    // the transaction durable. Rollback is only cleanup for
                    // the still-open case; the caller receives the typed
                    // uncertainty, never an invitation to blindly retry.
                    let _ = guard.execute_batch("ROLLBACK");
                    Err(Error::OutcomeUncertain(format!(
                        "sqlite: atomic import commit failed: {err}"
                    )))
                }
            },
            Err(error) => {
                if let Err(rollback) = guard.execute_batch("ROLLBACK") {
                    return Err(Error::Storage(format!(
                        "sqlite: atomic import failed ({error}); rollback failed ({rollback})"
                    )));
                }
                Err(error)
            }
        }
    }
}

/// Rolls back an atomic import's outer transaction that a panic or an early
/// return left open, so the database write lock is not held for the rest of
/// the connection's life.
///
/// [`SqliteStorage::import_batch_transaction`] disarms it once it holds the
/// connection lock to commit or roll back itself; an armed guard therefore
/// never drops while that lock is held, and the connection mutex, which is
/// not re-entrant, is free when it runs.
struct OpenImportTransaction<'a> {
    storage: &'a SqliteStorage,
    open: bool,
}

impl OpenImportTransaction<'_> {
    fn disarm(mut self) {
        self.open = false;
    }
}

impl Drop for OpenImportTransaction<'_> {
    fn drop(&mut self) {
        if self.open {
            let guard = self
                .storage
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = guard.execute_batch("ROLLBACK");
        }
    }
}

/// A view used only while [`SqliteStorage::import_batch_transaction`] owns
/// the outer transaction gate.
///
/// Each call commits a savepoint, not a database transaction. The view is
/// intentionally narrow: the core import interpreter needs only study
/// creation, study attributes, and the lifecycle capability. Unsupported
/// methods cannot accidentally escape the outer atomic publication boundary.
struct SqliteImportView<'a> {
    storage: &'a SqliteStorage,
}

impl SqliteImportView<'_> {
    fn with_savepoint<T>(&self, op: impl FnOnce(&Savepoint<'_>) -> Result<T>) -> Result<T> {
        let mut guard = self.storage.lock()?;
        let savepoint = guard
            .savepoint()
            .map_err(|err| sql("starting an atomic import savepoint", &err))?;
        let value = op(&savepoint)?;
        savepoint
            .commit()
            .map_err(|err| sql("committing an atomic import savepoint", &err))?;
        Ok(value)
    }
}

fn import_view_unsupported<T>(what: &str) -> Result<T> {
    Err(Error::Unsupported(format!(
        "sqlite atomic import view does not expose {what}"
    )))
}

impl Storage for SqliteImportView<'_> {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        cfg.validate()?;
        self.with_savepoint(|tx| insert_study(tx, &cfg))
    }

    fn study_config(&self, _study: StudyId) -> Result<StudyConfig> {
        import_view_unsupported("study configuration")
    }

    fn create_trial(
        &self,
        _study: StudyId,
        _template: Option<TrialTemplate>,
    ) -> Result<TrialRecord> {
        import_view_unsupported("trial creation")
    }

    fn try_transition(&self, _trial: TrialId, _from: TrialState, _to: TrialState) -> Result<bool> {
        import_view_unsupported("trial transitions")
    }

    fn write_params(
        &self,
        _trial: TrialId,
        _batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        import_view_unsupported("raw parameter writes")
    }

    fn report(&self, _trial: TrialId, _step: u64, _values: &[f64]) -> Result<()> {
        import_view_unsupported("raw reports")
    }

    fn set_values(&self, _trial: TrialId, _values: &[f64]) -> Result<()> {
        import_view_unsupported("raw objective writes")
    }

    fn set_error(&self, _trial: TrialId, _message: &str) -> Result<()> {
        import_view_unsupported("raw trial errors")
    }

    fn heartbeat(&self, _trial: TrialId, _now_millis: u64) -> Result<()> {
        import_view_unsupported("raw heartbeats")
    }

    fn put_state(&self, _scope: Scope, _blob: StateBlob) -> Result<()> {
        import_view_unsupported("raw state writes")
    }

    fn get_state(&self, _scope: Scope) -> Result<Option<StateBlob>> {
        import_view_unsupported("state reads")
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(self)
    }

    fn sync(&self, _study: StudyId, _cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        import_view_unsupported("study synchronization")
    }

    fn get_trial(&self, _trial: TrialId) -> Result<FrozenTrial> {
        import_view_unsupported("trial reads")
    }

    fn set_study_user_attr(
        &self,
        study: StudyId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        self.with_savepoint(|tx| set_study_user_attr_tx(tx, study, key, value))
    }
}

impl TrialLifecycleStorage for SqliteImportView<'_> {
    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        let now = self.storage.options.clock.now_millis();
        self.with_savepoint(|tx| {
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
        let finished_at = self.storage.options.clock.now_millis();
        self.with_savepoint(|tx| abandon_tx(tx, &request, finished_at))
    }

    fn observe(&self, _trial: TrialId) -> Result<LeaseObservation> {
        import_view_unsupported("lease observations")
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        self.with_savepoint(|tx| claim_tx(tx, &request))
    }

    fn renew(&self, _request: RenewRequest) -> Result<LeaseObservation> {
        import_view_unsupported("lease renewal")
    }

    fn fail_stale(&self, _request: FailStaleRequest) -> Result<bool> {
        import_view_unsupported("stale-worker failure")
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        self.with_savepoint(|tx| fenced_mutate_tx(tx, request, None))
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        let finished_at = self.storage.options.clock.now_millis();
        self.with_savepoint(|tx| {
            terminal_with_intent_tx(
                tx,
                finished_at,
                request,
                FinalizationIntent::default(),
                None,
            )
            .map(|_| ())
        })
    }

    fn terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        let finished_at = self.storage.options.clock.now_millis();
        self.with_savepoint(|tx| terminal_with_intent_tx(tx, finished_at, request, intent, None))
    }

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        self.with_savepoint(|tx| advance_outbox_tx(tx, &request, None))
    }
}

impl AtomicImportStorage for SqliteStorage {
    fn import_batch(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
        self.import_batch_transaction(batch)
    }
}

/// A study's mutable bookkeeping, read under the write lock.
struct StudyRow {
    /// The change-log head.
    seq: u64,
    /// The next trial number to hand out.
    next_number: u64,
    /// How many objectives the study declares.
    objectives: usize,
}

/// Reads a study's bookkeeping row.
fn study_row<C: Deref<Target = Connection>>(tx: &C, study: StudyId) -> Result<StudyRow> {
    let (seq, next_number, objectives) = tx
        .query_row(
            "SELECT seq, next_number, objectives FROM study WHERE id = ?1",
            [to_i64(study.get())],
            |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            },
        )
        .optional()
        .map_err(|err| sql("reading a study", &err))?
        .ok_or_else(|| no_study(study))?;
    Ok(StudyRow {
        seq: to_u64(seq),
        next_number: to_u64(next_number),
        objectives: usize::try_from(objectives).map_err(|_| {
            Error::Storage(format!(
                "sqlite: {study} records {objectives} as its objective count"
            ))
        })?,
    })
}

/// Advances a study's change-log head by one, returning the new value.
fn bump_seq<C: Deref<Target = Connection>>(tx: &C, study: StudyId, current: u64) -> Result<u64> {
    let next = current.checked_add(1).ok_or_else(|| overflow("sequence"))?;
    tx.execute(
        "UPDATE study SET seq = ?1 WHERE id = ?2",
        [to_i64(next), to_i64(study.get())],
    )
    .map_err(|err| sql("advancing the study sequence", &err))?;
    Ok(next)
}

/// What a write against a trial needs to know before it may proceed.
struct TrialLock {
    /// The owning study.
    study: StudyId,
    /// The study's bookkeeping row.
    row: StudyRow,
}

/// Loads a trial for writing, refusing a finished one.
///
/// Finished trials are immutable — that is the invariant every write method
/// shares, so it is checked in exactly one place.
fn lock_trial<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    what: &str,
) -> Result<TrialLock> {
    let (study, state): (i64, String) = tx
        .query_row(
            "SELECT study, state FROM trial WHERE id = ?1",
            [to_i64(trial.get())],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()
        .map_err(|err| sql("reading a trial", &err))?
        .ok_or_else(|| no_trial(trial))?;
    let state = state_from_text(&state)?;
    if lifecycle_row(tx, trial)?.is_some() {
        return Err(unsupported(what));
    }
    if state.is_finished() {
        return Err(Error::Conflict(format!(
            "{what}: {trial} is {state:?} and finished trials are immutable"
        )));
    }
    let study = StudyId::new(to_u64(study));
    Ok(TrialLock {
        study,
        row: study_row(tx, study)?,
    })
}

/// Stamps a trial as changed: one new sequence number, one delta.
fn touch<C: Deref<Target = Connection>>(tx: &C, trial: TrialId, lock: &TrialLock) -> Result<()> {
    let seq = bump_seq(tx, lock.study, lock.row.seq)?;
    tx.execute(
        "UPDATE trial SET seq = ?1 WHERE id = ?2",
        [to_i64(seq), to_i64(trial.get())],
    )
    .map_err(|err| sql("stamping a trial", &err))?;
    Ok(())
}

/// Writes a trial's objective values, replacing whatever was there.
fn put_values<C: Deref<Target = Connection>>(tx: &C, trial: TrialId, values: &[f64]) -> Result<()> {
    tx.execute(
        "DELETE FROM trial_value WHERE trial = ?1",
        [to_i64(trial.get())],
    )
    .map_err(|err| sql("clearing objective values", &err))?;
    for (index, value) in values.iter().enumerate() {
        let (real, tag) = split_f64(*value);
        tx.execute(
            "INSERT INTO trial_value(trial, idx, value, tag) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![
                to_i64(trial.get()),
                i64::try_from(index).unwrap_or(i64::MAX),
                real,
                tag
            ],
        )
        .map_err(|err| sql("writing an objective value", &err))?;
    }
    Ok(())
}

/// Writes one parameter row, replacing any previous binding of that name.
fn put_param<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    name: &str,
    value: ParamValue,
    dist: Option<&Distribution>,
) -> Result<()> {
    let (kind, num, num_tag, int_value) = param_columns(&value);
    // A categorical's *label* is what a person reading the table wants; the
    // index alone is meaningless without the distribution beside it.
    let label = match (dist, value) {
        (Some(Distribution::Cat { choices }), ParamValue::Cat(index)) => {
            choices.label(index).map(str::to_owned)
        }
        _ => None,
    };
    let dist = dist
        .map(|dist| to_json(&format!("the distribution of `{name}`"), dist))
        .transpose()?;
    tx.execute(
        "INSERT INTO trial_param(trial, name, kind, num, num_tag, int_value, label, dist)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
         ON CONFLICT(trial, name) DO UPDATE SET
             kind = excluded.kind, num = excluded.num, num_tag = excluded.num_tag,
             int_value = excluded.int_value, label = excluded.label, dist = excluded.dist",
        rusqlite::params![
            to_i64(trial.get()),
            name,
            kind,
            num,
            num_tag,
            int_value,
            label,
            dist
        ],
    )
    .map_err(|err| sql("writing a parameter", &err))?;
    Ok(())
}

/// The study-wide distribution the compatibility gate compares against.
fn recorded_distribution<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    name: &str,
) -> Result<Option<Distribution>> {
    let raw: Option<String> = tx
        .query_row(
            "SELECT dist FROM study_param WHERE study = ?1 AND name = ?2",
            rusqlite::params![to_i64(study.get()), name],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| sql("reading the recorded distribution", &err))?;
    raw.map(|raw| from_json(&format!("the recorded distribution of `{name}`"), &raw))
        .transpose()
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("{what} requires the trial lifecycle capability"))
}

/// Writes one study user attribute inside the caller's transaction.
fn set_study_user_attr_tx<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    key: &str,
    value: serde_json::Value,
) -> Result<()> {
    validate_user_attr_key(key)?;
    let raw: String = tx
        .query_row(
            "SELECT user_attrs FROM study WHERE id = ?1",
            [to_i64(study.get())],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| sql("reading study user attributes", &err))?
        .ok_or_else(|| no_study(study))?;
    let mut attrs: UserAttrs = from_json("study user attributes", &raw)?;
    attrs.insert(key.to_owned(), value);
    let encoded = to_json("study user attributes", &attrs)?;
    tx.execute(
        "UPDATE study SET user_attrs = ?1 WHERE id = ?2",
        rusqlite::params![encoded, to_i64(study.get())],
    )
    .map_err(|err| sql("writing study user attributes", &err))?;
    Ok(())
}

/// Inserts one already-validated study while the caller owns the write lock.
fn insert_study<C: Deref<Target = Connection>>(tx: &C, cfg: &StudyConfig) -> Result<StudyId> {
    let directions = cfg
        .directions()
        .iter()
        .copied()
        .map(Direction::as_str)
        .collect::<Vec<_>>()
        .join(",");
    let objectives = i64::try_from(cfg.directions().len())
        .map_err(|_| Error::InvalidSpace("absurdly many objectives".to_owned()))?;
    let config = to_json("the study configuration", cfg)?;

    tx.execute(
        "INSERT INTO study(name, seed, directions, objectives, config, next_number, seq)
         VALUES (?1, ?2, ?3, ?4, ?5, 0, 0)",
        rusqlite::params![
            cfg.name(),
            to_i64(cfg.seed()),
            directions,
            objectives,
            config
        ],
    )
    .map_err(|err| sql("creating a study", &err))?;
    Ok(StudyId::new(to_u64(tx.last_insert_rowid())))
}
