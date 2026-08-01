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
//! `atune_meta`. A trial is a row per parameter and a row per objective value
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
//! and because the journal shipped a bug where floats came back 1 ULP off.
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

mod encode;
mod read;
mod schema;
#[cfg(test)]
mod tests;

pub use schema::SCHEMA_VERSION;

use atune_core::clock::{Clock, SystemClock};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{Cursor, Scope, StateBlob, Storage};
use atune_core::study::StudyConfig;
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use encode::{
    direction_text, from_json, no_study, no_trial, overflow, param_columns, scope_key, split_f64,
    sql, state_from_text, state_text, to_i64, to_json, to_u64,
};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior};
use std::collections::BTreeMap;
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

/// How long to sleep between two attempts at the WAL conversion, at most.
///
/// The retry backs off from 1 ms to this; the cap keeps a handle that lost the
/// race from sitting idle long after the winner finished.
const WAL_RETRY_CAP: std::time::Duration = std::time::Duration::from_millis(20);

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
                    .unwrap_or(Path::new(":memory:"))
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
        if self.read_only {
            return Err(Error::Storage(format!(
                "sqlite {}: this handle was opened read-only and cannot write; \
                 reopen it with `SqliteStorage::open`",
                self.path
                    .as_deref()
                    .unwrap_or(Path::new(":memory:"))
                    .display()
            )));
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
        let mut guard = self.lock()?;
        let tx = guard
            .transaction_with_behavior(TransactionBehavior::Deferred)
            .map_err(|err| sql("starting a read transaction", &err))?;
        let value = op(&tx)?;
        tx.commit()
            .map_err(|err| sql("finishing a read transaction", &err))?;
        Ok(value)
    }
}

/// The flags a read-only connection opens with: no `CREATE`, no write.
fn read_only_flags() -> rusqlite::OpenFlags {
    rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY
        | rusqlite::OpenFlags::SQLITE_OPEN_URI
        | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX
}

/// Whether a `rusqlite` failure is "somebody else holds the lock".
///
/// `SQLITE_BUSY` and `SQLITE_LOCKED` are the same answer at this level: the
/// operation did not happen and retrying it later may work.
fn is_busy(err: &rusqlite::Error) -> bool {
    matches!(
        err,
        rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error {
                code: rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked,
                ..
            },
            _
        )
    )
}

/// Whether a `rusqlite` failure is "this connection may not write".
///
/// `SQLITE_READONLY` and `SQLITE_CANTOPEN` are the two shapes a read-only open
/// of a WAL database in an unwritable directory takes, depending on which side
/// file `SQLite` tried to create first.
fn is_read_only_fault(err: &rusqlite::Error) -> bool {
    matches!(
        err,
        rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error {
                code: rusqlite::ErrorCode::ReadOnly | rusqlite::ErrorCode::CannotOpen,
                ..
            },
            _
        )
    )
}

/// The journal modes that end the WAL negotiation.
///
/// `wal` is the goal; `memory` is what an in-memory database reports and can
/// never leave, so it is settled too rather than a failure.
fn mode_is_settled(mode: &str) -> bool {
    mode.eq_ignore_ascii_case("wal") || mode.eq_ignore_ascii_case("memory")
}

/// Reads the journal mode a connection is currently in.
fn journal_mode_of(conn: &Connection) -> rusqlite::Result<String> {
    conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))
}

/// Puts the connection into WAL, waiting out the handles racing it there.
///
/// Converting a *fresh* file from the default rollback journal to WAL takes an
/// **exclusive** lock, and `SQLite` does not reliably route that acquisition
/// through the busy handler — so `PRAGMA journal_mode = WAL` returns
/// `SQLITE_BUSY` immediately when another handle is mid-conversion, however
/// generous [`SqliteOptions::busy_timeout_millis`] is. Installing the busy
/// handler earlier is necessary but *not* sufficient; the retry below is the
/// other half.
///
/// Three things make it terminate: the mode is read first, so a database
/// already in WAL (every reopen) issues no lock-taking statement at all; a
/// re-read that reports `wal` accepts immediately, because a *different* handle
/// completing the conversion is a success, not a race lost; and a `busy_timeout`
/// of `0` performs exactly one attempt, which is the documented "make contention
/// an immediate error".
fn select_wal(conn: &Connection, path: Option<&Path>, budget: std::time::Duration) -> Result<()> {
    let start = std::time::Instant::now();
    let mut backoff = std::time::Duration::from_millis(1);
    let mut last: Option<rusqlite::Error> = None;

    loop {
        // Already there? Then nothing needs a lock. This is both the reopen
        // fast path and the "somebody else converted it while we waited" exit.
        match journal_mode_of(conn) {
            Ok(mode) if mode_is_settled(&mode) => return Ok(()),
            Ok(_) => {}
            Err(err) if is_busy(&err) => last = Some(err),
            Err(err) => return Err(sql("reading the journal mode", &err)),
        }
        match conn.query_row("PRAGMA journal_mode = WAL", [], |row| {
            row.get::<_, String>(0)
        }) {
            Ok(mode) if mode_is_settled(&mode) => return Ok(()),
            // A mode we did not ask for means the switch silently did not take;
            // treat it exactly like a busy answer and try again.
            Ok(_) => {}
            Err(err) if is_busy(&err) => last = Some(err),
            // "This connection may not write" is terminal, not contention:
            // retrying cannot help, and spinning out the whole budget before
            // reporting "still locked by another handle" would be a lie as well
            // as a stall. It is what a rollback-journal database the process
            // cannot write answers.
            Err(err) if is_read_only_fault(&err) => {
                return Err(Error::Storage(format!(
                    "sqlite: {} is not in WAL mode and this process cannot write it to convert \
                     it, so it cannot be opened for writing; use \
                     `SqliteStorage::open_read_only` to read it: {err}",
                    path.unwrap_or(Path::new(":memory:")).display()
                )));
            }
            Err(err) => return Err(sql("selecting the journal mode", &err)),
        }
        if start.elapsed() >= budget {
            break;
        }
        std::thread::sleep(backoff.min(budget.saturating_sub(start.elapsed())));
        backoff = (backoff * 2).min(WAL_RETRY_CAP);
    }

    // One last look: the winner may have finished inside the final sleep.
    if journal_mode_of(conn).is_ok_and(|mode| mode_is_settled(&mode)) {
        return Ok(());
    }
    Err(Error::Storage(format!(
        "sqlite: selecting the journal mode for {}: still locked by another handle after {} ms{}",
        path.unwrap_or(Path::new(":memory:")).display(),
        budget.as_millis(),
        last.map(|err| format!(" ({err})")).unwrap_or_default()
    )))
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
fn study_row(tx: &Transaction<'_>, study: StudyId) -> Result<StudyRow> {
    tx.query_row(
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
    .ok_or_else(|| no_study(study))
    .and_then(|(seq, next_number, objectives)| {
        Ok(StudyRow {
            seq: to_u64(seq),
            next_number: to_u64(next_number),
            objectives: usize::try_from(objectives).map_err(|_| {
                Error::Storage(format!(
                    "sqlite: {study} records {objectives} as its objective count"
                ))
            })?,
        })
    })
}

/// Advances a study's change-log head by one, returning the new value.
fn bump_seq(tx: &Transaction<'_>, study: StudyId, current: u64) -> Result<u64> {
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
fn lock_trial(tx: &Transaction<'_>, trial: TrialId, what: &str) -> Result<TrialLock> {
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
fn touch(tx: &Transaction<'_>, trial: TrialId, lock: &TrialLock) -> Result<()> {
    let seq = bump_seq(tx, lock.study, lock.row.seq)?;
    tx.execute(
        "UPDATE trial SET seq = ?1 WHERE id = ?2",
        [to_i64(seq), to_i64(trial.get())],
    )
    .map_err(|err| sql("stamping a trial", &err))?;
    Ok(())
}

/// Writes a trial's objective values, replacing whatever was there.
fn put_values(tx: &Transaction<'_>, trial: TrialId, values: &[f64]) -> Result<()> {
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
fn put_param(
    tx: &Transaction<'_>,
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
fn recorded_distribution(
    tx: &Transaction<'_>,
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

impl Storage for SqliteStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        cfg.validate()?;
        let directions = cfg
            .directions()
            .iter()
            .copied()
            .map(direction_text)
            .collect::<Vec<_>>()
            .join(",");
        let objectives = i64::try_from(cfg.directions().len())
            .map_err(|_| Error::InvalidSpace("absurdly many objectives".to_owned()))?;
        let name = cfg.name().to_owned();
        let seed = to_i64(cfg.seed());
        let config = to_json("the study configuration", &cfg)?;

        self.write(|tx| {
            tx.execute(
                "INSERT INTO study(name, seed, directions, objectives, config, next_number, seq)
                 VALUES (?1, ?2, ?3, ?4, ?5, 0, 0)",
                rusqlite::params![name, seed, directions, objectives, config],
            )
            .map_err(|err| sql("creating a study", &err))?;
            Ok(StudyId::new(to_u64(tx.last_insert_rowid())))
        })
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.read(|tx| {
            let raw: String = tx
                .query_row(
                    "SELECT config FROM study WHERE id = ?1",
                    [to_i64(study.get())],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| sql("reading a study configuration", &err))?
                .ok_or_else(|| no_study(study))?;
            from_json("the study configuration", &raw)
        })
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        let now = self.options.clock.now_millis();
        let worker = self.options.worker;
        self.write(|tx| {
            // Read, insert and bump inside one IMMEDIATE transaction: this is
            // the whole race-safe-contiguous-numbering story. No application
            // counter, no AUTOINCREMENT that could leave a gap.
            let row = study_row(tx, study)?;
            let number = row.next_number;
            let next_number = number
                .checked_add(1)
                .ok_or_else(|| overflow("trial number"))?;
            let seq = bump_seq(tx, study, row.seq)?;

            tx.execute(
                "INSERT INTO trial(study, number, state, seq, created_at_millis, worker, parent)
                 VALUES (?1, ?2, 'waiting', ?3, ?4, ?5, ?6)",
                rusqlite::params![
                    to_i64(study.get()),
                    to_i64(number),
                    to_i64(seq),
                    to_i64(now),
                    to_i64(worker.get()),
                    // Recorded verbatim and never resolved: nothing follows the
                    // link, so validating it would only invent a failure mode.
                    template
                        .as_ref()
                        .and_then(|template| template.parent)
                        .map(|parent| to_i64(parent.get())),
                ],
            )
            .map_err(|err| sql("creating a trial", &err))?;
            let id = TrialId::new(to_u64(tx.last_insert_rowid()));

            if let Some(template) = &template {
                // A template's fixed parameters are known before sampling; their
                // distributions are not, so they carry none and do not enter the
                // compatibility gate until a `write_params` supplies them.
                for (name, value) in &template.fixed {
                    put_param(tx, id, name, *value, None)?;
                }
            }
            tx.execute(
                "UPDATE study SET next_number = ?1 WHERE id = ?2",
                [to_i64(next_number), to_i64(study.get())],
            )
            .map_err(|err| sql("advancing the trial counter", &err))?;

            Ok(TrialRecord {
                id,
                number: TrialNumber::new(number),
                study,
                state: TrialState::Waiting,
                created_at_millis: now,
            })
        })
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        let now = self.options.clock.now_millis();
        let worker = self.options.worker;
        self.write(|tx| {
            let (study, current): (i64, String) = tx
                .query_row(
                    "SELECT study, state FROM trial WHERE id = ?1",
                    [to_i64(trial.get())],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()
                .map_err(|err| sql("reading a trial state", &err))?
                .ok_or_else(|| no_trial(trial))?;

            // The current-state check comes FIRST: a caller whose `from` is
            // stale has lost a race, whatever it went on to ask for. Losing a
            // race is normal, so it is `Ok(false)` and never an error.
            if state_from_text(&current)? != from {
                return Ok(false);
            }
            if !from.can_transition_to(to) {
                return Err(Error::Conflict(format!(
                    "{trial}: {from:?} -> {to:?} is not a legal transition"
                )));
            }

            let study = StudyId::new(to_u64(study));
            let row = study_row(tx, study)?;
            let seq = row.seq.checked_add(1).ok_or_else(|| overflow("sequence"))?;
            // The conditional UPDATE is what decides the boolean: its affected
            // row count is 1 for the winner and 0 for everyone who arrived after
            // the state had already moved. The study's own sequence is advanced
            // only *after* that count is known, so a lost race leaves the study
            // exactly as it was — no phantom delta, no cursor movement.
            //
            // The worker stamp is claimed on `-> Running` and nowhere else: a
            // worker failing somebody else's stale trial over must not end up
            // recorded as its owner.
            let changed = tx
                .execute(
                    "UPDATE trial
                       SET state = ?1, seq = ?2,
                           worker = CASE WHEN ?3 THEN ?4 ELSE worker END,
                           finished_at_millis = CASE WHEN ?5 THEN ?6 ELSE finished_at_millis END
                     WHERE id = ?7 AND state = ?8",
                    rusqlite::params![
                        state_text(to),
                        to_i64(seq),
                        to == TrialState::Running,
                        to_i64(worker.get()),
                        to.is_finished(),
                        to_i64(now),
                        to_i64(trial.get()),
                        state_text(from),
                    ],
                )
                .map_err(|err| sql("transitioning a trial", &err))?;
            if changed == 0 {
                // Unreachable while this transaction holds the write lock, and
                // still the honest answer if it ever were not: somebody else
                // moved the trial first.
                return Ok(false);
            }
            bump_seq(tx, study, row.seq)?;
            Ok(true)
        })
    }

    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "write_params")?;

            // ---- validate the whole batch, mutating nothing -----------------
            let mut in_batch: BTreeMap<&str, &Distribution> = BTreeMap::new();
            for (name, dist, value) in batch {
                dist.validate()?;
                let recorded = recorded_distribution(tx, lock.study, name)?;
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

            // ---- commit -----------------------------------------------------
            for (name, dist, value) in batch {
                put_param(tx, trial, name, *value, Some(dist))?;
                tx.execute(
                    "INSERT OR IGNORE INTO study_param(study, name, dist) VALUES (?1, ?2, ?3)",
                    rusqlite::params![
                        to_i64(lock.study.get()),
                        name,
                        to_json(&format!("the distribution of `{name}`"), dist)?
                    ],
                )
                .map_err(|err| sql("recording a distribution", &err))?;
            }
            touch(tx, trial, &lock)
        })
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "report")?;
            let id = to_i64(trial.get());

            // Reports are keyed by step: a repeated step overwrites its entry
            // *in place*, so the vector never grows and an earlier step never
            // moves behind a later one.
            //
            // Both statements below are index lookups, and that is the whole
            // performance story of this method: the step lookup rides
            // `trial_report_by_step` and the ordinal is the tail of the
            // `(trial, ord)` primary key. Scanning instead — which is what a
            // `count(*)` and an unindexed step lookup did — makes writing an
            // n-point learning curve O(n^2).
            let existing: Option<i64> = tx
                .query_row(
                    "SELECT ord FROM trial_report WHERE trial = ?1 AND step = ?2",
                    [id, to_i64(step)],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| sql("looking a report step up", &err))?;
            let ord = if let Some(ord) = existing {
                tx.execute(
                    "DELETE FROM trial_report_value WHERE trial = ?1 AND ord = ?2",
                    [id, ord],
                )
                .map_err(|err| sql("clearing a report's values", &err))?;
                ord
            } else {
                // `max(ord) + 1`, not `count(*)`: the same number (ordinals are
                // dense and no report row is ever deleted) at O(log n) instead
                // of O(n), and `coalesce` supplies the 0 for the first report.
                let ord: i64 = tx
                    .query_row(
                        "SELECT coalesce(max(ord) + 1, 0) FROM trial_report WHERE trial = ?1",
                        [id],
                        |row| row.get(0),
                    )
                    .map_err(|err| sql("choosing a report ordinal", &err))?;
                tx.execute(
                    "INSERT INTO trial_report(trial, ord, step) VALUES (?1, ?2, ?3)",
                    [id, ord, to_i64(step)],
                )
                .map_err(|err| sql("writing a report", &err))?;
                ord
            };
            for (index, value) in values.iter().enumerate() {
                let (real, tag) = split_f64(*value);
                tx.execute(
                    "INSERT INTO trial_report_value(trial, ord, idx, value, tag)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    rusqlite::params![id, ord, i64::try_from(index).unwrap_or(i64::MAX), real, tag],
                )
                .map_err(|err| sql("writing a report value", &err))?;
            }
            touch(tx, trial, &lock)
        })
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "set_values")?;
            if values.len() != lock.row.objectives {
                return Err(Error::Conflict(format!(
                    "set_values: study declares {} objective(s), got {}",
                    lock.row.objectives,
                    values.len()
                )));
            }
            put_values(tx, trial, values)?;
            touch(tx, trial, &lock)
        })
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "set_error")?;
            // Verbatim, and replacing rather than appending: the last thing that
            // went wrong is what the record should say.
            tx.execute(
                "UPDATE trial SET error = ?1 WHERE id = ?2",
                rusqlite::params![message, to_i64(trial.get())],
            )
            .map_err(|err| sql("recording a trial error", &err))?;
            touch(tx, trial, &lock)
        })
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "heartbeat")?;
            // The CALLER's timestamp, verbatim: staleness is a comparison
            // between a value one worker wrote and a value another read, so
            // storage must never substitute a clock reading of its own.
            tx.execute(
                "UPDATE trial SET heartbeat_millis = ?1 WHERE id = ?2",
                [to_i64(now_millis), to_i64(trial.get())],
            )
            .map_err(|err| sql("recording a heartbeat", &err))?;
            touch(tx, trial, &lock)
        })
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        let data = to_json("a state blob", &blob.data)?;
        self.write(|tx| {
            match &scope {
                Scope::Study(study)
                | Scope::Sampler(study)
                | Scope::Scheduler(study)
                | Scope::Named(study, _) => {
                    study_row(tx, *study)?;
                }
                Scope::Trial(trial) => {
                    let known: Option<i64> = tx
                        .query_row(
                            "SELECT id FROM trial WHERE id = ?1",
                            [to_i64(trial.get())],
                            |row| row.get(0),
                        )
                        .optional()
                        .map_err(|err| sql("reading a trial", &err))?;
                    if known.is_none() {
                        return Err(no_trial(*trial));
                    }
                }
            }
            let (kind, owner, name) = scope_key(&scope);
            // A state write replaces; it never appends or merges, and `kind`
            // and `version` are part of what it replaces.
            tx.execute(
                "INSERT INTO state(scope, owner, name, kind, version, data)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(scope, owner, name) DO UPDATE SET
                     kind = excluded.kind, version = excluded.version, data = excluded.data",
                rusqlite::params![kind, owner, name, blob.kind, blob.version, data],
            )
            .map_err(|err| sql("writing a state blob", &err))?;
            // Deliberately NO `touch`: a state write is not a trial change, so
            // it produces no delta and does not advance the study's cursor.
            Ok(())
        })
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        self.read(|tx| {
            let (kind, owner, name) = scope_key(&scope);
            let found: Option<(String, i64, String)> = tx
                .query_row(
                    "SELECT kind, version, data FROM state
                     WHERE scope = ?1 AND owner = ?2 AND name = ?3",
                    rusqlite::params![kind, owner, name],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .optional()
                .map_err(|err| sql("reading a state blob", &err))?;
            found
                .map(|(blob_kind, version, data)| {
                    let version = u32::try_from(version).map_err(|_| {
                        Error::Storage(format!("sqlite: state blob version {version} is not a u32"))
                    })?;
                    Ok(StateBlob::new(
                        blob_kind,
                        version,
                        from_json("a state blob", &data)?,
                    ))
                })
                .transpose()
        })
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        self.read(|tx| {
            let head: Option<i64> = tx
                .query_row(
                    "SELECT seq FROM study WHERE id = ?1",
                    [to_i64(study.get())],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| sql("reading a study head", &err))?;
            let head = to_u64(head.ok_or_else(|| no_study(study))?);
            let deltas = read::load_deltas(tx, study, cursor)?;
            // Monotone by contract, and equal to the input exactly when nothing
            // is new — including for a cursor from the future.
            Ok((deltas, Cursor::new(head.max(cursor.get()))))
        })
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.read(|tx| read::load_trial(tx, trial))
    }
}
