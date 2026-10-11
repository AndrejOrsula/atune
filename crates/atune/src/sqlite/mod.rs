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

mod encode;
#[cfg(test)]
mod paging_tests;
mod read;
mod schema;
#[cfg(test)]
mod tests;

pub use schema::SCHEMA_VERSION;

use atune_core::attrs::{UserAttrs, validate_user_attr_key};
use atune_core::checkpoint::CHECKPOINT_BLOB_KIND;
use atune_core::clock::{Clock, SystemClock};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::pareto::CONSTRAINT_BLOB_KIND;
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::finalization::{
    FinalizationWriteKind, finalization_scope, is_reserved_finalization_scope,
    plan_finalization_acquire, plan_finalization_release, plan_finalization_renew,
    read_finalization_observation, validate_guarded_access,
};
use atune_core::storage::lifecycle::{
    LifecycleEffectTarget, LifecycleFacts, LifecyclePlan, LifecycleRequest, LifecycleTrialFacts,
    plan_lifecycle,
};
use atune_core::storage::{
    AbandonRequest, AtomicImportStorage, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest,
    FencedMutation, FencedMutationRequest, FinalizationAcquireRequest, FinalizationIntent,
    FinalizationObservation, FinalizationToken, FinalizedStateRequest, ImportBatch,
    ImportBatchResult, LeaseObservation, OutboxAdvanceRequest, OutboxCursor, OutboxEffect,
    OutboxEffectCompletion, OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPage,
    OutboxPageItem, OutboxPageRequest, OutboxPhase, OutboxRecord, ParamWrite,
    REPLACEMENT_BLOB_KIND, RenewRequest, ReplacementOutcome, ReservationOutcome,
    ReserveAndCreateRequest, Scope, SnapshotConsistency, SnapshotRequest, StateBlob, Storage,
    StorageSnapshot, StudyCatalog, StudyCreateOutcome, StudyLoadOutcome, StudySummary, SyncPage,
    TerminalOutcome, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
    apply_import_batch, replacement_scope,
};
use atune_core::study::{ESTIMATE_BLOB_KIND, LINEAGE_BLOB_KIND, StudyConfig};
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use encode::{
    direction_text, from_json, no_study, no_trial, overflow, param_columns, scope_key, seq_bound,
    split_f64, sql, state_from_text, state_text, to_i64, to_json, to_u64,
};
use rusqlite::{Connection, OptionalExtension, Savepoint, Transaction, TransactionBehavior};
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

/// How long to sleep between two attempts at the WAL conversion, at most.
///
/// The retry backs off from 1 ms to this; the cap keeps a handle that lost the
/// race from sitting idle long after the winner finished.
const WAL_RETRY_CAP: std::time::Duration = std::time::Duration::from_millis(20);

/// Keep a state batch below `SQLite`'s conservative 999-variable limit.
///
/// A state key occupies three bound variables (`scope`, `owner`, and `name`).
/// `SQLite` builds with a larger limit are common, but 300 keys remains valid
/// for every supported build and keeps a request bounded without needing a
/// temporary table.
const SNAPSHOT_STATE_SCOPES_PER_QUERY: usize = 300;

/// The structural events exposed by the `SQLite` snapshot test seam.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
enum SnapshotStatement {
    StateBatch {
        scope_count: usize,
        bind_count: usize,
    },
    OutboxPayload,
}

#[derive(Debug, Default)]
#[cfg_attr(not(test), allow(dead_code))]
struct SnapshotQueryProbe {
    statements: Vec<SnapshotStatement>,
}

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
                    .unwrap_or(Path::new(":memory:"))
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
        let _operation = self.operation_lock()?;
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
    fn import_batch_transaction(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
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
        let _operation = self.operation_lock()?;
        {
            let guard = self.lock()?;
            guard
                .execute_batch("BEGIN IMMEDIATE")
                .map_err(|err| sql("starting an atomic import transaction", &err))?;
        }

        let result = {
            let view = SqliteImportView { storage: self };
            apply_import_batch(&view, batch)
        };
        let guard = self.lock()?;
        match result {
            Ok(value) => match guard.execute_batch("COMMIT") {
                Ok(()) => Ok(value),
                Err(err) => {
                    // A commit error may be reported after SQLite has made
                    // the transaction durable. Rollback is only cleanup for
                    // the still-open case; the caller receives uncertainty,
                    // never an invitation to blindly retry.
                    let _ = guard.execute_batch("ROLLBACK");
                    Err(Error::Storage(format!(
                        "sqlite: atomic import commit outcome is uncertain: {err}"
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
fn study_row<C: Deref<Target = Connection>>(tx: &C, study: StudyId) -> Result<StudyRow> {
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

/// The private ownership metadata for one lifecycle-managed trial.
#[derive(Debug, Clone, Copy)]
struct LifecycleRow {
    owner: Option<WorkerId>,
    epoch: u64,
    heartbeat_seq: u64,
}

/// The trial columns lifecycle operations need without assembling a public
/// [`FrozenTrial`] snapshot.
#[derive(Debug, Clone, Copy)]
struct TrialStateRow {
    study: StudyId,
    state: TrialState,
    heartbeat_millis: Option<u64>,
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("{what} requires the trial lifecycle capability"))
}

fn trial_state_row<C: Deref<Target = Connection>>(tx: &C, trial: TrialId) -> Result<TrialStateRow> {
    let row: Option<(i64, String, Option<i64>)> = tx
        .query_row(
            "SELECT study, state, heartbeat_millis FROM trial WHERE id = ?1",
            [to_i64(trial.get())],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(|err| sql("reading a trial for lifecycle", &err))?;
    let (study, state, heartbeat_millis) = row.ok_or_else(|| no_trial(trial))?;
    Ok(TrialStateRow {
        study: StudyId::new(to_u64(study)),
        state: state_from_text(&state)?,
        heartbeat_millis: heartbeat_millis.map(to_u64),
    })
}

fn lifecycle_row<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
) -> Result<Option<LifecycleRow>> {
    let row: Option<(Option<i64>, i64, i64)> = tx
        .query_row(
            "SELECT owner, epoch, heartbeat_seq FROM trial_lifecycle WHERE trial = ?1",
            [to_i64(trial.get())],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(|err| sql("reading trial lifecycle metadata", &err))?;
    Ok(row.map(|(owner, epoch, heartbeat_seq)| LifecycleRow {
        owner: owner.map(|raw| WorkerId::new(to_u64(raw))),
        epoch: to_u64(epoch),
        heartbeat_seq: to_u64(heartbeat_seq),
    }))
}

fn lifecycle_entry<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    what: &str,
) -> Result<LifecycleRow> {
    if let Some(row) = lifecycle_row(tx, trial)? {
        return Ok(row);
    }
    // Distinguish an unknown trial from a real raw CRUD trial.  This mirrors
    // the memory backend and keeps lifecycle callers from treating a missing
    // identity as a lease race.
    let _ = trial_state_row(tx, trial)?;
    Err(unsupported(what))
}

/// Loads only the state headers named by one lifecycle request.
fn lifecycle_states<C: Deref<Target = Connection>, I>(
    tx: &C,
    scopes: I,
) -> Result<BTreeMap<Scope, StateBlob>>
where
    I: IntoIterator<Item = Scope>,
{
    let mut states = BTreeMap::new();
    for scope in scopes {
        let (kind, owner, name) = scope_key(&scope);
        let found: Option<(String, i64)> = tx
            .query_row(
                "SELECT kind, version FROM state
                 WHERE scope = ?1 AND owner = ?2 AND name = ?3",
                rusqlite::params![kind, owner, name],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(|err| sql("reading lifecycle state schema", &err))?;
        if let Some((kind, raw_version)) = found {
            let version = u32::try_from(raw_version).map_err(|_| {
                Error::Storage(format!(
                    "sqlite: lifecycle state version {raw_version} is not a u32"
                ))
            })?;
            states.insert(
                scope,
                StateBlob::new(kind, version, serde_json::Value::Null),
            );
        }
    }
    Ok(states)
}

/// Reads one complete state blob while the caller owns the transaction.
fn state_blob<C: Deref<Target = Connection>>(
    tx: &C,
    scope: &Scope,
    what: &str,
) -> Result<Option<StateBlob>> {
    let (scope_kind, owner, name) = scope_key(scope);
    let found: Option<(String, i64, String)> = tx
        .query_row(
            "SELECT kind, version, data FROM state
             WHERE scope = ?1 AND owner = ?2 AND name = ?3",
            rusqlite::params![scope_kind, owner, name],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(|err| sql(&format!("reading {what}"), &err))?;
    found
        .map(|(kind, raw_version, data)| {
            let version = u32::try_from(raw_version).map_err(|_| {
                Error::Storage(format!("sqlite: {what} version {raw_version} is not a u32"))
            })?;
            Ok(StateBlob::new(kind, version, from_json(what, &data)?))
        })
        .transpose()
}

/// Reads the reserved study-wide finalization claim, if activated.
fn finalization_blob<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
) -> Result<Option<StateBlob>> {
    state_blob(tx, &finalization_scope(study), "finalization claim state")
}

/// Validates a lifecycle write against the study-wide finalization claim.
fn validate_finalization_write<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    owner: Option<FinalizationToken>,
    kind: FinalizationWriteKind,
) -> Result<()> {
    let claim = finalization_blob(tx, study)?;
    validate_guarded_access(claim.as_ref(), study, owner, kind)
}

/// Loads the study-wide distributions required by parameter validation.
fn lifecycle_seen<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
) -> Result<BTreeMap<String, Distribution>> {
    let mut statement = tx
        .prepare("SELECT name, dist FROM study_param WHERE study = ?1 ORDER BY name ASC")
        .map_err(|err| sql("preparing lifecycle distributions", &err))?;
    let rows = statement
        .query_map([to_i64(study.get())], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })
        .map_err(|err| sql("reading lifecycle distributions", &err))?;
    rows.map(|row| {
        let (name, raw) = row.map_err(|err| sql("reading a lifecycle distribution", &err))?;
        Ok((
            name.clone(),
            from_json(&format!("the recorded distribution of `{name}`"), &raw)?,
        ))
    })
    .collect()
}

/// Returns the next storage-global trial id used by lifecycle planning.
fn next_trial_id<C: Deref<Target = Connection>>(tx: &C) -> Result<u64> {
    let raw: i64 = tx
        .query_row("SELECT coalesce(max(id) + 1, 0) FROM trial", [], |row| {
            row.get(0)
        })
        .map_err(|err| sql("reading the next lifecycle trial id", &err))?;
    Ok(to_u64(raw))
}

/// Reads the bounded facts shared by all `SQLite` lifecycle decisions.
fn lifecycle_facts<'a, C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    seen: &'a BTreeMap<String, Distribution>,
    states: &'a BTreeMap<Scope, StateBlob>,
    outbox: Option<&'a OutboxRecord>,
    effect_targets: &'a [LifecycleEffectTarget],
) -> Result<LifecycleFacts<'a>> {
    let current = trial_state_row(tx, trial)?;
    let lifecycle = lifecycle_row(tx, trial)?;
    let managed = lifecycle.is_some();
    let row = study_row(tx, current.study)?;
    let created: i64 = tx
        .query_row(
            "SELECT count(*) FROM trial WHERE study = ?1",
            [to_i64(current.study.get())],
            |row| row.get(0),
        )
        .map_err(|err| sql("counting lifecycle trials", &err))?;
    Ok(LifecycleFacts::new(
        LifecycleTrialFacts::new(
            trial,
            current.study,
            current.state,
            lifecycle.as_ref().and_then(|row| row.owner),
            lifecycle.as_ref().map_or(0, |row| row.epoch),
            current.heartbeat_millis,
            lifecycle.as_ref().map_or(0, |row| row.heartbeat_seq),
            managed,
        ),
        row.objectives,
        study_constraint_arity(tx, current.study)?,
        u64::try_from(created)
            .map_err(|_| Error::Storage("sqlite: trial count does not fit in u64".into()))?,
        row.next_number,
        row.seq,
        TrialId::new(next_trial_id(tx)?),
        seen,
        states,
        outbox,
        effect_targets,
    ))
}

/// Loads resume-target facts without loading unrelated trial state.
fn lifecycle_effect_targets<C: Deref<Target = Connection>>(
    tx: &C,
    effects: &[OutboxEffectIntent],
) -> Result<Vec<LifecycleEffectTarget>> {
    let mut targets = Vec::new();
    for effect in effects {
        let OutboxEffect::Resume { trial } = effect.effect else {
            continue;
        };
        let row: Option<(i64, String)> = tx
            .query_row(
                "SELECT study, state FROM trial WHERE id = ?1",
                [to_i64(trial.get())],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(|err| sql("reading a resume effect target", &err))?;
        if let Some((study, state)) = row {
            targets.push(LifecycleEffectTarget::new(
                trial,
                StudyId::new(to_u64(study)),
                state_from_text(&state)?,
            ));
        }
    }
    Ok(targets)
}

fn token_matches<C: Deref<Target = Connection>>(tx: &C, token: TrialOwnerToken) -> Result<bool> {
    let trial = trial_state_row(tx, token.trial_id())?;
    let lifecycle = lifecycle_entry(tx, token.trial_id(), "owner token")?;
    Ok(trial.state == TrialState::Running
        && lifecycle.owner == Some(token.worker())
        && lifecycle.epoch == token.epoch())
}

/// Returns a trial id only for the known trial-keyed named scopes.
fn named_trial_scope_id(name: &str) -> Option<TrialId> {
    [
        CHECKPOINT_BLOB_KIND,
        CONSTRAINT_BLOB_KIND,
        ESTIMATE_BLOB_KIND,
        "atune.fan",
        LINEAGE_BLOB_KIND,
        REPLACEMENT_BLOB_KIND,
        "atune.retry",
    ]
    .into_iter()
    .find_map(|kind| {
        let prefix = format!("{kind}.");
        let raw = name.strip_prefix(&prefix)?.parse::<u64>().ok()?;
        let trial = TrialId::new(raw);
        (name == format!("{prefix}{}", trial.get())).then_some(trial)
    })
}

fn study_constraint_arity<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
) -> Result<Option<u32>> {
    let raw: Option<i64> = tx
        .query_row(
            "SELECT constraint_arity FROM study_lifecycle WHERE study = ?1",
            [to_i64(study.get())],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| sql("reading the study constraint arity", &err))?;
    raw.map(|raw| {
        u32::try_from(raw).map_err(|_| {
            Error::Storage(format!(
                "sqlite: study {study} records invalid constraint arity {raw}"
            ))
        })
    })
    .transpose()
}

fn accept_study_constraint_arity<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    arity: u32,
) -> Result<()> {
    if let Some(expected) = study_constraint_arity(tx, study)? {
        if expected != arity {
            return Err(Error::Conflict(format!(
                "study constraint arity is {expected}, got {arity}"
            )));
        }
        return Ok(());
    }

    tx.execute(
        "INSERT INTO study_lifecycle(study, constraint_arity) VALUES (?1, ?2)",
        rusqlite::params![to_i64(study.get()), to_i64(u64::from(arity))],
    )
    .map_err(|err| sql("recording the study constraint arity", &err))?;
    Ok(())
}

fn put_constraints<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    scope: &Scope,
    blob: &StateBlob,
    arity: u32,
) -> Result<()> {
    let data = to_json("a lifecycle constraint blob", &blob.data)?;
    accept_study_constraint_arity(tx, study, arity)?;
    put_state_row(tx, scope, blob, &data)
}

fn managed_trial_for_scope<C: Deref<Target = Connection>>(
    tx: &C,
    scope: &Scope,
) -> Result<Option<TrialId>> {
    match scope {
        Scope::Trial(trial) => lifecycle_row(tx, *trial).map(|row| row.map(|_| *trial)),
        Scope::Named(study, name) => {
            let Some(trial) = named_trial_scope_id(name) else {
                return Ok(None);
            };
            let candidate: Option<i64> = tx
                .query_row(
                    "SELECT study FROM trial WHERE id = ?1",
                    [to_i64(trial.get())],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| sql("reading a named state trial", &err))?;
            if candidate.map(to_u64) != Some(study.get()) {
                return Ok(None);
            }
            lifecycle_row(tx, trial).map(|row| row.map(|_| trial))
        }
        Scope::Study(_) | Scope::Sampler(_) | Scope::Scheduler(_) => Ok(None),
    }
}

fn put_state_row<C: Deref<Target = Connection>>(
    tx: &C,
    scope: &Scope,
    blob: &StateBlob,
    data: &str,
) -> Result<()> {
    let (kind, owner, name) = scope_key(scope);
    tx.execute(
        "INSERT INTO state(scope, owner, name, kind, version, data)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT(scope, owner, name) DO UPDATE SET
             kind = excluded.kind, version = excluded.version, data = excluded.data",
        rusqlite::params![kind, owner, name, blob.kind, blob.version, data],
    )
    .map_err(|err| sql("writing a state blob", &err))?;
    Ok(())
}

fn outbox_phase_text(phase: OutboxPhase) -> &'static str {
    match phase {
        OutboxPhase::Initial => "initial",
        OutboxPhase::Sampler => "sampler",
        OutboxPhase::Scheduler => "scheduler",
        OutboxPhase::Resume => "resume",
        OutboxPhase::Effects => "effects",
        OutboxPhase::Done => "done",
    }
}

fn outbox_phase_from_text(raw: &str) -> Result<OutboxPhase> {
    match raw {
        "initial" => Ok(OutboxPhase::Initial),
        "sampler" => Ok(OutboxPhase::Sampler),
        "scheduler" => Ok(OutboxPhase::Scheduler),
        "resume" => Ok(OutboxPhase::Resume),
        "effects" => Ok(OutboxPhase::Effects),
        "done" => Ok(OutboxPhase::Done),
        _ => Err(Error::Storage(format!(
            "sqlite: unknown outbox phase {raw:?}"
        ))),
    }
}

fn outbox_record<C: Deref<Target = Connection>>(
    tx: &C,
    key: OutboxKey,
) -> Result<Option<OutboxRecord>> {
    let row: Option<(String, String, String, String)> = tx
        .query_row(
            "SELECT phase, terminal, intent, completed_effects
             FROM outbox
             WHERE trial = ?1 AND worker = ?2 AND epoch = ?3",
            rusqlite::params![
                to_i64(key.trial_id().get()),
                to_i64(key.worker().get()),
                to_i64(key.epoch()),
            ],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .optional()
        .map_err(|err| sql("reading a finalization outbox", &err))?;
    let Some((phase, terminal, intent, completed_effects)) = row else {
        return Ok(None);
    };
    Ok(Some(decode_outbox_record(
        key,
        &phase,
        &terminal,
        &intent,
        &completed_effects,
    )?))
}

fn decode_outbox_record(
    key: OutboxKey,
    phase: &str,
    terminal: &str,
    intent: &str,
    completed_effects: &str,
) -> Result<OutboxRecord> {
    Ok(OutboxRecord {
        key,
        phase: outbox_phase_from_text(phase)?,
        terminal: from_json("a finalization terminal outcome", terminal)?,
        intent: from_json("a finalization intent", intent)?,
        completed_effects: from_json("completed finalization effects", completed_effects)?,
    })
}

/// The metadata selected for one bounded outbox candidate.
///
/// Payload contents stay out of this query on purpose.  `SQLite` can therefore
/// select one ordered key and its byte lengths before this backend admits and
/// decodes the payload.
#[derive(Debug)]
struct OutboxPageCandidate {
    key: OutboxKey,
    terminal_seq: u64,
    state: TrialState,
    phase: String,
    terminal_bytes: usize,
    intent_bytes: usize,
    completed_effects_bytes: usize,
}

type OutboxPageRow = (i64, i64, i64, i64, String, String, i64, i64, i64);

/// Converts a `SQLite` BLOB length while retaining a useful backend error.
fn outbox_payload_len(raw: i64, column: &str) -> Result<usize> {
    usize::try_from(raw).map_err(|_| {
        Error::Storage(format!(
            "sqlite: outbox {column} payload length {raw} does not fit in usize"
        ))
    })
}

/// Selects the least ordered outbox candidate after `after`.
///
/// The `LIMIT 1` is important: a page does not first materialize all outbox
/// rows and then trim them.  The three payload lengths are measured as UTF-8
/// bytes (`CAST(... AS BLOB)`), not characters, before any JSON decoding.
fn next_outbox_page_candidate<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    horizon: u64,
    after: Option<(u64, OutboxKey)>,
) -> Result<Option<OutboxPageCandidate>> {
    let after_position = after.map(|(position, _)| seq_bound(position));
    let after_key = after.map(|(_, key)| key);
    let row: Option<OutboxPageRow> = tx
        .query_row(
            "SELECT o.trial, o.worker, o.epoch, t.seq, t.state, o.phase,
                    length(CAST(o.terminal AS BLOB)),
                    length(CAST(o.intent AS BLOB)),
                    length(CAST(o.completed_effects AS BLOB))
             FROM outbox AS o
             JOIN trial AS t ON t.id = o.trial
             WHERE t.study = ?1
               AND t.seq <= ?2
               AND (
                    ?3 IS NULL
                    OR t.seq > ?3
                    OR (t.seq = ?3 AND (
                        o.trial > ?4
                        OR (o.trial = ?4 AND (
                            o.worker > ?5
                            OR (o.worker = ?5 AND o.epoch > ?6)
                        ))
                    ))
               )
             ORDER BY t.seq ASC, o.trial ASC, o.worker ASC, o.epoch ASC
             LIMIT 1",
            rusqlite::params![
                to_i64(study.get()),
                seq_bound(horizon),
                after_position,
                after_key.map_or(0, |key| to_i64(key.trial_id().get())),
                after_key.map_or(0, |key| to_i64(key.worker().get())),
                after_key.map_or(0, |key| to_i64(key.epoch())),
            ],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                    row.get(6)?,
                    row.get(7)?,
                    row.get(8)?,
                ))
            },
        )
        .optional()
        .map_err(|err| sql("reading a bounded finalization outbox candidate", &err))?;
    let Some((
        trial,
        worker,
        epoch,
        terminal_seq,
        state,
        phase,
        terminal_bytes,
        intent_bytes,
        completed_effects_bytes,
    )) = row
    else {
        return Ok(None);
    };

    Ok(Some(OutboxPageCandidate {
        key: OutboxKey::new(
            TrialId::new(to_u64(trial)),
            WorkerId::new(to_u64(worker)),
            to_u64(epoch),
        ),
        terminal_seq: to_u64(terminal_seq),
        state: state_from_text(&state)?,
        phase,
        terminal_bytes: outbox_payload_len(terminal_bytes, "terminal")?,
        intent_bytes: outbox_payload_len(intent_bytes, "intent")?,
        completed_effects_bytes: outbox_payload_len(completed_effects_bytes, "completed effects")?,
    }))
}

/// Checks the terminal membership relationship shared by page candidates and
/// cursor anchors.
fn validate_outbox_terminal(
    expected_key: OutboxKey,
    record: &OutboxRecord,
    state: TrialState,
) -> Result<()> {
    if record.key != expected_key {
        return Err(Error::Conflict(format!(
            "sqlite outbox map key does not match record key for {}:{}",
            expected_key.trial_id(),
            expected_key.epoch()
        )));
    }
    let outcome_state = match &record.terminal {
        TerminalOutcome::Complete(_) => TrialState::Complete,
        TerminalOutcome::Pruned => TrialState::Pruned,
        TerminalOutcome::Failed(_) => TrialState::Failed,
    };
    if outcome_state != state {
        return Err(Error::Conflict(format!(
            "sqlite outbox {}:{} terminal outcome disagrees with trial state",
            record.key.trial_id(),
            record.key.epoch()
        )));
    }
    Ok(())
}

/// Computes a conservative serialized `OutboxRecord` length from stored JSON.
///
/// `SQLite` stores each nested value in the same compact JSON representation
/// that the record serializer emits.  Whitespace or another accepted JSON
/// spelling only makes the stored byte length larger, so this remains an
/// upper bound while avoiding a payload decode or temporary full encoding.
fn outbox_candidate_encoded_len(candidate: &OutboxPageCandidate) -> Result<usize> {
    let phase = outbox_phase_from_text(&candidate.phase)?;
    let key_bytes = serde_json::to_vec(&candidate.key)
        .map_err(|err| Error::Storage(format!("sqlite: serializing an outbox key: {err}")))?
        .len();
    let phase_bytes = serde_json::to_vec(&phase)
        .map_err(|err| Error::Storage(format!("sqlite: serializing an outbox phase: {err}")))?
        .len();
    let fixed_bytes = b"{\"key\":".len()
        + b",\"terminal\":".len()
        + b",\"phase\":".len()
        + b",\"intent\":".len()
        + b",\"completed_effects\":".len()
        + 1; // closing `}`
    key_bytes
        .checked_add(phase_bytes)
        .and_then(|bytes| bytes.checked_add(candidate.terminal_bytes))
        .and_then(|bytes| bytes.checked_add(candidate.intent_bytes))
        .and_then(|bytes| bytes.checked_add(candidate.completed_effects_bytes))
        .and_then(|bytes| bytes.checked_add(fixed_bytes))
        .ok_or_else(|| Error::ResourceLimit {
            resource: "outbox page bytes".into(),
            limit: usize::MAX,
        })
}

/// Captures and validates the horizon/anchor for one bounded page request.
fn outbox_page_horizon<C: Deref<Target = Connection>>(
    tx: &C,
    request: &OutboxPageRequest,
) -> Result<u64> {
    let study = study_row(tx, request.study())?;
    let Some(cursor) = request.after() else {
        return Ok(study.seq);
    };
    if cursor.study() != request.study() {
        return Err(Error::Conflict(
            "sqlite outbox page cursor belongs to another study".into(),
        ));
    }
    if cursor.horizon() > study.seq {
        return Err(Error::Conflict(
            "sqlite outbox page cursor is beyond the current study history".into(),
        ));
    }
    let record = outbox_record(tx, cursor.key())?.ok_or_else(|| {
        Error::Conflict("sqlite outbox page cursor anchor is no longer present".into())
    })?;
    let anchor: Option<(i64, i64, String)> = tx
        .query_row(
            "SELECT study, seq, state FROM trial WHERE id = ?1",
            [to_i64(cursor.key().trial_id().get())],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(|err| sql("reading an outbox page cursor anchor", &err))?;
    let Some((anchor_study, anchor_seq, anchor_state)) = anchor else {
        return Err(Error::Conflict(
            "sqlite outbox page cursor anchor trial is no longer present".into(),
        ));
    };
    let anchor_study = StudyId::new(to_u64(anchor_study));
    if anchor_study != request.study() {
        return Err(Error::Conflict(
            "sqlite outbox page cursor anchor belongs to another study".into(),
        ));
    }
    let anchor_seq = to_u64(anchor_seq);
    let anchor_state = state_from_text(&anchor_state)?;
    if anchor_seq != cursor.position() || anchor_seq > cursor.horizon() {
        return Err(Error::Conflict(
            "sqlite outbox page cursor anchor has an incompatible terminal sequence".into(),
        ));
    }
    if !anchor_state.is_finished() {
        return Err(Error::Conflict(
            "sqlite outbox page cursor anchor trial is not terminal".into(),
        ));
    }
    validate_outbox_terminal(cursor.key(), &record, anchor_state)?;
    Ok(cursor.horizon())
}

/// Reads one bounded `SQLite` outbox page inside one read transaction.
fn list_outbox_page_tx<C: Deref<Target = Connection>>(
    tx: &C,
    request: &OutboxPageRequest,
) -> Result<OutboxPage> {
    request.validate()?;
    let horizon = outbox_page_horizon(tx, request)?;
    let mut after = request
        .after()
        .map(|cursor| (cursor.position(), cursor.key()));
    let mut items = Vec::new();
    let mut encoded_bytes = 0_usize;

    loop {
        let Some(candidate) = next_outbox_page_candidate(tx, request.study(), horizon, after)?
        else {
            return Ok(OutboxPage::new(items, None, horizon, false));
        };
        if candidate.terminal_seq > horizon {
            return Err(Error::Conflict(format!(
                "sqlite outbox page candidate {}:{} is beyond history horizon {horizon}",
                candidate.key.trial_id(),
                candidate.key.epoch()
            )));
        }
        if after.is_some_and(|after| (candidate.terminal_seq, candidate.key) <= after) {
            return Err(Error::Conflict(
                "sqlite outbox page selector returned a non-progressing candidate".into(),
            ));
        }
        if !candidate.state.is_finished() {
            return Err(Error::Conflict(format!(
                "sqlite outbox {}:{} belongs to nonterminal trial {}",
                candidate.key.trial_id(),
                candidate.key.epoch(),
                candidate.key.trial_id()
            )));
        }

        if items.len() >= request.max_records() {
            let cursor = items
                .last()
                .map(|item: &OutboxPageItem| item.cursor)
                .ok_or_else(|| {
                    Error::Storage(
                        "sqlite outbox page reached its record bound without a cursor".into(),
                    )
                })?;
            return Ok(OutboxPage::new(items, Some(cursor), horizon, true));
        }

        let encoded = outbox_candidate_encoded_len(&candidate)?;
        if encoded > request.max_bytes() {
            if items.is_empty() {
                return Err(Error::ResourceLimit {
                    resource: "outbox record bytes".into(),
                    limit: request.max_bytes(),
                });
            }
            let cursor = items
                .last()
                .map(|item: &OutboxPageItem| item.cursor)
                .ok_or_else(|| {
                    Error::Storage("sqlite outbox oversized candidate lost its predecessor".into())
                })?;
            return Ok(OutboxPage::new(items, Some(cursor), horizon, true));
        }
        if encoded > request.max_bytes() - encoded_bytes {
            let cursor = items
                .last()
                .map(|item: &OutboxPageItem| item.cursor)
                .ok_or_else(|| {
                    Error::Storage(
                        "sqlite outbox page byte bound stopped before its first record".into(),
                    )
                })?;
            return Ok(OutboxPage::new(items, Some(cursor), horizon, true));
        }

        let record = outbox_record(tx, candidate.key)?.ok_or_else(|| {
            Error::Storage(format!(
                "sqlite: outbox {:?} disappeared during bounded listing",
                candidate.key
            ))
        })?;
        validate_outbox_terminal(candidate.key, &record, candidate.state)?;
        encoded_bytes = encoded_bytes
            .checked_add(encoded)
            .ok_or_else(|| Error::ResourceLimit {
                resource: "outbox page bytes".into(),
                limit: request.max_bytes(),
            })?;
        let cursor = OutboxCursor::new(
            request.study(),
            horizon,
            candidate.terminal_seq,
            candidate.key,
        );
        after = Some((candidate.terminal_seq, candidate.key));
        items.push(OutboxPageItem::new(cursor, record));
    }
}

/// Reads all requested state rows with one bounded set query per chunk.
fn snapshot_states<C: Deref<Target = Connection>>(
    tx: &C,
    scopes: impl IntoIterator<Item = Scope>,
    mut observe: impl FnMut(SnapshotStatement),
) -> Result<BTreeMap<Scope, StateBlob>> {
    let requested = scopes
        .into_iter()
        .map(|scope| {
            let (kind, owner, name) = scope_key(&scope);
            let name = name.to_owned();
            (scope, kind, owner, name)
        })
        .collect::<Vec<_>>();
    let requested_by_key = requested
        .iter()
        .map(|(scope, kind, owner, name)| {
            (((*kind).to_owned(), *owner, name.clone()), scope.clone())
        })
        .collect::<BTreeMap<_, _>>();

    let mut states = BTreeMap::new();
    for chunk in requested.chunks(SNAPSHOT_STATE_SCOPES_PER_QUERY) {
        let placeholders = (0..chunk.len())
            .map(|_| "(?, ?, ?)")
            .collect::<Vec<_>>()
            .join(", ");
        let query = format!(
            "SELECT scope, owner, name, kind, version, data FROM state
             WHERE (scope, owner, name) IN ({placeholders})
             ORDER BY scope ASC, owner ASC, name ASC"
        );
        let bindings = chunk
            .iter()
            .flat_map(|(_, kind, owner, name)| {
                [
                    rusqlite::types::Value::Text((*kind).to_owned()),
                    rusqlite::types::Value::Integer(*owner),
                    rusqlite::types::Value::Text(name.clone()),
                ]
            })
            .collect::<Vec<_>>();
        let mut statement = tx
            .prepare(&query)
            .map_err(|err| sql("preparing snapshot state batch", &err))?;
        observe(SnapshotStatement::StateBatch {
            scope_count: chunk.len(),
            bind_count: bindings.len(),
        });
        let rows = statement
            .query_map(rusqlite::params_from_iter(bindings), |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, String>(5)?,
                ))
            })
            .map_err(|err| sql("reading snapshot state batch", &err))?;

        for row in rows {
            let (scope_kind, owner, name, kind, raw_version, data) =
                row.map_err(|err| sql("reading a snapshot state row", &err))?;
            let scope = requested_by_key
                .get(&(scope_kind.clone(), owner, name.clone()))
                .cloned()
                .ok_or_else(|| {
                    Error::Storage(format!(
                        "sqlite: snapshot state row {scope_kind}:{owner}:{name} was not requested"
                    ))
                })?;
            let version = u32::try_from(raw_version).map_err(|_| {
                Error::Storage(format!(
                    "sqlite: snapshot state version {raw_version} is not a u32"
                ))
            })?;
            states.insert(
                scope,
                StateBlob::new(kind, version, from_json("snapshot state", &data)?),
            );
        }
    }
    Ok(states)
}

/// Reads every outbox payload for one study in one deterministic joined query.
fn snapshot_outboxes<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    mut observe: impl FnMut(SnapshotStatement),
) -> Result<Vec<OutboxRecord>> {
    let mut statement = tx
        .prepare(
            "SELECT o.trial, o.worker, o.epoch, o.phase, o.terminal,
                    o.intent, o.completed_effects
             FROM outbox AS o
             JOIN trial AS t ON t.id = o.trial
             WHERE t.study = ?1
             ORDER BY o.trial ASC, o.worker ASC, o.epoch ASC",
        )
        .map_err(|err| sql("preparing snapshot outbox payload", &err))?;
    observe(SnapshotStatement::OutboxPayload);
    let rows = statement
        .query_map([to_i64(study.get())], |row| {
            Ok((
                OutboxKey::new(
                    TrialId::new(to_u64(row.get::<_, i64>(0)?)),
                    WorkerId::new(to_u64(row.get::<_, i64>(1)?)),
                    to_u64(row.get::<_, i64>(2)?),
                ),
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, String>(6)?,
            ))
        })
        .map_err(|err| sql("reading snapshot outbox payload", &err))?;

    rows.map(|row| {
        let (key, phase, terminal, intent, completed_effects) =
            row.map_err(|err| sql("reading a snapshot outbox row", &err))?;
        decode_outbox_record(key, &phase, &terminal, &intent, &completed_effects)
    })
    .collect()
}

fn outbox_payload(record: &OutboxRecord) -> Result<(String, String, String)> {
    Ok((
        to_json("a finalization terminal outcome", &record.terminal)?,
        to_json("a finalization intent", &record.intent)?,
        to_json("completed finalization effects", &record.completed_effects)?,
    ))
}

fn insert_outbox<C: Deref<Target = Connection>>(tx: &C, record: &OutboxRecord) -> Result<()> {
    let (terminal, intent, completed_effects) = outbox_payload(record)?;
    tx.execute(
        "INSERT INTO outbox
            (trial, worker, epoch, phase, terminal, intent, completed_effects)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        rusqlite::params![
            to_i64(record.key.trial_id().get()),
            to_i64(record.key.worker().get()),
            to_i64(record.key.epoch()),
            outbox_phase_text(record.phase),
            terminal,
            intent,
            completed_effects,
        ],
    )
    .map_err(|err| sql("creating a finalization outbox", &err))?;
    Ok(())
}

fn update_outbox<C: Deref<Target = Connection>>(tx: &C, record: &OutboxRecord) -> Result<()> {
    let (terminal, intent, completed_effects) = outbox_payload(record)?;
    let changed = tx
        .execute(
            "UPDATE outbox SET phase = ?1, terminal = ?2, intent = ?3,
                    completed_effects = ?4
             WHERE trial = ?5 AND worker = ?6 AND epoch = ?7",
            rusqlite::params![
                outbox_phase_text(record.phase),
                terminal,
                intent,
                completed_effects,
                to_i64(record.key.trial_id().get()),
                to_i64(record.key.worker().get()),
                to_i64(record.key.epoch()),
            ],
        )
        .map_err(|err| sql("updating a finalization outbox", &err))?;
    if changed == 0 {
        return Err(Error::NotFound(format!(
            "outbox {}:{}:{}",
            record.key.trial_id(),
            record.key.worker(),
            record.key.epoch()
        )));
    }
    Ok(())
}

fn missing_outbox<C: Deref<Target = Connection>>(tx: &C, key: OutboxKey) -> Result<Error> {
    if lifecycle_row(tx, key.trial_id())?.is_some_and(|row| row.epoch > key.epoch()) {
        return Ok(Error::LeaseLost);
    }
    let known: Option<i64> = tx
        .query_row(
            "SELECT id FROM trial WHERE id = ?1",
            [to_i64(key.trial_id().get())],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| sql("checking a missing finalization outbox", &err))?;
    Ok(if known.is_some() {
        Error::NotFound(format!(
            "outbox {}:{}:{}",
            key.trial_id(),
            key.worker(),
            key.epoch()
        ))
    } else {
        no_trial(key.trial_id())
    })
}

fn find_effect(record: &OutboxRecord, key: OutboxEffectKey) -> Result<&OutboxEffectIntent> {
    record
        .intent
        .effects
        .iter()
        .find(|effect| effect.id == key.effect_id())
        .ok_or_else(|| {
            Error::NotFound(format!(
                "outbox effect {}:{}:{}:{}",
                key.outbox().trial_id(),
                key.outbox().worker(),
                key.outbox().epoch(),
                key.effect_id()
            ))
        })
}

fn reserve_lifecycle_trial_tx<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    max_trials: Option<u64>,
    template: Option<&TrialTemplate>,
    attempt: u32,
    now: u64,
) -> Result<ReservationOutcome> {
    let row = study_row(tx, study)?;
    let created: i64 = tx
        .query_row(
            "SELECT count(*) FROM trial WHERE study = ?1",
            [to_i64(study.get())],
            |row| row.get(0),
        )
        .map_err(|err| sql("counting durable study trials", &err))?;
    let created = u64::try_from(created).map_err(|_| {
        Error::Storage(format!(
            "sqlite: durable trial count {created} does not fit in u64"
        ))
    })?;
    if max_trials.is_some_and(|limit| created >= limit) {
        return Ok(ReservationOutcome::Exhausted);
    }

    let number = row.next_number;
    let next_number = number
        .checked_add(1)
        .ok_or_else(|| overflow("trial number"))?;
    let seq = bump_seq(tx, study, row.seq)?;
    tx.execute(
        "INSERT INTO trial(study, number, state, seq, created_at_millis, retries, worker, parent)
         VALUES (?1, ?2, 'waiting', ?3, ?4, ?5, ?6, ?7)",
        rusqlite::params![
            to_i64(study.get()),
            to_i64(number),
            to_i64(seq),
            to_i64(now),
            i64::from(attempt),
            Option::<i64>::None,
            template
                .and_then(|template| template.parent)
                .map(|parent| to_i64(parent.get())),
        ],
    )
    .map_err(|err| sql("creating a lifecycle trial", &err))?;
    let trial = TrialId::new(to_u64(tx.last_insert_rowid()));

    if let Some(template) = template {
        for (name, value) in &template.fixed {
            put_param(tx, trial, name, *value, None)?;
        }
    }
    tx.execute(
        "UPDATE study SET next_number = ?1 WHERE id = ?2",
        [to_i64(next_number), to_i64(study.get())],
    )
    .map_err(|err| sql("advancing the lifecycle trial counter", &err))?;
    tx.execute(
        "INSERT INTO trial_lifecycle(trial, owner, epoch, heartbeat_seq)
         VALUES (?1, NULL, 0, 0)",
        [to_i64(trial.get())],
    )
    .map_err(|err| sql("recording lifecycle metadata", &err))?;

    Ok(ReservationOutcome::Created(TrialReservation::from_parts(
        trial,
    )))
}

fn validate_param_batch<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    batch: &[ParamWrite],
) -> Result<()> {
    let mut in_batch: BTreeMap<&str, &Distribution> = BTreeMap::new();
    for (name, dist, value) in batch {
        dist.validate()?;
        let recorded = recorded_distribution(tx, study, name)?;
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
    Ok(())
}

fn put_param_batch<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    trial: TrialId,
    batch: &[ParamWrite],
) -> Result<()> {
    for (name, dist, value) in batch {
        put_param(tx, trial, name, *value, Some(dist))?;
        tx.execute(
            "INSERT OR IGNORE INTO study_param(study, name, dist) VALUES (?1, ?2, ?3)",
            rusqlite::params![
                to_i64(study.get()),
                name,
                to_json(&format!("the distribution of `{name}`"), dist)?
            ],
        )
        .map_err(|err| sql("recording a distribution", &err))?;
    }
    Ok(())
}

/// Writes or replaces one report without applying the raw-storage ownership
/// check or emitting a trial sequence delta.
fn put_report<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    step: u64,
    values: &[f64],
) -> Result<()> {
    let id = to_i64(trial.get());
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
    Ok(())
}

/// Inserts or replaces one trial user attribute without applying ownership or
/// sequence checks; callers keep those checks in their enclosing transaction.
fn put_trial_user_attr<C: Deref<Target = Connection>>(
    tx: &C,
    trial: TrialId,
    key: &str,
    value: serde_json::Value,
) -> Result<()> {
    let raw: String = tx
        .query_row(
            "SELECT user_attrs FROM trial WHERE id = ?1",
            [to_i64(trial.get())],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| sql("reading trial user attributes", &err))?
        .ok_or_else(|| no_trial(trial))?;
    let mut attrs: UserAttrs = from_json("trial user attributes", &raw)?;
    attrs.insert(key.to_owned(), value);
    let encoded = to_json("trial user attributes", &attrs)?;
    tx.execute(
        "UPDATE trial SET user_attrs = ?1 WHERE id = ?2",
        rusqlite::params![encoded, to_i64(trial.get())],
    )
    .map_err(|err| sql("writing trial user attributes", &err))?;
    Ok(())
}

/// Applies one owner-fenced mutation inside the caller's transaction.
#[allow(
    clippy::too_many_lines,
    reason = "all fenced mutation variants share one transaction and planner"
)]
fn fenced_mutate_tx<C: Deref<Target = Connection>>(
    tx: &C,
    request: FencedMutationRequest,
    finalization_owner: Option<FinalizationToken>,
) -> Result<()> {
    let trial = request.token.trial_id();
    let current = trial_state_row(tx, trial)?;
    let canonical_state = matches!(
        &request.mutation,
        FencedMutation::PauseWithState {
            sampler_state: Some(_),
            ..
        } | FencedMutation::PauseWithState {
            scheduler_state: Some(_),
            ..
        }
    );
    if finalization_owner.is_some() || canonical_state {
        validate_finalization_write(
            tx,
            current.study,
            finalization_owner,
            FinalizationWriteKind::Mutation,
        )?;
    }
    let scopes = match &request.mutation {
        FencedMutation::PutState { scope, .. } | FencedMutation::PutConstraints { scope, .. } => {
            vec![scope.clone()]
        }
        FencedMutation::PauseWithState {
            sampler_state,
            scheduler_state,
        } => {
            let mut scopes = Vec::new();
            if sampler_state.is_some() {
                scopes.push(Scope::Sampler(current.study));
            }
            if scheduler_state.is_some() {
                scopes.push(Scope::Scheduler(current.study));
            }
            scopes
        }
        FencedMutation::WriteParams(_)
        | FencedMutation::Report { .. }
        | FencedMutation::SetUserAttr { .. }
        | FencedMutation::Pause => Vec::new(),
    };
    let states = lifecycle_states(tx, scopes)?;
    let seen = lifecycle_seen(tx, current.study)?;
    let (planned_pause, planned_constraint_arity) = {
        let facts = lifecycle_facts(tx, trial, &seen, &states, None, &[])?;
        let plan = plan_lifecycle(&facts, LifecycleRequest::Fenced(&request))?;
        let LifecyclePlan::Fenced {
            pause,
            constraint_arity,
        } = plan
        else {
            return Err(Error::Storage("fenced planner returned wrong plan".into()));
        };
        (pause, constraint_arity)
    };

    let applied_pause = match request.mutation {
        FencedMutation::WriteParams(batch) => {
            put_param_batch(tx, current.study, trial, &batch)?;
            false
        }
        FencedMutation::Report { step, values } => {
            put_report(tx, trial, step, &values)?;
            false
        }
        FencedMutation::SetUserAttr { key, value } => {
            put_trial_user_attr(tx, trial, &key, value)?;
            false
        }
        FencedMutation::PutState { scope, blob } => {
            let data = to_json("a lifecycle state blob", &blob.data)?;
            put_state_row(tx, &scope, &blob, &data)?;
            false
        }
        FencedMutation::PutConstraints { scope, blob, arity } => {
            debug_assert_eq!(planned_constraint_arity, Some(arity));
            put_constraints(tx, current.study, &scope, &blob, arity)?;
            false
        }
        FencedMutation::Pause => {
            let changed = tx
                .execute(
                    "UPDATE trial SET state = 'paused'
                     WHERE id = ?1 AND state = 'running'
                       AND EXISTS (
                           SELECT 1 FROM trial_lifecycle
                           WHERE trial = ?1 AND owner = ?2 AND epoch = ?3
                       )",
                    rusqlite::params![
                        to_i64(trial.get()),
                        to_i64(request.token.worker().get()),
                        to_i64(request.token.epoch()),
                    ],
                )
                .map_err(|err| sql("pausing a lifecycle trial", &err))?;
            if changed == 0 {
                return Err(Error::LeaseLost);
            }
            let metadata_changed = tx
                .execute(
                    "UPDATE trial_lifecycle SET owner = NULL
                     WHERE trial = ?1 AND owner = ?2 AND epoch = ?3",
                    rusqlite::params![
                        to_i64(trial.get()),
                        to_i64(request.token.worker().get()),
                        to_i64(request.token.epoch()),
                    ],
                )
                .map_err(|err| sql("clearing a paused lifecycle owner", &err))?;
            if metadata_changed == 0 {
                return Err(Error::LeaseLost);
            }
            true
        }
        FencedMutation::PauseWithState {
            sampler_state,
            scheduler_state,
        } => {
            if let Some(state) = sampler_state {
                let data = to_json("a pause sampler state", &state.data)?;
                put_state_row(tx, &Scope::Sampler(current.study), &state, &data)?;
            }
            if let Some(state) = scheduler_state {
                let data = to_json("a pause scheduler state", &state.data)?;
                put_state_row(tx, &Scope::Scheduler(current.study), &state, &data)?;
            }
            let changed = tx
                .execute(
                    "UPDATE trial SET state = 'paused'
                     WHERE id = ?1 AND state = 'running'
                       AND EXISTS (
                           SELECT 1 FROM trial_lifecycle
                           WHERE trial = ?1 AND owner = ?2 AND epoch = ?3
                       )",
                    rusqlite::params![
                        to_i64(trial.get()),
                        to_i64(request.token.worker().get()),
                        to_i64(request.token.epoch()),
                    ],
                )
                .map_err(|err| sql("pausing a lifecycle trial with state", &err))?;
            if changed == 0 {
                return Err(Error::LeaseLost);
            }
            let metadata_changed = tx
                .execute(
                    "UPDATE trial_lifecycle SET owner = NULL
                     WHERE trial = ?1 AND owner = ?2 AND epoch = ?3",
                    rusqlite::params![
                        to_i64(trial.get()),
                        to_i64(request.token.worker().get()),
                        to_i64(request.token.epoch()),
                    ],
                )
                .map_err(|err| sql("clearing a paused lifecycle owner", &err))?;
            if metadata_changed == 0 {
                return Err(Error::LeaseLost);
            }
            true
        }
    };
    debug_assert_eq!(planned_pause, applied_pause);

    let lock = TrialLock {
        study: current.study,
        row: study_row(tx, current.study)?,
    };
    touch(tx, trial, &lock)
}

/// Commits one terminal result and its initial outbox intent in one transaction.
#[allow(
    clippy::too_many_lines,
    reason = "terminal, owner release, and outbox insertion share one transaction"
)]
fn terminal_with_intent_tx<C: Deref<Target = Connection>>(
    tx: &C,
    finished_at: u64,
    request: TerminalRequest,
    intent: FinalizationIntent,
    finalization_owner: Option<FinalizationToken>,
) -> Result<OutboxKey> {
    let trial = request.token.trial_id();
    let current = trial_state_row(tx, trial)?;
    if finalization_owner.is_some()
        || intent.sampler_state.is_some()
        || intent.scheduler_state.is_some()
    {
        validate_finalization_write(
            tx,
            current.study,
            finalization_owner,
            FinalizationWriteKind::Terminal,
        )?;
    }
    let key = OutboxKey::from_token(request.token);
    let existing_outbox = outbox_record(tx, key)?;
    let targets = lifecycle_effect_targets(tx, &intent.effects)?;
    let mut scopes = Vec::new();
    if intent.sampler_state.is_some() {
        scopes.push(Scope::Sampler(current.study));
    }
    if intent.scheduler_state.is_some() {
        scopes.push(Scope::Scheduler(current.study));
    }
    let states = lifecycle_states(tx, scopes)?;
    let seen = lifecycle_seen(tx, current.study)?;
    {
        let facts = lifecycle_facts(
            tx,
            trial,
            &seen,
            &states,
            existing_outbox.as_ref(),
            &targets,
        )?;
        let _ = plan_lifecycle(
            &facts,
            LifecycleRequest::Terminal {
                request: &request,
                intent: &intent,
            },
        )?;
    }
    if let TerminalOutcome::Complete(values) = &request.outcome {
        put_values(tx, trial, values)?;
    }

    if let Some(state) = &intent.sampler_state {
        let data = to_json("a terminal sampler state", &state.data)?;
        put_state_row(tx, &Scope::Sampler(current.study), state, &data)?;
    }
    if let Some(state) = &intent.scheduler_state {
        let data = to_json("a terminal scheduler state", &state.data)?;
        put_state_row(tx, &Scope::Scheduler(current.study), state, &data)?;
    }

    let changed = match &request.outcome {
        TerminalOutcome::Complete(_) => tx.execute(
            "UPDATE trial SET state = 'complete', finished_at_millis = ?1
                 WHERE id = ?2 AND state = 'running'
                   AND EXISTS (
                       SELECT 1 FROM trial_lifecycle
                       WHERE trial = ?2 AND owner = ?3 AND epoch = ?4
                   )",
            rusqlite::params![
                to_i64(finished_at),
                to_i64(trial.get()),
                to_i64(request.token.worker().get()),
                to_i64(request.token.epoch()),
            ],
        ),
        TerminalOutcome::Pruned => tx.execute(
            "UPDATE trial SET state = 'pruned', finished_at_millis = ?1
                 WHERE id = ?2 AND state = 'running'
                   AND EXISTS (
                       SELECT 1 FROM trial_lifecycle
                       WHERE trial = ?2 AND owner = ?3 AND epoch = ?4
                   )",
            rusqlite::params![
                to_i64(finished_at),
                to_i64(trial.get()),
                to_i64(request.token.worker().get()),
                to_i64(request.token.epoch()),
            ],
        ),
        TerminalOutcome::Failed(reason) => tx.execute(
            "UPDATE trial SET state = 'failed', error = ?1,
                            finished_at_millis = ?2
                 WHERE id = ?3 AND state = 'running'
                   AND EXISTS (
                       SELECT 1 FROM trial_lifecycle
                       WHERE trial = ?3 AND owner = ?4 AND epoch = ?5
                   )",
            rusqlite::params![
                reason,
                to_i64(finished_at),
                to_i64(trial.get()),
                to_i64(request.token.worker().get()),
                to_i64(request.token.epoch()),
            ],
        ),
    }
    .map_err(|err| sql("committing a lifecycle terminal state", &err))?;
    if changed == 0 {
        return Err(Error::LeaseLost);
    }
    let metadata_changed = tx
        .execute(
            "UPDATE trial_lifecycle SET owner = NULL
             WHERE trial = ?1 AND owner = ?2 AND epoch = ?3",
            rusqlite::params![
                to_i64(trial.get()),
                to_i64(request.token.worker().get()),
                to_i64(request.token.epoch()),
            ],
        )
        .map_err(|err| sql("clearing a terminal lifecycle owner", &err))?;
    if metadata_changed == 0 {
        return Err(Error::LeaseLost);
    }
    let lock = TrialLock {
        study: current.study,
        row: study_row(tx, current.study)?,
    };
    touch(tx, trial, &lock)?;
    insert_outbox(
        tx,
        &OutboxRecord {
            key,
            terminal: request.outcome,
            phase: OutboxPhase::Initial,
            intent,
            completed_effects: Vec::new(),
        },
    )?;
    Ok(key)
}

/// Advances one outbox phase inside the caller's transaction.
fn advance_outbox_tx<C: Deref<Target = Connection>>(
    tx: &C,
    request: &OutboxAdvanceRequest,
    finalization_owner: Option<FinalizationToken>,
) -> Result<OutboxPhase> {
    let Some(record) = outbox_record(tx, request.key)? else {
        return Err(missing_outbox(tx, request.key)?);
    };
    let trial = trial_state_row(tx, request.key.trial_id())?;
    // An already-passed phase is an idempotent no-op.  Legacy callers must
    // still be able to replay it after finalization ownership activates,
    // because it publishes no phase, state, or effect change.  An explicitly
    // owned replay remains fenced even when it is a no-op.
    if record.phase.is_done() || record.phase > request.phase {
        if let Some(owner) = finalization_owner {
            validate_finalization_write(
                tx,
                trial.study,
                Some(owner),
                FinalizationWriteKind::OutboxAdvance,
            )?;
        }
        return Ok(record.phase);
    }
    if finalization_owner.is_some()
        || request.sampler_state.is_some()
        || request.scheduler_state.is_some()
        || matches!(request.phase, OutboxPhase::Initial | OutboxPhase::Sampler)
    {
        let kind = if finalization_owner.is_some()
            || request.sampler_state.is_some()
            || request.scheduler_state.is_some()
        {
            FinalizationWriteKind::OutboxAdvance
        } else {
            FinalizationWriteKind::InitialSamplerAdvance
        };
        validate_finalization_write(tx, trial.study, finalization_owner, kind)?;
    }
    let mut scopes = Vec::new();
    if request.sampler_state.is_some() {
        scopes.push(Scope::Sampler(trial.study));
    }
    if request.scheduler_state.is_some() {
        scopes.push(Scope::Scheduler(trial.study));
    }
    let states = lifecycle_states(tx, scopes)?;
    let targets = lifecycle_effect_targets(tx, &request.effects)?;
    let seen = lifecycle_seen(tx, trial.study)?;
    let (phase, changed) = {
        let facts = lifecycle_facts(
            tx,
            request.key.trial_id(),
            &seen,
            &states,
            Some(&record),
            &targets,
        )?;
        let plan = plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(request))?;
        let LifecyclePlan::AdvanceOutbox { phase, changed } = plan else {
            return Err(Error::Storage("outbox planner returned wrong plan".into()));
        };
        (phase, changed)
    };
    if !changed {
        return Ok(record.phase);
    }
    let mut record = record;
    if let Some(state) = &request.sampler_state {
        let data = to_json("a finalization sampler state", &state.data)?;
        put_state_row(tx, &Scope::Sampler(trial.study), state, &data)?;
        record.intent.sampler_state = Some(state.clone());
    }
    if let Some(state) = &request.scheduler_state {
        let data = to_json("a finalization scheduler state", &state.data)?;
        put_state_row(tx, &Scope::Scheduler(trial.study), state, &data)?;
        record.intent.scheduler_state = Some(state.clone());
    }
    for effect in &request.effects {
        if !record
            .intent
            .effects
            .iter()
            .any(|candidate| candidate.id == effect.id)
        {
            record.intent.effects.push(effect.clone());
        }
    }
    record.phase = phase;
    update_outbox(tx, &record)?;
    Ok(record.phase)
}

/// Claims one lifecycle reservation inside the caller's transaction.
fn claim_tx<C: Deref<Target = Connection>>(
    tx: &C,
    request: &ClaimRequest,
) -> Result<TrialOwnerToken> {
    let trial = match request.target {
        ClaimTarget::Reservation(reservation) => reservation.trial_id(),
        ClaimTarget::Paused(trial) => trial,
    };
    let current = trial_state_row(tx, trial)?;
    let expected = match request.target {
        ClaimTarget::Reservation(_) => TrialState::Waiting,
        ClaimTarget::Paused(_) => TrialState::Paused,
    };
    let states = if let Some((scope, _)) = request.state.as_ref() {
        lifecycle_states(tx, [scope.clone()])?
    } else {
        BTreeMap::new()
    };
    let seen = lifecycle_seen(tx, current.study)?;
    let (next_epoch, next_heartbeat_seq) = {
        let facts = lifecycle_facts(tx, trial, &seen, &states, None, &[])?;
        let plan = plan_lifecycle(&facts, LifecycleRequest::Claim(request))?;
        let LifecyclePlan::Claim {
            epoch,
            heartbeat_seq,
            ..
        } = plan
        else {
            return Err(Error::Storage("claim planner returned wrong plan".into()));
        };
        (epoch, heartbeat_seq)
    };
    let state_data = request
        .state
        .as_ref()
        .map(|(_, blob)| to_json("a lifecycle state blob", &blob.data))
        .transpose()?;

    put_param_batch(tx, current.study, trial, &request.params)?;
    if let Some((scope, blob)) = &request.state {
        put_state_row(
            tx,
            scope,
            blob,
            state_data
                .as_deref()
                .ok_or_else(|| Error::Storage("sqlite: missing lifecycle state encoding".into()))?,
        )?;
    }

    let changed = tx
        .execute(
            "UPDATE trial SET state = 'running', worker = ?1,
                    heartbeat_millis = ?2
             WHERE id = ?3 AND state = ?4
               AND EXISTS (
                   SELECT 1 FROM trial_lifecycle
                   WHERE trial = ?3 AND owner IS NULL
               )",
            rusqlite::params![
                to_i64(request.worker.get()),
                to_i64(request.heartbeat_millis),
                to_i64(trial.get()),
                state_text(expected),
            ],
        )
        .map_err(|err| sql("claiming a lifecycle trial", &err))?;
    if changed == 0 {
        return Err(Error::LeaseLost);
    }
    let metadata_changed = tx
        .execute(
            "UPDATE trial_lifecycle
             SET owner = ?1, epoch = ?2, heartbeat_seq = ?3
             WHERE trial = ?4 AND owner IS NULL",
            rusqlite::params![
                to_i64(request.worker.get()),
                to_i64(next_epoch),
                to_i64(next_heartbeat_seq),
                to_i64(trial.get()),
            ],
        )
        .map_err(|err| sql("recording the lifecycle claim", &err))?;
    if metadata_changed == 0 {
        return Err(Error::LeaseLost);
    }
    let lock = TrialLock {
        study: current.study,
        row: study_row(tx, current.study)?,
    };
    touch(tx, trial, &lock)?;

    Ok(TrialOwnerToken::from_parts(
        trial,
        request.worker,
        next_epoch,
    ))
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

/// Abandons an unclaimed lifecycle reservation inside the caller's transaction.
fn abandon_tx<C: Deref<Target = Connection>>(
    tx: &C,
    request: &AbandonRequest,
    finished_at: u64,
) -> Result<bool> {
    let trial = request.reservation.trial_id();
    let lifecycle = lifecycle_entry(tx, trial, "abandon")?;
    let current = trial_state_row(tx, trial)?;
    if current.state != TrialState::Waiting || lifecycle.owner.is_some() {
        return Ok(false);
    }

    let changed = tx
        .execute(
            "UPDATE trial SET state = 'failed', error = ?1,
                    finished_at_millis = ?2
             WHERE id = ?3 AND state = 'waiting'
               AND EXISTS (
                   SELECT 1 FROM trial_lifecycle
                   WHERE trial = ?3 AND owner IS NULL
               )",
            rusqlite::params![request.reason, to_i64(finished_at), to_i64(trial.get())],
        )
        .map_err(|err| sql("abandoning a lifecycle reservation", &err))?;
    if changed == 0 {
        return Ok(false);
    }
    let lock = TrialLock {
        study: current.study,
        row: study_row(tx, current.study)?,
    };
    touch(tx, trial, &lock)?;
    Ok(true)
}

/// Inserts one already-validated study while the caller owns the write lock.
fn insert_study<C: Deref<Target = Connection>>(tx: &C, cfg: &StudyConfig) -> Result<StudyId> {
    let directions = cfg
        .directions()
        .iter()
        .copied()
        .map(direction_text)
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

/// Reads the complete `SQLite`-backed storage snapshot inside one transaction.
fn read_snapshot_tx<C: Deref<Target = Connection>, F>(
    tx: &C,
    request: &SnapshotRequest,
    mut observe: F,
) -> Result<StorageSnapshot>
where
    F: FnMut(SnapshotStatement),
{
    let head: Option<i64> = tx
        .query_row(
            "SELECT seq FROM study WHERE id = ?1",
            [to_i64(request.study().get())],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| sql("reading a study head for a snapshot", &err))?;
    let head = to_u64(head.ok_or_else(|| no_study(request.study()))?);
    let deltas = read::load_deltas(tx, request.study(), request.cursor())?;
    let cursor = Cursor::new(head.max(request.cursor().get()));

    let mut scopes = request.concrete_scopes(&deltas);
    let named_prefixes = request.named_prefixes().collect::<Vec<_>>();
    if !named_prefixes.is_empty() {
        let names = {
            let mut statement = tx
                .prepare(
                    "SELECT name FROM state
                     WHERE scope = 'named' AND owner = ?1
                     ORDER BY name ASC",
                )
                .map_err(|err| sql("preparing named snapshot state enumeration", &err))?;
            statement
                .query_map([to_i64(request.study().get())], |row| {
                    row.get::<_, String>(0)
                })
                .map_err(|err| sql("enumerating named snapshot state", &err))?
                .collect::<rusqlite::Result<Vec<_>>>()
                .map_err(|err| sql("reading named snapshot state", &err))?
        };
        for name in names {
            if named_prefixes.iter().any(|prefix| name.starts_with(prefix)) {
                scopes.insert(Scope::Named(request.study(), name));
            }
        }
    }

    let states = snapshot_states(tx, scopes, &mut observe)?;
    let outboxes = if request.includes_outbox() {
        snapshot_outboxes(tx, request.study(), &mut observe)?
    } else {
        Vec::new()
    };

    Ok(StorageSnapshot::new(
        deltas,
        cursor,
        states,
        outboxes,
        SnapshotConsistency::Atomic,
    ))
}

/// `SQLite` may resolve a symlink before locating WAL/SHM files; protect both forms.
fn sqlite_backing_paths(path: Option<&Path>) -> Result<Vec<PathBuf>> {
    let Some(path) = path else {
        return Ok(Vec::new());
    };
    // SQLite reserves this exact spelling for an ephemeral database.
    if path == Path::new(":memory:") {
        return Ok(Vec::new());
    }
    let absolute = std::path::absolute(path)
        .map_err(|error| Error::Storage(format!("sqlite source path: {error}")))?;
    let mut roots = vec![absolute];
    if let Ok(canonical) = path.canonicalize()
        && !roots.contains(&canonical)
    {
        roots.push(canonical);
    }
    let mut paths = Vec::new();
    for root in roots {
        for suffix in ["-wal", "-shm", "-journal"] {
            let mut sidecar = root.as_os_str().to_os_string();
            sidecar.push(suffix);
            paths.push(PathBuf::from(sidecar));
        }
        paths.push(root);
    }
    Ok(paths)
}

impl Storage for SqliteStorage {
    fn backing_paths(&self) -> Option<Vec<PathBuf>> {
        Some(self.backing_paths.clone())
    }

    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        cfg.validate()?;
        self.write(|tx| insert_study(tx, &cfg))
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

    fn study_user_attrs(&self, study: StudyId) -> Result<UserAttrs> {
        self.read(|tx| {
            let raw: String = tx
                .query_row(
                    "SELECT user_attrs FROM study WHERE id = ?1",
                    [to_i64(study.get())],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| sql("reading study user attributes", &err))?
                .ok_or_else(|| no_study(study))?;
            from_json("study user attributes", &raw)
        })
    }

    fn set_study_user_attr(
        &self,
        study: StudyId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        validate_user_attr_key(key)?;
        self.write(|tx| {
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

            if lifecycle_row(tx, trial)?.is_some() {
                return Err(unsupported("try_transition"));
            }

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
            validate_param_batch(tx, lock.study, batch)?;

            // ---- commit -----------------------------------------------------
            put_param_batch(tx, lock.study, trial, batch)?;
            touch(tx, trial, &lock)
        })
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "report")?;
            put_report(tx, trial, step, values)?;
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

    fn set_trial_user_attr(
        &self,
        trial: TrialId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        validate_user_attr_key(key)?;
        self.write(|tx| {
            let lock = lock_trial(tx, trial, "set_trial_user_attr")?;
            put_trial_user_attr(tx, trial, key, value)?;
            touch(tx, trial, &lock)
        })
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        let data = to_json("a state blob", &blob.data)?;
        self.write(|tx| {
            if let Scope::Named(study, _) = &scope
                && is_reserved_finalization_scope(&scope, *study)
            {
                return Err(Error::Unsupported(
                    "the finalization claim state is reserved for lifecycle ownership".into(),
                ));
            }
            if let Some(trial) = managed_trial_for_scope(tx, &scope)? {
                return Err(unsupported(&format!("put_state for {trial}")));
            }
            match &scope {
                Scope::Study(study) | Scope::Named(study, _) => {
                    study_row(tx, *study)?;
                }
                Scope::Sampler(study) | Scope::Scheduler(study) => {
                    study_row(tx, *study)?;
                    let claim = finalization_blob(tx, *study)?;
                    validate_guarded_access(
                        claim.as_ref(),
                        *study,
                        None,
                        FinalizationWriteKind::CanonicalState,
                    )?;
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
            // A state write replaces; it never appends or merges, and `kind`
            // and `version` are part of what it replaces.
            put_state_row(tx, &scope, &blob, &data)?;
            // Deliberately NO `touch`: a state write is not a trial change, so
            // it produces no delta and does not advance the study's cursor.
            Ok(())
        })
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(self)
    }

    fn atomic_import(&self) -> Option<&dyn AtomicImportStorage> {
        Some(self)
    }

    fn study_catalog(&self) -> Option<&dyn StudyCatalog> {
        Some(self)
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

    #[allow(
        clippy::too_many_lines,
        reason = "the snapshot query assembles one backend-local read model"
    )]
    fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
        self.read(|tx| read_snapshot_tx(tx, request, |_| {}))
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

    fn sync_limited(&self, study: StudyId, cursor: Cursor, max_trials: usize) -> Result<SyncPage> {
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
            let (deltas, more) = read::load_deltas_limited(tx, study, cursor, max_trials)?;
            // A truncated page may only cover what it hands out, or the changes
            // the `LIMIT` left behind would be lost; an untruncated one is a
            // whole `sync` and so lands on the study head like one, which is
            // what lets a caller stop paging without a final empty round trip.
            let page = if more {
                deltas.last().map_or(cursor, |delta| Cursor::new(delta.seq))
            } else {
                Cursor::new(head.max(cursor.get()))
            };
            Ok(SyncPage {
                deltas,
                cursor: page,
                more,
            })
        })
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.read(|tx| read::load_trial(tx, trial))
    }
}

#[cfg(test)]
impl SqliteStorage {
    fn read_snapshot_with_probe(
        &self,
        request: &SnapshotRequest,
    ) -> Result<(StorageSnapshot, SnapshotQueryProbe)> {
        let mut probe = SnapshotQueryProbe::default();
        let snapshot = self.read(|tx| {
            read_snapshot_tx(tx, request, |statement| probe.statements.push(statement))
        })?;
        Ok((snapshot, probe))
    }
}

impl StudyCatalog for SqliteStorage {
    fn create_if_empty(&self, cfg: StudyConfig) -> Result<StudyCreateOutcome> {
        // Validate before checking occupancy: an invalid candidate remains an
        // error even when another process already owns the catalog.
        cfg.validate()?;
        self.write(|tx| {
            // `write` starts BEGIN IMMEDIATE, so this check and the insert
            // below share the same SQLite write lock with no TOCTOU window.
            let occupied: Option<i64> = tx
                .query_row("SELECT id FROM study LIMIT 1", [], |row| row.get(0))
                .optional()
                .map_err(|err| sql("checking whether the study catalog is empty", &err))?;
            if occupied.is_some() {
                return Ok(StudyCreateOutcome::Occupied);
            }
            Ok(StudyCreateOutcome::Created(insert_study(tx, &cfg)?))
        })
    }

    fn list_studies(&self) -> Result<Vec<StudySummary>> {
        self.read(|tx| {
            let mut statement = tx
                .prepare("SELECT id, name FROM study ORDER BY id ASC")
                .map_err(|err| sql("preparing the study catalog listing", &err))?;
            let mut rows = statement
                .query([])
                .map_err(|err| sql("reading the study catalog listing", &err))?;
            let mut studies = Vec::new();
            while let Some(row) = rows
                .next()
                .map_err(|err| sql("reading a study catalog row", &err))?
            {
                let id = row
                    .get::<_, i64>(0)
                    .map_err(|err| sql("reading a study catalog id", &err))?;
                let name = row
                    .get::<_, String>(1)
                    .map_err(|err| sql("reading a study catalog name", &err))?;
                studies.push(StudySummary::new(StudyId::new(to_u64(id)), name));
            }
            Ok(studies)
        })
    }

    fn find_by_name(&self, name: &str) -> Result<StudyLoadOutcome> {
        self.read(|tx| {
            let mut statement = tx
                .prepare("SELECT id FROM study WHERE name = ?1 ORDER BY id ASC LIMIT 2")
                .map_err(|err| sql("preparing the study-name lookup", &err))?;
            let mut rows = statement
                .query([name])
                .map_err(|err| sql("reading the study-name lookup", &err))?;
            let Some(row) = rows
                .next()
                .map_err(|err| sql("reading the first study-name match", &err))?
            else {
                return Ok(StudyLoadOutcome::NotFound);
            };
            let id = row
                .get::<_, i64>(0)
                .map_err(|err| sql("reading the matching study id", &err))?;
            if rows
                .next()
                .map_err(|err| sql("checking for duplicate study-name matches", &err))?
                .is_some()
            {
                return Ok(StudyLoadOutcome::Conflict);
            }
            Ok(StudyLoadOutcome::Loaded(StudyId::new(to_u64(id))))
        })
    }
}

impl TrialLifecycleStorage for SqliteStorage {
    fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
        self.read(|tx| {
            study_row(tx, study)?;
            let claim = finalization_blob(tx, study)?;
            read_finalization_observation(study, claim.as_ref())
        })
    }

    fn acquire_finalization(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<FinalizationToken> {
        self.write(|tx| {
            study_row(tx, request.study)?;
            let current = finalization_blob(tx, request.study)?;
            let (replacement, token) = plan_finalization_acquire(current.as_ref(), request)?;
            let data = to_json("finalization claim state", &replacement.data)?;
            put_state_row(tx, &finalization_scope(request.study), &replacement, &data)?;
            Ok(token)
        })
    }

    fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
        self.write(|tx| {
            study_row(tx, token.study())?;
            let current = finalization_blob(tx, token.study())?;
            let (replacement, observation) = plan_finalization_renew(current.as_ref(), token)?;
            let data = to_json("finalization claim state", &replacement.data)?;
            put_state_row(tx, &finalization_scope(token.study()), &replacement, &data)?;
            Ok(observation)
        })
    }

    fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
        self.write(|tx| {
            study_row(tx, token.study())?;
            let current = finalization_blob(tx, token.study())?;
            let (replacement, ()) = plan_finalization_release(current.as_ref(), token)?;
            let data = to_json("finalization claim state", &replacement.data)?;
            put_state_row(tx, &finalization_scope(token.study()), &replacement, &data)
        })
    }

    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        let now = self.options.clock.now_millis();
        self.write(|tx| {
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
        let trial = request.reservation.trial_id();
        let finished_at = self.options.clock.now_millis();
        self.write(|tx| {
            let lifecycle = lifecycle_entry(tx, trial, "abandon")?;
            let current = trial_state_row(tx, trial)?;
            if current.state != TrialState::Waiting || lifecycle.owner.is_some() {
                return Ok(false);
            }

            let changed = tx
                .execute(
                    "UPDATE trial SET state = 'failed', error = ?1,
                            finished_at_millis = ?2
                     WHERE id = ?3 AND state = 'waiting'
                       AND EXISTS (
                           SELECT 1 FROM trial_lifecycle
                           WHERE trial = ?3 AND owner IS NULL
                       )",
                    rusqlite::params![request.reason, to_i64(finished_at), to_i64(trial.get())],
                )
                .map_err(|err| sql("abandoning a lifecycle reservation", &err))?;
            if changed == 0 {
                return Ok(false);
            }
            let lock = TrialLock {
                study: current.study,
                row: study_row(tx, current.study)?,
            };
            touch(tx, trial, &lock)?;
            Ok(true)
        })
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        self.read(|tx| {
            let current = trial_state_row(tx, trial)?;
            let lifecycle = lifecycle_row(tx, trial)?;
            Ok(LeaseObservation::from_parts(
                trial,
                current.state,
                lifecycle.and_then(|row| row.owner),
                lifecycle.map_or(0, |row| row.epoch),
                current.heartbeat_millis,
                lifecycle.map_or(0, |row| row.heartbeat_seq),
            ))
        })
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        let trial = match request.target {
            ClaimTarget::Reservation(reservation) => reservation.trial_id(),
            ClaimTarget::Paused(trial) => trial,
        };
        self.write(|tx| {
            let current = trial_state_row(tx, trial)?;
            let expected = match request.target {
                ClaimTarget::Reservation(_) => TrialState::Waiting,
                ClaimTarget::Paused(_) => TrialState::Paused,
            };
            let states = if let Some((scope, _)) = request.state.as_ref() {
                lifecycle_states(tx, [scope.clone()])?
            } else {
                BTreeMap::new()
            };
            let seen = lifecycle_seen(tx, current.study)?;
            let (next_epoch, next_heartbeat_seq) = {
                let facts = lifecycle_facts(tx, trial, &seen, &states, None, &[])?;
                let plan = plan_lifecycle(&facts, LifecycleRequest::Claim(&request))?;
                let LifecyclePlan::Claim {
                    epoch,
                    heartbeat_seq,
                    ..
                } = plan
                else {
                    return Err(Error::Storage("claim planner returned wrong plan".into()));
                };
                (epoch, heartbeat_seq)
            };
            let state_data = request
                .state
                .as_ref()
                .map(|(_, blob)| to_json("a lifecycle state blob", &blob.data))
                .transpose()?;

            put_param_batch(tx, current.study, trial, &request.params)?;
            if let Some((scope, blob)) = &request.state {
                put_state_row(
                    tx,
                    scope,
                    blob,
                    state_data.as_deref().ok_or_else(|| {
                        Error::Storage("sqlite: missing lifecycle state encoding".into())
                    })?,
                )?;
            }

            let changed = tx
                .execute(
                    "UPDATE trial SET state = 'running', worker = ?1,
                            heartbeat_millis = ?2
                     WHERE id = ?3 AND state = ?4
                       AND EXISTS (
                           SELECT 1 FROM trial_lifecycle
                           WHERE trial = ?3 AND owner IS NULL
                       )",
                    rusqlite::params![
                        to_i64(request.worker.get()),
                        to_i64(request.heartbeat_millis),
                        to_i64(trial.get()),
                        state_text(expected),
                    ],
                )
                .map_err(|err| sql("claiming a lifecycle trial", &err))?;
            if changed == 0 {
                return Err(Error::LeaseLost);
            }
            let metadata_changed = tx
                .execute(
                    "UPDATE trial_lifecycle
                     SET owner = ?1, epoch = ?2, heartbeat_seq = ?3
                     WHERE trial = ?4 AND owner IS NULL",
                    rusqlite::params![
                        to_i64(request.worker.get()),
                        to_i64(next_epoch),
                        to_i64(next_heartbeat_seq),
                        to_i64(trial.get()),
                    ],
                )
                .map_err(|err| sql("recording the lifecycle claim", &err))?;
            if metadata_changed == 0 {
                return Err(Error::LeaseLost);
            }
            let lock = TrialLock {
                study: current.study,
                row: study_row(tx, current.study)?,
            };
            touch(tx, trial, &lock)?;

            Ok(TrialOwnerToken::from_parts(
                trial,
                request.worker,
                next_epoch,
            ))
        })
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        self.write(|tx| {
            if !token_matches(tx, request.token)? {
                return Err(Error::LeaseLost);
            }
            let current = trial_state_row(tx, request.token.trial_id())?;
            let lifecycle = lifecycle_entry(tx, request.token.trial_id(), "renew")?;
            let next_heartbeat_seq = lifecycle
                .heartbeat_seq
                .checked_add(1)
                .ok_or_else(|| overflow("heartbeat sequence"))?;
            let changed = tx
                .execute(
                    "UPDATE trial SET heartbeat_millis = ?1
                     WHERE id = ?2 AND state = 'running'
                       AND EXISTS (
                           SELECT 1 FROM trial_lifecycle
                           WHERE trial = ?2 AND owner = ?3 AND epoch = ?4
                       )",
                    rusqlite::params![
                        to_i64(request.heartbeat_millis),
                        to_i64(request.token.trial_id().get()),
                        to_i64(request.token.worker().get()),
                        to_i64(request.token.epoch()),
                    ],
                )
                .map_err(|err| sql("renewing a lifecycle heartbeat", &err))?;
            if changed == 0 {
                return Err(Error::LeaseLost);
            }
            let metadata_changed = tx
                .execute(
                    "UPDATE trial_lifecycle SET heartbeat_seq = ?1
                     WHERE trial = ?2 AND owner = ?3 AND epoch = ?4",
                    rusqlite::params![
                        to_i64(next_heartbeat_seq),
                        to_i64(request.token.trial_id().get()),
                        to_i64(request.token.worker().get()),
                        to_i64(request.token.epoch()),
                    ],
                )
                .map_err(|err| sql("recording a renewed heartbeat", &err))?;
            if metadata_changed == 0 {
                return Err(Error::LeaseLost);
            }
            let lock = TrialLock {
                study: current.study,
                row: study_row(tx, current.study)?,
            };
            touch(tx, request.token.trial_id(), &lock)?;
            Ok(LeaseObservation::from_parts(
                request.token.trial_id(),
                TrialState::Running,
                Some(request.token.worker()),
                request.token.epoch(),
                Some(request.heartbeat_millis),
                next_heartbeat_seq,
            ))
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one transaction owns stale-failure planning and application"
    )]
    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
        // `now_millis` and `grace_millis` are caller proof metadata. The
        // canonical sweeper proves that this complete observation stayed
        // unchanged over its local interval; SQLite must not compare that
        // clock with the owner's heartbeat clock. Its own clock is used only
        // for the durable terminal timestamp below.
        let FailStaleRequest {
            observation,
            reason,
            intent,
            now_millis,
            grace_millis,
            ..
        } = request;
        let trial = observation.trial_id();
        let finished_at = self.options.clock.now_millis();
        self.write(|tx| {
            let current = trial_state_row(tx, trial)?;
            let targets = lifecycle_effect_targets(tx, &intent.effects)?;
            let mut scopes = Vec::new();
            if intent.sampler_state.is_some() {
                scopes.push(Scope::Sampler(current.study));
            }
            if intent.scheduler_state.is_some() {
                scopes.push(Scope::Scheduler(current.study));
            }
            let states = lifecycle_states(tx, scopes)?;
            let seen = lifecycle_seen(tx, current.study)?;
            let existing_key = observation
                .owner()
                .map(|owner| OutboxKey::new(trial, owner, observation.epoch()));
            let existing_outbox = existing_key
                .map(|key| outbox_record(tx, key))
                .transpose()?
                .flatten();
            let stale_request =
                FailStaleRequest::new(observation, now_millis, grace_millis, reason.clone())
                    .with_intent(intent.clone());
            let plan = {
                let facts = lifecycle_facts(
                    tx,
                    trial,
                    &seen,
                    &states,
                    existing_outbox.as_ref(),
                    &targets,
                )?;
                plan_lifecycle(&facts, LifecycleRequest::FailStale(&stale_request))?
            };
            let key = match plan {
                LifecyclePlan::StaleRaceLost => return Ok(false),
                LifecyclePlan::StaleWon { key } => {
                    // A stale observation that lost its race is a successful
                    // no-op, even after finalization ownership activates.
                    // Check the canonical-state fence only for the winner,
                    // before any terminal/outbox mutation can publish.
                    if intent.sampler_state.is_some() || intent.scheduler_state.is_some() {
                        validate_finalization_write(
                            tx,
                            current.study,
                            None,
                            FinalizationWriteKind::CanonicalState,
                        )?;
                    }
                    key
                }
                _ => return Err(Error::Storage("stale planner returned wrong plan".into())),
            };
            let heartbeat = observation
                .heartbeat_millis()
                .ok_or_else(|| Error::Storage("sqlite: stale failure has no heartbeat".into()))?;
            let owner = key.worker();
            let changed = tx
                .execute(
                    "UPDATE trial SET state = 'failed', error = ?1,
                            finished_at_millis = ?2
                     WHERE id = ?3 AND state = ?4 AND heartbeat_millis = ?5",
                    rusqlite::params![
                        &reason,
                        to_i64(finished_at),
                        to_i64(trial.get()),
                        state_text(observation.state()),
                        to_i64(heartbeat),
                    ],
                )
                .map_err(|err| sql("failing a stale lifecycle trial", &err))?;
            if changed == 0 {
                return Ok(false);
            }
            let metadata_changed = tx
                .execute(
                    "UPDATE trial_lifecycle SET owner = NULL
                     WHERE trial = ?1 AND owner = ?2 AND epoch = ?3 AND heartbeat_seq = ?4",
                    rusqlite::params![
                        to_i64(trial.get()),
                        to_i64(owner.get()),
                        to_i64(observation.epoch()),
                        to_i64(observation.heartbeat_seq()),
                    ],
                )
                .map_err(|err| sql("clearing a stale lifecycle owner", &err))?;
            if metadata_changed == 0 {
                return Err(Error::LeaseLost);
            }
            if let Some(state) = &intent.sampler_state {
                let data = to_json("a stale-failure sampler state", &state.data)?;
                put_state_row(tx, &Scope::Sampler(current.study), state, &data)?;
            }
            if let Some(state) = &intent.scheduler_state {
                let data = to_json("a stale-failure scheduler state", &state.data)?;
                put_state_row(tx, &Scope::Scheduler(current.study), state, &data)?;
            }
            let lock = TrialLock {
                study: current.study,
                row: study_row(tx, current.study)?,
            };
            touch(tx, trial, &lock)?;
            insert_outbox(
                tx,
                &OutboxRecord {
                    key,
                    terminal: TerminalOutcome::Failed(reason),
                    phase: OutboxPhase::Initial,
                    intent,
                    completed_effects: Vec::new(),
                },
            )?;
            Ok(true)
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "all mutation variants must share one SQLite owner check and transaction"
    )]
    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        self.write(|tx| {
            let trial = request.token.trial_id();
            let current = trial_state_row(tx, trial)?;
            if matches!(
                &request.mutation,
                FencedMutation::PauseWithState {
                    sampler_state: Some(_),
                    ..
                } | FencedMutation::PauseWithState {
                    scheduler_state: Some(_),
                    ..
                }
            ) {
                validate_finalization_write(
                    tx,
                    current.study,
                    None,
                    FinalizationWriteKind::CanonicalState,
                )?;
            }
            let scopes = match &request.mutation {
                FencedMutation::PutState { scope, .. }
                | FencedMutation::PutConstraints { scope, .. } => vec![scope.clone()],
                FencedMutation::PauseWithState {
                    sampler_state,
                    scheduler_state,
                } => {
                    let mut scopes = Vec::new();
                    if sampler_state.is_some() {
                        scopes.push(Scope::Sampler(current.study));
                    }
                    if scheduler_state.is_some() {
                        scopes.push(Scope::Scheduler(current.study));
                    }
                    scopes
                }
                FencedMutation::WriteParams(_)
                | FencedMutation::Report { .. }
                | FencedMutation::SetUserAttr { .. }
                | FencedMutation::Pause => Vec::new(),
            };
            let states = lifecycle_states(tx, scopes)?;
            let seen = lifecycle_seen(tx, current.study)?;
            let (planned_pause, planned_constraint_arity) = {
                let facts = lifecycle_facts(tx, trial, &seen, &states, None, &[])?;
                let plan = plan_lifecycle(&facts, LifecycleRequest::Fenced(&request))?;
                let LifecyclePlan::Fenced {
                    pause,
                    constraint_arity,
                } = plan
                else {
                    return Err(Error::Storage("fenced planner returned wrong plan".into()));
                };
                (pause, constraint_arity)
            };

            let applied_pause = match request.mutation {
                FencedMutation::WriteParams(batch) => {
                    put_param_batch(tx, current.study, trial, &batch)?;
                    false
                }
                FencedMutation::Report { step, values } => {
                    put_report(tx, trial, step, &values)?;
                    false
                }
                FencedMutation::SetUserAttr { key, value } => {
                    put_trial_user_attr(tx, trial, &key, value)?;
                    false
                }
                FencedMutation::PutState { scope, blob } => {
                    let data = to_json("a lifecycle state blob", &blob.data)?;
                    put_state_row(tx, &scope, &blob, &data)?;
                    false
                }
                FencedMutation::PutConstraints { scope, blob, arity } => {
                    debug_assert_eq!(planned_constraint_arity, Some(arity));
                    put_constraints(tx, current.study, &scope, &blob, arity)?;
                    false
                }
                FencedMutation::Pause => {
                    let changed = tx
                        .execute(
                            "UPDATE trial SET state = 'paused'
                             WHERE id = ?1 AND state = 'running'
                               AND EXISTS (
                                   SELECT 1 FROM trial_lifecycle
                                   WHERE trial = ?1 AND owner = ?2 AND epoch = ?3
                               )",
                            rusqlite::params![
                                to_i64(trial.get()),
                                to_i64(request.token.worker().get()),
                                to_i64(request.token.epoch()),
                            ],
                        )
                        .map_err(|err| sql("pausing a lifecycle trial", &err))?;
                    if changed == 0 {
                        return Err(Error::LeaseLost);
                    }
                    let metadata_changed = tx
                        .execute(
                            "UPDATE trial_lifecycle SET owner = NULL
                             WHERE trial = ?1 AND owner = ?2 AND epoch = ?3",
                            rusqlite::params![
                                to_i64(trial.get()),
                                to_i64(request.token.worker().get()),
                                to_i64(request.token.epoch()),
                            ],
                        )
                        .map_err(|err| sql("clearing a paused lifecycle owner", &err))?;
                    if metadata_changed == 0 {
                        return Err(Error::LeaseLost);
                    }
                    true
                }
                FencedMutation::PauseWithState {
                    sampler_state,
                    scheduler_state,
                } => {
                    if let Some(state) = sampler_state {
                        let data = to_json("a pause sampler state", &state.data)?;
                        put_state_row(tx, &Scope::Sampler(current.study), &state, &data)?;
                    }
                    if let Some(state) = scheduler_state {
                        let data = to_json("a pause scheduler state", &state.data)?;
                        put_state_row(tx, &Scope::Scheduler(current.study), &state, &data)?;
                    }
                    let changed = tx
                        .execute(
                            "UPDATE trial SET state = 'paused'
                             WHERE id = ?1 AND state = 'running'
                               AND EXISTS (
                                   SELECT 1 FROM trial_lifecycle
                                   WHERE trial = ?1 AND owner = ?2 AND epoch = ?3
                               )",
                            rusqlite::params![
                                to_i64(trial.get()),
                                to_i64(request.token.worker().get()),
                                to_i64(request.token.epoch()),
                            ],
                        )
                        .map_err(|err| sql("pausing a lifecycle trial with state", &err))?;
                    if changed == 0 {
                        return Err(Error::LeaseLost);
                    }
                    let metadata_changed = tx
                        .execute(
                            "UPDATE trial_lifecycle SET owner = NULL
                             WHERE trial = ?1 AND owner = ?2 AND epoch = ?3",
                            rusqlite::params![
                                to_i64(trial.get()),
                                to_i64(request.token.worker().get()),
                                to_i64(request.token.epoch()),
                            ],
                        )
                        .map_err(|err| sql("clearing a paused lifecycle owner", &err))?;
                    if metadata_changed == 0 {
                        return Err(Error::LeaseLost);
                    }
                    true
                }
            };
            debug_assert_eq!(planned_pause, applied_pause);

            let lock = TrialLock {
                study: current.study,
                row: study_row(tx, current.study)?,
            };
            touch(tx, trial, &lock)
        })
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        self.terminal_with_intent(request, FinalizationIntent::default())
            .map(|_| ())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "terminal state, owner release, seam state, and outbox intent commit in one transaction"
    )]
    fn terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        self.write(|tx| {
            let trial = request.token.trial_id();
            let current = trial_state_row(tx, trial)?;
            if intent.sampler_state.is_some() || intent.scheduler_state.is_some() {
                validate_finalization_write(
                    tx,
                    current.study,
                    None,
                    FinalizationWriteKind::CanonicalState,
                )?;
            }
            let key = OutboxKey::from_token(request.token);
            let existing_outbox = outbox_record(tx, key)?;
            let targets = lifecycle_effect_targets(tx, &intent.effects)?;
            let mut scopes = Vec::new();
            if intent.sampler_state.is_some() {
                scopes.push(Scope::Sampler(current.study));
            }
            if intent.scheduler_state.is_some() {
                scopes.push(Scope::Scheduler(current.study));
            }
            let states = lifecycle_states(tx, scopes)?;
            let seen = lifecycle_seen(tx, current.study)?;
            {
                let facts = lifecycle_facts(
                    tx,
                    trial,
                    &seen,
                    &states,
                    existing_outbox.as_ref(),
                    &targets,
                )?;
                let _ = plan_lifecycle(
                    &facts,
                    LifecycleRequest::Terminal {
                        request: &request,
                        intent: &intent,
                    },
                )?;
            }
            if let TerminalOutcome::Complete(values) = &request.outcome {
                put_values(tx, trial, values)?;
            }

            if let Some(state) = &intent.sampler_state {
                let data = to_json("a terminal sampler state", &state.data)?;
                put_state_row(tx, &Scope::Sampler(current.study), state, &data)?;
            }
            if let Some(state) = &intent.scheduler_state {
                let data = to_json("a terminal scheduler state", &state.data)?;
                put_state_row(tx, &Scope::Scheduler(current.study), state, &data)?;
            }

            let finished_at = self.options.clock.now_millis();
            let changed = match &request.outcome {
                TerminalOutcome::Complete(_) => tx.execute(
                    "UPDATE trial SET state = 'complete', finished_at_millis = ?1
                         WHERE id = ?2 AND state = 'running'
                           AND EXISTS (
                               SELECT 1 FROM trial_lifecycle
                               WHERE trial = ?2 AND owner = ?3 AND epoch = ?4
                           )",
                    rusqlite::params![
                        to_i64(finished_at),
                        to_i64(trial.get()),
                        to_i64(request.token.worker().get()),
                        to_i64(request.token.epoch()),
                    ],
                ),
                TerminalOutcome::Pruned => tx.execute(
                    "UPDATE trial SET state = 'pruned', finished_at_millis = ?1
                         WHERE id = ?2 AND state = 'running'
                           AND EXISTS (
                               SELECT 1 FROM trial_lifecycle
                               WHERE trial = ?2 AND owner = ?3 AND epoch = ?4
                           )",
                    rusqlite::params![
                        to_i64(finished_at),
                        to_i64(trial.get()),
                        to_i64(request.token.worker().get()),
                        to_i64(request.token.epoch()),
                    ],
                ),
                TerminalOutcome::Failed(reason) => tx.execute(
                    "UPDATE trial SET state = 'failed', error = ?1,
                                finished_at_millis = ?2
                         WHERE id = ?3 AND state = 'running'
                           AND EXISTS (
                               SELECT 1 FROM trial_lifecycle
                               WHERE trial = ?3 AND owner = ?4 AND epoch = ?5
                           )",
                    rusqlite::params![
                        reason,
                        to_i64(finished_at),
                        to_i64(trial.get()),
                        to_i64(request.token.worker().get()),
                        to_i64(request.token.epoch()),
                    ],
                ),
            }
            .map_err(|err| sql("committing a lifecycle terminal state", &err))?;
            if changed == 0 {
                return Err(Error::LeaseLost);
            }
            let metadata_changed = tx
                .execute(
                    "UPDATE trial_lifecycle SET owner = NULL
                     WHERE trial = ?1 AND owner = ?2 AND epoch = ?3",
                    rusqlite::params![
                        to_i64(trial.get()),
                        to_i64(request.token.worker().get()),
                        to_i64(request.token.epoch()),
                    ],
                )
                .map_err(|err| sql("clearing a terminal lifecycle owner", &err))?;
            if metadata_changed == 0 {
                return Err(Error::LeaseLost);
            }
            let lock = TrialLock {
                study: current.study,
                row: study_row(tx, current.study)?,
            };
            touch(tx, trial, &lock)?;
            insert_outbox(
                tx,
                &OutboxRecord {
                    key,
                    terminal: request.outcome,
                    phase: OutboxPhase::Initial,
                    intent,
                    completed_effects: Vec::new(),
                },
            )?;
            Ok(key)
        })
    }

    fn terminal_with_intent_owned(
        &self,
        owner: FinalizationToken,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        let finished_at = self.options.clock.now_millis();
        self.write(|tx| terminal_with_intent_tx(tx, finished_at, request, intent, Some(owner)))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one SQLite transaction owns the complete outbox phase state machine"
    )]
    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        self.write(|tx| {
            let Some(record) = outbox_record(tx, request.key)? else {
                return Err(missing_outbox(tx, request.key)?);
            };
            let trial = trial_state_row(tx, request.key.trial_id())?;
            // Replaying an already-passed or done phase is a legacy-safe
            // no-op.  Ownership activation must not turn that replay into a
            // failure because it publishes nothing.  The owned counterpart
            // validates its explicit token in `advance_outbox_tx`.
            if record.phase.is_done() || record.phase > request.phase {
                return Ok(record.phase);
            }
            if request.sampler_state.is_some()
                || request.scheduler_state.is_some()
                || matches!(request.phase, OutboxPhase::Initial | OutboxPhase::Sampler)
            {
                let kind = if request.sampler_state.is_some() || request.scheduler_state.is_some() {
                    FinalizationWriteKind::CanonicalState
                } else {
                    FinalizationWriteKind::InitialSamplerAdvance
                };
                validate_finalization_write(tx, trial.study, None, kind)?;
            }
            let mut scopes = Vec::new();
            if request.sampler_state.is_some() {
                scopes.push(Scope::Sampler(trial.study));
            }
            if request.scheduler_state.is_some() {
                scopes.push(Scope::Scheduler(trial.study));
            }
            let states = lifecycle_states(tx, scopes)?;
            let targets = lifecycle_effect_targets(tx, &request.effects)?;
            let seen = lifecycle_seen(tx, trial.study)?;
            let (phase, changed) = {
                let facts = lifecycle_facts(
                    tx,
                    request.key.trial_id(),
                    &seen,
                    &states,
                    Some(&record),
                    &targets,
                )?;
                let plan = plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&request))?;
                let LifecyclePlan::AdvanceOutbox { phase, changed } = plan else {
                    return Err(Error::Storage("outbox planner returned wrong plan".into()));
                };
                (phase, changed)
            };
            if !changed {
                return Ok(record.phase);
            }
            let mut record = record;
            if let Some(state) = &request.sampler_state {
                let data = to_json("a finalization sampler state", &state.data)?;
                put_state_row(tx, &Scope::Sampler(trial.study), state, &data)?;
                record.intent.sampler_state = Some(state.clone());
            }
            if let Some(state) = &request.scheduler_state {
                let data = to_json("a finalization scheduler state", &state.data)?;
                put_state_row(tx, &Scope::Scheduler(trial.study), state, &data)?;
                record.intent.scheduler_state = Some(state.clone());
            }
            for effect in &request.effects {
                if !record
                    .intent
                    .effects
                    .iter()
                    .any(|candidate| candidate.id == effect.id)
                {
                    record.intent.effects.push(effect.clone());
                }
            }
            record.phase = phase;
            update_outbox(tx, &record)?;
            Ok(record.phase)
        })
    }

    fn advance_outbox_owned(
        &self,
        owner: FinalizationToken,
        request: OutboxAdvanceRequest,
        _operation: atune_core::telemetry::OperationId,
    ) -> Result<OutboxPhase> {
        self.write(|tx| advance_outbox_tx(tx, &request, Some(owner)))
    }

    fn mutate_owned(&self, owner: FinalizationToken, request: FencedMutationRequest) -> Result<()> {
        self.write(|tx| fenced_mutate_tx(tx, request, Some(owner)))
    }

    fn get_outbox(&self, key: OutboxKey) -> Result<Option<OutboxRecord>> {
        self.read(|tx| outbox_record(tx, key))
    }

    fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
        self.read(|tx| {
            let mut statement = tx
                .prepare(
                    "SELECT trial, worker, epoch
                     FROM outbox ORDER BY trial ASC, worker ASC, epoch ASC",
                )
                .map_err(|err| sql("listing finalization outboxes", &err))?;
            let keys = statement
                .query_map([], |row| {
                    Ok(OutboxKey::new(
                        TrialId::new(to_u64(row.get::<_, i64>(0)?)),
                        WorkerId::new(to_u64(row.get::<_, i64>(1)?)),
                        to_u64(row.get::<_, i64>(2)?),
                    ))
                })
                .map_err(|err| sql("listing finalization outbox keys", &err))?
                .collect::<rusqlite::Result<Vec<_>>>()
                .map_err(|err| sql("reading finalization outbox keys", &err))?;
            keys.into_iter()
                .map(|key| {
                    outbox_record(tx, key)?.ok_or_else(|| {
                        Error::Storage(format!("sqlite: outbox {key:?} disappeared during listing"))
                    })
                })
                .collect()
        })
    }

    fn list_outbox_page(&self, request: OutboxPageRequest) -> Result<OutboxPage> {
        self.read(|tx| list_outbox_page_tx(tx, &request))
    }

    fn complete_outbox_effect(&self, request: OutboxEffectCompletion) -> Result<()> {
        self.write(|tx| {
            let Some(mut record) = outbox_record(tx, request.key.outbox())? else {
                return Err(missing_outbox(tx, request.key.outbox())?);
            };
            let effect = find_effect(&record, request.key)?;
            if record.completed_effects.contains(&request.key) {
                return Ok(());
            }
            if matches!(effect.effect, OutboxEffect::CreateReplacement(_)) {
                let found: Option<i64> = tx
                    .query_row(
                        "SELECT replacement_trial FROM outbox_replacement
                         WHERE trial = ?1 AND worker = ?2 AND epoch = ?3 AND effect = ?4",
                        rusqlite::params![
                            to_i64(request.key.outbox().trial_id().get()),
                            to_i64(request.key.outbox().worker().get()),
                            to_i64(request.key.outbox().epoch()),
                            i64::from(request.key.effect_id()),
                        ],
                        |row| row.get(0),
                    )
                    .optional()
                    .map_err(|err| sql("checking replacement effect completion", &err))?;
                if found.is_none() {
                    return Err(Error::Conflict(
                        "replacement effect must be completed by create_replacement".into(),
                    ));
                }
            }
            record.completed_effects.push(request.key);
            update_outbox(tx, &record)
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one transaction owns replacement planning and application"
    )]
    fn create_replacement(&self, effect_key: OutboxEffectKey) -> Result<ReplacementOutcome> {
        let now = self.options.clock.now_millis();
        self.write(|tx| {
            let Some(mut record) = outbox_record(tx, effect_key.outbox())? else {
                return Err(missing_outbox(tx, effect_key.outbox())?);
            };
            let effect = find_effect(&record, effect_key)?.clone();
            let existing: Option<i64> = tx
                .query_row(
                    "SELECT replacement_trial FROM outbox_replacement
                     WHERE trial = ?1 AND worker = ?2 AND epoch = ?3 AND effect = ?4",
                    rusqlite::params![
                        to_i64(effect_key.outbox().trial_id().get()),
                        to_i64(effect_key.outbox().worker().get()),
                        to_i64(effect_key.outbox().epoch()),
                        i64::from(effect_key.effect_id()),
                    ],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| sql("reading replacement effect idempotency", &err))?;
            if let Some(trial) = existing {
                return Ok(ReplacementOutcome::AlreadyCreated(
                    TrialReservation::from_parts(TrialId::new(to_u64(trial))),
                ));
            }
            let source = trial_state_row(tx, effect_key.outbox().trial_id())?;
            let next_scope = replacement_scope(source.study, TrialId::new(next_trial_id(tx)?));
            let states = lifecycle_states(tx, [next_scope])?;
            let targets = lifecycle_effect_targets(tx, &record.intent.effects)?;
            let seen = lifecycle_seen(tx, source.study)?;
            let plan = {
                let facts = lifecycle_facts(
                    tx,
                    effect_key.outbox().trial_id(),
                    &seen,
                    &states,
                    Some(&record),
                    &targets,
                )?;
                plan_lifecycle(&facts, LifecycleRequest::CreateReplacement(effect_key))?
            };
            let (planned_trial, planned_number, planned_metadata) = match plan {
                LifecyclePlan::ReplacementExhausted => return Ok(ReplacementOutcome::Exhausted),
                LifecyclePlan::CreateReplacement {
                    trial,
                    number,
                    metadata,
                } => (trial, number, metadata),
                _ => {
                    return Err(Error::Storage(
                        "replacement planner returned wrong plan".into(),
                    ));
                }
            };
            let OutboxEffect::CreateReplacement(replacement) = effect.effect else {
                return Err(Error::Storage(
                    "replacement planner accepted a non-replacement effect".into(),
                ));
            };
            let replacement_state = planned_metadata;
            if study_row(tx, source.study)?.next_number != planned_number {
                return Err(Error::Storage(
                    "sqlite: replacement number disagrees with lifecycle plan".into(),
                ));
            }
            let outcome = reserve_lifecycle_trial_tx(
                tx,
                source.study,
                replacement.max_trials,
                Some(&replacement.template),
                replacement.attempt,
                now,
            )?;
            let ReservationOutcome::Created(reservation) = outcome else {
                return Ok(ReplacementOutcome::Exhausted);
            };
            if reservation.trial_id() != planned_trial {
                return Err(Error::Storage(
                    "sqlite: replacement identity disagrees with lifecycle plan".into(),
                ));
            }
            let replacement_scope = replacement_scope(source.study, reservation.trial_id());
            let data = to_json("replacement metadata", &replacement_state.data)?;
            put_state_row(tx, &replacement_scope, &replacement_state, &data)?;
            tx.execute(
                "INSERT INTO outbox_replacement
                    (trial, worker, epoch, effect, replacement_trial)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                rusqlite::params![
                    to_i64(effect_key.outbox().trial_id().get()),
                    to_i64(effect_key.outbox().worker().get()),
                    to_i64(effect_key.outbox().epoch()),
                    i64::from(effect_key.effect_id()),
                    to_i64(reservation.trial_id().get()),
                ],
            )
            .map_err(|err| sql("recording replacement effect idempotency", &err))?;
            if !record.completed_effects.contains(&effect_key) {
                record.completed_effects.push(effect_key);
                update_outbox(tx, &record)?;
            }
            Ok(ReplacementOutcome::Created(reservation))
        })
    }

    fn put_finalized_state(&self, request: FinalizedStateRequest) -> Result<()> {
        self.write(|tx| {
            let current = trial_state_row(tx, request.trial)?;
            let states = lifecycle_states(tx, [request.scope.clone()])?;
            let seen = lifecycle_seen(tx, current.study)?;
            let facts = lifecycle_facts(tx, request.trial, &seen, &states, None, &[])?;
            let plan = plan_lifecycle(&facts, LifecycleRequest::FinalizedState(&request))?;
            debug_assert!(matches!(plan, LifecyclePlan::FinalizedState));
            let data = to_json("a finalized state blob", &request.blob.data)?;
            put_state_row(tx, &request.scope, &request.blob, &data)
        })
    }
}
