use atune_core::clock::{Clock, SystemClock};
use atune_core::error::{Error, Result};
use atune_core::id::WorkerId;
use rusqlite::{Connection, Transaction, TransactionBehavior};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use super::{connection, encode, schema};
use std::time;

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
    pub(super) worker: WorkerId,
    /// The clock `created_at_millis` and `finished_at_millis` come from.
    pub(super) clock: Arc<dyn Clock>,
    /// How long to wait for the write lock.
    pub(super) busy_timeout_millis: u64,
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
    /// [`atune_core::trial::FrozenTrial::worker`] names, and therefore what tells a human which
    /// process is sitting on a trial that stopped heartbeating.
    #[must_use]
    pub const fn worker(mut self, worker: WorkerId) -> Self {
        self.worker = worker;
        self
    }

    /// Uses `clock` for the two timestamps the [`atune_core::storage::Storage`] trait has no
    /// parameter for.
    ///
    /// [`heartbeat`](atune_core::storage::Storage::heartbeat)'s stamp always comes from the caller;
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
    fn busy_timeout(&self) -> time::Duration {
        time::Duration::from_millis(self.busy_timeout_millis.min(MAX_BUSY_TIMEOUT_MILLIS))
    }
}

/// A [`atune_core::storage::Storage`] backend over a single `SQLite` database.
///
/// See the [module documentation](crate::sqlite) for the schema, the float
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
    pub(super) backing_paths: Vec<PathBuf>,
    /// Serializes all operations, including a multi-call import transaction.
    ///
    /// The connection mutex protects one `SQLite` handle. An atomic import
    /// holds it from `BEGIN IMMEDIATE` through commit or rollback; this second
    /// mutex prevents any ordinary operation from observing its intermediate
    /// savepoints while the core import interpreter runs.
    pub(super) operation_gate: Mutex<()>,
    /// The connection. `Mutex` rather than `RwLock` because even a read needs
    /// `&mut Connection` to open its snapshot transaction.
    pub(super) conn: Mutex<Connection>,
    /// The database's path; `None` for an in-memory database.
    pub(super) path: Option<PathBuf>,
    /// The knobs this handle was opened with.
    pub(super) options: SqliteOptions,
    /// Whether the connection was opened `SQLITE_OPEN_READONLY`, in which case
    /// every mutation is refused here rather than by `SQLite`.
    pub(super) read_only: bool,
}

impl SqliteStorage {
    pub(super) fn read_only_write_error(&self) -> Error {
        Error::Storage(format!(
            "sqlite {}: this handle was opened read-only and cannot write; \
             reopen it with `SqliteStorage::try_new`",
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
    /// at), or if migrating it forward fails. [`Error::Incompatible`] if the
    /// file carries no atune schema version but already holds tables — another
    /// program's database, such as an Optuna RDB — which is refused with
    /// nothing written.
    pub fn try_new(path: impl AsRef<Path>) -> Result<Self> {
        Self::try_new_with_options(path, SqliteOptions::new())
    }

    /// Opens the database at `path` with explicit options.
    ///
    /// # Errors
    ///
    /// As [`try_new`](SqliteStorage::try_new).
    pub fn try_new_with_options(path: impl AsRef<Path>, options: SqliteOptions) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let conn = Connection::open(&path).map_err(|err| {
            encode::sql(&format!("opening the database at {}", path.display()), &err)
        })?;
        Self::try_new_with_connection(conn, Some(path), options)
    }

    /// Opens the database at `path` for **read-only** queries.
    ///
    /// This is the path a pure reader — a dashboard, `atune best`, `atune
    /// trials`, anything that only inspects a study — should take, and it is the
    /// twin of [`atune_core::storage::JournalStorage::try_new_read_only`]. Unlike
    /// [`try_new`](SqliteStorage::try_new) it **neither creates the file nor writes to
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
    /// The returned handle serves every *read* of the [`atune_core::storage::Storage`] trait —
    /// [`study_config`](atune_core::storage::Storage::study_config), [`sync`](atune_core::storage::Storage::sync),
    /// [`get_trial`](atune_core::storage::Storage::get_trial), [`get_state`](atune_core::storage::Storage::get_state). A
    /// *mutating* call fails with [`Error::Storage`] naming the handle as
    /// read-only. This is an inherent method, not part of the frozen [`atune_core::storage::Storage`]
    /// trait.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file does not exist or cannot be read, or if
    /// its schema version is not the one this build reads: a **newer** version
    /// is refused (as [`try_new`](SqliteStorage::try_new) refuses it) and an **older**
    /// one is reported as needing a migration this handle may not perform —
    /// reopen it writable. [`Error::Incompatible`] for another program's
    /// database, as [`try_new`](SqliteStorage::try_new) refuses it.
    ///
    /// [`JournalStorage::try_new_read_only`]: atune_core::storage::JournalStorage::try_new_read_only
    pub fn try_new_read_only(path: impl AsRef<Path>) -> Result<Self> {
        Self::try_new_read_only_with_options(path, SqliteOptions::new())
    }

    /// Opens the database at `path` read-only with explicit options.
    ///
    /// Only [`busy_timeout_millis`](SqliteOptions::busy_timeout_millis) has any
    /// effect: a read-only handle writes nothing, so it stamps no worker and
    /// reads no clock.
    ///
    /// # Errors
    ///
    /// As [`try_new_read_only`](SqliteStorage::try_new_read_only).
    pub fn try_new_read_only_with_options(
        path: impl AsRef<Path>,
        options: SqliteOptions,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let conn =
            Connection::open_with_flags(&path, connection::read_only_flags()).map_err(|err| {
                encode::sql(
                    &format!("opening the database at {} read-only", path.display()),
                    &err,
                )
            })?;
        // The busy handler first, exactly as in `prepare`: a reader still meets
        // the writer's lock, it just never takes one of its own.
        conn.busy_timeout(options.busy_timeout())
            .map_err(|err| encode::sql("setting the busy timeout", &err))?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")
            .map_err(|err| encode::sql("applying the connection pragmas", &err))?;
        // Probe before anything else, so the one obscure failure a read-only
        // open can produce names its cause. See the doc above: a WAL reader
        // still needs `SQLite` to create the `-shm` side file, so an unwritable
        // *directory* fails here — with SQLITE_READONLY from whatever statement
        // ran first, which explains nothing.
        conn.query_row("PRAGMA user_version", [], |row| row.get::<_, i64>(0))
            .map_err(|err| {
                if connection::is_read_only_fault(&err) {
                    Error::Storage(format!(
                        "sqlite: {} could not be opened for reading: a WAL database needs SQLite \
                         to create its `-shm` side file even for a read-only connection, so the \
                         enclosing directory must be writable (a SQLite protocol requirement, not \
                         an atune one); use JournalStorage for a read-only filesystem: {err}",
                        path.display()
                    ))
                } else {
                    encode::sql(&format!("reading {}", path.display()), &err)
                }
            })?;
        // Deliberately no journal-mode switch and no migration: both write.
        schema::check_readable(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            backing_paths: connection::sqlite_backing_paths(Some(&path))?,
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
    pub fn try_new_in_memory() -> Result<Self> {
        Self::try_new_in_memory_with_options(SqliteOptions::new())
    }

    /// An ephemeral database with explicit options.
    ///
    /// # Errors
    ///
    /// As [`try_new_in_memory`](SqliteStorage::try_new_in_memory).
    pub fn try_new_in_memory_with_options(options: SqliteOptions) -> Result<Self> {
        let conn = Connection::open_in_memory()
            .map_err(|err| encode::sql("opening an in-memory database", &err))?;
        Self::try_new_with_connection(conn, None, options)
    }

    /// The schema version stamped on the database at `path`.
    ///
    /// `Ok(None)` if there is no file there. `Ok(Some(0))` means the file
    /// exists but carries no atune schema yet. This is the way to ask "was this
    /// written by a newer atune?" **without** opening the study — which
    /// [`try_new`](SqliteStorage::try_new) would refuse to do.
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
        let conn = Connection::open_with_flags(path, connection::read_only_flags())
            .map_err(|err| encode::sql(&format!("opening {} read-only", path.display()), &err))?;
        schema::version_of(&conn).map(Some)
    }

    /// The database's path, or `None` for an in-memory database.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Whether this handle was opened read-only
    /// ([`try_new_read_only`](SqliteStorage::try_new_read_only)), in which case every
    /// mutating [`atune_core::storage::Storage`] call fails.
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
            .map_err(|err| encode::sql("reading the journal mode", &err))
    }

    // ------------------------------------------------------------ internals

    /// Applies the pragmas and the migration ladder to a fresh connection.
    fn try_new_with_connection(
        conn: Connection,
        path: Option<PathBuf>,
        options: SqliteOptions,
    ) -> Result<Self> {
        // The busy handler goes on FIRST, before any statement that can meet a
        // lock. It used to be installed after the journal-mode switch, and *N*
        // workers opening one not-yet-existing study then lost most of their
        // opens to an immediate `SQLITE_BUSY` — the backend's own headline use
        // case, broken by two lines being in the wrong order.
        let mut conn = conn;
        conn.busy_timeout(options.busy_timeout())
            .map_err(|err| encode::sql("setting the busy timeout", &err))?;
        // NORMAL is the standard WAL pairing: a commit does not fsync, but the
        // database can only lose the tail of the very last transactions on a
        // *power* loss, never on a process crash — and a killed worker is the
        // failure this backend actually meets. Neither pragma takes a lock.
        conn.execute_batch("PRAGMA synchronous = NORMAL; PRAGMA foreign_keys = ON;")
            .map_err(|err| encode::sql("applying the connection pragmas", &err))?;
        // Before the WAL switch, which rewrites the header of a rollback-journal
        // file: a foreign database must be refused with nothing written.
        schema::refuse_foreign(&conn)?;
        connection::select_wal(&conn, path.as_deref(), options.busy_timeout())?;
        schema::migrate(&mut conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            backing_paths: connection::sqlite_backing_paths(path.as_deref())?,
            operation_gate: Mutex::new(()),
            path,
            options,
            read_only: false,
        })
    }

    /// Takes the connection, reporting poisoning as a storage fault.
    pub(super) fn lock(&self) -> Result<MutexGuard<'_, Connection>> {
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
    pub(super) fn operation_lock(&self) -> Result<MutexGuard<'_, ()>> {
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
    /// transaction rolls back and nothing was written. An error from the
    /// `COMMIT` itself is [`Error::OutcomeUncertain`], as for an atomic import
    /// `SQLite` may report one after the write became durable.
    pub(super) fn write<T>(&self, op: impl FnOnce(&Transaction<'_>) -> Result<T>) -> Result<T> {
        let _operation = self.operation_lock()?;
        if self.read_only {
            return Err(self.read_only_write_error());
        }
        let mut guard = self.lock()?;
        let tx = guard
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| encode::sql("starting a write transaction", &err))?;
        let value = op(&tx)?;
        tx.commit().map_err(|err| {
            Error::OutcomeUncertain(format!("sqlite: write commit failed: {err}"))
        })?;
        Ok(value)
    }

    /// Runs a read inside one deferred transaction, so a snapshot spread over
    /// several tables is consistent.
    pub(super) fn read<T>(&self, op: impl FnOnce(&Transaction<'_>) -> Result<T>) -> Result<T> {
        let _operation = self.operation_lock()?;
        let mut guard = self.lock()?;
        let tx = guard
            .transaction_with_behavior(TransactionBehavior::Deferred)
            .map_err(|err| encode::sql("starting a read transaction", &err))?;
        let value = op(&tx)?;
        tx.commit()
            .map_err(|err| encode::sql("finishing a read transaction", &err))?;
        Ok(value)
    }
}
