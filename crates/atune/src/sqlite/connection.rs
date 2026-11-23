//! Opening the database file: read-only connection flags, busy and
//! read-only fault classification, the WAL conversion, and the backing paths
//! a handle protects.

use super::encode;
use atune_core::error::{Error, Result};
use rusqlite::{Connection, ErrorCode, OpenFlags, ffi};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use std::{path, thread};

/// How long to sleep between two attempts at the WAL conversion, at most.
///
/// The retry backs off from 1 ms to this; the cap keeps a handle that lost the
/// race from sitting idle long after the winner finished.
pub(super) const WAL_RETRY_CAP: Duration = Duration::from_millis(20);

/// The flags a read-only connection opens with: no `CREATE`, no write.
pub(super) fn read_only_flags() -> OpenFlags {
    OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI | OpenFlags::SQLITE_OPEN_NO_MUTEX
}

/// Whether a `rusqlite` failure is "somebody else holds the lock".
///
/// `SQLITE_BUSY` and `SQLITE_LOCKED` are the same answer at this level: the
/// operation did not happen and retrying it later may work.
pub(super) fn is_busy(err: &rusqlite::Error) -> bool {
    matches!(
        err,
        rusqlite::Error::SqliteFailure(
            ffi::Error {
                code: ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked,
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
pub(super) fn is_read_only_fault(err: &rusqlite::Error) -> bool {
    matches!(
        err,
        rusqlite::Error::SqliteFailure(
            ffi::Error {
                code: ErrorCode::ReadOnly | ErrorCode::CannotOpen,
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
pub(super) fn mode_is_settled(mode: &str) -> bool {
    mode.eq_ignore_ascii_case("wal") || mode.eq_ignore_ascii_case("memory")
}

/// Reads the journal mode a connection is currently in.
pub(super) fn journal_mode_of(conn: &Connection) -> rusqlite::Result<String> {
    conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))
}

/// What one read of the journal mode says about the WAL negotiation.
#[derive(Debug)]
enum ModeProbe {
    /// The mode is settled; the negotiation is over.
    Settled,
    /// Not settled yet, and nothing stood in the way of reading it.
    Pending,
    /// Another handle holds the lock; a later attempt may succeed.
    Busy(rusqlite::Error),
}

/// Classifies a journal-mode read. A fault other than contention ends the
/// negotiation as itself rather than being retried or reported as a lock.
fn probe_mode(read: rusqlite::Result<String>) -> Result<ModeProbe> {
    match read {
        Ok(mode) if mode_is_settled(&mode) => Ok(ModeProbe::Settled),
        Ok(_) => Ok(ModeProbe::Pending),
        Err(err) if is_busy(&err) => Ok(ModeProbe::Busy(err)),
        Err(err) => Err(encode::sql("reading the journal mode", &err)),
    }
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
///
/// `budget` bounds the whole negotiation, not each statement. The busy handler
/// still governs the journal-mode statements, so before each one it is cut to
/// what is left of the budget; otherwise every statement that met the lock
/// could wait out a fresh full budget. The configured wait is restored for the
/// statements that follow.
pub(super) fn select_wal(conn: &Connection, path: Option<&Path>, budget: Duration) -> Result<()> {
    let negotiated = negotiate_wal(conn, path, budget);
    let restored = conn
        .busy_timeout(budget)
        .map_err(|err| encode::sql("restoring the busy timeout", &err));
    negotiated.and(restored)
}

/// Caps the busy handler for the next statement at what is left of `budget`.
fn wait_at_most(conn: &Connection, budget: Duration, start: Instant) -> Result<()> {
    conn.busy_timeout(budget.saturating_sub(start.elapsed()))
        .map_err(|err| encode::sql("setting the busy timeout", &err))
}

/// The retry loop of [`select_wal`], run under budget-capped busy waits.
fn negotiate_wal(conn: &Connection, path: Option<&Path>, budget: Duration) -> Result<()> {
    let start = Instant::now();
    let mut backoff = Duration::from_millis(1);
    let mut last: Option<rusqlite::Error> = None;

    loop {
        match attempt_wal_selection(conn, path, budget, start)? {
            WalAttempt::Settled => return Ok(()),
            WalAttempt::Retry(err) => last = err.or(last),
        }
        if start.elapsed() >= budget {
            break;
        }
        thread::sleep(backoff.min(budget.saturating_sub(start.elapsed())));
        backoff = (backoff * 2).min(WAL_RETRY_CAP);
    }

    finish_wal_negotiation(conn, path, budget, start, last)
}

enum WalAttempt {
    Settled,
    Retry(Option<rusqlite::Error>),
}

fn attempt_wal_selection(
    conn: &Connection,
    path: Option<&Path>,
    budget: Duration,
    start: Instant,
) -> Result<WalAttempt> {
    let mut last = match probe_wal_before_selection(conn, budget, start)? {
        ModeProbe::Settled => return Ok(WalAttempt::Settled),
        ModeProbe::Pending => None,
        ModeProbe::Busy(err) => Some(err),
    };
    wait_at_most(conn, budget, start)?;
    match request_wal_mode(conn, path)? {
        WalAttempt::Settled => return Ok(WalAttempt::Settled),
        WalAttempt::Retry(err) => last = err.or(last),
    }
    Ok(WalAttempt::Retry(last))
}

fn probe_wal_before_selection(
    conn: &Connection,
    budget: Duration,
    start: Instant,
) -> Result<ModeProbe> {
    // Already there? Then nothing needs a lock. This is both the reopen
    // fast path and the "somebody else converted it while we waited" exit.
    wait_at_most(conn, budget, start)?;
    probe_mode(journal_mode_of(conn))
}

fn request_wal_mode(conn: &Connection, path: Option<&Path>) -> Result<WalAttempt> {
    match conn.query_row("PRAGMA journal_mode = WAL", [], |row| {
        row.get::<_, String>(0)
    }) {
        Ok(mode) if mode_is_settled(&mode) => return Ok(WalAttempt::Settled),
        // A mode we did not ask for means the switch silently did not take;
        // treat it exactly like a busy answer and try again.
        Ok(_) => {}
        Err(err) if is_busy(&err) => return Ok(WalAttempt::Retry(Some(err))),
        // "This connection may not write" is terminal, not contention:
        // retrying cannot help, and spinning out the whole budget before
        // reporting "still locked by another handle" would be a lie as well
        // as a stall. It is what a rollback-journal database the process
        // cannot write answers.
        Err(err) if is_read_only_fault(&err) => {
            return Err(Error::Storage(format!(
                "sqlite: {} is not in WAL mode and this process cannot write it to convert \
                 it, so it cannot be opened for writing; use \
                 `SqliteStorage::try_new_read_only` to read it: {err}",
                path.unwrap_or_else(|| Path::new(":memory:")).display()
            )));
        }
        Err(err) => return Err(encode::sql("selecting the journal mode", &err)),
    }
    Ok(WalAttempt::Retry(None))
}

fn finish_wal_negotiation(
    conn: &Connection,
    path: Option<&Path>,
    budget: Duration,
    start: Instant,
    mut last: Option<rusqlite::Error>,
) -> Result<()> {
    // One last look: the winner may have finished inside the final sleep. A
    // fault other than contention is reported as itself, not as a lock.
    wait_at_most(conn, budget, start)?;
    match probe_mode(journal_mode_of(conn))? {
        ModeProbe::Settled => return Ok(()),
        ModeProbe::Pending => {}
        ModeProbe::Busy(err) => last = Some(err),
    }
    Err(Error::Storage(format!(
        "sqlite: selecting the journal mode for {}: still locked by another handle after {} ms{}",
        path.unwrap_or_else(|| Path::new(":memory:")).display(),
        budget.as_millis(),
        last.map(|err| format!(" ({err})")).unwrap_or_default()
    )))
}

/// `SQLite` may resolve a symlink before locating WAL/SHM files; protect both forms.
pub(super) fn sqlite_backing_paths(path: Option<&Path>) -> Result<Vec<PathBuf>> {
    let Some(path) = path else {
        return Ok(Vec::new());
    };
    // SQLite reserves this exact spelling for an ephemeral database.
    if path == Path::new(":memory:") {
        return Ok(Vec::new());
    }
    let absolute = path::absolute(path)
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

#[cfg(test)]
mod tests {
    use super::ModeProbe;
    use crate::test_support::TempDir;
    use atune_core::error::Error;
    use rusqlite::{Connection, ffi};
    use std::ffi::c_int;
    use std::time::{Duration, Instant};

    fn failure(code: c_int) -> rusqlite::Error {
        rusqlite::Error::SqliteFailure(ffi::Error::new(code), None)
    }

    #[test]
    fn settled_and_pending_modes_are_told_apart() {
        for mode in ["wal", "WAL", "memory"] {
            assert!(
                matches!(
                    super::probe_mode(Ok(mode.to_owned())),
                    Ok(ModeProbe::Settled)
                ),
                "{mode} is settled"
            );
        }
        assert!(matches!(
            super::probe_mode(Ok("delete".to_owned())),
            Ok(ModeProbe::Pending)
        ));
    }

    #[test]
    fn contention_is_retried_and_any_other_fault_is_reported_as_itself() {
        for code in [ffi::SQLITE_BUSY, ffi::SQLITE_LOCKED] {
            assert!(matches!(
                super::probe_mode(Err(failure(code))),
                Ok(ModeProbe::Busy(_))
            ));
        }
        let Err(Error::Storage(message)) = super::probe_mode(Err(failure(ffi::SQLITE_IOERR)))
        else {
            panic!("an I/O fault must end the negotiation");
        };
        assert!(message.contains("reading the journal mode"), "{message}");
        assert!(!message.contains("locked"), "{message}");
    }

    /// A second connection holds an exclusive rollback-journal lock for the
    /// whole negotiation. Every journal-mode statement then meets the lock, so
    /// the budget alone decides when the open gives up.
    #[test]
    fn wal_negotiation_under_a_held_lock_stays_within_its_budget() {
        const BUDGET: Duration = Duration::from_millis(600);
        let dir = TempDir::new("sqlite-wal-budget");
        let path = dir.join("held.db");
        let holder = Connection::open(&path).unwrap();
        holder
            .execute_batch(
                "PRAGMA journal_mode = DELETE; CREATE TABLE t(a);
                 BEGIN EXCLUSIVE; INSERT INTO t VALUES (1);",
            )
            .unwrap();

        let contender = Connection::open(&path).unwrap();
        contender.busy_timeout(BUDGET).unwrap();
        let start = Instant::now();
        let outcome = super::select_wal(&contender, Some(&path), BUDGET);
        let elapsed = start.elapsed();

        let Err(Error::Storage(message)) = outcome else {
            panic!("a held exclusive lock must keep the file out of WAL: {outcome:?}");
        };
        assert!(
            message.contains("still locked by another handle"),
            "{message}"
        );
        assert!(
            elapsed >= BUDGET,
            "the negotiation must retry for its whole budget, gave up after {elapsed:?}"
        );
        // Loose on purpose: a loaded host may run late, but before the fix
        // each statement could wait out a fresh full budget (three or more).
        assert!(
            elapsed < BUDGET * 2,
            "the negotiation must not exceed its {BUDGET:?} budget, took {elapsed:?}"
        );
        let restored: i64 = contender
            .query_row("PRAGMA busy_timeout", [], |row| row.get(0))
            .unwrap();
        assert_eq!(
            u128::try_from(restored).unwrap(),
            BUDGET.as_millis(),
            "later statements get the configured wait back"
        );

        holder.execute_batch("COMMIT;").unwrap();
        super::select_wal(&contender, Some(&path), BUDGET).expect("the released file converts");
    }
}
