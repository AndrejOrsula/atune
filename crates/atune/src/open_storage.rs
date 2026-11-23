//! Open a storage backend from a spec string.
//!
//! One shared front door — [`open_storage`] — that turns a short, human-typed
//! spec (`":memory:"`, a `*.atj` path, a `*.db`/`*.sqlite` path) into an
//! `Arc<dyn Storage>`. It is the seam the Python bindings, `atune import` and
//! `atune serve` all route through, so that "how a study file's name selects a
//! backend" is decided in exactly one place.
//!
//! Every arm is feature-gated so that **every** feature combination compiles:
//! the `:memory:` arm is always present ([`MemStorage`] lives in `atune_core`
//! and is `wasm32`-clean), the `*.atj` arm needs `system`, the `SQLite` arm
//! needs `sqlite`, and the `atune://host:port` arm needs `remote`. A spec that
//! names a backend this build was compiled without is a *typed* error naming
//! the missing feature, not a compile error. The ordinary wasm gate excludes
//! `JournalStorage`, `SqliteStorage`, and `RemoteStorage`; explicitly enabling
//! `remote` on `wasm32-unknown-unknown` is compile-only because that target's
//! `std::net` operations fail at runtime.

use std::path::Path;
use std::sync::Arc;

#[cfg(feature = "remote")]
use crate::remote::RemoteStorage;
#[cfg(feature = "sqlite")]
use crate::sqlite::SqliteStorage;
use atune_core::error::Error;
#[cfg(feature = "system")]
use atune_core::storage::{JournalOptions, JournalStorage};
use atune_core::storage::{MemStorage, Storage};
use std::ffi::OsStr;

/// Opens the storage backend named by `spec`.
///
/// The spec is matched in this order:
///
/// - `":memory:"` (matched **literally**, exact) → an ephemeral [`MemStorage`],
///   available in every feature combination.
/// - a spec beginning `atune://` → a [`RemoteStorage`](crate::storage) client
///   connected to the `host:port` that follows (needs the `remote` feature).
///   Matched by prefix, before any extension check, since an `atune://` address
///   has no meaningful file extension.
/// - one of Optuna's `SQLAlchemy` URLs (`sqlite:///…`, `postgresql://…`,
///   `mysql://…`, with or without a `+driver` suffix) → a typed error naming
///   what to write instead. Matched before the extension check, because
///   `sqlite:///x.db` *has* the extension `db` (see the private `optuna_url`
///   helper below).
/// - a path ending `.atj` → the flagship
///   [`JournalStorage`](crate::storage::JournalStorage), opened create-or-open
///   (needs the `system` feature).
/// - a path ending `.db`, `.sqlite` or `.sqlite3` → the
///   [`SqliteStorage`](crate::storage), opened create-or-open (needs the
///   `sqlite` feature).
///
/// The extension match is ASCII case-insensitive; `":memory:"` and the
/// `atune://` prefix are not.
///
/// # Errors
///
/// [`Error::Storage`] if the spec is in no recognized form (the message lists
/// the accepted forms and echoes the offending spec), if it is one of Optuna's
/// storage URLs (the message names the plain path, or the export route for a
/// server), if it names a backend
/// this build was compiled without (the message names the missing feature and
/// the spec), or if the underlying backend fails to open the file.
pub fn open_storage(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    // Exact, before any extension check: a study literally named `:memory:` is
    // the in-memory backend, never a file.
    if spec == ":memory:" {
        return Ok(Arc::new(MemStorage::new()));
    }

    // A network address, by prefix, before the extension check: `atune://host:port`
    // has no meaningful file extension. `open_remote` connects (or, without the
    // feature, names it).
    if spec.starts_with("atune://") {
        return open_remote(spec);
    }

    // Optuna's SQLAlchemy URLs, recognized *before* the extension check, because
    // `sqlite:///x.db` ends in `.db` and would otherwise be handed to the SQLite
    // backend as a **path** — which fails with "unable to open database file:
    // sqlite:///x.db", a message that is loud but teaches nothing. A migrating
    // user's storage string is the first thing they carry over, so each of these
    // forms gets an answer that names the next action.
    if let Some(error) = optuna_url(spec) {
        return Err(error);
    }

    // The extension selects the file backend, ASCII case-insensitively. Using
    // `Path::extension` (rather than a raw suffix match) means the comparison is
    // against the true extension, and it is what the clippy pedantic lint asks
    // for over `str::ends_with`.
    let ext = file_extension(spec);

    match ext.as_deref() {
        Some("atj") => open_journal(spec),
        Some("db" | "sqlite" | "sqlite3") => open_sqlite(spec),
        _ => Err(unknown_spec(spec)),
    }
}

/// Opens an existing storage backend for observation only.
///
/// Unlike [`open_storage`], this front door never creates a file, acquires a
/// writer lock, or migrates a database. It accepts existing `.atj` journals,
/// `.db`/`.sqlite`/`.sqlite3` databases, and `atune://` endpoints through the
/// remote observer role. `:memory:` remains unsupported because it has no
/// persistent observation target.
///
/// The returned storage handle is still the backend-neutral [`Storage`] seam;
/// pair it with [`crate::study::StudyReader`] for a complete non-recovering
/// study read. Writable [`open_storage`] behavior is unchanged.
///
/// # Errors
///
/// [`Error::Unsupported`] for `:memory:`, when the `remote` feature is disabled,
/// or when a remote endpoint rejects observer negotiation. [`Error::Storage`]
/// for an unrecognized spec or Optuna URL, when a file backend's feature is
/// disabled, or for the underlying backend's read/open error for an existing
/// file.
pub fn open_storage_read_only(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    if spec == ":memory:" {
        return Err(read_only_unsupported(
            spec,
            "the in-memory backend has no persistent observer target",
        ));
    }
    if spec.starts_with("atune://") {
        return open_remote_read_only(spec);
    }
    // Keep Optuna URL diagnostics aligned with the writable front door. These
    // strings are not paths and must not accidentally reach a file backend.
    if let Some(error) = optuna_url(spec) {
        return Err(error);
    }

    let ext = file_extension(spec);
    match ext.as_deref() {
        Some("atj") => open_journal_read_only(spec),
        Some("db" | "sqlite" | "sqlite3") => open_sqlite_read_only(spec),
        _ => Err(unknown_spec(spec)),
    }
}

/// [`open_storage`] for an `.atj` journal, opened with `journal`'s options.
///
/// The spec front door's way to set a journal's caps
/// ([`JournalOptions::max_records`], [`JournalOptions::max_journal_bytes`]) or
/// any other journal option. Only a spec [`open_storage`] would open as a
/// journal is accepted, so options meant for a journal are never dropped
/// unseen on another backend.
///
/// # Errors
///
/// [`Error::Unsupported`] if `spec` does not select the journal (the message
/// echoes it); otherwise as [`open_storage`] for that journal.
#[cfg(feature = "system")]
pub fn open_storage_with_options(
    spec: &str,
    journal: JournalOptions,
) -> crate::Result<Arc<dyn Storage>> {
    require_journal_spec(spec)?;
    Ok(Arc::new(JournalStorage::try_new_with_options(
        spec, journal,
    )?))
}

/// [`open_storage_read_only`] for an `.atj` journal, opened with `journal`'s
/// options.
///
/// A reader needs caps at least as large as the journal's live records and
/// bytes, so a journal written with raised caps is observed through this.
///
/// # Errors
///
/// [`Error::Unsupported`] if `spec` does not select the journal (the message
/// echoes it); otherwise as [`open_storage_read_only`] for that journal.
#[cfg(feature = "system")]
pub fn open_storage_read_only_with_options(
    spec: &str,
    journal: JournalOptions,
) -> crate::Result<Arc<dyn Storage>> {
    require_journal_spec(spec)?;
    Ok(Arc::new(JournalStorage::try_new_read_only_with_options(
        spec, journal,
    )?))
}

/// Refuses a spec that [`open_storage`]'s dispatch would not route to the
/// journal, in that dispatch's order.
#[cfg(feature = "system")]
fn require_journal_spec(spec: &str) -> crate::Result<()> {
    let journal = spec != ":memory:"
        && !spec.starts_with("atune://")
        && optuna_url(spec).is_none()
        && file_extension(spec).as_deref() == Some("atj");
    if journal {
        Ok(())
    } else {
        Err(Error::Unsupported(format!(
            "journal options apply to an `.atj` journal, and `{spec}` is not one"
        )))
    }
}

/// Returns the path extension normalized for backend dispatch.
fn file_extension(spec: &str) -> Option<String> {
    Path::new(spec)
        .extension()
        .and_then(OsStr::to_str)
        .map(str::to_ascii_lowercase)
}

/// The `*.atj` arm, when `system` is available: create-or-open, exactly the
/// constructor the CLI's `open_journal` uses so behavior stays consistent.
#[cfg(feature = "system")]
fn open_journal(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    Ok(Arc::new(JournalStorage::try_new(spec)?))
}

/// The `*.atj` read arm, when `system` is available: existing file only.
#[cfg(feature = "system")]
fn open_journal_read_only(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    Ok(Arc::new(JournalStorage::try_new_read_only(spec)?))
}

/// The `*.atj` read arm, when `system` is off: a typed error naming the feature.
#[cfg(not(feature = "system"))]
fn open_journal_read_only(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    Err(feature_unavailable(
        "system",
        "an `.atj` journal file for read-only observation",
        spec,
    ))
}

/// The `*.atj` arm, when `system` is off: a typed error naming the feature.
#[cfg(not(feature = "system"))]
fn open_journal(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    Err(feature_unavailable(
        "system",
        "an `.atj` journal file",
        spec,
    ))
}

/// The `SQLite` arm, when `sqlite` is available: create-or-open the database.
#[cfg(feature = "sqlite")]
fn open_sqlite(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    Ok(Arc::new(SqliteStorage::try_new(spec)?))
}

/// The `SQLite` read arm, when `sqlite` is available: existing file only.
#[cfg(feature = "sqlite")]
fn open_sqlite_read_only(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    Ok(Arc::new(SqliteStorage::try_new_read_only(spec)?))
}

/// The `SQLite` read arm, when `sqlite` is off: a typed error naming the feature.
#[cfg(not(feature = "sqlite"))]
fn open_sqlite_read_only(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    Err(feature_unavailable(
        "sqlite",
        "a SQLite database file for read-only observation (`.db`, `.sqlite`, `.sqlite3`)",
        spec,
    ))
}

/// The `SQLite` arm, when `sqlite` is off: a typed error naming the feature.
#[cfg(not(feature = "sqlite"))]
fn open_sqlite(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    Err(feature_unavailable(
        "sqlite",
        "a SQLite database file (`.db`, `.sqlite`, `.sqlite3`)",
        spec,
    ))
}

/// The `atune://` arm, when `remote` is available: connect a client to the
/// `host:port` that follows the scheme.
#[cfg(feature = "remote")]
fn open_remote(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    let addr = spec.strip_prefix("atune://").unwrap_or(spec);
    Ok(Arc::new(RemoteStorage::try_new(addr)?))
}

/// The `atune://` read arm, when `remote` is available: negotiate the
/// server-enforced observer role rather than opening a writable connection.
#[cfg(feature = "remote")]
fn open_remote_read_only(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    let addr = spec.strip_prefix("atune://").unwrap_or(spec);
    Ok(Arc::new(RemoteStorage::try_new_with_observer(addr)?))
}

/// The `atune://` read arm, when `remote` is off: [`Error::Unsupported`] because
/// read-only observation is unavailable in this build.
#[cfg(not(feature = "remote"))]
fn open_remote_read_only(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    Err(read_only_unsupported(
        spec,
        "remote observation needs the `remote` feature",
    ))
}

/// The `atune://` arm, when `remote` is off: a typed error naming the feature.
#[cfg(not(feature = "remote"))]
fn open_remote(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    Err(feature_unavailable(
        "remote",
        "a remote `atune://host:port` server",
        spec,
    ))
}

/// The error for one of Optuna's storage URLs, or `None` if `spec` is not one.
///
/// Optuna's `storage=` is a `SQLAlchemy` URL and atune's is a path, so the string
/// a migrating user carries over is the first thing that breaks. Two families
/// are recognized, and each is answered with the action rather than with a
/// restatement of the failure:
///
/// - `sqlite:///x.db` (and the `sqlite+pysqlite://` driver spelling) — a path
///   wearing a scheme. The message names the plain path, but only for an atune
///   study or a new file: the database behind an Optuna URL is usually Optuna's
///  own, which atune refuses, so it also names the import route.
/// - `postgresql://…`, `mysql://…` and their relatives — a server atune has no
///   backend for and will not grow one. The message names the export route
///   instead of leaving the reader to guess there is one.
///
/// Matched on the scheme **before** the extension check, because
/// `Path::new("sqlite:///x.db").extension()` is `db` and the `SQLite` arm would
/// otherwise try to open the whole URL as a filename.
fn optuna_url(spec: &str) -> Option<Error> {
    let (scheme, rest) = spec.split_once("://")?;
    // SQLAlchemy carries the DBAPI driver in the scheme (`postgresql+psycopg2`,
    // `mysql+pymysql`), so the family is what precedes the `+`.
    let family = scheme
        .split('+')
        .next()
        .unwrap_or(scheme)
        .to_ascii_lowercase();
    match family.as_str() {
        "sqlite" => {
            // `sqlite:///relative.db` and `sqlite:////absolute.db`: SQLAlchemy's
            // third slash separates the (empty) host from the path, so exactly
            // one leading slash is the URL's and the rest is the path.
            let path = rest.strip_prefix('/').unwrap_or(rest);
            if path.is_empty() {
                return Some(Error::Storage(format!(
                    "storage spec `{spec}` is Optuna's URL for an in-memory database; atune spells \
                     that `:memory:`"
                )));
            }
            // Not simply "pass the path": the file behind an Optuna URL is
            // usually Optuna's own database, which atune refuses.
            Some(Error::Storage(format!(
                "storage spec `{spec}` is Optuna's SQLAlchemy URL for a SQLite file and atune \
                 takes a plain path; drop the scheme and pass `{path}` only if that file is an \
                 atune study (or does not exist yet). A database Optuna wrote is refused, not \
                 shared: give atune a new `.db` path, or move the study across by exporting it \
                 from Optuna to a journal and running `atune import` \
                 (docs/howto/optuna-interop.md)"
            )))
        }
        "postgresql" | "postgres" | "mysql" | "mariadb" | "mssql" | "oracle" | "cockroachdb" => {
            Some(Error::Storage(format!(
                "storage spec `{spec}` names an RDB server and atune has no RDB-server backend; \
                 run the study against an `.atj` journal or a `.db` SQLite file and move it with \
                 `atune export`/`atune import` (docs/howto/optuna-interop.md)"
            )))
        }
        _ => None,
    }
}

/// The error for a spec in no recognized form: it lists the accepted forms and
/// echoes the offending spec so the caller can see exactly what was rejected.
fn unknown_spec(spec: &str) -> Error {
    Error::Storage(format!(
        "unrecognized storage spec `{spec}`: expected `:memory:`, an `atune://host:port` server, \
         an `.atj` journal file, or a `.db`/`.sqlite`/`.sqlite3` SQLite database file"
    ))
}

fn read_only_unsupported(spec: &str, reason: &str) -> Error {
    Error::Unsupported(format!(
        "read-only storage spec `{spec}` is unsupported: {reason}"
    ))
}

/// The error for a spec whose backend this build lacks: it names the missing
/// feature and echoes the spec. Compiled only in the builds that can reach a
/// disabled arm (any of the features off).
#[cfg(any(
    not(feature = "system"),
    not(feature = "sqlite"),
    not(feature = "remote")
))]
fn feature_unavailable(feature: &str, kind: &str, spec: &str) -> Error {
    Error::Storage(format!(
        "storage spec `{spec}` names {kind}, which needs the `{feature}` feature; \
         this build of atune was compiled without it"
    ))
}

#[cfg(test)]
mod tests {
    use crate::study::StudyConfig;
    #[cfg(any(feature = "system", feature = "sqlite"))]
    use crate::study::StudyReader;
    #[cfg(feature = "remote")]
    use atune_core::storage::{MemStorage, Storage};

    #[cfg(any(feature = "system", feature = "sqlite"))]
    use crate::test_support::TempDir;
    use atune_core::error;
    #[cfg(any(feature = "sqlite", feature = "system"))]
    use atune_core::id::WorkerId;
    #[cfg(any(feature = "sqlite", feature = "system"))]
    use atune_core::storage::ClaimRequest;
    #[cfg(any(feature = "sqlite", feature = "system"))]
    use atune_core::storage::ClaimTarget;
    #[cfg(any(feature = "sqlite", feature = "system"))]
    use atune_core::storage::FinalizationIntent;
    #[cfg(any(feature = "sqlite", feature = "system"))]
    use atune_core::storage::OutboxPhase;
    #[cfg(any(feature = "sqlite", feature = "system"))]
    use atune_core::storage::ReservationOutcome;
    #[cfg(any(feature = "sqlite", feature = "system"))]
    use atune_core::storage::ReserveAndCreateRequest;
    #[cfg(any(feature = "sqlite", feature = "system"))]
    use atune_core::storage::TerminalOutcome;
    #[cfg(any(feature = "sqlite", feature = "system"))]
    use atune_core::storage::TerminalRequest;
    #[cfg(feature = "system")]
    use atune_core::trial::TrialState;
    #[cfg(any(feature = "system", feature = "sqlite"))]
    use std::ffi::OsString;
    #[cfg(any(feature = "sqlite", feature = "system"))]
    use std::fs;
    #[cfg(feature = "system")]
    use std::fs::File;
    #[cfg(all(feature = "system", unix))]
    use std::fs::Permissions;
    #[cfg(feature = "remote")]
    use std::net::TcpListener;
    #[cfg(any(feature = "sqlite", feature = "system"))]
    use std::path::Path;
    #[cfg(all(feature = "system", unix))]
    use std::path::PathBuf;
    #[cfg(feature = "remote")]
    use std::thread;

    #[cfg(all(feature = "system", unix))]
    struct FileModeGuard {
        path: PathBuf,
        mode: u32,
    }

    #[cfg(all(feature = "system", unix))]
    impl Drop for FileModeGuard {
        fn drop(&mut self) {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = fs::set_permissions(&self.path, Permissions::from_mode(self.mode));
        }
    }

    #[cfg(all(feature = "system", unix))]
    fn read_only_file_mode(path: &Path, mode: u32) -> FileModeGuard {
        use std::os::unix::fs::PermissionsExt as _;
        let previous = fs::metadata(path)
            .expect("read journal permissions")
            .permissions()
            .mode();
        fs::set_permissions(path, Permissions::from_mode(mode))
            .expect("set journal read-only permissions");
        FileModeGuard {
            path: path.to_path_buf(),
            mode: previous,
        }
    }

    #[cfg(any(feature = "system", feature = "sqlite"))]
    fn storage_directory_entries(path: &Path) -> Vec<OsString> {
        let mut entries: Vec<_> = fs::read_dir(path)
            .expect("read journal directory")
            .map(|entry| entry.expect("directory entry").file_name())
            .collect();
        entries.sort();
        entries
    }

    #[test]
    fn memory_spec_opens_and_is_usable() {
        let storage = super::open_storage(":memory:").expect("`:memory:` always opens");
        let id = storage
            .create_study(StudyConfig::new("demo").with_seed(7))
            .expect("create a study in the fresh backend");
        // Round-trip through the Storage trait proves the handle is live.
        assert_eq!(storage.study_config(id).unwrap().name(), "demo");
        assert_eq!(storage.study_config(id).unwrap().seed(), 7);
    }

    #[cfg(feature = "system")]
    #[test]
    fn atj_spec_opens_and_reopens_to_the_same_study() {
        let dir = TempDir::new("journal");
        let path = dir.join("study.atj");
        let spec = path.to_str().expect("utf-8 temp path");

        let id = {
            let storage = super::open_storage(spec).expect("create-or-open the journal");
            storage
                .create_study(StudyConfig::new("resume").with_seed(11))
                .expect("create a study")
        };

        // Reopening the same path replays the journal and sees the same study.
        let reopened = super::open_storage(spec).expect("reopen the journal");
        assert_eq!(reopened.study_config(id).unwrap().name(), "resume");
        assert_eq!(reopened.study_config(id).unwrap().seed(), 11);
    }

    #[cfg(feature = "system")]
    #[test]
    fn atj_extension_is_case_insensitive() {
        let dir = TempDir::new("journal-case");
        let path = dir.join("STUDY.ATJ");
        let spec = path.to_str().expect("utf-8 temp path");
        let storage = super::open_storage(spec).expect("`.ATJ` routes to the journal backend");
        storage
            .create_study(StudyConfig::new("caps"))
            .expect("usable handle");
    }

    #[cfg(feature = "system")]
    #[test]
    fn journal_options_reach_the_writer_and_the_reader() {
        use atune_core::error::Error;
        use atune_core::storage::JournalOptions;

        let dir = TempDir::new("journal-options");
        let path = dir.join("study.atj");
        let spec = path.to_str().expect("utf-8 temp path");
        // Without compaction the record cap is a hard stop the writer must hit;
        // with it, the cap only triggers compaction.
        let small = JournalOptions::new().max_records(16).compaction(false);
        let storage =
            super::open_storage_with_options(spec, small.clone()).expect("open with options");
        let id = storage
            .create_study(StudyConfig::new("capped"))
            .expect("create a study");
        let created = (0..40)
            .map(|_| storage.create_trial(id, None))
            .take_while(Result::is_ok)
            .count();
        assert!(
            created < 40,
            "the 16-record cap reached the writer: {created}"
        );
        drop(storage);
        let observed = super::open_storage_read_only_with_options(spec, small).expect("observe");
        assert_eq!(observed.study_config(id).unwrap().name(), "capped");
        let tight = JournalOptions::new().max_records(1);
        let refused = super::open_storage_read_only_with_options(spec, tight)
            .err()
            .expect("a reader's cap applies too");
        assert!(
            matches!(refused, Error::ResourceLimit { .. }),
            "{refused:?}"
        );
        assert_eq!(
            super::open_storage(spec)
                .expect("reopen with the default caps")
                .create_trial(id, None)
                .expect("the default cap admits the next trial")
                .number
                .get(),
            u64::try_from(created).expect("a small count")
        );
    }

    #[cfg(feature = "system")]
    #[test]
    fn journal_options_refuse_every_other_spec() {
        use atune_core::error::Error;
        use atune_core::storage::JournalOptions;

        let dir = TempDir::new("journal-options-elsewhere");
        let database = dir.join("study.db");
        let database = database.to_str().expect("utf-8 temp path");
        let options = JournalOptions::new().max_records(16);
        for spec in [":memory:", database, "atune://127.0.0.1:9", "study.txt"] {
            let error = super::open_storage_with_options(spec, options.clone())
                .err()
                .expect("journal options name a journal");
            assert!(
                matches!(&error, Error::Unsupported(message) if message.contains(spec)),
                "{spec}: {error:?}"
            );
            let error = super::open_storage_read_only_with_options(spec, options.clone())
                .err()
                .expect("journal options name a journal");
            assert!(matches!(error, Error::Unsupported(_)), "{spec}: {error:?}");
        }
        assert!(
            storage_directory_entries(dir.path()).is_empty(),
            "a refused spec opens nothing"
        );
    }

    #[cfg(feature = "system")]
    #[test]
    fn read_only_atj_does_not_create_a_missing_file() {
        let dir = TempDir::new("journal-read-only-missing");
        let path = dir.join("missing.atj");
        let spec = path.to_str().expect("utf-8 temp path");
        let expected_error = File::open(&path)
            .expect_err("the observer target must start missing")
            .to_string();
        let error = super::open_storage_read_only(spec)
            .err()
            .expect("a missing observer target must fail");
        assert!(!path.exists(), "read-only opening never creates a journal");
        assert!(
            error.to_string().contains(&expected_error),
            "expected underlying open error {expected_error:?}, got {error}"
        );
    }

    #[cfg(feature = "system")]
    #[test]
    fn read_only_atj_reopens_an_existing_study() {
        let dir = TempDir::new("journal-read-only");
        let path = dir.join("study.atj");
        let spec = path.to_str().expect("utf-8 temp path");
        let id = super::open_storage(spec)
            .expect("create journal")
            .create_study(StudyConfig::new("observer"))
            .expect("create study");
        let before = fs::read(&path).expect("read journal before observer");
        let observed =
            super::open_storage_read_only(spec).expect("open existing journal read-only");
        assert_eq!(
            observed.study_config(id).expect("read study"),
            StudyConfig::new("observer")
        );
        assert_eq!(
            fs::read(&path).expect("read journal after observer"),
            before
        );
    }

    #[cfg(feature = "system")]
    #[test]
    fn read_only_atj_observes_an_active_writer_and_pending_outbox() {
        let dir = TempDir::new("journal-read-only-active-writer");
        let path = dir.join("study.atj");
        let spec = path.to_str().expect("utf-8 temp path");
        let writer = super::open_storage(spec).expect("create journal writer");
        let study = writer
            .create_study(StudyConfig::new("active-observer"))
            .expect("create study");
        let lifecycle = writer
            .trial_lifecycle()
            .expect("journal lifecycle capability");
        let reservation = match lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
            .expect("reserve trial")
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => {
                panic!("unbounded budget cannot be exhausted")
            }
        };
        let token = lifecycle
            .claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                WorkerId::new(1),
                1,
            ))
            .expect("claim trial");
        let key = lifecycle
            .terminal_with_intent(
                TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
                FinalizationIntent::new(),
            )
            .expect("commit pending finalization");
        let before = fs::read(&path).expect("read journal before observer");
        let before_entries = storage_directory_entries(dir.path());

        // Keep the writable facade handle alive: the observer must not need
        // the writer lock, recover the pending outbox, or publish a side file.
        let observed = super::open_storage_read_only(spec).expect("open while writer is alive");
        let mut reader = StudyReader::try_new(observed, study).expect("hydrate active journal");
        assert_eq!(reader.view().len(), 1);
        assert_eq!(
            reader.view().all().next().expect("completed trial").state,
            TrialState::Complete
        );
        let pending_finalizations = reader.pending_finalizations();
        let [pending_finalization] = pending_finalizations else {
            panic!("expected exactly one pending finalization");
        };
        assert_eq!(pending_finalization.key, key);
        assert_eq!(pending_finalization.phase, OutboxPhase::Initial);
        reader.refresh().expect("refresh active journal");
        assert_eq!(reader.pending_finalizations().len(), 1);
        assert_eq!(
            fs::read(&path).expect("read journal after observer"),
            before
        );
        assert_eq!(storage_directory_entries(dir.path()), before_entries);
    }

    #[cfg(all(feature = "system", unix))]
    #[test]
    fn read_only_atj_opens_a_444_file_without_mutation() {
        let dir = TempDir::new("journal-read-only-file");
        let path = dir.join("study.atj");
        let spec = path.to_str().expect("utf-8 temp path");
        let study = super::open_storage(spec)
            .expect("create journal")
            .create_study(StudyConfig::new("observer"))
            .expect("create study");
        let before = fs::read(&path).expect("read journal before observer");
        let before_entries = storage_directory_entries(dir.path());
        let _restore_mode = read_only_file_mode(&path, 0o444);

        let storage = super::open_storage_read_only(spec).expect("open read-only journal");
        let reader = StudyReader::try_new(storage, study).expect("hydrate read-only journal");
        assert_eq!(reader.config().name(), "observer");
        assert!(reader.view().all().next().is_none());
        assert_eq!(
            fs::read(&path).expect("read journal after observer"),
            before
        );
        assert_eq!(storage_directory_entries(dir.path()), before_entries);
    }

    #[test]
    fn read_only_memory_and_remote_are_typed_errors() {
        assert!(matches!(
            super::open_storage_read_only(":memory:"),
            Err(error::Error::Unsupported(_))
        ));
        #[cfg(not(feature = "remote"))]
        assert!(matches!(
            super::open_storage_read_only("atune://127.0.0.1:9999"),
            Err(error::Error::Unsupported(_))
        ));
        #[cfg(feature = "remote")]
        assert!(matches!(
            super::open_storage_read_only(&closed_remote_spec()),
            Err(error::Error::Storage(_))
        ));
    }

    /// An `atune://` spec for a loopback port nothing listens on: bound
    /// ephemerally and released, rather than a fixed port that another
    /// process on the host may own.
    #[cfg(feature = "remote")]
    fn closed_remote_spec() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        format!("atune://127.0.0.1:{port}")
    }

    #[cfg(feature = "remote")]
    #[test]
    fn read_only_remote_spec_connects_as_an_observer() {
        use crate::remote::{self, ServeConfig};
        use std::net::TcpListener;
        use std::sync::Arc;

        let backend = Arc::new(MemStorage::new());
        let study = backend
            .create_study(StudyConfig::new("facade-observer"))
            .expect("create study before serving");
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback server");
        let address = listener.local_addr().expect("read loopback address");
        thread::spawn(move || remote::serve_with(backend, listener, ServeConfig::default()));

        let spec = format!("atune://{address}");
        let observed = super::open_storage_read_only(&spec).expect("observer facade opens remote");
        assert_eq!(
            observed.study_config(study).expect("observer reads study"),
            StudyConfig::new("facade-observer")
        );
        assert!(matches!(
            observed.set_study_user_attr(study, "blocked", serde_json::json!(true)),
            Err(error::Error::Unsupported(_))
        ));
    }

    #[cfg(feature = "sqlite")]
    #[test]
    fn db_spec_opens_and_is_usable() {
        let dir = TempDir::new("sqlite");
        for name in ["study.db", "study.sqlite", "study.sqlite3"] {
            let path = dir.join(name);
            let spec = path.to_str().expect("utf-8 temp path");
            let storage = super::open_storage(spec).expect("create-or-open the database");
            let id = storage
                .create_study(StudyConfig::new("sql"))
                .expect("create a study");
            assert_eq!(storage.study_config(id).unwrap().name(), "sql");
        }
    }

    #[cfg(feature = "sqlite")]
    #[test]
    fn read_only_sqlite_specs_do_not_create_missing_files() {
        let dir = TempDir::new("sqlite-read-only-missing");
        for name in ["missing.db", "missing.sqlite", "missing.sqlite3"] {
            let path = dir.join(name);
            let spec = path.to_str().expect("utf-8 temp path");
            let error = super::open_storage_read_only(spec)
                .err()
                .expect("a missing observer target must fail");
            assert!(!path.exists(), "read-only opening created {name}: {error}");
        }
    }

    #[cfg(feature = "sqlite")]
    #[test]
    fn read_only_db_reopens_an_existing_study() {
        let dir = TempDir::new("sqlite-read-only");
        let path = dir.join("study.db");
        let spec = path.to_str().expect("utf-8 temp path");
        let id = super::open_storage(spec)
            .expect("create database")
            .create_study(StudyConfig::new("observer"))
            .expect("create study");
        let observed =
            super::open_storage_read_only(spec).expect("open existing database read-only");
        assert_eq!(
            observed.study_config(id).expect("read study"),
            StudyConfig::new("observer")
        );
    }

    #[cfg(feature = "sqlite")]
    #[test]
    fn read_only_db_observes_an_active_writer_and_pending_outbox() {
        let dir = TempDir::new("sqlite-read-only-active-writer");
        let path = dir.join("study.db");
        let spec = path.to_str().expect("utf-8 temp path");
        let writer = super::open_storage(spec).expect("create database writer");
        let study = writer
            .create_study(StudyConfig::new("active-observer"))
            .expect("create study");
        let lifecycle = writer
            .trial_lifecycle()
            .expect("SQLite lifecycle capability");
        let reservation = match lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
            .expect("reserve trial")
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => {
                panic!("unbounded budget cannot be exhausted")
            }
        };
        let trial = reservation.trial_id();
        let token = lifecycle
            .claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                WorkerId::new(1),
                1,
            ))
            .expect("claim trial");
        let key = lifecycle
            .terminal_with_intent(
                TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
                FinalizationIntent::new(),
            )
            .expect("commit pending finalization");
        let before_trial = writer.get_trial(trial).expect("read trial before observer");
        let before = fs::read(&path).expect("read database before observer");
        let before_entries = storage_directory_entries(dir.path());

        // Keep the writable facade handle alive. SQLite may manage WAL/SHM
        // contents while both handles are open; only the main file and names
        // are part of this no-mutation assertion.
        let observed = super::open_storage_read_only(spec).expect("open while writer is alive");
        let mut reader = StudyReader::try_new(observed, study).expect("hydrate active database");
        assert_eq!(reader.view().len(), 1);
        assert_eq!(
            reader.view().all().next().expect("completed trial"),
            &before_trial
        );
        let pending_finalizations = reader.pending_finalizations();
        let [pending_finalization] = pending_finalizations else {
            panic!("expected exactly one pending finalization");
        };
        assert_eq!(pending_finalization.key, key);
        assert_eq!(pending_finalization.phase, OutboxPhase::Initial);
        reader.refresh().expect("refresh active database");
        assert_eq!(reader.pending_finalizations().len(), 1);
        assert_eq!(
            writer.get_trial(trial).expect("read trial after observer"),
            before_trial
        );
        assert_eq!(
            fs::read(&path).expect("read database after observer"),
            before
        );
        assert_eq!(storage_directory_entries(dir.path()), before_entries);
    }

    #[test]
    fn unknown_spec_is_a_typed_error_naming_the_spec() {
        // `Result::err` (not `expect_err`) avoids requiring the `Ok` type
        // `Arc<dyn Storage>` to be `Debug`, which it is not.
        let err = super::open_storage("foo.txt")
            .err()
            .expect("`.txt` is not a storage spec");
        let message = err.to_string();
        assert!(message.contains("foo.txt"), "echoes the spec: {message}");
        assert!(
            message.contains(":memory:"),
            "lists the accepted forms: {message}"
        );
    }

    // Optuna's storage URLs are recognized before the extension check, so that a
    // migrating user's `storage=` string is answered with the next action rather
    // than with a filesystem error that echoes the URL back as a path.
    //
    // These BITE: `sqlite:///x.db` ends in `.db`, so without the check it reached
    // the SQLite backend and failed with "unable to open database file:
    // sqlite:///x.db" — loud, and teaching nothing.
    #[test]
    fn an_optuna_sqlite_url_names_the_plain_path() {
        for (spec, path) in [
            ("sqlite:///study.db", "study.db"),
            ("sqlite:////var/lib/study.db", "/var/lib/study.db"),
            ("sqlite+pysqlite:///study.db", "study.db"),
        ] {
            let message = super::open_storage(spec)
                .err()
                .expect("an Optuna SQLite URL is not a path")
                .to_string();
            assert!(
                message.contains(&format!("`{path}`")),
                "must name the plain path `{path}`: {message}"
            );
            assert!(
                message.contains("drop the scheme"),
                "must say what to do: {message}"
            );
            // the file behind an Optuna URL is usually Optuna's own
            // database, so the hint must not stop at "pass the path".
            assert!(
                message.contains("only if that file is an atune study")
                    && message.contains("atune import"),
                "must not steer the user into Optuna's own database: {message}"
            );
        }
    }

    #[test]
    fn an_optuna_rdb_url_names_the_export_route() {
        for spec in [
            "postgresql://user@localhost/optuna",
            "postgresql+psycopg2://user@localhost/optuna",
            "mysql://user@localhost/optuna",
        ] {
            let message = super::open_storage(spec)
                .err()
                .expect("atune has no RDB-server backend")
                .to_string();
            assert!(
                message.contains("no RDB-server backend"),
                "must say the backend does not exist: {message}"
            );
            assert!(
                message.contains("atune export") && message.contains("optuna-interop"),
                "must name the export route and where it is documented: {message}"
            );
        }
    }

    #[test]
    fn a_sqlite_url_with_no_path_names_the_memory_spec() {
        let message = super::open_storage("sqlite://")
            .err()
            .expect("an empty SQLite URL is not a path")
            .to_string();
        assert!(message.contains(":memory:"), "{message}");
    }

    // The feature-off arms name the missing feature. These only compile — and
    // only run — in a build without the feature (e.g. the default `sqlite`-off
    // build for the SQLite arm), so they are asserted where expressible.
    #[cfg(not(feature = "system"))]
    #[test]
    fn atj_without_system_names_the_feature() {
        let err = super::open_storage("study.atj")
            .err()
            .expect("`.atj` needs `system`");
        let message = err.to_string();
        assert!(message.contains("system"), "names the feature: {message}");
        assert!(message.contains("study.atj"), "echoes the spec: {message}");
    }

    #[cfg(not(feature = "sqlite"))]
    #[test]
    fn db_without_sqlite_names_the_feature() {
        let err = super::open_storage("study.db")
            .err()
            .expect("`.db` needs `sqlite`");
        let message = err.to_string();
        assert!(message.contains("sqlite"), "names the feature: {message}");
        assert!(message.contains("study.db"), "echoes the spec: {message}");
    }

    #[cfg(not(feature = "remote"))]
    #[test]
    fn atune_url_without_remote_names_the_feature() {
        let err = super::open_storage("atune://127.0.0.1:9999")
            .err()
            .expect("`atune://` needs `remote`");
        let message = err.to_string();
        assert!(message.contains("remote"), "names the feature: {message}");
        assert!(
            message.contains("atune://127.0.0.1:9999"),
            "echoes the spec: {message}"
        );
    }

    // With the feature on, the `atune://` arm is wired: a connect to a port
    // nothing is listening on is a typed [`Error::Storage`], never a panic.
    #[cfg(feature = "remote")]
    #[test]
    fn atune_url_with_remote_is_wired_and_fails_cleanly() {
        use atune_core::error::Error;
        let err = super::open_storage(&closed_remote_spec())
            .err()
            .expect("nothing is listening on a released ephemeral port");
        assert!(
            matches!(err, Error::Storage(_)),
            "a failed connect is a typed storage error: {err:?}"
        );
    }
}
