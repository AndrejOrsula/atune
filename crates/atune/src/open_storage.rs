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
//! the missing feature, not a compile error — the wasm gate never sees
//! `JournalStorage`, `SqliteStorage` or `RemoteStorage`.
use std::path::Path;
use std::sync::Arc;

use atune_core::error::Error;
use atune_core::storage::{MemStorage, Storage};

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
    let ext = Path::new(spec)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .map(str::to_ascii_lowercase);

    match ext.as_deref() {
        Some("atj") => open_journal(spec),
        Some("db" | "sqlite" | "sqlite3") => open_sqlite(spec),
        _ => Err(unknown_spec(spec)),
    }
}

/// The `*.atj` arm, when `system` is available: create-or-open, exactly the
/// constructor the CLI's `open_journal` uses so behavior stays consistent.
#[cfg(feature = "system")]
fn open_journal(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    Ok(Arc::new(atune_core::storage::JournalStorage::open(spec)?))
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
    Ok(Arc::new(crate::sqlite::SqliteStorage::open(spec)?))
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
    Ok(Arc::new(crate::remote::RemoteStorage::connect(addr)?))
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
/// - `sqlite:///x.db` (and the `sqlite+pysqlite://` driver spelling) — the same
///   file atune opens, wearing a scheme. The message names the plain path.
/// - `postgresql://…`, `mysql://…` and their relatives — a server atune has no
/// backend will not grow one. The message names the
///   export route instead of leaving the reader to guess there is one.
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
            Some(Error::Storage(format!(
                "storage spec `{spec}` is Optuna's SQLAlchemy URL for a SQLite file and atune \
                 takes the plain path; drop the scheme and pass `{path}`"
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
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::open_storage;
    use crate::study::StudyConfig;

    // A unique temporary directory that removes itself on drop. The crate takes
    // no `tempfile` dependency (mirrors the pattern in `tests/sqlite_storage.rs`).
    #[cfg(any(feature = "system", feature = "sqlite"))]
    #[derive(Debug)]
    struct TempDir {
        path: std::path::PathBuf,
    }

    #[cfg(any(feature = "system", feature = "sqlite"))]
    impl TempDir {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "atune-open-storage-{tag}-{}-{unique}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn join(&self, name: &str) -> std::path::PathBuf {
            self.path.join(name)
        }
    }

    #[cfg(any(feature = "system", feature = "sqlite"))]
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn memory_spec_opens_and_is_usable() {
        let storage = open_storage(":memory:").expect("`:memory:` always opens");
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
            let storage = open_storage(spec).expect("create-or-open the journal");
            storage
                .create_study(StudyConfig::new("resume").with_seed(11))
                .expect("create a study")
        };

        // Reopening the same path replays the journal and sees the same study.
        let reopened = open_storage(spec).expect("reopen the journal");
        assert_eq!(reopened.study_config(id).unwrap().name(), "resume");
        assert_eq!(reopened.study_config(id).unwrap().seed(), 11);
    }

    #[cfg(feature = "system")]
    #[test]
    fn atj_extension_is_case_insensitive() {
        let dir = TempDir::new("journal-case");
        let path = dir.join("STUDY.ATJ");
        let spec = path.to_str().expect("utf-8 temp path");
        let storage = open_storage(spec).expect("`.ATJ` routes to the journal backend");
        storage
            .create_study(StudyConfig::new("caps"))
            .expect("usable handle");
    }

    #[cfg(feature = "sqlite")]
    #[test]
    fn db_spec_opens_and_is_usable() {
        let dir = TempDir::new("sqlite");
        for name in ["study.db", "study.sqlite", "study.sqlite3"] {
            let path = dir.join(name);
            let spec = path.to_str().expect("utf-8 temp path");
            let storage = open_storage(spec).expect("create-or-open the database");
            let id = storage
                .create_study(StudyConfig::new("sql"))
                .expect("create a study");
            assert_eq!(storage.study_config(id).unwrap().name(), "sql");
        }
    }

    #[test]
    fn unknown_spec_is_a_typed_error_naming_the_spec() {
        // `Result::err` (not `expect_err`) avoids requiring the `Ok` type
        // `Arc<dyn Storage>` to be `Debug`, which it is not.
        let err = open_storage("foo.txt")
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
            let message = open_storage(spec)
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
        }
    }

    #[test]
    fn an_optuna_rdb_url_names_the_export_route() {
        for spec in [
            "postgresql://user@localhost/optuna",
            "postgresql+psycopg2://user@localhost/optuna",
            "mysql://user@localhost/optuna",
        ] {
            let message = open_storage(spec)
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
        let message = open_storage("sqlite://")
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
        let err = open_storage("study.atj")
            .err()
            .expect("`.atj` needs `system`");
        let message = err.to_string();
        assert!(message.contains("system"), "names the feature: {message}");
        assert!(message.contains("study.atj"), "echoes the spec: {message}");
    }

    #[cfg(not(feature = "sqlite"))]
    #[test]
    fn db_without_sqlite_names_the_feature() {
        let err = open_storage("study.db")
            .err()
            .expect("`.db` needs `sqlite`");
        let message = err.to_string();
        assert!(message.contains("sqlite"), "names the feature: {message}");
        assert!(message.contains("study.db"), "echoes the spec: {message}");
    }

    #[cfg(not(feature = "remote"))]
    #[test]
    fn atune_url_without_remote_names_the_feature() {
        let err = open_storage("atune://127.0.0.1:9999")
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
        let err = open_storage("atune://127.0.0.1:1")
            .err()
            .expect("nothing is listening on port 1");
        assert!(
            matches!(err, Error::Storage(_)),
            "a failed connect is a typed storage error: {err:?}"
        );
    }
}
