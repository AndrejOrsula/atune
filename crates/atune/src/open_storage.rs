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
//! and is `wasm32`-clean), the `*.atj` arm needs `system`, and the `SQLite` arm
//! needs `sqlite`. A spec that names a backend this build was compiled without
//! is a *typed* error naming the missing feature, not a compile error — the
//! wasm gate never sees `JournalStorage` or `SqliteStorage`.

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
/// - a path ending `.atj` → the flagship
///   [`JournalStorage`](crate::storage::JournalStorage), opened create-or-open
///   (needs the `system` feature).
/// - a path ending `.db`, `.sqlite` or `.sqlite3` → the
///   [`SqliteStorage`](crate::storage), opened create-or-open (needs the
///   `sqlite` feature).
///
/// The extension match is ASCII case-insensitive; `":memory:"` is not.
///
/// # Errors
///
/// [`Error::Storage`] if the spec is in no recognized form (the message lists
/// the accepted forms and echoes the offending spec), if it names a backend
/// this build was compiled without (the message names the missing feature and
/// the spec), or if the underlying backend fails to open the file.
pub fn open_storage(spec: &str) -> crate::Result<Arc<dyn Storage>> {
    // Exact, before any extension check: a study literally named `:memory:` is
    // the in-memory backend, never a file.
    if spec == ":memory:" {
        return Ok(Arc::new(MemStorage::new()));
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

/// The error for a spec in no recognized form: it lists the accepted forms and
/// echoes the offending spec so the caller can see exactly what was rejected.
fn unknown_spec(spec: &str) -> Error {
    Error::Storage(format!(
        "unrecognized storage spec `{spec}`: expected `:memory:`, an `.atj` journal file, \
         or a `.db`/`.sqlite`/`.sqlite3` SQLite database file"
    ))
}

/// The error for a spec whose backend this build lacks: it names the missing
/// feature and echoes the spec. Compiled only in the builds that can reach a
/// disabled arm (one, or both, features off).
#[cfg(any(not(feature = "system"), not(feature = "sqlite")))]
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
}
