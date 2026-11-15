//! Shared test support: a self-cleaning temporary directory.
//!
//! `atune_core` deliberately takes no `tempfile` dev-dependency, so the test
//! targets share this one helper instead of each carrying a private copy;
//! the library's unit tests include it too, as `crate::test_support`.
//! Journal fault injection lives beside it in `journal.rs`, included by path.
#![allow(
    dead_code,
    clippy::expect_used,
    clippy::panic,
    reason = "shared test support asserts directly and each test target uses a different subset"
)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::{env, fs, io, process};

/// A directory for one test's files, removed on drop when this value created it.
#[derive(Debug)]
pub struct TempDir {
    /// The directory.
    path: PathBuf,
    /// Whether drop removes `path`: `true` only for a directory created here.
    owned: bool,
}

impl TempDir {
    /// Creates a fresh directory named
    /// `atune-<test target>-<tag>-<process id>-<serial>` under the system temp
    /// directory, removed on drop.
    ///
    /// The directory is created exclusively: a path that already exists (a
    /// leftover from an earlier run, say) is skipped rather than adopted, so a
    /// test never starts from stale files and drop only ever removes a
    /// directory this value created.
    ///
    /// # Panics
    ///
    /// If the directory cannot be created for any reason other than the path
    /// already existing.
    pub fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        loop {
            let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(
                "atune-{}-{tag}-{}-{serial}",
                env!("CARGO_CRATE_NAME"),
                process::id()
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self { path, owned: true },
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("create temporary directory {}: {error}", path.display()),
            }
        }
    }

    /// A directory the caller supplied (e.g. a real NFS mount): created if
    /// missing and used, but never removed, because it is not ours to delete.
    ///
    /// # Panics
    ///
    /// If the directory cannot be created.
    pub fn new_with_path(path: PathBuf) -> Self {
        fs::create_dir_all(&path).expect("create borrowed test directory");
        Self { path, owned: false }
    }

    /// The directory itself.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// `name` inside the directory.
    pub fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if self.owned {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}
