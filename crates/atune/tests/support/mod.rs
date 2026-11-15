//! Shared test support: a self-cleaning temporary directory.
//!
//! The facade deliberately takes no `tempfile` dev-dependency, so the test
//! targets share this one helper instead of each carrying a private copy; the
//! library's unit tests include it too, as `crate::test_support`.
#![allow(
    dead_code,
    clippy::panic,
    reason = "shared test support asserts directly and each test target uses a different subset"
)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::{env, fs, io, process};

/// A directory for one test's files, removed on drop.
#[derive(Debug)]
pub struct TempDir {
    /// The directory.
    path: PathBuf,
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
                Ok(()) => return Self { path },
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("create temporary directory {}: {error}", path.display()),
            }
        }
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
        let _ = fs::remove_dir_all(&self.path);
    }
}
