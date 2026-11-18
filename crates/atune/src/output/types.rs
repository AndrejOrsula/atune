use std::path::PathBuf;
use std::sync::Arc;

use same_file::Handle;
use tempfile::NamedTempFile;

use super::access::AccessMetadata;

/// A complete, preflighted set of output destinations.
///
/// `protected` is `None` when the source backend cannot report provenance and
/// `Some` (including `Some(Vec::new())`) when it can. Unknown provenance is
/// deliberately fail-closed: an existing destination cannot be replaced.
/// Destinations are compared after resolving their parents and by stable file
/// identity where both paths exist, so relative paths, parent aliases, and
/// hard links cannot bypass the preflight.
#[derive(Debug)]
pub struct OutputPlan {
    pub(super) state: Arc<PlanState>,
}

#[derive(Debug)]
pub(super) struct PlanState {
    pub(super) protected: Option<Vec<ProtectedPath>>,
    pub(super) destinations: Vec<Destination>,
}

#[derive(Debug)]
pub(super) struct ProtectedPath {
    pub(super) path: PathBuf,
    pub(super) identity: Option<FileIdentity>,
    pub(super) directory: bool,
}

#[derive(Debug)]
pub(super) struct Destination {
    pub(super) path: PathBuf,
    pub(super) initial: DestinationState,
}

/// Stable identity for an existing path. `same-file` supplies the primary
/// cross-platform handle; Unix metadata is retained as a no-read fallback for
/// outputs whose owner intentionally removed read permission.
#[derive(Debug)]
pub(super) struct FileIdentity {
    #[cfg(unix)]
    pub(super) dev: u64,
    #[cfg(unix)]
    pub(super) ino: u64,
    pub(super) same_file: Option<Handle>,
}

impl PartialEq for FileIdentity {
    fn eq(&self, other: &Self) -> bool {
        #[cfg(unix)]
        {
            match (&self.same_file, &other.same_file) {
                (Some(left), Some(right)) => left == right,
                _ => self.dev == other.dev && self.ino == other.ino,
            }
        }
        #[cfg(not(unix))]
        {
            self.same_file == other.same_file
        }
    }
}

impl Eq for FileIdentity {}

#[derive(Debug)]
pub(super) enum DestinationState {
    Missing,
    Existing {
        identity: FileIdentity,
        access: AccessMetadata,
    },
}

/// One artifact being written before publication.
///
/// The file returned by [`file_mut`](Self::file_mut) is the temporary file,
/// not the destination. [`path`](Self::path) likewise returns that temporary
/// path, which allows path-based writers such as `SQLite` to open it directly.
#[must_use = "dropping the guard discards the staged output"]
#[derive(Debug)]
pub struct StagedOutput {
    pub(super) temp: NamedTempFile,
    pub(super) destination_index: usize,
    pub(super) state: Arc<PlanState>,
}
