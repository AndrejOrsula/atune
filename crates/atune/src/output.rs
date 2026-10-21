//! Safe, staged publication for file outputs.
//!
//! An [`OutputPlan`] validates every destination before a caller creates an
//! artifact. A [`StagedOutput`] then writes the complete artifact to an
//! exclusively-created temporary file in the destination directory and
//! publishes it only after source and destination identities are checked
//! again. This keeps generic exporters from replacing a study file or one of
//! its fixed sidecars by accident.
//!
//! Existing-output access retention includes [`std::fs::Permissions`] plus the
//! supported platform access metadata: Unix owner/group and mode, Linux POSIX
//! access ACLs, macOS extended ACLs, and Windows owner/group/DACL protection.
//! On a target that is neither Unix nor Windows only the portable
//! [`std::fs::Permissions`] (the read-only bit) is retained. Arbitrary xattrs,
//! audit SACLs, mandatory labels, alternate streams, and hostile-directory
//! races remain outside this contract.

use std::fs::{self, File, Metadata};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use same_file::Handle;
use tempfile::NamedTempFile;

use crate::error::{Error, Result};

mod access;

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
    state: Arc<PlanState>,
}

#[derive(Debug)]
struct PlanState {
    protected: Option<Vec<ProtectedPath>>,
    destinations: Vec<Destination>,
}

#[derive(Debug)]
struct ProtectedPath {
    path: PathBuf,
    identity: Option<FileIdentity>,
    directory: bool,
}

#[derive(Debug)]
struct Destination {
    path: PathBuf,
    initial: DestinationState,
}

/// Stable identity for an existing path. `same-file` supplies the primary
/// cross-platform handle; Unix metadata is retained as a no-read fallback for
/// outputs whose owner intentionally removed read permission.
#[derive(Debug)]
struct FileIdentity {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    same_file: Option<Handle>,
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
enum DestinationState {
    Missing,
    Existing {
        identity: FileIdentity,
        access: access::AccessMetadata,
    },
}

/// One artifact being written before publication.
///
/// The file returned by [`file_mut`](Self::file_mut) is the temporary file,
/// not the destination. [`path`](Self::path) likewise returns that temporary
/// path, which allows path-based writers such as `SQLite` to open it directly.
#[derive(Debug)]
pub struct StagedOutput {
    temp: NamedTempFile,
    destination_index: usize,
    state: Arc<PlanState>,
}

impl OutputPlan {
    /// Preflights all protected source paths and all output destinations.
    ///
    /// Every destination parent must already exist. A destination symlink, a
    /// destination alias or hard link to a protected source, and duplicate
    /// destinations are rejected. If provenance is unknown, existing
    /// destinations are rejected rather than replaced. No output file is
    /// created by this method.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Conflict`] for an unsafe alias, symlink, duplicate, or
    /// unknown-provenance replacement, and [`Error::Storage`] for an
    /// inaccessible path or parent.
    pub fn new(protected: Option<Vec<PathBuf>>, destinations: &[&Path]) -> Result<Self> {
        let protected: Option<Vec<ProtectedPath>> = protected
            .map(capture_protected)
            .transpose()?
            .map(|paths| paths.into_iter().collect());

        let mut planned = Vec::with_capacity(destinations.len());
        for requested in destinations {
            let absolute = std::path::absolute(requested)
                .map_err(|error| Error::Storage(format!("resolving output path: {error}")))?;
            if protected.as_ref().is_some_and(|sources| {
                sources
                    .iter()
                    .any(|source| source.directory && absolute.starts_with(&source.path))
            }) {
                return Err(Error::Conflict(format!(
                    "output destination `{}` is inside a protected directory",
                    requested.display()
                )));
            }
            let destination = Destination::capture(requested)?;

            if planned
                .iter()
                .any(|other| destinations_alias(other, &destination))
            {
                return Err(Error::Conflict(format!(
                    "output destination `{}` aliases another destination",
                    requested.display()
                )));
            }

            if let Some(protected) = &protected {
                if protected
                    .iter()
                    .any(|source| protected_alias(source, &destination))
                {
                    return Err(Error::Conflict(format!(
                        "output destination `{}` aliases a protected source",
                        requested.display()
                    )));
                }
            } else if destination.initial.is_existing() {
                return Err(Error::Conflict(format!(
                    "cannot replace existing output `{}`: source provenance is unknown",
                    requested.display()
                )));
            }

            planned.push(destination);
        }

        Ok(Self {
            state: Arc::new(PlanState {
                protected,
                destinations: planned,
            }),
        })
    }

    /// Creates an exclusively-created temporary file beside `path`.
    ///
    /// `path` may use a relative spelling or an aliased parent; it must name
    /// one of the destinations supplied to [`Self::new`]. Existing destination
    /// access metadata is applied to the staged inode before publication. New
    /// targets are made owner-only before this method returns on Unix (mode
    /// `0600`, inherited access ACL removed) and on Windows (a protected,
    /// owner-only DACL). Elsewhere the fallback can only clear the portable
    /// read-only bit, so a new target keeps the platform's default access.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Conflict`] when `path` was not preflighted or is a
    /// symlink, and [`Error::Storage`] when the temporary file cannot be
    /// created or configured.
    pub fn stage(&self, path: &Path) -> Result<StagedOutput> {
        if optional_metadata(path)?.is_some_and(|metadata| metadata.file_type().is_symlink()) {
            return Err(Error::Conflict(format!(
                "output destination `{}` is a symlink",
                path.display()
            )));
        }
        let normalized = normalize_path(path)?;
        let Some((destination_index, destination)) = self
            .state
            .destinations
            .iter()
            .enumerate()
            .find(|(_, destination)| destination.path == normalized)
        else {
            return Err(Error::Conflict(format!(
                "output destination `{}` was not preflighted",
                path.display()
            )));
        };

        let Some(parent) = destination.path.parent() else {
            return Err(Error::Storage(format!(
                "output destination `{}` has no parent directory",
                destination.path.display()
            )));
        };
        let mut temp = NamedTempFile::new_in(parent).map_err(|error| {
            Error::Storage(format!(
                "creating staged output beside `{}`: {error}",
                destination.path.display()
            ))
        })?;
        access::establish_private(&mut temp)?;

        Ok(StagedOutput {
            temp,
            destination_index,
            state: Arc::clone(&self.state),
        })
    }
}

impl StagedOutput {
    /// Returns the temporary path used for this staged artifact.
    #[must_use]
    pub fn path(&self) -> &Path {
        self.temp.path()
    }

    /// Returns mutable access to the staged artifact's file.
    ///
    /// Writers must finish all writes before calling [`publish`](Self::publish).
    #[must_use]
    pub fn file_mut(&mut self) -> &mut File {
        self.temp.as_file_mut()
    }

    /// Flushes, closes, revalidates, and publishes the staged artifact.
    ///
    /// Existing destinations with known provenance are replaced by a rename;
    /// new destinations use no-clobber publication. Any source or destination
    /// identity change aborts publication and leaves the destination untouched.
    ///
    /// The staged contents are synced before the rename on every target. On
    /// Unix the rename is atomic and is followed by a sync of the parent
    /// directory, so the published name survives a power loss once this
    /// returns; a directory synchronization failure after a successful rename
    /// returns an error that explicitly says publication already occurred.
    /// Other targets have no directory sync here: on Windows the rename is
    /// `MoveFileExW` without write-through, which Windows does not document as
    /// atomic, so a power loss soon after this returns can still show the
    /// previous destination, or no file for a new one.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Conflict`] when a protected source or pre-existing
    /// destination changed, and [`Error::Storage`] for synchronization or
    /// publication failures.
    pub fn publish(self) -> Result<()> {
        let Self {
            mut temp,
            destination_index,
            state,
        } = self;
        let Some(destination) = state.destinations.get(destination_index) else {
            return Err(Error::Storage(
                "staged output refers to an unknown destination".to_owned(),
            ));
        };

        apply_destination_permissions(&mut temp, destination)?;
        temp.as_file().sync_all().map_err(|error| {
            Error::Storage(format!(
                "syncing staged output `{}`: {error}",
                destination.path.display()
            ))
        })?;
        // `into_temp_path` drops the named temporary file's open handle. The
        // complete artifact is therefore closed before its path is published.
        let temp_path = temp.into_temp_path();

        revalidate_protected(&state)?;
        revalidate_destination(destination)?;

        let published = match &destination.initial {
            DestinationState::Existing { .. } => temp_path.persist(&destination.path),
            DestinationState::Missing => temp_path.persist_noclobber(&destination.path),
        };
        published.map_err(|error| {
            Error::Storage(format!(
                "publishing output `{}`: {}",
                destination.path.display(),
                error.error
            ))
        })?;

        sync_parent_directory(&destination.path)
    }
}

fn capture_protected(paths: Vec<PathBuf>) -> Result<Vec<ProtectedPath>> {
    let mut protected = Vec::new();
    for path in paths {
        let normalized = normalize_path(&path)?;
        let metadata = optional_metadata(&normalized)?;
        let resolved_metadata = metadata
            .as_ref()
            .map(|_| fs::metadata(&normalized))
            .transpose()
            .map_err(|error| Error::Storage(format!("reading protected source: {error}")))?;
        let directory = resolved_metadata.as_ref().is_some_and(Metadata::is_dir)
            || normalized.as_os_str().to_string_lossy().ends_with(".d");
        if resolved_metadata.as_ref().is_some_and(Metadata::is_dir) {
            let resolved = normalized.canonicalize().map_err(|error| {
                Error::Storage(format!("resolving protected directory: {error}"))
            })?;
            capture_descendants(&resolved, &mut protected)?;
            if resolved != normalized {
                protected.push(ProtectedPath {
                    identity: Some(identity_from_path(&resolved)?),
                    path: resolved,
                    directory: true,
                });
            }
        }
        let identity = metadata
            .as_ref()
            .map(|_| identity_from_path(&normalized))
            .transpose()?;
        protected.push(ProtectedPath {
            path: normalized,
            identity,
            directory,
        });
    }
    Ok(protected)
}

/// Extents are immutable but an output can be a hard-link alias outside the
/// data directory. Capture files inside protected directories at preflight.
fn capture_descendants(directory: &Path, protected: &mut Vec<ProtectedPath>) -> Result<()> {
    for entry in fs::read_dir(directory).map_err(|error| {
        Error::Storage(format!(
            "reading protected directory {}: {error}",
            directory.display()
        ))
    })? {
        let entry = entry.map_err(|error| {
            Error::Storage(format!(
                "reading protected entry {}: {error}",
                directory.display()
            ))
        })?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|error| {
            Error::Storage(format!(
                "reading protected metadata {}: {error}",
                path.display()
            ))
        })?;
        if metadata.is_dir() {
            capture_descendants(&path, protected)?;
        }
        protected.push(ProtectedPath {
            identity: Some(identity_from_path(&path)?),
            directory: metadata.is_dir(),
            path,
        });
    }
    Ok(())
}

impl Destination {
    fn capture(requested: &Path) -> Result<Self> {
        let path = normalize_path(requested)?;
        let Some(metadata) = optional_metadata(&path)? else {
            return Ok(Self {
                path,
                initial: DestinationState::Missing,
            });
        };

        if metadata.file_type().is_symlink() {
            return Err(Error::Conflict(format!(
                "output destination `{}` is a symlink",
                requested.display()
            )));
        }
        if !metadata.is_file() {
            return Err(Error::Conflict(format!(
                "output destination `{}` is not a regular file",
                requested.display()
            )));
        }
        let identity = identity_from_path(&path)?;
        let access = access::capture(&path, &metadata)?;
        Ok(Self {
            path,
            initial: DestinationState::Existing { identity, access },
        })
    }
}

fn identity_from_path(path: &Path) -> Result<FileIdentity> {
    match Handle::from_path(path) {
        Ok(same_file) => {
            #[cfg(unix)]
            {
                Ok(FileIdentity {
                    dev: same_file.dev(),
                    ino: same_file.ino(),
                    same_file: Some(same_file),
                })
            }
            #[cfg(not(unix))]
            {
                Ok(FileIdentity {
                    same_file: Some(same_file),
                })
            }
        }
        Err(error) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;

                let metadata = fs::symlink_metadata(path).map_err(|metadata_error| {
                    Error::Storage(format!(
                        "reading file identity `{}`: {error}; metadata fallback failed: {metadata_error}",
                        path.display()
                    ))
                })?;
                Ok(FileIdentity {
                    dev: metadata.dev(),
                    ino: metadata.ino(),
                    same_file: None,
                })
            }
            #[cfg(not(unix))]
            {
                Err(Error::Storage(format!(
                    "reading file identity `{}`: {error}",
                    path.display()
                )))
            }
        }
    }
}

impl DestinationState {
    fn is_existing(&self) -> bool {
        matches!(self, Self::Existing { .. })
    }
}

fn destinations_alias(left: &Destination, right: &Destination) -> bool {
    if left.path == right.path {
        return true;
    }
    match (&left.initial, &right.initial) {
        (
            DestinationState::Existing {
                identity: left_identity,
                ..
            },
            DestinationState::Existing {
                identity: right_identity,
                ..
            },
        ) => left_identity == right_identity,
        _ => false,
    }
}

fn protected_alias(source: &ProtectedPath, destination: &Destination) -> bool {
    if source.path == destination.path
        || (source.directory && destination.path.starts_with(&source.path))
    {
        return true;
    }
    match (&source.identity, &destination.initial) {
        (Some(source_identity), DestinationState::Existing { identity, .. }) => {
            source_identity == identity
        }
        _ => false,
    }
}

fn revalidate_protected(state: &PlanState) -> Result<()> {
    let Some(protected) = &state.protected else {
        return Ok(());
    };

    for source in protected {
        let metadata = optional_metadata(&source.path)?;
        match (&source.identity, metadata) {
            (None, None) => {}
            (None, Some(_)) => {
                return Err(Error::Conflict(format!(
                    "protected source `{}` appeared after preflight",
                    source.path.display()
                )));
            }
            (Some(_), None) => {
                return Err(Error::Conflict(format!(
                    "protected source `{}` disappeared after preflight",
                    source.path.display()
                )));
            }
            (Some(expected), Some(_)) => {
                let current = identity_from_path(&source.path)?;
                if expected != &current {
                    return Err(Error::Conflict(format!(
                        "protected source `{}` changed after preflight",
                        source.path.display()
                    )));
                }
            }
        }
    }
    Ok(())
}

fn revalidate_destination(destination: &Destination) -> Result<()> {
    let metadata = optional_metadata(&destination.path)?;
    match (&destination.initial, metadata) {
        (DestinationState::Missing, None) => Ok(()),
        (DestinationState::Missing, Some(_)) => Err(Error::Conflict(format!(
            "new output destination `{}` appeared after preflight",
            destination.path.display()
        ))),
        (DestinationState::Existing { .. }, None) => Err(Error::Conflict(format!(
            "output destination `{}` disappeared after preflight",
            destination.path.display()
        ))),
        (DestinationState::Existing { identity, access }, Some(metadata)) => {
            if metadata.file_type().is_symlink() {
                return Err(Error::Conflict(format!(
                    "output destination `{}` became a symlink",
                    destination.path.display()
                )));
            }
            if !metadata.is_file() {
                return Err(Error::Conflict(format!(
                    "output destination `{}` is no longer a regular file",
                    destination.path.display()
                )));
            }
            let current = identity_from_path(&destination.path)?;
            if identity != &current {
                return Err(Error::Conflict(format!(
                    "output destination `{}` changed after preflight",
                    destination.path.display()
                )));
            }
            let current_access = access::capture(&destination.path, &metadata)?;
            if access != &current_access {
                return Err(Error::Conflict(format!(
                    "output destination `{}` access metadata changed after preflight",
                    destination.path.display()
                )));
            }
            Ok(())
        }
    }
}

fn apply_destination_permissions(
    temp: &mut NamedTempFile,
    destination: &Destination,
) -> Result<()> {
    let DestinationState::Existing { access, .. } = &destination.initial else {
        return Ok(());
    };
    access::apply(temp, access).map_err(|error| match error {
        Error::Storage(reason) => Error::Storage(format!(
            "configuring staged output `{}` with destination access failed: {reason}",
            destination.path.display()
        )),
        other => other,
    })
}

fn optional_metadata(path: &Path) -> Result<Option<Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => Ok(Some(metadata)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(Error::Storage(format!(
            "reading path `{}`: {error}",
            path.display()
        ))),
    }
}

fn normalize_path(path: &Path) -> Result<PathBuf> {
    let absolute = std::path::absolute(path).map_err(|error| {
        Error::Storage(format!(
            "resolving output path `{}`: {error}",
            path.display()
        ))
    })?;
    let Some(file_name) = absolute.file_name() else {
        return Err(Error::Conflict(format!(
            "output path `{}` has no file name",
            path.display()
        )));
    };
    let Some(parent) = absolute.parent() else {
        return Err(Error::Conflict(format!(
            "output path `{}` has no parent directory",
            path.display()
        )));
    };
    let canonical_parent = parent.canonicalize().map_err(|error| {
        Error::Storage(format!(
            "resolving output parent `{}`: {error}",
            parent.display()
        ))
    })?;
    Ok(canonical_parent.join(file_name))
}

/// Makes a completed rename durable by syncing the directory that holds it.
///
/// Only Unix can do this here: a directory opens as a file and `fsync`
/// persists its entries. The standard library offers no directory sync on
/// Windows or the remaining targets, and this crate adds no unsafe platform
/// call for one, so there this is a documented no-op (see
/// [`StagedOutput::publish`]).
#[allow(
    clippy::unnecessary_wraps,
    reason = "non-Unix targets have no directory fsync, but publication reports the same Result"
)]
fn sync_parent_directory(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        let Some(parent) = path.parent() else {
            return Err(Error::Storage(format!(
                "output `{}` published, but it has no parent directory to sync",
                path.display()
            )));
        };
        let directory = File::open(parent).map_err(|error| {
            Error::Storage(format!(
                "output `{}` published, but syncing parent `{}` failed: {error}",
                path.display(),
                parent.display()
            ))
        })?;
        directory.sync_all().map_err(|error| {
            Error::Storage(format!(
                "output `{}` published, but syncing parent `{}` failed: {error}",
                path.display(),
                parent.display()
            ))
        })?;
    }
    #[cfg(not(unix))]
    {
        // The durability gap documented on `StagedOutput::publish`.
        let _ = path;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::path::Path;

    use tempfile::tempdir;

    use super::OutputPlan;
    use crate::Error;

    #[cfg(target_os = "linux")]
    fn linux_acl_bytes(entries: &[(u16, u16, u32)]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(4 + entries.len() * 8);
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        for &(tag, permissions, identifier) in entries {
            bytes.extend_from_slice(&tag.to_le_bytes());
            bytes.extend_from_slice(&permissions.to_le_bytes());
            bytes.extend_from_slice(&identifier.to_le_bytes());
        }
        bytes
    }

    #[cfg(target_os = "linux")]
    fn set_linux_xattr(path: &Path, name: &str, value: &[u8]) -> bool {
        match rustix::fs::setxattr(path, name, value, rustix::fs::XattrFlags::empty()) {
            Ok(()) => true,
            Err(
                rustix::io::Errno::ACCESS
                | rustix::io::Errno::NOSYS
                | rustix::io::Errno::OPNOTSUPP
                | rustix::io::Errno::PERM,
            ) => false,
            Err(error) => panic!("setting Linux ACL xattr failed: {error}"),
        }
    }

    fn publish(protected: Option<Vec<std::path::PathBuf>>, path: &Path, bytes: &[u8]) {
        let plan = OutputPlan::new(protected, &[path]).unwrap();
        let mut staged = plan.stage(path).unwrap();
        staged.file_mut().write_all(bytes).unwrap();
        staged.publish().unwrap();
    }

    #[test]
    fn known_empty_provenance_can_replace_existing_output() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("result");
        publish(Some(Vec::new()), &path, b"first");
        publish(Some(Vec::new()), &path, b"second");
        assert_eq!(std::fs::read(path).unwrap(), b"second");
    }

    #[test]
    fn unknown_provenance_refuses_existing_output() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"keep").unwrap();
        let error = OutputPlan::new(None, &[path.as_path()]).unwrap_err();
        assert!(matches!(error, Error::Conflict(_)));
        assert_eq!(std::fs::read(path).unwrap(), b"keep");
    }

    #[test]
    fn protected_source_aliases_are_rejected() {
        let dir = tempdir().unwrap();
        let source = dir.path().join("source");
        let alias = dir.path().join("alias");
        std::fs::write(&source, b"source").unwrap();
        std::fs::hard_link(&source, &alias).unwrap();
        assert!(matches!(
            OutputPlan::new(Some(vec![source]), &[alias.as_path()]),
            Err(Error::Conflict(_))
        ));
    }

    #[test]
    fn journal_data_descendants_are_protected_before_and_after_directory_creation() {
        use crate::storage::{JournalStorage, Storage};
        let dir = tempdir().unwrap();
        let path = dir.path().join("study.atj");
        let storage = JournalStorage::open(&path).unwrap();
        let data = dir.path().join("study.atj.d");
        let nested = data.join("nested").join("output");
        assert!(matches!(
            OutputPlan::new(storage.backing_paths(), &[nested.as_path()]),
            Err(Error::Conflict(_))
        ));
        storage
            .create_study(crate::study::StudyConfig::new("protected"))
            .unwrap();
        let extent = std::fs::read_dir(&data)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        assert!(matches!(
            OutputPlan::new(storage.backing_paths(), &[extent.as_path()]),
            Err(Error::Conflict(_))
        ));
        let hard_link = dir.path().join("extent-hard-link");
        std::fs::hard_link(&extent, &hard_link).unwrap();
        assert!(matches!(
            OutputPlan::new(storage.backing_paths(), &[hard_link.as_path()]),
            Err(Error::Conflict(_))
        ));
        #[cfg(unix)]
        {
            let alias = dir.path().join("data-alias");
            std::os::unix::fs::symlink(&data, &alias).unwrap();
            let alias_child = alias.join(extent.file_name().unwrap());
            assert!(matches!(
                OutputPlan::new(storage.backing_paths(), &[alias_child.as_path()]),
                Err(Error::Conflict(_))
            ));
        }
    }

    #[cfg(unix)]
    #[test]
    fn output_symlink_is_rejected_without_following_target() {
        let dir = tempdir().unwrap();
        let source = dir.path().join("source");
        let output = dir.path().join("output");
        std::fs::write(&source, b"source").unwrap();
        std::fs::write(&output, b"keep").unwrap();
        std::os::unix::fs::symlink(&source, dir.path().join("link")).unwrap();
        let link = dir.path().join("link");
        assert!(matches!(
            OutputPlan::new(Some(vec![source]), &[link.as_path()]),
            Err(Error::Conflict(_))
        ));
        assert_eq!(std::fs::read(output).unwrap(), b"keep");
    }

    #[test]
    fn destination_collision_is_rejected_before_staging() {
        let dir = tempdir().unwrap();
        let first = dir.path().join("first");
        let second = dir.path().join("second");
        assert!(matches!(
            OutputPlan::new(Some(Vec::new()), &[first.as_path(), first.as_path()]),
            Err(Error::Conflict(_))
        ));
        OutputPlan::new(Some(Vec::new()), &[first.as_path(), second.as_path()])
            .expect("distinct output paths must be accepted");
    }

    #[test]
    fn new_target_does_not_clobber_a_racing_file() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("result");
        let plan = OutputPlan::new(Some(Vec::new()), &[path.as_path()]).unwrap();
        let mut staged = plan.stage(&path).unwrap();
        staged.file_mut().write_all(b"new").unwrap();
        std::fs::write(&path, b"racer").unwrap();
        assert!(matches!(staged.publish(), Err(Error::Conflict(_))));
        assert_eq!(std::fs::read(path).unwrap(), b"racer");
    }

    #[test]
    fn failed_publish_cleans_staged_temporary() {
        let dir = tempdir().unwrap();
        let source = dir.path().join("source");
        let path = dir.path().join("result");
        std::fs::write(&source, b"source").unwrap();
        let plan = OutputPlan::new(Some(vec![source.clone()]), &[path.as_path()]).unwrap();
        let mut staged = plan.stage(&path).unwrap();
        staged.file_mut().write_all(b"new").unwrap();
        let replacement = dir.path().join("replacement");
        std::fs::write(&replacement, b"replacement").unwrap();
        std::fs::rename(replacement, &source).unwrap();

        assert!(matches!(staged.publish(), Err(Error::Conflict(_))));
        let entries = std::fs::read_dir(dir.path()).unwrap().count();
        assert_eq!(entries, 1, "failed publication must remove its temporary");
    }

    #[cfg(unix)]
    #[test]
    fn existing_destination_permissions_are_retained() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
        publish(Some(Vec::new()), &path, b"new");
        let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o640);
    }

    #[cfg(unix)]
    #[test]
    fn zero_mode_destination_is_retained_without_reopening_after_publish() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
        publish(Some(Vec::new()), &path, b"new");
        let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o000);
    }

    #[cfg(unix)]
    #[test]
    fn destination_permission_change_aborts_without_restoring_old_mode() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();

        let plan = OutputPlan::new(Some(Vec::new()), &[path.as_path()]).unwrap();
        let mut staged = plan.stage(&path).unwrap();
        staged.file_mut().write_all(b"new").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();

        assert!(matches!(staged.publish(), Err(Error::Conflict(_))));
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn destination_acl_change_aborts_without_mutating_existing_output() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();
        let original = linux_acl_bytes(&[
            (0x0001, 0o6, 0xffff_ffff),
            (0x0002, 0o4, 65_534),
            (0x0004, 0o6, 0xffff_ffff),
            (0x0010, 0o4, 0xffff_ffff),
            (0x0020, 0o4, 0xffff_ffff),
        ]);
        if !set_linux_xattr(&path, super::access::LINUX_ACCESS_ACL_XATTR, &original) {
            eprintln!("skipping ACL failure-preservation probe: access ACL xattr unsupported");
            return;
        }
        let changed = linux_acl_bytes(&[
            (0x0001, 0o6, 0xffff_ffff),
            (0x0002, 0o4, 65_534),
            (0x0004, 0o6, 0xffff_ffff),
            (0x0010, 0o0, 0xffff_ffff),
            (0x0020, 0o4, 0xffff_ffff),
        ]);
        let plan = OutputPlan::new(Some(Vec::new()), &[path.as_path()]).unwrap();
        let mut staged = plan.stage(&path).unwrap();
        staged.file_mut().write_all(b"new").unwrap();
        assert!(set_linux_xattr(
            &path,
            super::access::LINUX_ACCESS_ACL_XATTR,
            &changed
        ));

        assert!(matches!(staged.publish(), Err(Error::Conflict(_))));
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        assert_eq!(
            super::access::capture_linux_acl(&path).unwrap(),
            Some(changed)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_acl_and_changed_group_identity_are_retained() {
        use std::os::unix::fs::MetadataExt;

        let dir = tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();

        let current_gid = rustix::process::getgid().as_raw();
        let Some(destination_gid) = rustix::process::getgroups()
            .unwrap()
            .into_iter()
            .map(rustix::process::Gid::as_raw)
            .find(|gid| *gid != current_gid)
        else {
            eprintln!("skipping changed-group ACL probe: no supplementary group");
            return;
        };
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        rustix::fs::fchown(
            &file,
            None,
            Some(rustix::fs::Gid::from_raw(destination_gid)),
        )
        .unwrap();
        drop(file);

        let acl = linux_acl_bytes(&[
            (0x0001, 0o6, 0xffff_ffff),
            (0x0002, 0o4, 65_534),
            (0x0004, 0o0, 0xffff_ffff),
            (0x0010, 0o4, 0xffff_ffff),
            (0x0020, 0o0, 0xffff_ffff),
        ]);
        if !set_linux_xattr(&path, super::access::LINUX_ACCESS_ACL_XATTR, &acl) {
            eprintln!("skipping changed-group ACL probe: access ACL xattr unsupported");
            return;
        }
        let expected_gid = std::fs::metadata(&path).unwrap().gid();
        assert_eq!(expected_gid, destination_gid);
        assert_eq!(
            super::access::capture_linux_acl(&path).unwrap(),
            Some(acl.clone())
        );

        publish(Some(Vec::new()), &path, b"new");

        let metadata = std::fs::metadata(&path).unwrap();
        assert_eq!(metadata.gid(), expected_gid);
        assert_eq!(super::access::capture_linux_acl(&path).unwrap(), Some(acl));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_inherited_default_acl_is_removed_before_staging() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().unwrap();
        let default_acl = linux_acl_bytes(&[
            (0x0001, 0o7, 0xffff_ffff),
            (0x0002, 0o4, 65_534),
            (0x0004, 0o7, 0xffff_ffff),
            (0x0010, 0o7, 0xffff_ffff),
            (0x0020, 0o4, 0xffff_ffff),
        ]);
        if !set_linux_xattr(dir.path(), "system.posix_acl_default", &default_acl) {
            eprintln!("skipping inherited-ACL probe: default ACL xattr unsupported");
            return;
        }

        let inherited = dir.path().join("inherited");
        std::fs::File::create(&inherited).unwrap();
        assert!(
            super::access::capture_linux_acl(&inherited)
                .unwrap()
                .is_some()
        );
        std::fs::remove_file(inherited).unwrap();

        let path = dir.path().join("result");
        let plan = OutputPlan::new(Some(Vec::new()), &[path.as_path()]).unwrap();
        let mut staged = plan.stage(&path).unwrap();
        assert_eq!(
            std::fs::metadata(staged.path())
                .unwrap()
                .permissions()
                .mode()
                & 0o7777,
            0o600
        );
        assert_eq!(
            super::access::capture_linux_acl(staged.path()).unwrap(),
            None
        );
        staged.file_mut().write_all(b"new").unwrap();
        staged.publish().unwrap();
        assert_eq!(super::access::capture_linux_acl(&path).unwrap(), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_extended_acl_is_retained() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();
        let acl = vec![exacl::AclEntry::allow_user("root", exacl::Perm::READ, None)];
        exacl::setfacl(&[path.as_path()], &acl, None).unwrap();

        let mut expected = exacl::getfacl(&path, None).unwrap();
        expected.sort();
        publish(Some(Vec::new()), &path, b"new");

        let mut actual = exacl::getfacl(&path, None).unwrap();
        actual.sort();
        assert_eq!(actual, expected);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_inherited_acl_is_removed_before_staging() {
        let dir = tempdir().unwrap();
        let inherited_acl = vec![exacl::AclEntry::allow_user(
            "root",
            exacl::Perm::READ,
            exacl::Flag::FILE_INHERIT | exacl::Flag::DIRECTORY_INHERIT,
        )];
        exacl::setfacl(&[dir.path()], &inherited_acl, None).unwrap();

        let inherited = dir.path().join("inherited");
        std::fs::File::create(&inherited).unwrap();
        assert_ne!(
            exacl::getfacl(&inherited, None).unwrap(),
            [] as [exacl::AclEntry; 0]
        );
        std::fs::remove_file(inherited).unwrap();

        let path = dir.path().join("result");
        let plan = OutputPlan::new(Some(Vec::new()), &[path.as_path()]).unwrap();
        let staged = plan.stage(&path).unwrap();
        assert_eq!(
            exacl::getfacl(staged.path(), None).unwrap(),
            [] as [exacl::AclEntry; 0]
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_new_target_has_a_protected_owner_only_dacl() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("result");
        let plan = OutputPlan::new(Some(Vec::new()), &[path.as_path()]).unwrap();
        let mut staged = plan.stage(&path).unwrap();
        let dacl = super::access::windows_file_dacl(&*staged.file_mut())
            .unwrap()
            .unwrap();
        assert!(dacl.starts_with("D:P"));
        assert_eq!(dacl.matches('(').count(), 1);
    }

    #[cfg(windows)]
    #[test]
    fn windows_existing_access_descriptor_is_retained() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();
        let source = std::fs::File::open(&path).unwrap();
        let expected = super::access::windows_file_access_descriptor(&source).unwrap();
        drop(source);

        publish(Some(Vec::new()), &path, b"new");

        let output = std::fs::File::open(&path).unwrap();
        let actual = super::access::windows_file_access_descriptor(&output).unwrap();
        assert_eq!(actual, expected);
    }
}
