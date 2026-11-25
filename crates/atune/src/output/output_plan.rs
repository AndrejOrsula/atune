use std::fs::{self, DirEntry, Metadata};
use std::io;
use std::path::{self as std_path, Path, PathBuf};
use std::sync::Arc;

use tempfile::NamedTempFile;

use crate::error::{Error, Result};

use super::types::{
    Destination, DestinationState, FileIdentity, OutputPlan, PlanState, ProtectedPath, StagedOutput,
};
use super::{access, path};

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
    pub fn try_new(protected: Option<Vec<PathBuf>>, destinations: &[&Path]) -> Result<Self> {
        let protected: Option<Vec<ProtectedPath>> = protected
            .map(capture_protected)
            .transpose()?
            .map(|paths| paths.into_iter().collect());

        let mut planned = Vec::with_capacity(destinations.len());
        for requested in destinations {
            planned.push(capture_destination(
                requested,
                &planned,
                protected.as_deref(),
            )?);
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
    /// one of the destinations supplied to [`Self::try_new`]. Existing destination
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
        if path::optional_metadata(path)?.is_some_and(|metadata| metadata.file_type().is_symlink())
        {
            return Err(Error::Conflict(format!(
                "output destination `{}` is a symlink",
                path.display()
            )));
        }
        let normalized = path::normalize_path(path)?;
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

fn capture_destination(
    requested: &Path,
    planned: &[Destination],
    protected: Option<&[ProtectedPath]>,
) -> Result<Destination> {
    let absolute = std_path::absolute(requested)
        .map_err(|error| Error::Storage(format!("resolving output path: {error}")))?;
    if protected.is_some_and(|sources| {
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
    validate_source_alias(requested, &destination, protected)?;
    Ok(destination)
}

fn validate_source_alias(
    requested: &Path,
    destination: &Destination,
    protected: Option<&[ProtectedPath]>,
) -> Result<()> {
    if let Some(protected) = protected {
        if protected
            .iter()
            .any(|source| protected_alias(source, destination))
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
    Ok(())
}

fn capture_protected(paths: Vec<PathBuf>) -> Result<Vec<ProtectedPath>> {
    let mut protected = Vec::new();
    for path in paths {
        capture_protected_path(&path, &mut protected)?;
    }
    Ok(protected)
}

fn capture_protected_path(path: &Path, protected: &mut Vec<ProtectedPath>) -> Result<()> {
    let normalized = path::normalize_path(path)?;
    let metadata = path::optional_metadata(&normalized)?;
    let resolved_metadata = metadata
        .as_ref()
        .map(|_| fs::metadata(&normalized))
        .transpose()
        .map_err(|error| Error::Storage(format!("reading protected source: {error}")))?;
    let directory = resolved_metadata.as_ref().is_some_and(Metadata::is_dir)
        || normalized.as_os_str().to_string_lossy().ends_with(".d");
    if resolved_metadata.as_ref().is_some_and(Metadata::is_dir) {
        capture_protected_directory(&normalized, protected)?;
    }
    let identity = metadata
        .as_ref()
        .map(|_| path::identity_from_path(&normalized))
        .transpose()?;
    protected.push(ProtectedPath {
        path: normalized,
        identity,
        directory,
    });
    Ok(())
}

fn capture_protected_directory(
    normalized: &Path,
    protected: &mut Vec<ProtectedPath>,
) -> Result<()> {
    let resolved = normalized
        .canonicalize()
        .map_err(|error| Error::Storage(format!("resolving protected directory: {error}")))?;
    capture_descendants(&resolved, protected)?;
    if resolved != normalized {
        protected.push(ProtectedPath {
            identity: Some(path::identity_from_path(&resolved)?),
            path: resolved,
            directory: true,
        });
    }
    Ok(())
}

/// Extents are immutable but an output can be a hard-link alias outside the
/// data directory. Capture files inside protected directories at preflight.
pub(super) fn capture_descendants(
    directory: &Path,
    protected: &mut Vec<ProtectedPath>,
) -> Result<()> {
    let entries = fs::read_dir(directory).map_err(|error| {
        Error::Storage(format!(
            "reading protected directory {}: {error}",
            directory.display()
        ))
    })?;
    capture_entries(directory, entries, protected)
}

/// Captures each entry yielded while reading a protected directory.
pub(super) fn capture_entries(
    directory: &Path,
    entries: impl IntoIterator<Item = io::Result<DirEntry>>,
    protected: &mut Vec<ProtectedPath>,
) -> Result<()> {
    for entry in entries {
        capture_entry(directory, entry, protected)?;
    }
    Ok(())
}

/// Captures one directory entry without following directory symlinks.
fn capture_entry(
    directory: &Path,
    entry: io::Result<DirEntry>,
    protected: &mut Vec<ProtectedPath>,
) -> Result<()> {
    let entry = entry.map_err(|error| {
        Error::Storage(format!(
            "reading protected entry {}: {error}",
            directory.display()
        ))
    })?;
    let path = entry.path();
    let metadata = protected_metadata(&path)?;
    if metadata.is_dir() {
        capture_descendants(&path, protected)?;
    }
    protected.push(ProtectedPath {
        identity: Some(path::identity_from_path(&path)?),
        directory: metadata.is_dir(),
        path,
    });
    Ok(())
}

/// Reads metadata for a protected entry without following a symbolic link.
pub(super) fn protected_metadata(path: &Path) -> Result<Metadata> {
    fs::symlink_metadata(path).map_err(|error| {
        Error::Storage(format!(
            "reading protected metadata {}: {error}",
            path.display()
        ))
    })
}

impl Destination {
    fn capture(requested: &Path) -> Result<Self> {
        let path = path::normalize_path(requested)?;
        let Some(metadata) = path::optional_metadata(&path)? else {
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
        let identity = path::identity_from_path(&path)?;
        let access = access::capture(&path, &metadata)?;
        Ok(Self {
            path,
            initial: DestinationState::Existing { identity, access },
        })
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

pub(super) fn revalidate_protected(state: &PlanState) -> Result<()> {
    let Some(protected) = &state.protected else {
        return Ok(());
    };

    for source in protected {
        let metadata = path::optional_metadata(&source.path)?;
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
                let current = path::identity_from_path(&source.path)?;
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

pub(super) fn revalidate_destination(destination: &Destination) -> Result<()> {
    let metadata = path::optional_metadata(&destination.path)?;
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
            revalidate_existing_destination(destination, identity, access, &metadata)
        }
    }
}

fn revalidate_existing_destination(
    destination: &Destination,
    expected_identity: &FileIdentity,
    expected_access: &access::AccessMetadata,
    metadata: &Metadata,
) -> Result<()> {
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
    let current = path::identity_from_path(&destination.path)?;
    if expected_identity != &current {
        return Err(Error::Conflict(format!(
            "output destination `{}` changed after preflight",
            destination.path.display()
        )));
    }
    let current_access = access::capture(&destination.path, metadata)?;
    if expected_access != &current_access {
        return Err(Error::Conflict(format!(
            "output destination `{}` access metadata changed after preflight",
            destination.path.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::OutputPlan;

    #[test]
    fn protected_directory_does_not_block_unrelated_destination() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source");
        let destination = directory.path().join("output");
        fs::create_dir(&source).unwrap();

        OutputPlan::try_new(Some(vec![source]), &[destination.as_path()])
            .expect("a protected directory must not protect unrelated paths");
    }

    #[cfg(unix)]
    #[test]
    fn aliased_protected_directory_blocks_missing_descendant() {
        use std::os::unix::fs as unix_fs;

        use crate::Error;

        let directory = tempfile::tempdir().unwrap();
        let protected = directory.path().join("protected");
        let alias = directory.path().join("alias");
        fs::create_dir(&protected).unwrap();
        unix_fs::symlink(&protected, &alias).unwrap();
        let destination = protected.join("not-created");

        assert!(matches!(
            OutputPlan::try_new(Some(vec![alias]), &[destination.as_path()]),
            Err(Error::Conflict(_))
        ));
    }
}
