use std::fs::File;
use std::path::Path;

use tempfile::NamedTempFile;

use crate::error::{Error, Result};

use super::types::{Destination, DestinationState, StagedOutput};
use super::{access, output_plan};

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

        output_plan::revalidate_protected(&state)?;
        output_plan::revalidate_destination(destination)?;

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
