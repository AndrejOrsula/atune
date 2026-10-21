//! Access handling for targets that are neither Unix nor Windows.
//!
//! The standard library exposes only the portable read-only bit here, so this
//! fallback cannot make a staged file owner-only or retain native access
//! metadata: `establish_private` merely clears the read-only bit and verifies
//! it, `capture` records nothing beyond the portable permissions the caller
//! already keeps, and `apply` leaves the platform's default access in place.

use std::fs::{self, Metadata, Permissions};
use std::path::Path;

use tempfile::NamedTempFile;

use crate::error::{Error, Result};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct PlatformAccess;

#[cfg(not(any(unix, windows)))]
pub(super) fn capture(_path: &Path) -> Result<PlatformAccess> {
    Ok(PlatformAccess)
}

#[cfg(not(any(unix, windows)))]
fn establish_private_access(temp: &mut NamedTempFile) -> Result<()> {
    fs::set_permissions(temp.path(), Permissions::from_readonly(false))
        .map_err(|error| Error::Storage(format!("setting private staged permissions: {error}")))?;
    let actual = temp
        .as_file()
        .metadata()
        .map_err(|error| Error::Storage(format!("reading private staged permissions: {error}")))?
        .permissions();
    if actual != Permissions::from_readonly(false) {
        return Err(Error::Storage(
            "private staged permissions differ after configuration".to_owned(),
        ));
    }
    Ok(())
}

pub(super) fn establish_private(temp: &mut NamedTempFile) -> Result<()> {
    establish_private_access(temp)
}

pub(super) fn apply(_temp: &mut NamedTempFile, _access: &PlatformAccess) -> Result<()> {
    Ok(())
}
