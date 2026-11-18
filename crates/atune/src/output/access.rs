#[cfg(any(windows, not(any(unix, windows))))]
use std::fs;
use std::fs::{Metadata, Permissions};
use std::path::Path;

use tempfile::NamedTempFile;

use crate::error::{Error, Result};
use imp::PlatformAccess;
#[cfg(all(test, windows))]
use std::ffi::OsString;
#[cfg(all(test, target_os = "linux"))]
use std::io;

#[cfg(unix)]
#[path = "access/unix.rs"]
mod imp;
#[cfg(windows)]
#[path = "access/windows.rs"]
mod imp;
#[cfg(not(any(unix, windows)))]
#[path = "access/other.rs"]
mod imp;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct AccessMetadata {
    permissions: Permissions,
    platform: PlatformAccess,
}

pub(super) fn capture(path: &Path, metadata: &Metadata) -> Result<AccessMetadata> {
    Ok(AccessMetadata {
        permissions: metadata.permissions(),
        platform: imp::capture(path)?,
    })
}

pub(super) fn establish_private(temp: &mut NamedTempFile) -> Result<()> {
    imp::establish_private(temp)
}

pub(super) fn apply(temp: &mut NamedTempFile, access: &AccessMetadata) -> Result<()> {
    imp::apply(temp, &access.platform)?;

    #[cfg(windows)]
    fs::set_permissions(temp.path(), access.permissions.clone())
        .map_err(|error| Error::Storage(format!("setting staged readonly attribute: {error}")))?;
    #[cfg(not(any(unix, windows)))]
    fs::set_permissions(temp.path(), access.permissions.clone())
        .map_err(|error| Error::Storage(format!("setting staged permissions: {error}")))?;

    // The platform snapshot carries native discretionary metadata, while the
    // portable permissions snapshot carries the Windows read-only bit and
    // cross-checks the final staged inode on every target.
    let actual = temp
        .as_file()
        .metadata()
        .map_err(|error| Error::Storage(format!("reading staged permissions: {error}")))?
        .permissions();
    if actual != access.permissions {
        return Err(Error::Storage(
            "staged portable permissions differ from destination".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
pub(super) const LINUX_ACCESS_ACL_XATTR: &str = imp::LINUX_ACCESS_ACL_XATTR;
#[cfg(all(test, target_os = "linux"))]
pub(super) fn capture_linux_acl(path: &Path) -> io::Result<Option<Vec<u8>>> {
    imp::capture_linux_acl(path)
}

#[cfg(all(test, windows))]
pub(super) fn windows_file_access_descriptor(file: &fs::File) -> Result<OsString> {
    imp::file_access_descriptor(file)
}
#[cfg(all(test, windows))]
pub(super) fn windows_file_dacl(file: &fs::File) -> Result<Option<String>> {
    imp::file_dacl(file)
}
