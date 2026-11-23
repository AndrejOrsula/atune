use std::fs::File;
#[cfg(target_os = "linux")]
use std::io;
use std::path::Path;

use tempfile::NamedTempFile;

use crate::error::{Error, Result};
#[cfg(target_os = "linux")]
use rustix::buffer;
#[cfg(unix)]
use rustix::fs::Gid;
#[cfg(unix)]
use rustix::fs::Mode;
#[cfg(unix)]
use rustix::fs::Uid;
#[cfg(all(unix, target_os = "linux"))]
use rustix::fs::XattrFlags;
#[cfg(unix)]
use rustix::fs::{self, Stat};
#[cfg(target_os = "linux")]
use rustix::io::Errno;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct PlatformAccess {
    uid: u32,
    gid: u32,
    mode: u32,
    #[cfg(target_os = "linux")]
    access_acl: Option<Vec<u8>>,
    #[cfg(target_os = "macos")]
    access_acl: Vec<exacl::AclEntry>,
}

#[cfg(unix)]
#[allow(
    clippy::useless_conversion,
    reason = "rustix exposes platform-specific stat integer aliases"
)]
pub(super) fn capture(path: &Path) -> Result<PlatformAccess> {
    // Prefer one open descriptor for the metadata read. This keeps ownership,
    // mode, and the Linux ACL tied to the same inode even when a trusted
    // caller changes the path while it is being inspected. A mode-000 file may
    // be stat-able but not readable; retain the path-based metadata fallback
    // for that case so permission preservation does not require read access.
    let file = File::open(path).ok();
    let stat = stat_for_path(file.as_ref(), path)?;
    let uid = u32::try_from(stat.st_uid).map_err(|_| {
        Error::Storage(format!(
            "reading access metadata `{}`: owner id is out of range",
            path.display()
        ))
    })?;
    let gid = u32::try_from(stat.st_gid).map_err(|_| {
        Error::Storage(format!(
            "reading access metadata `{}`: group id is out of range",
            path.display()
        ))
    })?;
    #[cfg(target_os = "linux")]
    let mode = stat.st_mode & 0o7777;
    #[cfg(target_os = "macos")]
    let mode = u32::from(stat.st_mode) & 0o7777;
    #[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
    let mode = u32::try_from(stat.st_mode).map_err(|_| {
        Error::Storage(format!(
            "reading access metadata `{}`: mode is out of range",
            path.display()
        ))
    })? & 0o7777;

    #[cfg(target_os = "linux")]
    let access_acl = match file.as_ref() {
        Some(file) => capture_linux_acl_fd(file),
        None => capture_linux_acl_path(path),
    }
    .map_err(|error| {
        Error::Storage(format!(
            "reading Linux access ACL `{}`: {error}",
            path.display()
        ))
    })?;

    #[cfg(target_os = "macos")]
    let access_acl = {
        let mut acl = exacl::getfacl(path, None).map_err(|error| {
            Error::Storage(format!(
                "reading macOS access ACL `{}`: {error}",
                path.display()
            ))
        })?;
        acl.sort();
        acl
    };

    Ok(PlatformAccess {
        uid,
        gid,
        mode,
        #[cfg(target_os = "linux")]
        access_acl,
        #[cfg(target_os = "macos")]
        access_acl,
    })
}

#[cfg(unix)]
fn stat_for_path(file: Option<&File>, path: &Path) -> Result<Stat> {
    match file {
        Some(file) => fs::fstat(file),
        None => fs::lstat(path),
    }
    .map_err(|error| {
        Error::Storage(format!(
            "reading access metadata `{}`: {error}",
            path.display()
        ))
    })
}

#[cfg(unix)]
fn establish_private_access(temp: &NamedTempFile) -> Result<()> {
    #[cfg(target_os = "linux")]
    remove_linux_acl(temp.as_file()).map_err(|error| {
        Error::Storage(format!("removing inherited staged access ACL: {error}"))
    })?;

    #[cfg(target_os = "macos")]
    exacl::setfacl(&[temp.path()], &[], None).map_err(|error| {
        Error::Storage(format!("removing inherited staged access ACL: {error}"))
    })?;

    fs::fchmod(temp.as_file(), Mode::from_raw_mode(0o600))
        .map_err(|error| Error::Storage(format!("setting private staged mode: {error}")))?;
    verify_private_unix_access(temp)
}

#[cfg(unix)]
#[allow(
    clippy::useless_conversion,
    reason = "rustix exposes platform-specific stat integer aliases"
)]
fn verify_private_unix_access(temp: &NamedTempFile) -> Result<()> {
    let stat = fs::fstat(temp.as_file())
        .map_err(|error| Error::Storage(format!("reading private staged metadata: {error}")))?;
    #[cfg(target_os = "linux")]
    let mode = stat.st_mode & 0o7777;
    #[cfg(target_os = "macos")]
    let mode = u32::from(stat.st_mode) & 0o7777;
    #[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
    let mode = u32::try_from(stat.st_mode)
        .map_err(|_| Error::Storage("private staged mode is out of range".to_owned()))?
        & 0o7777;
    if mode != 0o600 {
        return Err(Error::Storage(format!(
            "private staged mode is {mode:o}, expected 600"
        )));
    }

    #[cfg(target_os = "linux")]
    if capture_linux_acl_fd(temp.as_file())
        .map_err(|error| Error::Storage(format!("reading private staged Linux ACL: {error}")))?
        .is_some()
    {
        return Err(Error::Storage(
            "private staged file retained an inherited Linux access ACL".to_owned(),
        ));
    }

    #[cfg(target_os = "macos")]
    if !exacl::getfacl(temp.path(), None)
        .map_err(|error| Error::Storage(format!("reading private staged macOS ACL: {error}")))?
        .is_empty()
    {
        return Err(Error::Storage(
            "private staged file retained an inherited macOS access ACL".to_owned(),
        ));
    }

    Ok(())
}

#[cfg(unix)]
fn apply_unix_access(temp: &NamedTempFile, access: &PlatformAccess) -> Result<()> {
    fs::fchown(
        temp.as_file(),
        Some(Uid::from_raw(access.uid)),
        Some(Gid::from_raw(access.gid)),
    )
    .map_err(|error| Error::Storage(format!("setting staged owner/group: {error}")))?;

    // Set the mode before the ACL. On both Linux and macOS, chmod may update
    // ACL entries which represent the owner/group/other mode bits; applying
    // the captured ACL last keeps the final discretionary ACL byte-for-byte
    // (or entry-for-entry on macOS) equal to the source.
    #[cfg(target_os = "linux")]
    let mode = Mode::from_raw_mode(access.mode);
    #[cfg(not(target_os = "linux"))]
    let mode = Mode::from_raw_mode(access.mode.try_into().map_err(|_| {
        Error::Storage("staged mode is not representable on this Unix target".to_owned())
    })?);
    fs::fchmod(temp.as_file(), mode)
        .map_err(|error| Error::Storage(format!("setting staged mode: {error}")))?;

    #[cfg(target_os = "linux")]
    match &access.access_acl {
        Some(acl) => fs::fsetxattr(
            temp.as_file(),
            "system.posix_acl_access",
            acl,
            XattrFlags::empty(),
        )
        .map_err(|error| Error::Storage(format!("setting staged Linux access ACL: {error}")))?,
        None => remove_linux_acl(temp.as_file()).map_err(|error| {
            Error::Storage(format!("removing staged Linux access ACL: {error}"))
        })?,
    }

    #[cfg(target_os = "macos")]
    exacl::setfacl(&[temp.path()], &access.access_acl, None)
        .map_err(|error| Error::Storage(format!("setting staged macOS access ACL: {error}")))?;

    verify_unix_access(temp, access)
}

#[cfg(unix)]
#[allow(
    clippy::useless_conversion,
    reason = "rustix exposes platform-specific stat integer aliases"
)]
fn verify_unix_access(temp: &NamedTempFile, expected: &PlatformAccess) -> Result<()> {
    let stat = fs::fstat(temp.as_file())
        .map_err(|error| Error::Storage(format!("reading staged access metadata: {error}")))?;
    let uid = u32::try_from(stat.st_uid)
        .map_err(|_| Error::Storage("staged owner id is out of range".to_owned()))?;
    let gid = u32::try_from(stat.st_gid)
        .map_err(|_| Error::Storage("staged group id is out of range".to_owned()))?;
    #[cfg(target_os = "linux")]
    let mode = stat.st_mode & 0o7777;
    #[cfg(target_os = "macos")]
    let mode = u32::from(stat.st_mode) & 0o7777;
    #[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
    let mode = u32::try_from(stat.st_mode)
        .map_err(|_| Error::Storage("staged mode is out of range".to_owned()))?
        & 0o7777;
    if uid != expected.uid || gid != expected.gid || mode != expected.mode {
        return Err(Error::Storage(
            "staged Unix access metadata differs from destination".to_owned(),
        ));
    }

    verify_unix_acl(temp, expected)?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn verify_unix_acl(temp: &NamedTempFile, expected: &PlatformAccess) -> Result<()> {
    let actual = capture_linux_acl_fd(temp.as_file())
        .map_err(|error| Error::Storage(format!("reading staged Linux access ACL: {error}")))?;
    if actual != expected.access_acl {
        return Err(Error::Storage(
            "staged Linux access ACL differs from destination".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn verify_unix_acl(temp: &NamedTempFile, expected: &PlatformAccess) -> Result<()> {
    let mut actual = exacl::getfacl(temp.path(), None)
        .map_err(|error| Error::Storage(format!("reading staged macOS access ACL: {error}")))?;
    actual.sort();
    if actual != expected.access_acl {
        return Err(Error::Storage(
            "staged macOS access ACL differs from destination".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
fn verify_unix_acl(_temp: &NamedTempFile, _expected: &PlatformAccess) -> Result<()> {
    Ok(())
}

#[cfg(target_os = "linux")]
pub(super) const LINUX_ACCESS_ACL_XATTR: &str = "system.posix_acl_access";

#[cfg(all(target_os = "linux", test))]
pub(super) fn capture_linux_acl(path: &Path) -> io::Result<Option<Vec<u8>>> {
    match File::open(path) {
        Ok(file) => capture_linux_acl_fd(&file),
        Err(_) => capture_linux_acl_path(path),
    }
}

#[cfg(target_os = "linux")]
fn capture_linux_acl_fd(file: &File) -> io::Result<Option<Vec<u8>>> {
    let mut value = Vec::with_capacity(64 * 1024);
    match fs::fgetxattr(
        file,
        LINUX_ACCESS_ACL_XATTR,
        buffer::spare_capacity(&mut value),
    ) {
        Ok(_) => Ok(Some(value)),
        Err(error) if linux_xattr_absent(error) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

#[cfg(target_os = "linux")]
fn capture_linux_acl_path(path: &Path) -> io::Result<Option<Vec<u8>>> {
    let mut value = Vec::with_capacity(64 * 1024);
    // This fallback is only for a file that cannot be opened (for example a
    // mode-000 destination). Keep the final component no-following so a path
    // race cannot make the metadata read follow a newly installed symlink.
    match fs::lgetxattr(
        path,
        LINUX_ACCESS_ACL_XATTR,
        buffer::spare_capacity(&mut value),
    ) {
        Ok(_) => Ok(Some(value)),
        Err(error) if linux_xattr_absent(error) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

#[cfg(target_os = "linux")]
fn remove_linux_acl(file: &File) -> io::Result<()> {
    match fs::fremovexattr(file, LINUX_ACCESS_ACL_XATTR) {
        Ok(()) => Ok(()),
        Err(error) if linux_xattr_absent(error) => Ok(()),
        Err(error) => Err(error.into()),
    }
}

#[cfg(target_os = "linux")]
fn linux_xattr_absent(error: Errno) -> bool {
    error == Errno::NODATA || error == Errno::NOENT
}

pub(super) fn establish_private(temp: &mut NamedTempFile) -> Result<()> {
    establish_private_access(temp)
}

pub(super) fn apply(temp: &mut NamedTempFile, access: &PlatformAccess) -> Result<()> {
    apply_unix_access(temp, access)
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::{PlatformAccess, verify_unix_acl};
    use std::path::Path;

    #[test]
    fn capture_reports_linux_acl_read_errors() {
        let path = Path::new("/proc/self/status");

        let error = super::capture(path).unwrap_err();

        assert!(error.to_string().contains("reading Linux access ACL"));
    }

    #[test]
    fn verify_unix_acl_rejects_a_different_acl() {
        let temp = tempfile::NamedTempFile::new().unwrap();
        let expected = PlatformAccess {
            uid: 0,
            gid: 0,
            mode: 0o600,
            access_acl: Some(vec![1]),
        };

        let error = verify_unix_acl(&temp, &expected).unwrap_err();

        assert!(
            error
                .to_string()
                .contains("staged Linux access ACL differs from destination")
        );
    }
}
