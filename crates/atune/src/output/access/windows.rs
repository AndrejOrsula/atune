use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::path::Path;

use tempfile::NamedTempFile;
use windows_permissions::constants::{SeObjectType, SecurityInformation};
use windows_permissions::{LocalBox, SecurityDescriptor, wrappers};

use crate::error::{Error, Result};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct PlatformAccess {
    security_descriptor: OsString,
}

#[cfg(windows)]
pub(super) fn capture(path: &Path) -> Result<PlatformAccess> {
    let descriptor = wrappers::GetNamedSecurityInfo(
        path.as_os_str(),
        SeObjectType::SE_FILE_OBJECT,
        windows_access_information(),
    )
    .map_err(|error| {
        Error::Storage(format!(
            "reading Windows access descriptor `{}`: {error}",
            path.display()
        ))
    })?;
    let security_descriptor = wrappers::ConvertSecurityDescriptorToStringSecurityDescriptor(
        &descriptor,
        windows_access_information(),
    )
    .map_err(|error| {
        Error::Storage(format!(
            "encoding Windows access descriptor `{}`: {error}",
            path.display()
        ))
    })?;
    validate_windows_access_descriptor(&security_descriptor)?;
    Ok(PlatformAccess {
        security_descriptor,
    })
}

#[cfg(windows)]
fn establish_private_access(temp: &mut NamedTempFile) -> Result<()> {
    let descriptor = wrappers::GetSecurityInfo(
        temp.as_file(),
        SeObjectType::SE_FILE_OBJECT,
        SecurityInformation::Owner,
    )
    .map_err(|error| Error::Storage(format!("reading staged owner descriptor: {error}")))?;
    let owner = descriptor
        .owner()
        .ok_or_else(|| Error::Storage("staged file has no owner descriptor".to_owned()))?;
    let owner_sid = wrappers::ConvertSidToStringSid(owner)
        .map_err(|error| Error::Storage(format!("encoding staged owner SID: {error}")))?;
    let private_sddl = format!("D:P(A;;FA;;;{})", owner_sid.to_string_lossy());
    let private_descriptor: LocalBox<SecurityDescriptor> = private_sddl
        .parse()
        .map_err(|error| Error::Storage(format!("creating private staged descriptor: {error}")))?;
    let dacl = private_descriptor
        .dacl()
        .ok_or_else(|| Error::Storage("private staged descriptor has no DACL".to_owned()))?;
    wrappers::SetSecurityInfo(
        temp.as_file_mut(),
        SeObjectType::SE_FILE_OBJECT,
        SecurityInformation::Dacl | SecurityInformation::ProtectedDacl,
        None,
        None,
        Some(dacl),
        None,
    )
    .map_err(|error| Error::Storage(format!("setting private staged DACL: {error}")))?;

    verify_private_dacl(temp, &private_descriptor)
}

#[cfg(windows)]
fn verify_private_dacl(
    temp: &NamedTempFile,
    private_descriptor: &SecurityDescriptor,
) -> Result<()> {
    let expected = wrappers::ConvertSecurityDescriptorToStringSecurityDescriptor(
        private_descriptor,
        SecurityInformation::Dacl,
    )
    .map_err(|error| Error::Storage(format!("encoding private staged descriptor: {error}")))?;
    let actual = capture_file(temp.as_file())?;
    if windows_dacl_section(&actual.security_descriptor)
        != windows_dacl_section(OsStr::new(&expected))
    {
        return Err(Error::Storage(
            "staged file DACL is not owner-only after configuration".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(windows)]
fn apply_windows_access(temp: &mut NamedTempFile, access: &PlatformAccess) -> Result<()> {
    let source = access.security_descriptor.as_os_str();
    let descriptor: LocalBox<SecurityDescriptor> =
        source.to_string_lossy().parse().map_err(|error| {
            Error::Storage(format!("decoding destination security descriptor: {error}"))
        })?;
    let owner = descriptor
        .owner()
        .ok_or_else(|| Error::Storage("destination security descriptor has no owner".to_owned()))?;
    let group = descriptor
        .group()
        .ok_or_else(|| Error::Storage("destination security descriptor has no group".to_owned()))?;
    let dacl = descriptor.dacl();
    wrappers::SetSecurityInfo(
        temp.as_file_mut(),
        SeObjectType::SE_FILE_OBJECT,
        windows_access_information() | windows_dacl_protection(source)?,
        Some(owner),
        Some(group),
        dacl,
        None,
    )
    .map_err(|error| {
        Error::Storage(format!("setting staged Windows access descriptor: {error}"))
    })?;

    let actual = capture_file(temp.as_file())?;
    if actual.security_descriptor != access.security_descriptor {
        return Err(Error::Storage(
            "staged Windows access descriptor differs from destination".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(windows)]
fn windows_access_information() -> SecurityInformation {
    SecurityInformation::Owner | SecurityInformation::Group | SecurityInformation::Dacl
}

#[cfg(windows)]
fn capture_file(file: &File) -> Result<PlatformAccess> {
    let descriptor = wrappers::GetSecurityInfo(
        file,
        SeObjectType::SE_FILE_OBJECT,
        windows_access_information(),
    )
    .map_err(|error| Error::Storage(format!("reading Windows staged descriptor: {error}")))?;
    let security_descriptor = wrappers::ConvertSecurityDescriptorToStringSecurityDescriptor(
        &descriptor,
        windows_access_information(),
    )
    .map_err(|error| Error::Storage(format!("encoding Windows staged descriptor: {error}")))?;
    validate_windows_access_descriptor(&security_descriptor)?;
    Ok(PlatformAccess {
        security_descriptor,
    })
}

#[cfg(windows)]
fn validate_windows_access_descriptor(sddl: &OsStr) -> Result<()> {
    if windows_dacl_section(sddl).is_none() {
        return Err(Error::Storage(
            "Windows security descriptor has no representable DACL".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(windows)]
fn windows_dacl_protection(sddl: &OsStr) -> Result<SecurityInformation> {
    let section = windows_dacl_section(sddl)
        .ok_or_else(|| Error::Storage("Windows security descriptor has no DACL".to_owned()))?;
    if section[2..].starts_with('P') {
        Ok(SecurityInformation::ProtectedDacl)
    } else {
        Ok(SecurityInformation::UnprotectedDacl)
    }
}

#[cfg(windows)]
fn windows_dacl_section(sddl: &OsStr) -> Option<String> {
    let text = sddl.to_string_lossy();
    let start = text.find("D:")?;
    let rest = &text[start..];
    let end = rest[2..].find("S:").map_or(rest.len(), |offset| offset + 2);
    Some(rest[..end].to_owned())
}

pub(super) fn establish_private(temp: &mut NamedTempFile) -> Result<()> {
    establish_private_access(temp)
}

pub(super) fn apply(temp: &mut NamedTempFile, access: &PlatformAccess) -> Result<()> {
    apply_windows_access(temp, access)
}

#[cfg(test)]
pub(super) fn file_access_descriptor(file: &File) -> Result<OsString> {
    Ok(capture_file(file)?.security_descriptor)
}

#[cfg(test)]
pub(super) fn file_dacl(file: &File) -> Result<Option<String>> {
    let access = capture_file(file)?;
    Ok(windows_dacl_section(access.security_descriptor.as_os_str()))
}
