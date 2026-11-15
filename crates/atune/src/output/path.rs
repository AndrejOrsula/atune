use std::fs::{self, Metadata};
use std::io;
use std::path::{Path, PathBuf};

use same_file::Handle;

use crate::error::{Error, Result};

use super::types::FileIdentity;
use std::path;

pub(super) fn identity_from_path(path: &Path) -> Result<FileIdentity> {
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

pub(super) fn optional_metadata(path: &Path) -> Result<Option<Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => Ok(Some(metadata)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(Error::Storage(format!(
            "reading path `{}`: {error}",
            path.display()
        ))),
    }
}

pub(super) fn normalize_path(path: &Path) -> Result<PathBuf> {
    let absolute = path::absolute(path).map_err(|error| {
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
