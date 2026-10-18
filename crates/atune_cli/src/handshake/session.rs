//! The scripted-handshake session pointer: the durable sibling record a
//! standalone `ask` publishes atomically and the matching `tell` reads back.
//!
//! The on-disk shape is the version-1 JSON object written by
//! [`write_session`]; [`read_session`] rejects any other version, a missing or
//! mistyped field, and a record that names a different journal path.

use atune::id::{StudyId, TrialId, WorkerId};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cli::SamplerKind;
use crate::common::{CliError, CliResult};

/// Version of the durable scripted-operation session record.
const SESSION_VERSION: u64 = 1;

/// Makes same-process temporary names unique without ambient randomness.
static SESSION_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// Durable identity needed to continue one cross-process scripted operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ScriptSession {
    pub(super) storage: String,
    pub(super) study: StudyId,
    pub(super) trial: TrialId,
    pub(super) worker: WorkerId,
    pub(super) epoch: u64,
    pub(super) sampler: SamplerKind,
}

impl ScriptSession {
    /// Reconstructs the opaque owner token; the backend revalidates every part.
    pub(super) const fn token(&self) -> atune::storage::TrialOwnerToken {
        atune::storage::TrialOwnerToken::from_parts(self.trial, self.worker, self.epoch)
    }
}

/// Parses the stable CLI sampler name stored in sessions and child handoffs.
pub(super) fn parse_sampler_kind(value: &str) -> CliResult<SamplerKind> {
    match value {
        "random" => Ok(SamplerKind::Random),
        "tpe" => Ok(SamplerKind::Tpe),
        "qmc" => Ok(SamplerKind::Qmc),
        "grid" => Ok(SamplerKind::Grid),
        other => Err(CliError::usage(format!(
            "unsupported session sampler {other:?}"
        ))),
    }
}

/// The scripted-handshake pointer file for a study.
///
/// `study.jsonl` + `.session` = `study.jsonl.session`, a sibling of the journal
/// (never an extension change), so two studies in one directory never share it.
fn session_path(study: &Path) -> PathBuf {
    let mut name = study.as_os_str().to_os_string();
    name.push(".session");
    PathBuf::from(name)
}

/// Reads the current-trial pointer, if a prior `ask` left one.
///
/// A missing file is no current operation. Malformed/torn content fails loudly
/// so a new ask cannot strand the record it used to identify.
pub(super) fn read_session(study: &Path) -> CliResult<Option<ScriptSession>> {
    let text = match std::fs::read_to_string(session_path(study)) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let value: serde_json::Value = serde_json::from_str(&text)?;
    let field = |name: &str| {
        value
            .get(name)
            .ok_or_else(|| CliError::usage(format!("session record is missing `{name}`")))
    };
    let version = field("version")?
        .as_u64()
        .ok_or_else(|| CliError::usage("session record `version` is not an unsigned integer"))?;
    if version != SESSION_VERSION {
        return Err(CliError::usage(format!(
            "unsupported session record version {version}; expected {SESSION_VERSION}"
        )));
    }
    let number = |name: &str| -> CliResult<u64> {
        field(name)?.as_u64().ok_or_else(|| {
            CliError::usage(format!(
                "session record `{name}` is not an unsigned integer"
            ))
        })
    };
    let storage = field("storage")?
        .as_str()
        .ok_or_else(|| CliError::usage("session record `storage` is not a string"))?
        .to_owned();
    let sampler = parse_sampler_kind(
        field("sampler")?
            .as_str()
            .ok_or_else(|| CliError::usage("session record `sampler` is not a string"))?,
    )?;
    let session = ScriptSession {
        storage,
        study: StudyId::new(number("study")?),
        trial: TrialId::new(number("trial")?),
        worker: WorkerId::new(number("worker")?),
        epoch: number("epoch")?,
        sampler,
    };
    if session.storage != canonical_storage_identity(study)? {
        return Err(CliError::usage(
            "session record belongs to a different journal path",
        ));
    }
    Ok(Some(session))
}

/// Records the trial a scripted `ask` just created, for the matching `tell`.
///
/// # Errors
///
/// [`CliError::Io`] if the pointer file cannot be written.
pub(super) fn write_session(study: &Path, session: &ScriptSession) -> CliResult<()> {
    if session.storage != canonical_storage_identity(study)? {
        return Err(CliError::usage(
            "refusing to write a session for a different journal path",
        ));
    }
    let bytes = serde_json::to_vec(&serde_json::json!({
        "version": SESSION_VERSION,
        "storage": session.storage,
        "study": session.study.get(),
        "trial": session.trial.get(),
        "worker": session.worker.get(),
        "epoch": session.epoch,
        "sampler": session.sampler.to_string(),
    }))?;
    let target = session_path(study);
    let suffix = SESSION_TEMP_ID.fetch_add(1, Ordering::SeqCst);
    let temp = target.with_file_name(format!(
        "{}.tmp-{}-{suffix}",
        target
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or("atune.session"),
        std::process::id()
    ));
    let write_result = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        if std::env::var_os("ATUNE_SESSION_WRITE_FAIL").is_some() {
            return Err(std::io::Error::other(
                "injected scripted-session publish failure",
            ));
        }
        std::fs::rename(&temp, &target)?;
        std::fs::File::open(parent_directory(&target))?.sync_all()?;
        Ok(())
    })();
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&temp);
        return Err(error.into());
    }
    Ok(())
}

/// Directory whose entry must be synced after publishing `path`.
///
/// [`Path::parent`] represents the parent of a bare relative name as the empty
/// path. Opening that value fails with `ENOENT`; the actual directory is `.`.
fn parent_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Clears the current-trial pointer (best effort — a stale pointer is harmless).
pub(super) fn clear_session(study: &Path) {
    let _ = std::fs::remove_file(session_path(study));
}

/// Stable journal identity recorded in the scripted session.
pub(super) fn canonical_storage_identity(study: &Path) -> CliResult<String> {
    Ok(std::fs::canonicalize(study)?.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bare_session_filename_syncs_the_current_directory() {
        assert_eq!(
            parent_directory(Path::new("study.atj.session")),
            Path::new(".")
        );
        assert_eq!(
            parent_directory(Path::new("runs/study.atj.session")),
            Path::new("runs")
        );
    }
}
