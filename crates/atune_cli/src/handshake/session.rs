//! The scripted-handshake session pointer: the durable sibling record a
//! standalone `ask` publishes atomically and the matching `tell` reads back.
//!
//! The on-disk shape is the version-1 JSON object written by
//! [`write_session`]; [`read_session`] rejects any other version, a missing or
//! mistyped field, and a record that names a different journal path.

use atune::id::{StudyId, TrialId, WorkerId};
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
        atune::storage::TrialOwnerToken::new(self.trial, self.worker, self.epoch)
    }
}

/// Parses the stable CLI sampler name stored in sessions and child handoffs.
pub(super) fn parse_sampler_kind(value: &str) -> CliResult<SamplerKind> {
    match value {
        "random" => Ok(SamplerKind::Random),
        "tpe" => Ok(SamplerKind::Tpe),
        "qmc" => Ok(SamplerKind::Qmc),
        "grid" => Ok(SamplerKind::Grid),
        "gp" => Ok(SamplerKind::Gp),
        "cmaes" => Ok(SamplerKind::Cmaes),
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
/// so a new ask cannot strand the record it used to identify. An empty file is
/// another `ask`'s claim on a filesystem without hard links, about to be
/// replaced by its record ([`publish_exclusive`]), or left by an `ask` killed
/// in that instant; it fails loudly too, saying so.
pub(super) fn read_session(study: &Path) -> CliResult<Option<ScriptSession>> {
    let Some(text) = read_pointer(&session_path(study))? else {
        return Ok(None);
    };
    let session = parse_session(&serde_json::from_str(&text)?)?;
    if session.storage != canonical_storage_identity(study)? {
        return Err(CliError::usage(
            "session record belongs to a different journal path",
        ));
    }
    Ok(Some(session))
}

/// The pointer file's text, `None` if there is none, refusing an empty claim.
fn read_pointer(path: &Path) -> CliResult<Option<String>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if text.is_empty() {
        return Err(CliError::Runtime(format!(
            "another `atune ask` is publishing a current trial for this study; rerun to join it, or remove {} if no `atune ask` is running",
            path.display()
        )));
    }
    Ok(Some(text))
}

/// Decodes a version-1 session record, whichever journal it names.
fn parse_session(value: &serde_json::Value) -> CliResult<ScriptSession> {
    require_session_version(value)?;
    Ok(ScriptSession {
        storage: record_string(value, "storage")?.to_owned(),
        sampler: parse_sampler_kind(record_string(value, "sampler")?)?,
        study: StudyId::new(record_number(value, "study")?),
        trial: TrialId::new(record_number(value, "trial")?),
        worker: WorkerId::new(record_number(value, "worker")?),
        epoch: record_number(value, "epoch")?,
    })
}

/// Refuses a session record of any version but [`SESSION_VERSION`].
fn require_session_version(value: &serde_json::Value) -> CliResult<()> {
    let version = record_number(value, "version")?;
    if version != SESSION_VERSION {
        return Err(CliError::usage(format!(
            "unsupported session record version {version}; expected {SESSION_VERSION}"
        )));
    }
    Ok(())
}

/// A session record field that must be present.
fn record_field<'a>(value: &'a serde_json::Value, name: &str) -> CliResult<&'a serde_json::Value> {
    value
        .get(name)
        .ok_or_else(|| CliError::usage(format!("session record is missing `{name}`")))
}

/// A session record field that must be an unsigned integer.
fn record_number(value: &serde_json::Value, name: &str) -> CliResult<u64> {
    record_field(value, name)?.as_u64().ok_or_else(|| {
        CliError::usage(format!(
            "session record `{name}` is not an unsigned integer"
        ))
    })
}

/// A session record field that must be a string.
fn record_string<'a>(value: &'a serde_json::Value, name: &str) -> CliResult<&'a str> {
    record_field(value, name)?
        .as_str()
        .ok_or_else(|| CliError::usage(format!("session record `{name}` is not a string")))
}

/// Records the trial a scripted `ask` just created, for the matching `tell`.
///
/// The pointer is published without replacing an existing one. Two
/// standalone `ask`s that both found no pointer race to publish here; the
/// loser fails, and its caller retires the trial it claimed, instead of
/// silently orphaning the winner's running trial. That holds on a
/// filesystem without hard links too ([`publish_exclusive`]).
///
/// # Errors
///
/// [`CliError::Runtime`] if another `ask` published a pointer first;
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
    let temp = temp_path(&target);
    if let Err(error) = write_and_publish(&temp, &target, &bytes) {
        let _ = std::fs::remove_file(&temp);
        if error.kind() == std::io::ErrorKind::AlreadyExists {
            return Err(CliError::Runtime(
                "another `atune ask` published a current trial for this study first; rerun to join it"
                    .to_owned(),
            ));
        }
        return Err(error.into());
    }
    Ok(())
}

/// A process- and call-unique temporary name beside `target`.
fn temp_path(target: &Path) -> PathBuf {
    let suffix = SESSION_TEMP_ID.fetch_add(1, Ordering::SeqCst);
    target.with_file_name(format!(
        "{}.tmp-{}-{suffix}",
        target
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or("atune.session"),
        std::process::id()
    ))
}

/// Writes and syncs `bytes` to the fresh `temp`, then publishes it as `target`.
fn write_and_publish(temp: &Path, target: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(temp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    // The CLI tests' fault hook; release builds never read it.
    if cfg!(debug_assertions) && std::env::var_os("ATUNE_SESSION_WRITE_FAIL").is_some() {
        return Err(std::io::Error::other(
            "injected scripted-session publish failure",
        ));
    }
    publish_exclusive(temp, target, link_session)
}

/// Links `temp` to `target`, failing if `target` exists.
///
/// Debug builds honour `ATUNE_SESSION_NO_HARD_LINK`, the CLI tests' stand-in
/// for a filesystem without hard links; release builds never read it.
fn link_session(temp: &Path, target: &Path) -> std::io::Result<()> {
    #[cfg(debug_assertions)]
    if std::env::var_os("ATUNE_SESSION_NO_HARD_LINK").is_some() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "injected missing hard-link support",
        ));
    }
    std::fs::hard_link(temp, target)
}

/// Publishes the complete record at `temp` as `target`, failing with
/// [`AlreadyExists`](std::io::ErrorKind::AlreadyExists) if a pointer is there.
///
/// `link` is the no-replace primitive ([`link_session`]). Where it fails for
/// another reason, such as a filesystem without hard links, the name is
/// claimed by an exclusive create and the record renamed over that claim, so
/// a rival publisher still loses instead of being overwritten. Until
/// the rename, readers see the claim as an empty pointer ([`read_session`]).
fn publish_exclusive(
    temp: &Path,
    target: &Path,
    link: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    match link(temp, target) {
        // The pointer is published; the temporary name is only a leftover.
        Ok(()) => drop(std::fs::remove_file(temp)),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            return Err(error);
        }
        Err(_) => {
            drop(
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(target)?,
            );
            if let Err(error) = std::fs::rename(temp, target) {
                // Only this publisher's claim is there: an empty pointer left
                // behind would refuse every later `ask`.
                let _ = std::fs::remove_file(target);
                return Err(error);
            }
        }
    }
    std::fs::File::open(parent_directory(target))?.sync_all()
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

/// Clears the current-trial pointer if it still names `session`.
///
/// Best effort: a stale pointer is harmless, because the next `ask` finds its
/// trial finished and clears it. A pointer that names another operation, or
/// no longer reads back, belongs to another `ask` and stays.
pub(super) fn clear_session(study: &Path, session: &ScriptSession) {
    clear_session_after(study, session, || {});
}

/// [`clear_session`], running `after_check` between its check and its removal.
fn clear_session_after(study: &Path, session: &ScriptSession, after_check: impl FnOnce()) {
    if matches!(read_session(study), Ok(Some(current)) if current == *session) {
        after_check();
        retire_pointer(&session_path(study), session);
    }
}

/// Retires the pointer at `target` unless it turns out to be another `ask`'s.
///
/// Another `ask` can clear and republish the pointer after the caller's check,
/// and no filesystem primitive unlinks a name only if it still holds what was
/// read. A rename is the atomic take: what it moved aside can be judged at
/// leisure, and a foreign record goes back without replacing a newer one.
/// Advisory file locks are not an option: the journal refuses them on
/// shared filesystems, and this pointer lives beside the journal.
///
/// Until the record is back, `tell` finds no current trial and `ask` may start
/// a new one. If that `ask` publishes first, its pointer stands and the
/// displaced record is dropped; that trial's owner lease then expires.
fn retire_pointer(target: &Path, session: &ScriptSession) {
    let taken = temp_path(target);
    if std::fs::rename(target, &taken).is_ok() {
        settle_taken(&taken, target, session);
    }
}

/// Disposes of the record at `taken`, restoring it to `target` if it is
/// another `ask`'s and no newer pointer took the name.
fn settle_taken(taken: &Path, target: &Path, session: &ScriptSession) {
    let text = std::fs::read_to_string(taken).unwrap_or_default();
    // An empty claim stays dropped: its `ask` publishes by rename whether or
    // not the claim is there, and a restore could overwrite that record.
    if text.is_empty()
        || names_session(&text, session)
        || publish_exclusive(taken, target, link_session).is_err()
    {
        let _ = std::fs::remove_file(taken);
    }
}

/// Whether `text` is the record of exactly `session`.
fn names_session(text: &str, session: &ScriptSession) -> bool {
    serde_json::from_str(text)
        .ok()
        .and_then(|value| parse_session(&value).ok())
        .is_some_and(|record| record == *session)
}

/// Stable journal identity recorded in the scripted session.
pub(super) fn canonical_storage_identity(study: &Path) -> CliResult<String> {
    Ok(std::fs::canonicalize(study)?.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session_for(study: &Path, trial: u64) -> ScriptSession {
        ScriptSession {
            storage: canonical_storage_identity(study).unwrap(),
            study: StudyId::new(0),
            trial: TrialId::new(trial),
            worker: WorkerId::new(7),
            epoch: 1,
            sampler: SamplerKind::Random,
        }
    }

    /// Every sampler `atune run` can export as `ATUNE_SAMPLER`, and a pointer
    /// can record, parses back to itself.
    #[test]
    fn every_sampler_name_round_trips() {
        use clap::ValueEnum as _;

        for kind in SamplerKind::value_variants() {
            assert_eq!(parse_sampler_kind(&kind.to_string()).unwrap(), *kind);
        }
        parse_sampler_kind("gp-ei").unwrap_err();
    }

    #[test]
    fn a_published_pointer_is_never_replaced() {
        let dir = tempfile::TempDir::new().unwrap();
        let study = dir.path().join("study.atj");
        std::fs::write(&study, b"").unwrap();
        let first = session_for(&study, 1);

        write_session(&study, &first).unwrap();
        let error = write_session(&study, &session_for(&study, 2)).unwrap_err();

        assert!(error.to_string().contains("rerun to join it"), "{error}");
        assert_eq!(read_session(&study).unwrap(), Some(first));
        let names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names.len(), 2, "no temporary is left behind: {names:?}");
    }

    /// A link primitive that always fails as a filesystem without hard links.
    fn unsupported(_: &Path, _: &Path) -> std::io::Result<()> {
        Err(std::io::ErrorKind::Unsupported.into())
    }

    /// Without hard links, a second publisher is still refused.
    #[test]
    fn without_hard_links_a_published_pointer_is_never_replaced() {
        let dir = tempfile::TempDir::new().unwrap();
        let target = dir.path().join("study.atj.session");
        let first = dir.path().join("first.tmp");
        let second = dir.path().join("second.tmp");
        std::fs::write(&first, b"first").unwrap();
        std::fs::write(&second, b"second").unwrap();

        publish_exclusive(&first, &target, unsupported).unwrap();
        let error = publish_exclusive(&second, &target, unsupported).unwrap_err();

        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&target).unwrap(), b"first");
        assert!(!first.exists(), "the record itself became the pointer");
    }

    /// A claim the record cannot replace is retired instead of left behind
    /// as an empty pointer that would refuse every later `ask`.
    #[test]
    fn a_failed_rename_retires_the_claim() {
        let dir = tempfile::TempDir::new().unwrap();
        let target = dir.path().join("study.atj.session");

        let error =
            publish_exclusive(&dir.path().join("missing.tmp"), &target, unsupported).unwrap_err();

        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
        assert!(!target.exists(), "the claim is gone");
    }

    /// A pointer another `ask` clears and republishes after the check is the
    /// newer operation's, and stays for its `tell`.
    #[test]
    fn clearing_keeps_a_pointer_republished_after_the_check() {
        let dir = tempfile::TempDir::new().unwrap();
        let study = dir.path().join("study.atj");
        std::fs::write(&study, b"").unwrap();
        let (old, new) = (session_for(&study, 1), session_for(&study, 2));
        write_session(&study, &old).unwrap();

        clear_session_after(&study, &old, || {
            std::fs::remove_file(session_path(&study)).unwrap();
            write_session(&study, &new).unwrap();
        });

        assert_eq!(read_session(&study).unwrap(), Some(new));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    /// A displaced record never replaces a pointer published while it was
    /// aside, and leaves no temporary behind.
    #[test]
    fn a_taken_record_yields_to_a_newer_pointer() {
        let dir = tempfile::TempDir::new().unwrap();
        let study = dir.path().join("study.atj");
        std::fs::write(&study, b"").unwrap();
        let newest = session_for(&study, 3);
        write_session(&study, &newest).unwrap();
        let taken = dir.path().join("taken");
        std::fs::write(&taken, b"{\"displaced\":true}").unwrap();

        settle_taken(&taken, &session_path(&study), &session_for(&study, 1));

        assert_eq!(read_session(&study).unwrap(), Some(newest));
        assert!(!taken.exists(), "the displaced record is not left behind");
    }

    /// A pointer retired by a rival after the check leaves nothing to take.
    #[test]
    fn clearing_tolerates_a_pointer_removed_after_the_check() {
        let dir = tempfile::TempDir::new().unwrap();
        let study = dir.path().join("study.atj");
        std::fs::write(&study, b"").unwrap();
        let old = session_for(&study, 1);
        write_session(&study, &old).unwrap();

        clear_session_after(&study, &old, || {
            std::fs::remove_file(session_path(&study)).unwrap();
        });

        assert_eq!(read_session(&study).unwrap(), None);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    /// Content that is no session record is not this operation's to destroy.
    #[test]
    fn clearing_restores_an_unreadable_record_found_after_the_check() {
        let dir = tempfile::TempDir::new().unwrap();
        let study = dir.path().join("study.atj");
        std::fs::write(&study, b"").unwrap();
        let old = session_for(&study, 1);
        write_session(&study, &old).unwrap();

        clear_session_after(&study, &old, || {
            std::fs::write(session_path(&study), b"{torn").unwrap();
        });

        assert_eq!(std::fs::read(session_path(&study)).unwrap(), b"{torn");
    }

    /// A rival's empty claim is dropped, not restored: its publishing rename
    /// needs no claim, and a restore could overwrite the record it publishes.
    #[test]
    fn clearing_drops_a_claim_found_after_the_check() {
        let dir = tempfile::TempDir::new().unwrap();
        let study = dir.path().join("study.atj");
        std::fs::write(&study, b"").unwrap();
        let old = session_for(&study, 1);
        write_session(&study, &old).unwrap();

        clear_session_after(&study, &old, || {
            std::fs::write(session_path(&study), b"").unwrap();
        });

        assert_eq!(read_session(&study).unwrap(), None);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    /// An empty pointer is a claim another `ask` has not filled yet: the reader
    /// says so instead of reporting a JSON syntax error.
    #[test]
    fn an_empty_pointer_reads_as_a_publish_in_progress() {
        let dir = tempfile::TempDir::new().unwrap();
        let study = dir.path().join("study.atj");
        std::fs::write(&study, b"").unwrap();
        std::fs::write(session_path(&study), b"").unwrap();

        let error = read_session(&study).unwrap_err();

        assert!(matches!(error, CliError::Runtime(_)), "{error:?}");
        assert!(
            error.to_string().contains("is publishing a current trial"),
            "{error}"
        );
    }

    #[test]
    fn clearing_keeps_a_pointer_that_names_another_operation() {
        let dir = tempfile::TempDir::new().unwrap();
        let study = dir.path().join("study.atj");
        std::fs::write(&study, b"").unwrap();
        let current = session_for(&study, 2);
        write_session(&study, &current).unwrap();

        clear_session(&study, &session_for(&study, 1));
        assert_eq!(read_session(&study).unwrap(), Some(current.clone()));

        clear_session(&study, &current);
        assert_eq!(read_session(&study).unwrap(), None);
    }

    #[test]
    fn each_publish_gets_its_own_temporary_name() {
        let target = Path::new("runs/study.atj.session");

        let (first, second) = (temp_path(target), temp_path(target));

        assert_ne!(first, second);
        assert_eq!(first.parent(), Some(Path::new("runs")));
    }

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
