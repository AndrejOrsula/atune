//! Shared plumbing for every subcommand.
//!
//! The CLI is a thin shell over [`atune`]: this module holds the handful of
//! helpers that more than one subcommand needs — the error type, the
//! one-study-per-file convention, parameter parsing, sampler selection, value
//! rendering, and the scripted-handshake session pointer — and nothing else.

use atune::error::Error as AtuneError;
use atune::id::{StudyId, TrialId, WorkerId};
use atune::sampler::{Grid, Qmc, Random, Sampler, Tpe};
use atune::space::{Distribution, ParamValue, SpaceSchema, dsl};
use atune::storage::JournalStorage;
use atune::study::{Direction, Study, StudyLoadOutcome, StudyLocator};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cli::SamplerKind;

/// Sampler identity inherited by a scripted child of `atune run`.
pub(crate) const ENV_SAMPLER: &str = "ATUNE_SAMPLER";

/// Everything a subcommand can fail with.
///
/// [`Usage`](CliError::Usage) is a mistake in how the command was invoked (a
/// missing study, a malformed value) and exits `2`; everything else is a
/// runtime fault and exits `1`. No variant is ever a panic — a bad argument or
/// a failed child is a value, per documented safety rules.
#[derive(Debug, thiserror::Error)]
pub(crate) enum CliError {
    /// The command was invoked wrongly (bad or missing argument).
    #[error("{0}")]
    Usage(String),
    /// An error from the `atune` library (storage, sampler, DSL, …).
    #[error(transparent)]
    Atune(#[from] AtuneError),
    /// A filesystem error (reading or writing the session pointer).
    #[error("{0}")]
    Io(#[from] std::io::Error),
    /// A failure rendering `--format json` output.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

impl CliError {
    /// Builds a [`Usage`](CliError::Usage) error from a message.
    pub(crate) fn usage(message: impl Into<String>) -> Self {
        Self::Usage(message.into())
    }

    /// The process exit code this error maps to: `2` for a usage error, `1`
    /// otherwise (Unix convention).
    pub(crate) const fn exit_code(&self) -> i32 {
        match self {
            Self::Usage(_) => 2,
            Self::Atune(_) | Self::Io(_) | Self::Json(_) => 1,
        }
    }
}

/// The crate-wide result alias.
pub(crate) type CliResult<T> = Result<T, CliError>;

/// Opens (creating if absent) the journal at `path`.
///
/// # Errors
///
/// [`CliError::Atune`] if the file cannot be created or read or is not a
/// journal.
pub(crate) fn open_journal(path: &Path) -> CliResult<Arc<JournalStorage>> {
    Ok(Arc::new(JournalStorage::open(path)?))
}

/// Opens the journal at `path` **read-only**, for a pure query (`best`, `trials`).
///
/// It neither creates the file nor takes the append lock, so a mistyped path
/// leaves nothing behind and a study in a read-only directory is still readable.
/// The caller should check existence first for a friendly "no study yet" message
/// (the `report` module's `load_study` does exactly this).
///
/// # Errors
///
/// [`CliError::Atune`] if the file cannot be read or is not a journal.
pub(crate) fn open_journal_read_only(path: &Path) -> CliResult<Arc<JournalStorage>> {
    match JournalStorage::open_read_only(path) {
        Ok(storage) => Ok(Arc::new(storage)),
        // The read/porcelain commands open a journal file directly; `import` and
        // `serve` are the multi-backend commands (`.db`/`atune://` via
        // `open_storage`). If a journal open fails on what is plainly a
        // different backend, say so instead of misdiagnosing a valid SQLite
        // database as a corrupt journal.
        Err(err) => Err(non_journal_read_target(path).unwrap_or_else(|| CliError::Atune(err))),
    }
}

/// A friendly usage error when a read command is pointed at a study that is not
/// a journal file — a `SQLite` database or an `atune://` remote spec — which
/// these commands cannot open (they read `*.atj` journals only).
fn non_journal_read_target(path: &Path) -> Option<CliError> {
    let shown = path.display().to_string();
    let ext_is_sqlite = path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "db" | "sqlite" | "sqlite3"
            )
        });
    let is_sqlite = ext_is_sqlite || file_has_sqlite_magic(path);
    if shown.starts_with("atune://") {
        return Some(CliError::usage(format!(
            "`{shown}` is a remote (`atune://`) study, which the read commands cannot open — \
             they read a local journal file (`*.atj`). Use the `RemoteStorage` library API for \
             remote reads."
        )));
    }
    if is_sqlite {
        return Some(CliError::usage(format!(
            "`{shown}` is a SQLite database, which the read commands cannot open — they read a \
             journal file (`*.atj`). `atune import`/`serve` accept `.db` via the storage spec, \
             but `best`/`trials`/`report`/`importance`/`export`/`top` are journal-only; export or \
             import into a `*.atj` file to inspect it here."
        )));
    }
    None
}

/// Whether `path`'s first bytes are the `SQLite` file header (`SQLite format
/// 3\0`).
fn file_has_sqlite_magic(path: &Path) -> bool {
    use std::io::Read as _;
    let mut header = [0_u8; 16];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut header))
        .is_ok()
        && &header == b"SQLite format 3\0"
}

/// Loads the study a **read-only** viewer (`top`, `report`) points at.
///
/// A pure viewer must neither create the journal (a mistyped `--study` would
/// otherwise leave an empty file) nor lock it (which fails in a read-only
/// directory), so this checks existence, opens read-only, and confirms the study
/// is there before loading it. It is the shared front door for the two
/// viewers, and it guarantees the read-only, no-lock contract for both.
///
/// # Errors
///
/// [`CliError::Usage`] if the file is absent or holds no study yet;
/// [`CliError::Atune`] on a backend fault.
pub(crate) fn load_study_read_only(path: &Path) -> CliResult<Study> {
    // A remote / SQLite target the read path cannot open earns an actionable
    // message, not a misleading "no study yet".
    if let Some(err) = non_journal_read_target(path) {
        return Err(err);
    }
    if !path.exists() {
        return Err(no_study_yet(path));
    }
    let storage = open_journal_read_only(path)?;
    let Some(study_id) = locate_study(&storage)? else {
        return Err(no_study_yet(path));
    };
    Ok(Study::builder().storage(storage).load(study_id)?)
}

/// The "no study yet" usage error a viewer reports for an absent or empty file.
fn no_study_yet(path: &Path) -> CliError {
    CliError::usage(format!(
        "no study in `{}` yet — run `atune run` or `atune ask` first",
        path.display()
    ))
}

/// Locates the journal's only study through the catalog capability.
///
/// # Errors
/// [`CliError::Usage`] if a journal violates the CLI's one-study policy;
/// [`CliError::Atune`] on a catalog/backend fault.
pub(crate) fn locate_study(storage: &JournalStorage) -> CliResult<Option<StudyId>> {
    match StudyLocator::new(storage).find_only()? {
        StudyLoadOutcome::Loaded(id) => Ok(Some(id)),
        StudyLoadOutcome::NotFound => Ok(None),
        StudyLoadOutcome::Conflict => Err(CliError::usage(
            "the storage contains multiple studies; the CLI requires exactly one and will not guess an id",
        )),
    }
}

/// Parses `--param name=spec` entries into a search-space schema.
///
/// Each entry is a `name = spec` line in the string DSL, so this is exactly
/// [`dsl::parse_schema_lines`]; a malformed spec surfaces the DSL parser's own
/// message, prefixed with the parameter name.
///
/// # Errors
///
/// [`CliError::Usage`] if no parameters were given; [`CliError::Atune`] if any
/// spec fails to parse or a name is duplicated.
pub(crate) fn parse_params(entries: &[String]) -> CliResult<SpaceSchema> {
    if entries.is_empty() {
        return Err(CliError::usage(
            "no parameters to tune: pass at least one --param name=spec",
        ));
    }
    Ok(dsl::parse_schema_lines(entries)?)
}

/// Builds the requested sampler.
///
/// [`Grid`](atune::sampler::Grid) needs a declared, finite space; the others do
/// not. The default for `run` is [`Tpe`] (the headline sampler), and for the
/// scripted `ask` it is [`Random`] (per-name independent draws, deterministic
/// per trial number) — each subcommand passes its own default.
///
/// # Errors
///
/// [`CliError::Usage`] if `Grid` is asked for without a space;
/// [`CliError::Atune`] if a `Grid` over `space` cannot be built (an infinite
/// support).
pub(crate) fn build_sampler(
    kind: SamplerKind,
    space: Option<&SpaceSchema>,
) -> CliResult<Arc<dyn Sampler>> {
    Ok(match kind {
        SamplerKind::Random => Arc::new(Random::new()),
        SamplerKind::Tpe => Arc::new(Tpe::new()),
        SamplerKind::Qmc => Arc::new(Qmc::new()),
        SamplerKind::Grid => {
            let space = space.ok_or_else(|| {
                CliError::usage(
                    "the grid sampler needs a declared space (--param …); it is not available for \
                     define-by-run `ask`",
                )
            })?;
            Arc::new(Grid::new(space.clone())?)
        }
    })
}

/// Maximize when the flag is set, minimize otherwise (the default).
pub(crate) const fn direction(maximize: bool) -> Direction {
    if maximize {
        Direction::Maximize
    } else {
        Direction::Minimize
    }
}

/// A study name for a freshly created study: the caller's override, else the
/// file stem of the journal path, else the whole path.
pub(crate) fn study_name(path: &Path, override_name: Option<&str>) -> String {
    override_name.map_or_else(
        || {
            path.file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("study")
                .to_owned()
        },
        ToOwned::to_owned,
    )
}

/// Renders one sampled value as the exact text a shell or a report shows.
///
/// A categorical renders as its **label** (looked up in `dist`), never its
/// storage index — matching the subprocess executor's own rendering, so a value
/// printed by `atune ask` is identical to one substituted by `atune run`. The
/// rendering is total: an index with no label (only reachable from a
/// hand-edited journal) falls back to `#index` rather than panicking.
pub(crate) fn render_value(dist: Option<&Distribution>, value: &ParamValue) -> String {
    match value {
        ParamValue::F64(v) => format!("{v}"),
        ParamValue::I64(v) => v.to_string(),
        ParamValue::Bool(v) => v.to_string(),
        ParamValue::Cat(index) => match dist {
            Some(Distribution::Cat { choices }) => choices
                .label(*index)
                .map_or_else(|| format!("#{index}"), str::to_owned),
            _ => format!("#{index}"),
        },
    }
}

/// The journal path a subcommand should use: the explicit `--study`, else the
/// `ATUNE_JOURNAL` environment variable (which `run` sets on its children).
///
/// # Errors
///
/// [`CliError::Usage`] if neither is present.
pub(crate) fn resolve_study_path(explicit: Option<PathBuf>) -> CliResult<PathBuf> {
    explicit
        .or_else(|| std::env::var_os("ATUNE_JOURNAL").map(PathBuf::from))
        .ok_or_else(|| CliError::usage("no study given: pass --study <path> or set ATUNE_JOURNAL"))
}

// --------------------------------------------------------------- session pointer

/// Version of the durable scripted-operation session record.
const SESSION_VERSION: u64 = 1;

/// Makes same-process temporary names unique without ambient randomness.
static SESSION_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// Durable identity needed to continue one cross-process scripted operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ScriptSession {
    pub(crate) storage: String,
    pub(crate) study: StudyId,
    pub(crate) trial: TrialId,
    pub(crate) worker: WorkerId,
    pub(crate) epoch: u64,
    pub(crate) sampler: SamplerKind,
}

impl ScriptSession {
    /// Reconstructs the opaque owner token; the backend revalidates every part.
    pub(crate) const fn token(&self) -> atune::storage::TrialOwnerToken {
        atune::storage::TrialOwnerToken::from_parts(self.trial, self.worker, self.epoch)
    }
}

/// Parses the stable CLI sampler name stored in sessions and child handoffs.
pub(crate) fn parse_sampler_kind(value: &str) -> CliResult<SamplerKind> {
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
pub(crate) fn read_session(study: &Path) -> CliResult<Option<ScriptSession>> {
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
pub(crate) fn write_session(study: &Path, session: &ScriptSession) -> CliResult<()> {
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
pub(crate) fn clear_session(study: &Path) {
    let _ = std::fs::remove_file(session_path(study));
}

/// Stable journal identity recorded in the scripted session.
pub(crate) fn canonical_storage_identity(study: &Path) -> CliResult<String> {
    Ok(std::fs::canonicalize(study)?.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A read command pointed at a non-journal study gets an actionable hint,
    /// not a cryptic "corrupt journal" error; a real journal path is untouched.
    #[test]
    fn non_journal_targets_get_an_actionable_hint() {
        let db = non_journal_read_target(Path::new("run.db"));
        assert!(
            db.is_some_and(|err| err.to_string().contains("SQLite")),
            "a `.db` study should surface the SQLite hint"
        );
        let remote = non_journal_read_target(Path::new("atune://host:9000"));
        assert!(
            remote.is_some_and(|err| err.to_string().contains("atune://")),
            "an `atune://` spec should surface the remote hint"
        );
        assert!(
            non_journal_read_target(Path::new("study.atj")).is_none(),
            "a journal path is not diverted"
        );
        assert!(
            non_journal_read_target(Path::new("does_not_exist.atj")).is_none(),
            "a missing journal path is not diverted (nothing to sniff)"
        );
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
