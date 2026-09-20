//! Shared plumbing for every subcommand.
//!
//! The CLI is a thin shell over [`atune`]: this module holds the handful of
//! helpers that more than one subcommand needs — the error type, the
//! one-study-per-file convention, parameter parsing, sampler selection, value
//! rendering, and the scripted-handshake session pointer — and nothing else.

use atune::error::Error as AtuneError;
use atune::id::{StudyId, TrialId, WorkerId};
use atune::sampler::{Grid, Qmc, Random, Sampler, Tpe};
use atune::space::{Distribution, ParamValue, SpacePolicy, SpaceSchema, dsl};
use atune::storage::{JournalStorage, Storage};
use atune::study::{Direction, StudyLoadOutcome, StudyLocator, StudyReader};
use core::fmt::Write as _;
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
/// Local Journal and `SQLite` files are plaintext; require restrictive file
/// permissions, an encrypted volume, and protected backups (encrypted when
/// transferred).
///
/// # Errors
///
/// [`CliError::Atune`] if the file cannot be created or read or is not a
/// journal.
pub(crate) fn open_journal(path: &Path) -> CliResult<Arc<JournalStorage>> {
    Ok(Arc::new(JournalStorage::open(path)?))
}

/// Loads the study a **read-only** viewer (`top`, `report`) points at.
///
/// A pure viewer must neither create a file (a mistyped `--study` would
/// otherwise leave an empty file behind) nor load writable lifecycle state.
/// This checks ordinary paths for existence, opens the facade's read-only
/// backend (including a supported remote observer spec), and constructs
/// [`StudyReader`], which never performs recovery.
///
/// A remote `atune://` observer uses plaintext TCP with no authentication and
/// no TLS. Use loopback, or a private VPN with host firewall and cloud/network
/// ACLs, and an mTLS proxy when client identity is required. A private LAN
/// alone is not an identity boundary.
///
/// # Errors
///
/// [`CliError::Usage`] if the local file is absent or the storage holds no
/// study yet;
/// [`CliError::Atune`] on a backend fault.
pub(crate) fn load_study_read_only(path: &Path) -> CliResult<StudyReader> {
    let spec = path.to_str().ok_or_else(|| {
        CliError::usage(format!(
            "study path `{}` is not valid UTF-8",
            path.display()
        ))
    })?;
    // A remote spec is not a filesystem path. Let the facade decide whether
    // this build supports observer access rather than rejecting the scheme in
    // the CLI; local missing paths still fail without creating anything.
    if !is_remote_storage_spec(path) && !path.exists() {
        return Err(no_study_yet(path));
    }
    let storage = atune::open_storage_read_only(spec)?;
    let Some(study_id) = locate_study(storage.as_ref())? else {
        return Err(no_study_yet(path));
    };
    Ok(StudyReader::new(storage, study_id)?)
}

/// Whether `path` is being used as a non-filesystem storage specification.
///
/// An `atune://host:port` observer is plaintext TCP with no authentication and
/// no TLS; constrain it with loopback or a private VPN plus firewall and ACLs,
/// or an mTLS proxy when client identity is required.
pub(crate) fn is_remote_storage_spec(path: &Path) -> bool {
    path.to_str()
        .is_some_and(|spec| spec.starts_with("atune://"))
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
pub(crate) fn locate_study(storage: &dyn Storage) -> CliResult<Option<StudyId>> {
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
pub(crate) fn parse_params(entries: &[String]) -> CliResult<(SpaceSchema, SpacePolicy)> {
    if entries.is_empty() {
        return Err(CliError::usage(
            "no parameters to tune: pass at least one --param name=spec",
        ));
    }
    Ok(dsl::parse_schema_lines_growing(entries)?)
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

/// Renders one sampled value as raw text for the shell protocol and renderers.
/// Plain human-readable fields apply [`escape_plain_text`] at their output
/// boundary; this helper intentionally does not, because `ask` and machine
/// consumers require the original value text.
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

/// Escapes a dynamic field before it is emitted as human-readable terminal
/// text. Renderer-owned separators remain outside this helper, so a newline
/// added by the caller stays structural while a newline in the field becomes
/// a visible literal escape.
pub(crate) fn escape_plain_text(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '\u{0}'..='\u{1f}' | '\u{7f}' | '\u{80}'..='\u{9f}' | '\u{2028}' | '\u{2029}' => {
                let _ = write!(escaped, "\\u{{{:x}}}", u32::from(character));
            }
            _ => escaped.push(character),
        }
    }
    escaped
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

    #[test]
    fn plain_text_escape_matrix_keeps_structure_and_unicode() {
        let controls = "\u{0}\u{1}\u{8}\u{9}\n\r\u{1b}\u{1f}\u{7f}\u{80}\u{9f}\u{2028}\u{2029}";
        assert_eq!(
            escape_plain_text(controls),
            r"\u{0}\u{1}\u{8}\u{9}\u{a}\u{d}\u{1b}\u{1f}\u{7f}\u{80}\u{9f}\u{2028}\u{2029}"
        );
        assert_eq!(
            escape_plain_text("\u{1b}]8;;https://example.invalid\u{7}label\u{1b}\\"),
            r"\u{1b}]8;;https://example.invalid\u{7}label\u{1b}\"
        );
        assert_eq!(
            escape_plain_text("ordinary λ/é \\backslash"),
            "ordinary λ/é \\backslash"
        );
        assert_eq!(
            format!("header\n{}\nfooter", escape_plain_text("row\nvalue")),
            "header\nrow\\u{a}value\nfooter"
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
