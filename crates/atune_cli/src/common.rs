//! Shared plumbing for every subcommand.
//!
//! The CLI is a thin shell over [`atune`]: this module holds the handful of
//! helpers that more than one subcommand needs — the error type, the
//! one-study-per-file convention, parameter parsing, sampler selection, value
//! rendering, and the scripted-handshake session pointer — and nothing else.

use atune::error::Error as AtuneError;
use atune::id::{StudyId, TrialId};
use atune::sampler::{Grid, Qmc, Random, Sampler, Tpe};
use atune::space::{Distribution, ParamValue, SpaceSchema, dsl};
use atune::storage::{JournalStorage, Storage};
use atune::study::{Direction, Study};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::cli::SamplerKind;

/// The study a journal file holds, by the CLI's one-study-per-file convention.
///
/// A `--study s.atj` names a file, and that file carries exactly one study —
/// the first (and only) one created in it, which the storage layer always
/// numbers `study#0`. Every subcommand that opens an existing study loads this
/// id; the first `run`/`ask` to reach an empty file creates it.
pub(crate) const STUDY_ID: StudyId = StudyId::new(0);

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
    Ok(Arc::new(JournalStorage::open_read_only(path)?))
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
    if !path.exists() {
        return Err(no_study_yet(path));
    }
    let storage = open_journal_read_only(path)?;
    if !study_exists(&storage)? {
        return Err(no_study_yet(path));
    }
    Ok(Study::builder().storage(storage).load(STUDY_ID)?)
}

/// The "no study yet" usage error a viewer reports for an absent or empty file.
fn no_study_yet(path: &Path) -> CliError {
    CliError::usage(format!(
        "no study in `{}` yet — run `atune run` or `atune ask` first",
        path.display()
    ))
}

/// Whether the journal already holds the study.
///
/// # Errors
///
/// [`CliError::Atune`] on a backend fault other than "not found".
pub(crate) fn study_exists(storage: &JournalStorage) -> CliResult<bool> {
    match storage.study_config(STUDY_ID) {
        Ok(_) => Ok(true),
        Err(AtuneError::NotFound(_)) => Ok(false),
        Err(err) => Err(err.into()),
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
/// A missing or unparseable pointer is simply "no current trial" — never an
/// error, because a stale pointer must not wedge the next command.
pub(crate) fn read_session(study: &Path) -> Option<TrialId> {
    let text = std::fs::read_to_string(session_path(study)).ok()?;
    text.trim().parse::<u64>().ok().map(TrialId::new)
}

/// Records the trial a scripted `ask` just created, for the matching `tell`.
///
/// # Errors
///
/// [`CliError::Io`] if the pointer file cannot be written.
pub(crate) fn write_session(study: &Path, trial: TrialId) -> CliResult<()> {
    std::fs::write(session_path(study), trial.get().to_string())?;
    Ok(())
}

/// Clears the current-trial pointer (best effort — a stale pointer is harmless).
pub(crate) fn clear_session(study: &Path) {
    let _ = std::fs::remove_file(session_path(study));
}
