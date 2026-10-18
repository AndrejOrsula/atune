//! Shared plumbing for every subcommand.
//!
//! The CLI is a thin shell over [`atune`]: this module holds the handful of
//! helpers that more than one subcommand needs — the error type, the
//! one-study-per-file convention, parameter parsing, sampler selection, and
//! value rendering — and nothing else. The scripted-handshake session pointer
//! lives with its only user, in `handshake::session`.

use atune::error::Error as AtuneError;
use atune::id::StudyId;
use atune::sampler::{Grid, Qmc, Random, Sampler, Tpe};
use atune::space::{Distribution, ParamValue, SpacePolicy, SpaceSchema, dsl};
use atune::storage::{JournalStorage, Storage};
use atune::study::{Direction, StudyLoadOutcome, StudyLocator, StudyReader};
use core::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::cli::SamplerKind;

/// Sampler identity inherited by a scripted child of `atune run`.
pub(crate) const ENV_SAMPLER: &str = "ATUNE_SAMPLER";

/// Everything a subcommand can fail with.
///
/// [`Usage`](CliError::Usage) is a mistake in how the command was invoked (a
/// missing study, a malformed value) and exits `2`; everything else is a
/// runtime fault and exits `1`. No variant is ever a panic — a bad argument or
/// a failed child is a value.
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
}
