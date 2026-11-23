//! Shared plumbing for every subcommand.
//!
//! The CLI is a thin shell over [`atune`]: this module holds the handful of
//! helpers that more than one subcommand needs — the error type, the
//! one-study-per-file convention, parameter parsing, sampler selection, and
//! value rendering — and nothing else. The scripted-handshake session pointer
//! lives with its only user, in `handshake::session`.

use atune::error::Error as AtuneError;
use atune::id::StudyId;
use atune::sampler::{Cmaes, GpEi, Grid, Qmc, Random, Sampler, Tpe};
use atune::space::dsl::GrowingSchema;
use atune::space::{Distribution, ParamValue, SpaceSchema, dsl};
use atune::storage::{JournalStorage, Storage};
use atune::study::{Direction, StudyLoadOutcome, StudyLocator, StudyReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::cli::{JournalArgs, SamplerKind};
use std::io::StdoutLock;
use std::{env, io};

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
    Io(#[from] io::Error),
    /// A failure rendering `--format json` output.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    /// Another process won a create-if-empty race while this command started.
    #[error("{0}")]
    Runtime(String),
}

impl CliError {
    /// Builds a [`Usage`](CliError::Usage) error from a message.
    pub(crate) fn usage(message: String) -> Self {
        Self::Usage(message)
    }

    /// The process exit code this error maps to: `2` for a usage error, `1`
    /// otherwise (Unix convention).
    pub(crate) const fn exit_code(&self) -> i32 {
        match self {
            Self::Usage(_) => 2,
            Self::Atune(_) | Self::Io(_) | Self::Json(_) | Self::Runtime(_) => 1,
        }
    }
}

/// The crate-wide result alias.
pub(crate) type CliResult<T> = Result<T, CliError>;

/// Writes one complete stdout payload, treating a closed downstream pipe as
/// normal command termination.
pub(crate) fn write_stdout(text: &str) -> CliResult<()> {
    use std::io::Write as _;

    match io::stdout().lock().write_all(text.as_bytes()) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// A streamed stdout that remembers whether the downstream pipe closed, so a
/// command whose writer error unwinds through a library can still end quietly,
/// as [`write_stdout`] does. Wrap it in any buffering, not the reverse,
/// so a closed pipe found while flushing is seen too.
pub(crate) struct WatchedStdout {
    stdout: StdoutLock<'static>,
    closed: bool,
}

impl WatchedStdout {
    /// Locks stdout for one streamed payload.
    pub(crate) fn lock() -> Self {
        Self {
            stdout: io::stdout().lock(),
            closed: false,
        }
    }

    /// Whether a write or flush found the downstream pipe closed.
    pub(crate) const fn closed(&self) -> bool {
        self.closed
    }

    fn watch<T>(&mut self, result: io::Result<T>) -> io::Result<T> {
        if let Err(error) = &result
            && error.kind() == io::ErrorKind::BrokenPipe
        {
            self.closed = true;
        }
        result
    }
}

impl io::Write for WatchedStdout {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let result = io::Write::write(&mut self.stdout, buf);
        self.watch(result)
    }

    fn flush(&mut self) -> io::Result<()> {
        let result = io::Write::flush(&mut self.stdout);
        self.watch(result)
    }
}

/// Writes one diagnostic line to stderr, best effort: a closed or failing
/// stderr neither panics, as `eprintln!` would, nor changes the command's
/// result.
pub(crate) fn write_stderr_line(text: &str) {
    use std::io::Write as _;

    let _ = writeln!(io::stderr().lock(), "{text}");
}

/// Opens (creating if absent) the journal at `path`.
///
/// Local Journal and `SQLite` files are plaintext; require restrictive file
/// permissions, an encrypted volume, and protected backups (encrypted when
/// transferred).
///
/// `journal` sets the caps it opens with.
///
/// # Errors
///
/// [`CliError::Atune`] if the file cannot be created or read or is not a
/// journal.
pub(crate) fn open_journal(path: &Path, journal: &JournalArgs) -> CliResult<Arc<JournalStorage>> {
    let options = journal.options().unwrap_or_default();
    Ok(Arc::new(JournalStorage::try_new_with_options(
        path, options,
    )?))
}

/// Opens (creating if absent) the storage `spec` names, through the facade's
/// front door; `journal`'s caps need a `*.atj` spec.
///
/// # Errors
///
/// [`CliError::Usage`] if a journal cap is given for another spec;
/// [`CliError::Atune`] if the storage cannot be opened.
pub(crate) fn open_storage(spec: &str, journal: &JournalArgs) -> CliResult<Arc<dyn Storage>> {
    match journal.options() {
        Some(options) => atune::open_storage_with_options(spec, options).map_err(journal_cap_error),
        None => Ok(atune::open_storage(spec)?),
    }
}

/// Reports a journal cap given for a spec that is not a journal as a usage
/// mistake, and any other failure as itself.
fn journal_cap_error(error: AtuneError) -> CliError {
    match error {
        AtuneError::Unsupported(message) => CliError::usage(format!(
            "--journal-max-records and --journal-max-bytes: {message}"
        )),
        error => error.into(),
    }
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
pub(crate) fn load_study_read_only(path: &Path, journal: &JournalArgs) -> CliResult<StudyReader> {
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
    let storage = open_read_only_storage(spec, journal)?;
    let Some(study_id) = locate_study(storage.as_ref())? else {
        return Err(no_study_yet(path));
    };
    Ok(StudyReader::try_new(storage, study_id)?)
}

fn open_read_only_storage(spec: &str, journal: &JournalArgs) -> CliResult<Arc<dyn Storage>> {
    match journal.options() {
        Some(options) => {
            Ok(atune::open_storage_read_only_with_options(spec, options)
                .map_err(journal_cap_error)?)
        }
        None => Ok(atune::open_storage_read_only(spec)?),
    }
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
            "the storage contains multiple studies; the CLI requires exactly one and will not guess an id".to_owned(),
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
pub(crate) fn parse_params(entries: &[String]) -> CliResult<GrowingSchema> {
    if entries.is_empty() {
        return Err(CliError::usage(
            "no parameters to tune: pass at least one --param name=spec".to_owned(),
        ));
    }
    Ok(dsl::parse_schema_lines_growing(entries)?)
}

/// Builds the requested sampler.
///
/// [`Grid`](atune::sampler::Grid) needs a declared, finite space; the others do
/// not. [`GpEi`] and [`Cmaes`] are built with their defaults. The default for
/// `run` is [`Tpe`] (the headline sampler), and for the scripted `ask` it is
/// [`Random`] (per-name independent draws, deterministic per trial number) —
/// each subcommand passes its own default.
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
        SamplerKind::Gp => Arc::new(GpEi::new()),
        SamplerKind::Cmaes => Arc::new(Cmaes::new()),
        SamplerKind::Grid => {
            let space = space.ok_or_else(|| {
                CliError::usage(
                    "the grid sampler needs a declared space (--param …); it is not available for \
                     define-by-run `ask`"
                        .to_owned(),
                )
            })?;
            Arc::new(Grid::try_new(space.clone())?)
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
/// a visible literal escape. Unicode bidirectional controls (U+061C, U+200E,
/// U+200F, U+202A–U+202E, U+2066–U+2069) are escaped too: a terminal applies
/// them to the text around the field, so one could reorder what a reader sees.
pub(crate) fn escape_plain_text(value: &str) -> String {
    use core::fmt::Write as _;

    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '\u{0}'..='\u{1f}'
            | '\u{7f}'
            | '\u{80}'..='\u{9f}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{61c}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2066}'..='\u{2069}' => {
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
        .or_else(|| env::var_os("ATUNE_JOURNAL").map(PathBuf::from))
        .ok_or_else(|| {
            CliError::usage("no study given: pass --study <path> or set ATUNE_JOURNAL".to_owned())
        })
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
        let bidi = "\u{61c}\u{200e}\u{200f}\u{202a}\u{202e}\u{2066}\u{2069}";
        assert_eq!(
            escape_plain_text(bidi),
            r"\u{61c}\u{200e}\u{200f}\u{202a}\u{202e}\u{2066}\u{2069}"
        );
        assert_eq!(
            escape_plain_text("\u{61b}\u{61d}\u{200d}\u{2010}\u{2029}\u{202f}\u{2065}\u{206a}"),
            "\u{61b}\u{61d}\u{200d}\u{2010}\\u{2029}\u{202f}\u{2065}\u{206a}"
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
