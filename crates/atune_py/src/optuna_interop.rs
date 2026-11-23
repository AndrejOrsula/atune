//! Optuna journal and RDB-sqlite file interop: the Python face of
//! [`atune_facade::optuna_compat`].
//!
//! `Study.export_optuna_journal` and `Study.export_optuna_rdb` are the
//! bindings' `atune export --optuna` and `atune export --optuna-rdb`, and
//! [`import_optuna_journal`] is `atune import`. The mapping (distributions,
//! states, typed categorical payloads, attributes) is the facade's,
//! unchanged; this module only opens files and storage the way the CLI does.
//! It is distinct from the pure-Python `atune.optuna.to_optuna_study`
//! adapter, which copies a study into an in-memory Optuna study and
//! needs Optuna installed; these converters write and read Optuna's on-disk
//! formats and need no Python dependency.

use std::fs::File;
use std::io::BufReader;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use atune_facade::optuna_compat::{self, ImportOptions, ImportReport};
use atune_facade::output::OutputPlan;
use pyo3::prelude;
use pyo3::prelude::{PyResult, Python, pyfunction, pymethods};

use crate::errors::{self, AtuneError};
use crate::study_factory;
use atune_facade::Study;

/// Writes `study` as an Optuna journal file at `path`.
///
/// Mirrors `atune export --optuna PATH`: the destination is validated against
/// the study's own backing files, written to a staged temporary file and
/// published only once complete, so a failed export leaves `path` untouched
/// and an export can never replace the study it reads.
pub(crate) fn export_journal(study: &Study, path: &Path) -> atune_facade::Result<()> {
    let plan = OutputPlan::try_new(study.backing_paths(), &[path])?;
    let mut staged = plan.stage(path)?;
    optuna_compat::export_study(study, staged.file_mut())?;
    staged.publish()
}

/// The [`ImportOptions`] the four optional `max_*` limits name; `None` keeps
/// the facade's finite default for that limit.
fn import_options(
    max_source_bytes: Option<usize>,
    max_line_bytes: Option<usize>,
    max_operations: Option<usize>,
    max_model_entries: Option<usize>,
) -> ImportOptions {
    let mut options = ImportOptions::new();
    if let Some(limit) = max_source_bytes {
        options = options.max_source_bytes(limit);
    }
    if let Some(limit) = max_line_bytes {
        options = options.max_line_bytes(limit);
    }
    if let Some(limit) = max_operations {
        options = options.max_operations(limit);
    }
    if let Some(limit) = max_model_entries {
        options = options.max_model_entries(limit);
    }
    options
}

/// Replays the Optuna journal file at `path` into the atune storage `storage`.
///
/// The binding of `atune import`: `storage` is a spec string as
/// `create_study(storage=...)` takes it (`":memory:"`, a `*.atj` journal, a
/// `*.db` `SQLite` file or an `atune://host:port` server). `journal_max_records`
/// and `journal_max_bytes` set a `*.atj` destination's caps as
/// `create_study`'s do: positive integers, `None` keeps the defaults
/// (1,048,576 records and 128 MiB), any other spec raises before it is opened
/// or created, and they are not recorded. Every study in the journal is imported, each with
/// contiguous zero-based trial numbers, in one atomic batch: an error leaves
/// the destination without any of them. Categorical choices keep their JSON
/// scalar type and are labelled as Python's `str()` labels them; `[False,
/// True]` imports as a boolean parameter. Imported trials carry import-time
/// timestamps, and Optuna RUNNING trials import unfinished.
///
/// `max_source_bytes`, `max_line_bytes`, `max_operations` and
/// `max_model_entries` are the finite admission limits of the source (`None`
/// keeps each default: 64 MiB, 64 MiB, 1,048,576 and 1,048,576); zero is
/// refused. Raises `AtuneError` when the file cannot be opened, a limit is
/// invalid or exceeded, the source is malformed, or the destination refuses
/// the batch. Returns an [`OptunaImportReport`].
#[pyfunction]
#[pyo3(signature = (
    path,
    storage,
    *,
    max_source_bytes=None,
    max_line_bytes=None,
    max_operations=None,
    max_model_entries=None,
    journal_max_records=None,
    journal_max_bytes=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one keyword of the Python function"
)]
pub(crate) fn import_optuna_journal(
    py: Python<'_>,
    path: PathBuf,
    storage: &str,
    max_source_bytes: Option<usize>,
    max_line_bytes: Option<usize>,
    max_operations: Option<usize>,
    max_model_entries: Option<usize>,
    journal_max_records: Option<NonZeroUsize>,
    journal_max_bytes: Option<NonZeroUsize>,
) -> PyResult<OptunaImportReport> {
    let options = import_options(
        max_source_bytes,
        max_line_bytes,
        max_operations,
        max_model_entries,
    );
    // Refuse a bad limit before the destination is created or opened.
    options.validate().map_err(errors::err_to_py)?;
    let file = File::open(&path).map_err(move |error| {
        AtuneError::new_err(format!(
            "cannot open the Optuna journal `{}`: {error}",
            path.display()
        ))
    })?;
    // The destination's journal caps, as `create_study` takes them.
    let backend = study_factory::open_backend(storage, journal_max_records, journal_max_bytes)?;
    let report = py
        .detach(|| {
            optuna_compat::import_journal_with_options(
                BufReader::new(file),
                backend.as_ref(),
                options,
            )
        })
        .map_err(errors::err_to_py)?;
    Ok(OptunaImportReport::new(&report))
}

/// What [`import_optuna_journal`] imported and skipped (`atune import`'s
/// summary).
#[prelude::pyclass(name = "OptunaImportReport", frozen, module = "atune")]
pub(crate) struct OptunaImportReport {
    /// Complete source trial records decoded from the journal.
    #[pyo3(get)]
    parsed: usize,
    /// Compatible source trials included in the imported batch.
    #[pyo3(get)]
    attempted: usize,
    /// Trials durably committed to the destination.
    #[pyo3(get)]
    committed: usize,
    /// Entries skipped because of a typed incompatibility.
    #[pyo3(get)]
    incompatible: usize,
    /// Studies created in the destination.
    #[pyo3(get)]
    studies: usize,
    /// Trials reconstructed across all studies.
    #[pyo3(get)]
    trials: usize,
    /// The number of skipped entries, across all reasons.
    #[pyo3(get)]
    skipped_total: usize,
    /// One note per skip reason, prefixed with its count (`"3× reason"`).
    #[pyo3(get)]
    skipped: Vec<String>,
}

impl OptunaImportReport {
    /// Copies a facade [`ImportReport`]. Its `failed` field and `count()`
    /// alias are Rust compatibility surface and stay out of the new Python one.
    fn new(report: &ImportReport) -> Self {
        Self {
            parsed: report.parsed,
            attempted: report.attempted,
            committed: report.committed,
            incompatible: report.incompatible,
            studies: report.studies,
            trials: report.trials,
            skipped_total: report.skipped_total(),
            skipped: report.skipped_notes(),
        }
    }
}

#[pymethods]
impl OptunaImportReport {
    /// A short repr naming the study, trial, commit and skip counts.
    fn __repr__(&self) -> String {
        let counts = [
            ("studies", self.studies),
            ("trials", self.trials),
            ("committed", self.committed),
            ("skipped", self.skipped_total),
        ];
        let fields: Vec<String> = counts
            .iter()
            .map(|(name, count)| format!("{name}={count}"))
            .collect();
        format!("<atune.OptunaImportReport {}>", fields.join(" "))
    }
}
