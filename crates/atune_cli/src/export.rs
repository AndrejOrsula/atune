//! `atune export --optuna` — write a study as an Optuna journal file.
//!
//! The dashboard on-ramp: read
//! the atune study out of its journal and emit an Optuna journal-file op log, so
//! an existing `optuna-dashboard` (or `optuna.load_study`, the whole Optuna viz
//! stack) opens it with zero atune GUI code. The heavy lifting — the exact
//! distribution/state/intermediate/attr mapping — lives in
//! [`atune::optuna_compat`]; this module is the CLI shell around it.

use std::fs::File;
use std::io::{self, BufWriter, Write as _};
use std::path::Path;

use atune::optuna_compat;
use atune::study::Study;

use crate::cli::ExportArgs;
use crate::common::{CliError, CliResult, STUDY_ID, open_journal_read_only, study_exists};

/// Runs `atune export --optuna`.
///
/// Opens the study **read-only** (a pure query must neither create nor lock the
/// journal, exactly as `best`/`trials` do), then writes the Optuna journal to
/// the `--optuna` path — or to standard output when it is omitted or `-`.
///
/// # Errors
///
/// [`CliError::Usage`] if the study file is absent or holds no study;
/// [`CliError::Atune`] on a backend or export fault; [`CliError::Io`] if the
/// output file cannot be written.
pub(crate) fn export(args: &ExportArgs) -> CliResult<()> {
    if !args.study.exists() {
        return Err(no_study(args));
    }
    let storage = open_journal_read_only(&args.study)?;
    if !study_exists(&storage)? {
        return Err(no_study(args));
    }
    let study = Study::builder().storage(storage).load(STUDY_ID)?;

    match args.optuna.as_deref() {
        Some(path) if path != Path::new("-") => {
            let mut writer = BufWriter::new(File::create(path)?);
            optuna_compat::export_study(&study, &mut writer)?;
            writer.flush()?;
        }
        _ => {
            // Omitted or `-`: stream to stdout.
            let stdout = io::stdout();
            let mut writer = BufWriter::new(stdout.lock());
            optuna_compat::export_study(&study, &mut writer)?;
            writer.flush()?;
        }
    }
    Ok(())
}

/// The "no study yet" usage error for an absent or empty journal.
fn no_study(args: &ExportArgs) -> CliError {
    CliError::usage(format!(
        "no study in `{}` to export — run `atune run` or `atune ask` first",
        args.study.display()
    ))
}
