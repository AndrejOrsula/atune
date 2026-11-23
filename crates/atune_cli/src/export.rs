//! `atune export --optuna` — write a study as an Optuna journal file.
//!
//! Read the atune study out of its journal and emit
//! an Optuna journal-file op log, so an existing `optuna-dashboard` (or
//! `optuna.load_study`, the whole Optuna viz stack) opens it with zero atune GUI
//! code. The heavy lifting — the exact
//! distribution/state/intermediate/attr mapping — lives in
//! [`atune::optuna_compat`]; this module is the CLI shell around it.
// Optuna serialization and mapping live in `atune::optuna_compat`.

use std::io::BufWriter;
use std::path::Path;

use atune::optuna_compat;

use crate::cli::ExportArgs;
use crate::common::{self, CliError, CliResult, WatchedStdout};
use crate::summary;
use atune::output::{OutputPlan, StagedOutput};

/// Runs `atune export` (`--optuna` and/or `--optuna-rdb`).
///
/// Opens the study **read-only** (a pure query must neither create nor lock the
/// journal, exactly as `best`/`trials` do), then writes:
///
/// - the Optuna **journal** to the `--optuna` path, or to standard output when it
///   is omitted or `-` — unless only `--optuna-rdb` was given, in which case the
///   journal is not written at all (the user asked for the database, not a
///   stdout dump);
/// - the Optuna **RDB-sqlite** database to the `--optuna-rdb` path, when given.
///
/// The two outputs are independent; the RDB artifact is published before the
/// journal. A subsequent journal failure explicitly reports the already
/// published RDB. Best-effort snapshot reads and pending finalizations are
/// reported on stderr, never mixed into the Optuna journal stream or file schema.
///
/// # Errors
///
/// [`CliError::Usage`] if the study file is absent or holds no study;
/// [`CliError::Atune`] on a backend or export fault; [`CliError::Io`] if the
/// journal output file cannot be written.
pub(crate) fn export(args: &ExportArgs) -> CliResult<()> {
    if !common::is_remote_storage_spec(&args.study) && !args.study.exists() {
        return Err(no_study(args));
    }
    let reader = common::load_study_read_only(&args.study, &args.journal)?;

    // Resolve the complete output set before either artifact is published.
    let journal_path = args
        .optuna
        .as_deref()
        .filter(|path| *path != Path::new("-"));
    let destinations: Vec<&Path> = journal_path
        .into_iter()
        .chain(args.optuna_rdb.as_deref())
        .collect();
    let plan = OutputPlan::try_new(reader.backing_paths(), &destinations)?;
    let journal = stage_journal(&reader, &plan, journal_path)?;

    // The RDB-sqlite database (a file; never stdout).
    if let Some(path) = args.optuna_rdb.as_deref() {
        optuna_compat::export_reader_rdb(&reader, path)?;
    }

    // The journal. Written unless the invocation asked *only* for the database.
    publish_journal_output(args, &reader, journal)?;
    summary::emit_observer_status(reader.consistency(), reader.pending_finalizations());
    Ok(())
}

fn stage_journal(
    reader: &atune::StudyReader,
    plan: &OutputPlan,
    journal_path: Option<&Path>,
) -> CliResult<Option<StagedOutput>> {
    let Some(path) = journal_path else {
        return Ok(None);
    };
    let mut staged = plan.stage(path)?;
    optuna_compat::export_reader(reader, staged.file_mut())?;
    Ok(Some(staged))
}

fn publish_journal_output(
    args: &ExportArgs,
    reader: &atune::StudyReader,
    journal: Option<StagedOutput>,
) -> CliResult<()> {
    let result = write_journal_output(args, reader, journal);
    if let Err(error) = result {
        return Err(journal_failure(args, error));
    }
    Ok(())
}

fn write_journal_output(
    args: &ExportArgs,
    reader: &atune::StudyReader,
    journal: Option<StagedOutput>,
) -> CliResult<()> {
    match (args.optuna.as_deref(), args.optuna_rdb.is_some()) {
        (Some(path), _) if path != Path::new("-") => publish_journal_file(journal),
        // Explicit `-`, or no journal path while no database was requested either:
        // stream the journal to stdout (the historical default).
        (Some(_), _) | (None, false) => stream_journal(reader),
        // Only `--optuna-rdb`: the database is the whole output.
        (None, true) => Ok(()),
    }
}

fn publish_journal_file(journal: Option<StagedOutput>) -> CliResult<()> {
    if let Some(staged) = journal {
        staged.publish()?;
    }
    Ok(())
}

fn stream_journal(reader: &atune::StudyReader) -> CliResult<()> {
    use std::io::Write as _;

    let mut writer = BufWriter::new(WatchedStdout::lock());
    let streamed = optuna_compat::export_reader(reader, &mut writer)
        .map_err(CliError::from)
        .and_then(|()| writer.flush().map_err(CliError::from));
    // A closed downstream pipe ends the stream normally.
    if !writer.get_ref().closed() {
        streamed?;
    }
    Ok(())
}

fn journal_failure(args: &ExportArgs, error: CliError) -> CliError {
    match args.optuna_rdb.as_deref() {
        Some(path) => atune::Error::Storage(format!(
            "Optuna RDB output `{}` was already published; journal output failed: {error}",
            path.display()
        ))
        .into(),
        None => error,
    }
}

/// The "no study yet" usage error for an absent or empty journal.
fn no_study(args: &ExportArgs) -> CliError {
    CliError::usage(format!(
        "no study in `{}` to export — run `atune run` or `atune ask` first",
        args.study.display()
    ))
}
