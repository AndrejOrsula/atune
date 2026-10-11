//! `atune recipe` — export one trial's population-training recipe as JSON.
//!
//! A population-trained trial is usually a fork of a fork, so its result came
//! from a schedule rather than one configuration. The recipe is that schedule,
//! built by [`atune::study::StudySnapshot::recipe`]; this module is the CLI
//! shell around it.

use std::io::{self, Write as _};
use std::path::Path;

use crate::cli::RecipeArgs;
use crate::common::{self, CliError, CliResult};
use crate::summary;

/// Runs `atune recipe`.
///
/// Opens the study read-only, finds the trial numbered `--trial`, and writes
/// its recipe as pretty JSON followed by a newline, to `--out` when given and
/// to standard output otherwise. Snapshot consistency and pending
/// finalizations are reported on stderr.
///
/// # Errors
///
/// [`CliError::Usage`] if the study file is absent or the trial number is not
/// in the study; [`CliError::Atune`] for a backend fault or an inconsistent
/// lineage; [`CliError::Io`] if the output cannot be written.
pub(crate) fn recipe(args: &RecipeArgs) -> CliResult<()> {
    if !common::is_remote_storage_spec(&args.study) && !args.study.exists() {
        return Err(CliError::usage(format!(
            "no study in `{}` — run `atune run` or `atune ask` first",
            args.study.display()
        )));
    }
    let reader = common::load_study_read_only(&args.study)?;
    let snapshot = reader.snapshot();
    let leaf = snapshot
        .view()
        .all()
        .find(|trial| trial.number.get() == args.trial)
        .map(|trial| trial.id)
        .ok_or_else(|| {
            CliError::usage(format!(
                "trial {} is not in `{}`",
                args.trial,
                args.study.display()
            ))
        })?;
    let mut json = snapshot.recipe(leaf)?.to_json()?;
    json.push('\n');

    if let Some(path) = args.out.as_deref().filter(|path| *path != Path::new("-")) {
        let plan = atune::output::OutputPlan::new(reader.backing_paths(), &[path])?;
        let mut staged = plan.stage(path)?;
        staged.file_mut().write_all(json.as_bytes())?;
        staged.publish()?;
    } else {
        let mut stdout = io::stdout().lock();
        stdout.write_all(json.as_bytes())?;
        stdout.flush()?;
    }
    summary::emit_observer_status(reader.consistency(), reader.pending_finalizations());
    Ok(())
}
