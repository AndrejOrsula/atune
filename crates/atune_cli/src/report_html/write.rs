//! Output handling for the `atune report` command.

use std::io::Write as _;

use crate::cli::ReportArgs;
use crate::common::{self, CliResult};
use crate::summary::StudySummary;

/// Runs `atune report`.
///
/// Loads the study read-only, renders the HTML, and writes it to the `--out`
/// path — or to standard output when `--out` is omitted, so the report can be
/// piped.
///
/// # Errors
///
/// [`CliError::Usage`](crate::common::CliError::Usage) if the study file is
/// absent or holds no study; [`CliError::Atune`](crate::common::CliError::Atune)
/// on a backend fault; [`CliError::Io`](crate::common::CliError::Io) if the
/// output cannot be written.
pub(crate) fn report(args: &ReportArgs) -> CliResult<()> {
    let study = common::load_study_read_only(&args.study, &args.journal)?;
    let summary = StudySummary::from_reader(&study)?;
    let html = super::render_html(&summary);

    if let Some(path) = args.out.as_deref() {
        let plan = atune::output::OutputPlan::try_new(study.backing_paths(), &[path])?;
        let mut staged = plan.stage(path)?;
        staged.file_mut().write_all(html.as_bytes())?;
        staged.publish()?;
    } else {
        common::write_stdout(&html)?;
    }
    Ok(())
}
