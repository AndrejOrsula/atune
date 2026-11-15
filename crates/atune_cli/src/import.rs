//! `atune import` — read an Optuna journal file into an atune storage.
//!
//! The reverse of `atune export --optuna`: open the
//! destination storage from its spec string, replay
//! the Optuna journal op log into it, and print what was imported and what was
//! skipped. The translation itself — the two `CREATE_TRIAL` shapes, the
//! distribution/state mapping, the non-finite-token handling and the honest
//! lossiness accounting — lives in [`atune::optuna_compat`]; this module is the
//! CLI shell around it.
// Optuna serialization and mapping live in `atune::optuna_compat`.

use std::fs::File;
use std::io::BufReader;

use atune::optuna_compat;

use crate::cli::ImportArgs;
use crate::common::{self, CliError, CliResult};

/// Runs `atune import`.
///
/// Opens the destination `--storage` by spec (`:memory:`, a `*.atj` journal, a
/// `*.db` database), replays the Optuna journal at `input` into it, and prints
/// the [`ImportReport`](optuna_compat::ImportReport). The honesty caveats — that
/// imported trials carry import-time timestamps, and that Optuna
/// `RUNNING`/paused trials import unfinished — are printed alongside the counts.
///
/// # Errors
///
/// [`CliError::Usage`] if the journal file does not exist; [`CliError::Atune`]
/// if the storage spec is unrecognized or the destination backend faults;
/// [`CliError::Io`] if the journal cannot be read.
pub(crate) fn import(args: &ImportArgs) -> CliResult<()> {
    use std::fmt::Write as _;
    if !args.input.exists() {
        return Err(CliError::usage(format!(
            "no Optuna journal at `{}` to import",
            args.input.display()
        )));
    }

    let storage = common::open_storage(&args.storage, &args.journal)?;
    let reader = BufReader::new(File::open(&args.input)?);
    let report = optuna_compat::import_journal(reader, storage.as_ref())?;

    let mut output = format!(
        "imported {} stud{} and {} trial{} from `{}` into `{}`\n",
        report.studies,
        if report.studies == 1 { "y" } else { "ies" },
        report.trials,
        if report.trials == 1 { "" } else { "s" },
        common::escape_plain_text(&args.input.display().to_string()),
        common::escape_plain_text(&args.storage),
    );

    let skipped = report.skipped_total();
    if skipped > 0 {
        let _ = writeln!(
            output,
            "{skipped} entr{} skipped (not representable in atune):",
            if skipped == 1 { "y" } else { "ies" }
        );
        for note in report.skipped_notes() {
            let _ = writeln!(output, "  - {}", common::escape_plain_text(&note));
        }
    }

    // The two fidelity caveats a caller must know (`optuna_compat::import`).
    let _ = writeln!(
        output,
        "note: imported trials carry import-time timestamps (Optuna's datetimes are not \
         settable through the storage seam), and Optuna RUNNING/paused trials import unfinished."
    );
    common::write_stdout(&output)
}
