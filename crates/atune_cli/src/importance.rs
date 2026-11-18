//! `atune importance` — rank a study's parameters by hyperparameter importance.
//!
//! The terminal counterpart to the report's importance section: the in-house
//! **PED-ANOVA** evaluator over a study's completed trials, printed as a
//! two-column table most-important-first. It reads the journal **read-only** (no
//! create, no lock, exactly as `best`/`trials`/`report`/`export` do) and is a
//! pure function of the stored trials — the same study always prints the same
//! ranking. Best-effort snapshot reads and pending finalizations are reported
//! on stderr; the table itself remains unchanged. The heavy lifting lives in
//! [`atune::importance`]; this module is the CLI shell around it.

use crate::cli::ImportanceArgs;
use crate::common::{self, CliResult};
use crate::summary;
use atune::importance::{self, ParamImportance};

/// Runs `atune importance`.
///
/// Loads the study read-only, computes the PED-ANOVA importances for the chosen
/// objective, normalizes them to sum to one unless `--raw`, and prints a
/// two-column table sorted by importance descending (the order
/// [`param_importances`](atune::importance::param_importances) already returns).
///
/// # Errors
///
/// [`CliError::Usage`](crate::common::CliError::Usage) if the study file is
/// absent or holds no study; [`CliError::Atune`](crate::common::CliError::Atune)
/// on a backend fault or an out-of-range `--objective`.
pub(crate) fn importance(args: &ImportanceArgs) -> CliResult<()> {
    let study = common::load_study_read_only(&args.study, &args.journal)?;
    let raw = importance::param_importances_snapshot(study.snapshot(), args.objective)?;
    let importances = if args.raw {
        raw
    } else {
        atune::normalized(&raw)
    };
    common::write_stdout(&importance_table(&importances, args.raw))?;
    summary::emit_observer_status(study.consistency(), study.pending_finalizations());
    Ok(())
}

/// A two-column `parameter | importance` table, headed and column-aligned, in
/// the given (importance-descending) order.
///
/// Mirrors the aligned-column style of the `best`/`trials` tables. An empty
/// ranking — a study with no shared search space across its completed trials —
/// prints a one-line notice instead of an empty table.
fn importance_table(importances: &[ParamImportance], raw: bool) -> String {
    use core::fmt::Write as _;

    if importances.is_empty() {
        return "no parameter importances: the study has no completed trials with a shared \
                search space yet\n"
            .to_owned();
    }
    let header = if raw {
        "importance (raw)"
    } else {
        "importance"
    };
    let display_names: Vec<(String, f64)> = importances
        .iter()
        .map(|entry| (common::escape_plain_text(&entry.name), entry.importance))
        .collect();
    let name_width = display_names
        .iter()
        .map(|(name, _)| name.chars().count())
        .max()
        .unwrap_or(0)
        .max("parameter".len());
    let mut out = format!("{:<name_width$}  {:>16}\n", "parameter", header);
    for (name, value) in &display_names {
        // Writing into a `String` is infallible; the result is discarded.
        let _ = writeln!(out, "{name:<name_width$}  {:>16}", format!("{value:.6}"));
    }
    out
}
