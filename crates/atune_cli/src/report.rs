//! `atune best`, `atune trials`, and the `run` summary — reading a study back.
//!
//! Both read commands open the journal, load the study, and render its trials as
//! a compact table (`--format text`) or as JSON (`--format json`). A categorical
//! parameter renders as its label, matching what `ask`/`run` produced.

use atune::space::{Distribution, ParamValue};
use atune::study::Study;
use atune::trial::{FrozenTrial, TrialState};
use core::fmt::Write as _;
use serde_json::{Map, Value, json};

use crate::cli::{OutputFormat, StudyQuery};
use crate::common::{self, CliError, CliResult, locate_study, open_journal_read_only};

/// Loads the study a read command points at.
///
/// A pure query (`best`, `trials`) must not *create* the journal — a mistyped
/// `--study` path would otherwise leave an empty file behind and then claim "no
/// study" — and must not *lock* it, which fails in a read-only directory. So a
/// missing file is reported without creating anything, and an existing file is
/// opened read-only (no append lock), which needs no write access.
///
/// # Errors
///
/// [`CliError::Usage`] if the file is absent or holds no study yet;
/// [`CliError::Atune`] on a backend fault.
fn load_study(query: &StudyQuery) -> CliResult<Study> {
    if !query.study.exists() {
        return Err(no_study_yet(query));
    }
    let storage = open_journal_read_only(&query.study)?;
    let Some(study_id) = locate_study(&storage)? else {
        return Err(no_study_yet(query));
    };
    Ok(Study::builder().storage(storage).load(study_id)?)
}

/// The "no study yet" usage error for a query whose file is absent or empty.
fn no_study_yet(query: &StudyQuery) -> CliError {
    CliError::usage(format!(
        "no study in `{}` yet — run `atune run` or `atune ask` first",
        query.study.display()
    ))
}

/// Runs `atune best`.
///
/// # Errors
///
/// As [`load_study`]; plus [`CliError::Atune`] on a sync fault.
pub(crate) fn best(query: &StudyQuery) -> CliResult<()> {
    let study = load_study(query)?;
    let best = study.best_trial()?;
    match query.format {
        OutputFormat::Text => print!("{}", best_report(&study, best.as_ref())),
        OutputFormat::Json => {
            let value = best.as_ref().map_or(Value::Null, trial_json);
            println!("{}", serde_json::to_string_pretty(&value)?);
        }
    }
    Ok(())
}

/// Runs `atune trials`.
///
/// # Errors
///
/// As [`load_study`]; plus [`CliError::Atune`] on a sync fault.
pub(crate) fn trials(query: &StudyQuery) -> CliResult<()> {
    let study = load_study(query)?;
    let view = study.view()?;
    let mut all: Vec<&FrozenTrial> = view.all().collect();
    all.sort_by_key(|trial| trial.number.get());

    match query.format {
        OutputFormat::Text => print!("{}", trials_table(&all)),
        OutputFormat::Json => {
            let array = Value::Array(all.iter().map(|trial| trial_json(trial)).collect());
            println!("{}", serde_json::to_string_pretty(&array)?);
        }
    }
    Ok(())
}

/// Prints the summary `atune run` shows once tuning finishes.
///
/// # Errors
///
/// [`CliError::Atune`] on a sync fault.
pub(crate) fn print_run_summary(study: &Study) -> CliResult<()> {
    let view = study.view()?;
    let complete = view.completed().count();
    let pruned = view
        .all()
        .filter(|trial| trial.state == TrialState::Pruned)
        .count();
    let failed = view.failed().count();
    println!(
        "atune run: done — {} trial(s): {complete} complete, {pruned} pruned, {failed} failed",
        view.len(),
    );
    print!("{}", best_report(study, study.best_trial()?.as_ref()));
    Ok(())
}

/// The human-readable best-trial block (a trailing newline, so it prints as-is).
fn best_report(study: &Study, best: Option<&FrozenTrial>) -> String {
    let Some(trial) = best else {
        if study.config().is_multi_objective() {
            return format!(
                "no single best trial: this study has {} objectives (see `atune trials`)\n",
                study.config().directions().len()
            );
        }
        return "no completed trials yet\n".to_owned();
    };
    let mut out = format!(
        "best trial #{}: {}\n",
        trial.number.get(),
        objective_text(trial)
    );
    out.push_str(&config_block(trial));
    out
}

/// A trial's parameters, one `  name = value` line each (sorted by name).
pub(crate) fn config_block(trial: &FrozenTrial) -> String {
    let mut out = String::new();
    for (name, value) in &trial.params {
        out.push_str("  ");
        out.push_str(name);
        out.push_str(" = ");
        out.push_str(&common::render_value(trial.distributions.get(name), value));
        out.push('\n');
    }
    out
}

/// A one-line-per-trial table, headed and column-aligned enough to read.
fn trials_table(trials: &[&FrozenTrial]) -> String {
    if trials.is_empty() {
        return "no trials yet\n".to_owned();
    }
    let mut out = format!("{:>5}  {:<9}  {:<14}  params\n", "#", "state", "objective");
    for trial in trials {
        // Writing into a `String` is infallible; the result is discarded.
        let _ = writeln!(
            out,
            "{:>5}  {:<9}  {:<14}  {}",
            trial.number.get(),
            state_label(trial.state),
            objective_cell(trial),
            format_params(trial),
        );
    }
    out
}

/// `name=value, name=value` for a trial's parameters, sorted by name.
fn format_params(trial: &FrozenTrial) -> String {
    trial
        .params
        .iter()
        .map(|(name, value)| {
            format!(
                "{name}={}",
                common::render_value(trial.distributions.get(name), value)
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The objective, as `f = <v>` (single) or `[a, b]` (multi) or `—` (none).
fn objective_text(trial: &FrozenTrial) -> String {
    match trial.objective_value() {
        Some([value]) => format!("f = {value}"),
        Some(values) => format!(
            "[{}]",
            values
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        None => "—".to_owned(),
    }
}

/// The table cell for a trial's objective: the value, or `—` if it has none.
fn objective_cell(trial: &FrozenTrial) -> String {
    match trial.objective_value() {
        Some([value]) => value.to_string(),
        Some(values) => format!(
            "[{}]",
            values
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        None => "—".to_owned(),
    }
}

/// A short lower-case state label for the table.
fn state_label(state: TrialState) -> &'static str {
    match state {
        TrialState::Waiting => "waiting",
        TrialState::Running => "running",
        TrialState::Paused => "paused",
        TrialState::Complete => "complete",
        TrialState::Pruned => "pruned",
        TrialState::Failed => "failed",
    }
}

/// A trial as a JSON object.
fn trial_json(trial: &FrozenTrial) -> Value {
    let mut params = Map::new();
    for (name, value) in &trial.params {
        params.insert(
            name.clone(),
            param_json(trial.distributions.get(name), value),
        );
    }
    let (value, values) = match trial.objective_value() {
        Some([single]) => (f64_json(*single), Value::Array(vec![f64_json(*single)])),
        Some(many) => (
            Value::Null,
            Value::Array(many.iter().map(|v| f64_json(*v)).collect()),
        ),
        None => (Value::Null, Value::Null),
    };
    json!({
        "number": trial.number.get(),
        "id": trial.id.get(),
        "state": state_label(trial.state),
        "value": value,
        "values": values,
        "params": Value::Object(params),
        "error": trial.error.clone().map_or(Value::Null, Value::String),
    })
}

/// A parameter value as JSON: a categorical becomes its label string.
fn param_json(dist: Option<&Distribution>, value: &ParamValue) -> Value {
    match value {
        ParamValue::F64(v) => f64_json(*v),
        ParamValue::I64(v) => json!(v),
        ParamValue::Bool(v) => json!(v),
        ParamValue::Cat(_) => Value::String(common::render_value(dist, value)),
    }
}

/// An `f64` as a JSON number when finite, else as a string (JSON has no NaN).
fn f64_json(v: f64) -> Value {
    serde_json::Number::from_f64(v).map_or_else(|| Value::String(v.to_string()), Value::Number)
}
