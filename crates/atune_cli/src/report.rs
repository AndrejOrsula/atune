//! `atune best`, `atune trials`, and the `run` summary — reading a study back.
//!
//! Both read commands open the journal, load the study, and render its trials as
//! a compact table (`--format text`) or as JSON (`--format json`). A categorical
//! parameter renders as its label, matching what `ask`/`run` produced. Human
//! output appends exceptional observer status; JSON keeps its schema and sends
//! that status to stderr.

use atune::space::{Distribution, ParamValue};
use atune::study::{Study, StudyConfig, StudyReader};
use atune::trial::{FrozenTrial, TrialState};
use core::fmt::Write as _;
use serde_json::{Map, Value, json};

use crate::cli::{OutputFormat, StudyQuery};
use crate::common::{self, CliError, CliResult};
use crate::summary;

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
fn load_study(query: &StudyQuery) -> CliResult<StudyReader> {
    if !common::is_remote_storage_spec(&query.study) && !query.study.exists() {
        return Err(no_study_yet(query));
    }
    common::load_study_read_only(&query.study, &query.journal)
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
    let reader = load_study(query)?;
    let snapshot = reader.snapshot();
    let (best, pareto_front) = summary::canonical_ranking(reader.config(), snapshot);
    let any_complete = snapshot.view().completed().next().is_some();
    match query.format {
        OutputFormat::Text => common::write_stdout(&human_output(
            best_report(reader.config(), best.as_ref(), &pareto_front, any_complete),
            reader.consistency(),
            reader.pending_finalizations(),
        ))?,
        OutputFormat::Json => {
            let value = best.as_ref().map_or(Value::Null, trial_json);
            common::write_stdout(&format!("{}\n", serde_json::to_string_pretty(&value)?))?;
            summary::emit_observer_status(reader.consistency(), reader.pending_finalizations());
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
    let reader = load_study(query)?;
    let snapshot = reader.snapshot();
    let view = snapshot.view();
    let multi_objective = reader.config().is_multi_objective();
    let front_numbers: Vec<u64> = if multi_objective {
        let (_, pareto_front) = summary::canonical_ranking(reader.config(), snapshot);
        pareto_front
            .iter()
            .map(|trial| trial.number.get())
            .collect()
    } else {
        Vec::new()
    };
    let mut all: Vec<&FrozenTrial> = view.all().collect();
    all.sort_by_key(|trial| trial.number.get());

    match query.format {
        OutputFormat::Text => common::write_stdout(&human_output(
            trials_table(&all, multi_objective, &front_numbers),
            reader.consistency(),
            reader.pending_finalizations(),
        ))?,
        OutputFormat::Json => {
            let array = Value::Array(all.iter().map(|trial| trial_json(trial)).collect());
            common::write_stdout(&format!("{}\n", serde_json::to_string_pretty(&array)?))?;
            summary::emit_observer_status(reader.consistency(), reader.pending_finalizations());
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
    let snapshot = study.snapshot()?;
    let view = snapshot.view();
    let complete = view.completed().count();
    let pruned = view
        .all()
        .filter(|trial| trial.state == TrialState::Pruned)
        .count();
    let failed = view.failed().count();
    common::write_stdout(&format!(
        "atune run: done — {} trial(s): {complete} complete, {pruned} pruned, {failed} failed\n",
        view.len(),
    ))?;
    let (best, pareto_front) = summary::canonical_ranking(study.config(), &snapshot);
    common::write_stdout(&best_report(
        study.config(),
        best.as_ref(),
        &pareto_front,
        complete > 0,
    ))?;
    Ok(())
}

/// The human-readable best-trial block (a trailing newline, so it prints as-is).
///
/// `any_complete` tells "nothing has completed" apart from "every completed
/// trial scored NaN", which the ranking skips.
fn best_report(
    config: &StudyConfig,
    best: Option<&FrozenTrial>,
    pareto_front: &[FrozenTrial],
    any_complete: bool,
) -> String {
    let Some(trial) = best else {
        if config.is_multi_objective() {
            let mut out = format!(
                "no single best trial: this study has {} objectives (see `atune trials`)\n",
                config.directions().len()
            );
            out.push_str(&pareto_front_text(pareto_front));
            return out;
        }
        if any_complete {
            return "no best trial: no completed trial has a non-NaN objective value\n".to_owned();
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

/// The compact multi-objective answer to `best`: a canonical front, not a
/// fabricated scalar winner. The front is supplied by the hydrated snapshot,
/// already constrained and in trial-number order.
fn pareto_front_text(front: &[FrozenTrial]) -> String {
    if front.is_empty() {
        return String::new();
    }
    let least_violating = front
        .iter()
        .any(|trial| trial.declared_constraints().is_some())
        && !front.iter().any(|trial| {
            trial
                .declared_constraints()
                .is_some_and(atune::pareto::is_feasible)
        });
    let qualifier = if least_violating {
        " (least-violating; no feasible trial)"
    } else {
        ""
    };
    let mut out = format!("pareto front — {} trial(s){qualifier}:\n", front.len());
    for trial in front {
        let _ = writeln!(out, "  #{}: {}", trial.number.get(), objective_text(trial));
    }
    out
}

/// A trial's parameters, one `  name = value` line each (sorted by name).
pub(crate) fn config_block(trial: &FrozenTrial) -> String {
    let mut out = String::new();
    for (name, value) in &trial.params {
        out.push_str("  ");
        out.push_str(&common::escape_plain_text(name));
        out.push_str(" = ");
        let rendered = common::render_value(trial.distributions.get(name), value);
        out.push_str(&common::escape_plain_text(&rendered));
        out.push('\n');
    }
    out
}

/// A one-line-per-trial table, headed and column-aligned enough to read.
fn trials_table(trials: &[&FrozenTrial], multi_objective: bool, front_numbers: &[u64]) -> String {
    if trials.is_empty() {
        return "no trials yet\n".to_owned();
    }
    let header = if multi_objective {
        format!(
            "{:>5}  {:<9}  {:<14}  {:<6}  params\n",
            "#", "state", "objective", "front"
        )
    } else {
        format!("{:>5}  {:<9}  {:<14}  params\n", "#", "state", "objective")
    };
    let mut out = header;
    for trial in trials {
        // Writing into a `String` is infallible; the result is discarded.
        if multi_objective {
            let marker = if front_numbers.binary_search(&trial.number.get()).is_ok() {
                "front"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "{:>5}  {:<9}  {:<14}  {:<6}  {}",
                trial.number.get(),
                trial.state.as_str(),
                objective_cell(trial),
                marker,
                format_params(trial),
            );
        } else {
            let _ = writeln!(
                out,
                "{:>5}  {:<9}  {:<14}  {}",
                trial.number.get(),
                trial.state.as_str(),
                objective_cell(trial),
                format_params(trial),
            );
        }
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
                "{}={}",
                common::escape_plain_text(name),
                common::escape_plain_text(&common::render_value(
                    trial.distributions.get(name),
                    value,
                ))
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

/// Adds exceptional observer state to human-readable output. The normal
/// atomic/no-pending path appends nothing, preserving existing text exactly.
fn human_output(
    mut output: String,
    consistency: atune::storage::SnapshotConsistency,
    pending: &[atune::storage::OutboxRecord],
) -> String {
    output.push_str(&summary::observer_status_text(consistency, pending));
    output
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
        "state": trial.state.as_str(),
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use atune::id::{TrialId, WorkerId};
    use atune::space::{Distribution, ParamValue};
    use atune::storage::{
        Cursor, FinalizationIntent, MemStorage, OutboxEffectKey, OutboxKey, OutboxPhase,
        OutboxRecord, Scope, SnapshotConsistency, SnapshotRequest, Storage, StorageSnapshot,
        TerminalOutcome, TrialLifecycleStorage,
    };
    use atune::study::{Direction, Study, StudyConfig};
    use atune::trial::{FrozenTrial, TrialRecord, TrialState, TrialTemplate};

    use super::human_output;

    #[test]
    fn human_report_appends_best_effort_and_pending_status() {
        let key = OutboxKey::new(TrialId::new(1), WorkerId::new(7), 3);
        let pending = OutboxRecord {
            key,
            terminal: TerminalOutcome::Complete(vec![1.0]),
            phase: OutboxPhase::Effects,
            intent: FinalizationIntent::default(),
            completed_effects: vec![OutboxEffectKey::new(key, 11)],
        };

        let output = human_output(
            "best trial #1: f = 1\n".to_owned(),
            SnapshotConsistency::BestEffort,
            &[pending],
        );
        assert!(output.contains("observer: snapshot consistency: BestEffort"));
        assert!(output.contains("phase Effects"));
        assert!(output.contains("completed effects: 11"));
        assert_eq!(
            human_output(
                "best trial #1: f = 1\n".to_owned(),
                SnapshotConsistency::Atomic,
                &[],
            ),
            "best trial #1: f = 1\n",
            "the established atomic/no-pending text stays byte-stable"
        );
    }

    #[test]
    fn run_summary_uses_one_canonical_snapshot() {
        let storage = Arc::new(RunSummaryStorageSpy::new());
        let study = Study::builder()
            .storage(Arc::<RunSummaryStorageSpy>::clone(&storage))
            .create(
                StudyConfig::new("run-summary-snapshot")
                    .with_directions([Direction::Minimize, Direction::Minimize])
                    .unwrap(),
            )
            .unwrap();
        for values in [vec![1.0, 2.0], vec![2.0, 1.0]] {
            let ctx = study.ask().unwrap().unwrap();
            study.tell(ctx, values.into()).unwrap();
        }

        let before = storage.snapshot_reads();
        super::print_run_summary(&study).unwrap();
        assert_eq!(
            storage.snapshot_reads(),
            before + 1,
            "run summary must derive counts, best, and front from one canonical read epoch"
        );
    }

    /// A real lifecycle-capable backend with a spy around the canonical read
    /// seam. The wrapper delegates lifecycle ownership to `MemStorage`, so the
    /// study can execute normally while the summary's read count stays visible.
    struct RunSummaryStorageSpy {
        inner: Arc<MemStorage>,
        snapshot_reads: AtomicUsize,
    }

    impl RunSummaryStorageSpy {
        fn new() -> Self {
            Self {
                inner: Arc::new(MemStorage::new()),
                snapshot_reads: AtomicUsize::new(0),
            }
        }

        fn snapshot_reads(&self) -> usize {
            self.snapshot_reads.load(Ordering::SeqCst)
        }
    }

    impl Storage for RunSummaryStorageSpy {
        fn create_study(&self, cfg: StudyConfig) -> atune::Result<atune::id::StudyId> {
            self.inner.create_study(cfg)
        }

        fn study_config(&self, study: atune::id::StudyId) -> atune::Result<StudyConfig> {
            self.inner.study_config(study)
        }

        fn create_trial(
            &self,
            study: atune::id::StudyId,
            template: Option<TrialTemplate>,
        ) -> atune::Result<TrialRecord> {
            self.inner.create_trial(study, template)
        }

        fn try_transition(
            &self,
            trial: TrialId,
            from: TrialState,
            to: TrialState,
        ) -> atune::Result<bool> {
            self.inner.try_transition(trial, from, to)
        }

        fn write_params(
            &self,
            trial: TrialId,
            batch: &[(String, Distribution, ParamValue)],
        ) -> atune::Result<()> {
            self.inner.write_params(trial, batch)
        }

        fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> atune::Result<()> {
            self.inner.report(trial, step, values)
        }

        fn set_values(&self, trial: TrialId, values: &[f64]) -> atune::Result<()> {
            self.inner.set_values(trial, values)
        }

        fn set_error(&self, trial: TrialId, message: &str) -> atune::Result<()> {
            self.inner.set_error(trial, message)
        }

        fn heartbeat(&self, trial: TrialId, now_millis: u64) -> atune::Result<()> {
            self.inner.heartbeat(trial, now_millis)
        }

        fn put_state(&self, scope: Scope, blob: atune::storage::StateBlob) -> atune::Result<()> {
            self.inner.put_state(scope, blob)
        }

        fn get_state(&self, scope: Scope) -> atune::Result<Option<atune::storage::StateBlob>> {
            self.inner.get_state(scope)
        }

        fn read_snapshot(&self, request: &SnapshotRequest) -> atune::Result<StorageSnapshot> {
            self.snapshot_reads.fetch_add(1, Ordering::SeqCst);
            self.inner.read_snapshot(request)
        }

        fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
            self.inner.trial_lifecycle()
        }

        fn sync(
            &self,
            study: atune::id::StudyId,
            cursor: Cursor,
        ) -> atune::Result<(Vec<atune::trial::TrialDelta>, Cursor)> {
            self.inner.sync(study, cursor)
        }

        fn get_trial(&self, trial: TrialId) -> atune::Result<FrozenTrial> {
            self.inner.get_trial(trial)
        }
    }
}
