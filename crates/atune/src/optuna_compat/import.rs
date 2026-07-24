//! Optuna journal-file **import** — the reader half of `optuna-compat`.
//!
//! Replays an Optuna [`JournalStorage`] op log into any atune
//! [`Storage`](atune_core::storage::Storage).
//! Where [`export_study`](super::export_study) writes the log, this reads it: a
//! study produced by `optuna.optimize` or `study.add_trial` becomes an atune
//! study that `atune best`/`trials`/`report` — and a resumed `atune run` — can
//! use.
//!
//! **Verified against Optuna 4.9.0** (installed on the build machine; the op
//! codes, the `distribution_to_json` shapes and the state/direction integers
//! were read off its own output, not from memory). Optuna guarantees that
//! journal files "created since v3.1 remain usable in v4.0 and beyond", so the
//! wire format the importer targets is frozen upstream — the fidelity job is a
//! one-time one.
//!
//! # The two shapes of `CREATE_TRIAL` this unifies
//!
//! A journal frames one trial in one of two ways under op code `4`, and the
//! importer accepts both:
//!
//! - **the granular form** that `optuna.optimize` writes — an *empty*
//!   `CREATE_TRIAL` (study id + start time, no state or params), followed by a
//!   stream of ops keyed by `trial_id`: `SET_TRIAL_PARAM` (5),
//!   `SET_TRIAL_INTERMEDIATE_VALUE` (7), `SET_TRIAL_USER_ATTR` (8), closed by
//!   `SET_TRIAL_STATE_VALUES` (6);
//! - **the template form** that `study.add_trial` — and atune's own
//!   [`export_study`](super::export_study) — writes: a single `CREATE_TRIAL`
//!   carrying the whole trial (`state`, `value`/`values`, `distributions`,
//!   `params`, `user_attrs`, `intermediate_values`).
//!
//! The form is detected structurally: a `CREATE_TRIAL` carrying any of `state`,
//! `params` or `distributions` is the template form; otherwise it is the empty
//! granular one and is populated by the later `trial_id`-keyed ops.
//!
//! # Reconstruction uses the raw [`Storage`](atune_core::storage::Storage) seam
//!
//! Import writes through `create_trial` / `write_params` / `report` /
//! `set_values` / `set_error` / `try_transition` directly — **never** through
//! `ask`/`tell`, because `ask` re-samples parameters and would discard the ones
//! the journal recorded. Each trial is created `Waiting`, given its params and
//! intermediate curve, then walked to its terminal state through the legal
//! transitions (`Waiting → Running → Complete`/`Pruned`, or `Waiting → Failed`).
//!
//! # What cannot round-trip losslessly (reported, never silently dropped)
//!
//! Everything skipped is **counted** in the returned [`ImportReport`] with a
//! human-readable note; import never fails on a lossy entry:
//!
//! - **Timestamps are import-time.** Optuna's `datetime_start` /
//!   `datetime_complete` are not settable through the `Storage` seam
//!   (`create_trial` stamps its own clock), so an imported trial carries the
//!   time it was imported, not the time Optuna ran it.
//! - **Optuna `RUNNING`/`WAITING` trials import unfinished** (left `Waiting`
//!   with their params and any partial curve), and Optuna's paused-as-`RUNNING`
//!   convention is therefore unrecoverable — atune's own `Paused` was exported
//!   as `RUNNING` and cannot be told apart from a genuinely running trial.
//! - **Sampler/scheduler system attrs** (op 3 `SET_STUDY_SYSTEM_ATTR`, op 9
//!   `SET_TRIAL_SYSTEM_ATTR`, and any template `system_attrs`) are skipped:
//!   atune keeps that state as typed [`StateBlob`](atune_core::storage::StateBlob)s,
//!   not a pickled junk drawer, and a foreign sampler's state has no home here.
//! - **Reserved trial fields** atune exports for provenance —
//!   `atune:retries` / `atune:worker` / `atune:parent_trial_id` — have no
//!   `Storage` writer (they are reserved on [`FrozenTrial`](atune_core::trial::FrozenTrial))
//!   and are dropped, as is the multi-seed replicate fan
//!   (`atune:tune_replicates` / `atune:test_replicates`), which is a per-trial
//!   state-blob side channel out of scope for this slice.
//! - **Arbitrary Optuna user attrs** — anything the model has no field for —
//!   are dropped: atune has no free-form study or trial `user_attrs` table.
//!
//! # Non-finite floats
//!
//! Python's `json` writes the bare tokens `NaN` / `Infinity` / `-Infinity` for
//! non-finite floats (atune's own [`export`](super::export_study) does too), and
//! `serde_json` rejects them by default. The importer sanitizes those bare
//! tokens — **only outside JSON strings** — to quoted sentinels before parsing
//! and maps them back when reading a numeric field, so a diverged `NaN`/`±inf`
//! objective value survives an atune → export → import round trip verbatim.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::BufRead;

use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::Storage;
use atune_core::study::{Direction, ResourceUnit, StudyConfig};
use atune_core::trial::TrialState;
use serde_json::Value;

// Optuna `JournalOperation` op codes (verified against Optuna 4.9.0).
const OP_CREATE_STUDY: i64 = 0;
const OP_DELETE_STUDY: i64 = 1;
const OP_SET_STUDY_USER_ATTR: i64 = 2;
const OP_SET_STUDY_SYSTEM_ATTR: i64 = 3;
const OP_CREATE_TRIAL: i64 = 4;
const OP_SET_TRIAL_PARAM: i64 = 5;
const OP_SET_TRIAL_STATE_VALUES: i64 = 6;
const OP_SET_TRIAL_INTERMEDIATE_VALUE: i64 = 7;
const OP_SET_TRIAL_USER_ATTR: i64 = 8;
const OP_SET_TRIAL_SYSTEM_ATTR: i64 = 9;

// Optuna `TrialState` integers.
const STATE_COMPLETE: i64 = 1;
const STATE_PRUNED: i64 = 2;
const STATE_FAIL: i64 = 3;

// Quoted sentinels the non-finite sanitizer substitutes for the bare Python
// JSON tokens, chosen so they cannot collide with real string data.
const SENTINEL_NAN: &str = "\"@@atune_nonfinite:nan@@\"";
const SENTINEL_POS_INF: &str = "\"@@atune_nonfinite:+inf@@\"";
const SENTINEL_NEG_INF: &str = "\"@@atune_nonfinite:-inf@@\"";

/// The outcome of importing an Optuna journal.
///
/// [`studies`](Self::studies) and [`trials`](Self::trials) count what was
/// written; [`skipped`](Self::skipped_notes) records every entry that could not
/// be represented, each with its own count. Import is best-effort and total: a
/// lossy or unknown entry is counted here, never a hard error.
#[derive(Debug, Clone, Default)]
pub struct ImportReport {
    /// How many studies were created in the destination storage.
    pub studies: usize,
    /// How many trials were reconstructed across all studies.
    pub trials: usize,
    /// Skipped entries, keyed by a human-readable reason and counted.
    skipped: BTreeMap<String, usize>,
}

impl ImportReport {
    /// Records one skipped entry under `reason` (incrementing its count).
    fn note(&mut self, reason: impl Into<String>) {
        *self.skipped.entry(reason.into()).or_insert(0) += 1;
    }

    /// The total number of skipped entries, across all reasons.
    #[must_use]
    pub fn skipped_total(&self) -> usize {
        self.skipped.values().sum()
    }

    /// The skipped entries as one human-readable note per reason, each prefixed
    /// with its count (e.g. `3× trial system-attr op skipped`).
    #[must_use]
    pub fn skipped_notes(&self) -> Vec<String> {
        self.skipped
            .iter()
            .map(|(reason, count)| format!("{count}× {reason}"))
            .collect()
    }
}

/// Replays an Optuna journal op log from `reader` into `storage`.
///
/// Each line is one JSON op. The whole log is parsed first (so a study's
/// user-attr and trial ops are seen regardless of their order relative to
/// `CREATE_STUDY`), then every study is created and its trials reconstructed in
/// journal order — which gives each study contiguous, zero-based trial numbers
/// exactly as a native atune run would.
///
/// The `storage` is written through its raw [`Storage`](atune_core::storage::Storage)
/// seam. Pass any backend: `atune import` opens it from a spec string
/// (`:memory:`, a `*.atj` journal, a `*.db` database) with
/// [`open_storage`](crate::open_storage).
///
/// # Errors
///
/// [`Error::Storage`] if a line cannot be read, or if the destination backend
/// faults while a study or trial is being written. Entries that merely cannot
/// be represented in atune's model are **counted** in the returned
/// [`ImportReport`], not raised.
pub fn import_journal<R: BufRead>(reader: R, storage: &dyn Storage) -> Result<ImportReport> {
    let mut report = ImportReport::default();
    let ops = parse_ops(reader, &mut report)?;

    let mut studies: Vec<PendingStudy> = Vec::new();
    let mut trials: Vec<PendingTrial> = Vec::new();
    build_model(&ops, &mut studies, &mut trials, &mut report);

    reconstruct(storage, &studies, &trials, &mut report)?;
    Ok(report)
}

/// Reads every line, sanitizing non-finite tokens and parsing one op per line.
/// An unparseable line is counted and skipped rather than aborting the import.
fn parse_ops<R: BufRead>(reader: R, report: &mut ImportReport) -> Result<Vec<Value>> {
    let mut ops = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|err| Error::Storage(format!("reading journal: {err}")))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(&sanitize_non_finite(trimmed)) {
            Ok(value) => ops.push(value),
            Err(_) => report.note("unparseable journal line skipped".to_owned()),
        }
    }
    Ok(ops)
}

// ---------------------------------------------------------------- parse model

/// A study being reconstructed: its journal identity, config seeds and the
/// `atune:`-prefixed provenance attrs to restore.
#[derive(Debug)]
struct PendingStudy {
    name: String,
    directions: Vec<Direction>,
    user_attrs: Vec<(String, Value)>,
    deleted: bool,
}

/// A trial being reconstructed, in whichever op-4 form produced it.
#[derive(Debug)]
struct PendingTrial {
    /// The journal study this trial belongs to (0-based, creation order).
    study: usize,
    /// The Optuna `TrialState` integer, once a `SET_TRIAL_STATE_VALUES` (or a
    /// template `CREATE_TRIAL`) has supplied one. `None` = still unfinished.
    state: Option<i64>,
    /// The objective vector, once known (op 6 `values`, or template
    /// `value`/`values`).
    objective: Option<Vec<f64>>,
    params: Vec<PendingParam>,
    /// Intermediate reports, keyed by step (last write wins), so iteration is
    /// ascending by step.
    intermediates: BTreeMap<u64, f64>,
    user_attrs: Vec<(String, Value)>,
}

impl PendingTrial {
    fn new(study: usize) -> Self {
        Self {
            study,
            state: None,
            objective: None,
            params: Vec::new(),
            intermediates: BTreeMap::new(),
            user_attrs: Vec::new(),
        }
    }
}

/// One recorded parameter: its name, its parsed distribution document (the
/// stringified `distribution` field), and Optuna's float internal value.
#[derive(Debug)]
struct PendingParam {
    name: String,
    distribution: Option<Value>,
    internal: Option<f64>,
}

/// Folds the op stream into the study/trial model.
fn build_model(
    ops: &[Value],
    studies: &mut Vec<PendingStudy>,
    trials: &mut Vec<PendingTrial>,
    report: &mut ImportReport,
) {
    for op in ops {
        match op.get("op_code").and_then(Value::as_i64) {
            Some(OP_CREATE_STUDY) => {
                let name = op
                    .get("study_name")
                    .and_then(Value::as_str)
                    .unwrap_or("study")
                    .to_owned();
                let directions = parse_directions(op.get("directions"), report);
                studies.push(PendingStudy {
                    name,
                    directions,
                    user_attrs: Vec::new(),
                    deleted: false,
                });
            }
            Some(OP_DELETE_STUDY) => {
                if let Some(study) = study_index(op).and_then(|idx| studies.get_mut(idx)) {
                    study.deleted = true;
                }
                report.note("study deleted (DELETE_STUDY op) not imported".to_owned());
            }
            Some(OP_SET_STUDY_USER_ATTR) => {
                if let Some(study) = study_index(op).and_then(|idx| studies.get_mut(idx)) {
                    if let Some(attrs) = op.get("user_attr").and_then(Value::as_object) {
                        for (key, value) in attrs {
                            study.user_attrs.push((key.clone(), value.clone()));
                        }
                    }
                } else {
                    report.note(
                        "study user-attr op referencing an unknown study id skipped".to_owned(),
                    );
                }
            }
            Some(OP_SET_STUDY_SYSTEM_ATTR) => {
                report.note("study system-attr op skipped (sampler-internal)".to_owned());
            }
            Some(OP_CREATE_TRIAL) => {
                let study = study_index(op).unwrap_or(0);
                let mut trial = PendingTrial::new(study);
                if is_template_form(op) {
                    populate_template(&mut trial, op, report);
                }
                trials.push(trial);
            }
            Some(OP_SET_TRIAL_PARAM) => {
                if let Some(trial) = trial_of(op, trials) {
                    trial.params.push(param_from_op(op));
                } else {
                    report
                        .note("trial param op referencing an unknown trial id skipped".to_owned());
                }
            }
            Some(OP_SET_TRIAL_STATE_VALUES) => {
                if let Some(trial) = trial_of(op, trials) {
                    trial.state = op.get("state").and_then(Value::as_i64);
                    trial.objective = op.get("values").and_then(value_vec);
                } else {
                    report
                        .note("trial state op referencing an unknown trial id skipped".to_owned());
                }
            }
            Some(OP_SET_TRIAL_INTERMEDIATE_VALUE) => apply_intermediate_op(op, trials, report),
            Some(OP_SET_TRIAL_USER_ATTR) => {
                if let Some(trial) = trial_of(op, trials) {
                    if let Some(attrs) = op.get("user_attr").and_then(Value::as_object) {
                        for (key, value) in attrs {
                            trial.user_attrs.push((key.clone(), value.clone()));
                        }
                    }
                } else {
                    report.note(
                        "trial user-attr op referencing an unknown trial id skipped".to_owned(),
                    );
                }
            }
            Some(OP_SET_TRIAL_SYSTEM_ATTR) => {
                report.note("trial system-attr op skipped (sampler-internal)".to_owned());
            }
            Some(other) => report.note(format!("unknown op code {other} skipped")),
            None => report.note("op without an op_code skipped".to_owned()),
        }
    }
}

/// Builds a [`PendingParam`] from a `SET_TRIAL_PARAM` op's fields.
fn param_from_op(op: &Value) -> PendingParam {
    PendingParam {
        name: op
            .get("param_name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        distribution: op
            .get("distribution")
            .and_then(Value::as_str)
            .and_then(parse_distribution_doc),
        internal: op.get("param_value_internal").and_then(tolerant_f64),
    }
}

/// Applies a `SET_TRIAL_INTERMEDIATE_VALUE` op, counting an unknown trial id or
/// an unparseable step/value rather than dropping the op silently.
fn apply_intermediate_op(op: &Value, trials: &mut [PendingTrial], report: &mut ImportReport) {
    let parsed = (
        op.get("step").and_then(Value::as_u64),
        op.get("intermediate_value").and_then(tolerant_f64),
    );
    if let Some(trial) = trial_of(op, trials) {
        if let (Some(step), Some(value)) = parsed {
            trial.intermediates.insert(step, value);
        } else {
            report.note("intermediate value op with an unparseable step/value skipped".to_owned());
        }
    } else {
        report.note("intermediate value op referencing an unknown trial id skipped".to_owned());
    }
}

/// Fills a template-form `CREATE_TRIAL` (the whole trial in one op).
fn populate_template(trial: &mut PendingTrial, op: &Value, report: &mut ImportReport) {
    trial.state = op.get("state").and_then(Value::as_i64);
    // Template objective: `values` (multi-objective) wins, else `value`.
    trial.objective = op
        .get("values")
        .and_then(value_vec)
        .or_else(|| op.get("value").and_then(tolerant_f64).map(|v| vec![v]));

    let distributions = op.get("distributions").and_then(Value::as_object);
    if let Some(params) = op.get("params").and_then(Value::as_object) {
        for (name, internal) in params {
            let distribution = distributions
                .and_then(|d| d.get(name))
                .and_then(Value::as_str)
                .and_then(parse_distribution_doc);
            trial.params.push(PendingParam {
                name: name.clone(),
                distribution,
                internal: tolerant_f64(internal),
            });
        }
    }
    if let Some(intermediates) = op.get("intermediate_values").and_then(Value::as_object) {
        for (step, value) in intermediates {
            if let (Ok(step), Some(value)) = (step.parse::<u64>(), tolerant_f64(value)) {
                trial.intermediates.insert(step, value);
            } else {
                report.note(
                    "template intermediate value with an unparseable step/value skipped".to_owned(),
                );
            }
        }
    }
    if let Some(attrs) = op.get("user_attrs").and_then(Value::as_object) {
        for (key, value) in attrs {
            trial.user_attrs.push((key.clone(), value.clone()));
        }
    }
    if let Some(system) = op.get("system_attrs").and_then(Value::as_object)
        && !system.is_empty()
    {
        report.note("trial system-attr (template) skipped (sampler-internal)".to_owned());
    }
}

/// `true` if a `CREATE_TRIAL` carries the whole trial (template form).
fn is_template_form(op: &Value) -> bool {
    op.get("state").is_some() || op.get("params").is_some() || op.get("distributions").is_some()
}

/// The journal `study_id` of an op as a `Vec` index, if present and in range.
fn study_index(op: &Value) -> Option<usize> {
    usize::try_from(op.get("study_id").and_then(Value::as_i64)?).ok()
}

/// The `PendingTrial` an op's `trial_id` refers to (the global, 0-based id).
fn trial_of<'a>(op: &Value, trials: &'a mut [PendingTrial]) -> Option<&'a mut PendingTrial> {
    let id = usize::try_from(op.get("trial_id").and_then(Value::as_i64)?).ok()?;
    trials.get_mut(id)
}

/// Maps Optuna's `directions` array to atune directions (1 → Minimize,
/// 2 → Maximize). An empty or unknown list falls back to a single minimizing
/// objective, counted.
fn parse_directions(value: Option<&Value>, report: &mut ImportReport) -> Vec<Direction> {
    let mut directions = Vec::new();
    if let Some(array) = value.and_then(Value::as_array) {
        for entry in array {
            match entry.as_i64() {
                Some(2) => directions.push(Direction::Maximize),
                Some(1) => directions.push(Direction::Minimize),
                other => {
                    report.note(format!(
                        "unknown study direction {other:?} treated as minimize"
                    ));
                    directions.push(Direction::Minimize);
                }
            }
        }
    }
    if directions.is_empty() {
        report.note("study with no directions defaulted to a single minimize".to_owned());
        directions.push(Direction::Minimize);
    }
    directions
}

// -------------------------------------------------------------- reconstruction

/// Creates every study and reconstructs every trial into `storage`.
fn reconstruct(
    storage: &dyn Storage,
    studies: &[PendingStudy],
    trials: &[PendingTrial],
    report: &mut ImportReport,
) -> Result<()> {
    let mut ids: Vec<Option<StudyId>> = Vec::with_capacity(studies.len());
    for study in studies {
        if study.deleted {
            ids.push(None);
            continue;
        }
        let config = build_config(study, report);
        let id = storage.create_study(config)?;
        ids.push(Some(id));
        report.studies += 1;
    }

    for trial in trials {
        let Some(&Some(study)) = ids.get(trial.study) else {
            report.note("trial referencing an unknown or deleted study skipped".to_owned());
            continue;
        };
        let directions = studies
            .get(trial.study)
            .map_or(1, |study| study.directions.len());
        reconstruct_trial(storage, study, trial, directions, report)?;
        report.trials += 1;
    }
    Ok(())
}

/// Builds a [`StudyConfig`], restoring atune's own provenance study attrs
/// (`atune:seed` / `resource_unit` / `metric_names` / `seed_protocol`) when the
/// journal carries them, and counting everything else.
fn build_config(study: &PendingStudy, report: &mut ImportReport) -> StudyConfig {
    let mut config = StudyConfig::new(study.name.clone())
        .with_directions(study.directions.iter().copied())
        .unwrap_or_else(|_| StudyConfig::new(study.name.clone()));
    let mut metric_names: Option<Vec<String>> = None;

    for (key, value) in &study.user_attrs {
        match key.as_str() {
            // Provenance the round trip re-derives; dropped silently.
            "atune:exported_by" => {}
            "atune:seed" => match value.as_str().and_then(|s| s.parse::<u64>().ok()) {
                Some(seed) => config = config.with_seed(seed),
                None => report.note("study attr `atune:seed` unparseable; default kept".to_owned()),
            },
            "atune:resource_unit" => match value.as_str() {
                Some(label) => config = config.with_resource_unit(resource_unit(label)),
                None => report
                    .note("study attr `atune:resource_unit` not a string; default kept".to_owned()),
            },
            "atune:metric_names" => match value.as_array() {
                Some(array) => {
                    match array
                        .iter()
                        .map(|v| v.as_str().map(str::to_owned))
                        .collect::<Option<Vec<String>>>()
                    {
                        Some(names) => metric_names = Some(names),
                        None => report.note(
                            "study attr `atune:metric_names` has a non-string entry; dropped"
                                .to_owned(),
                        ),
                    }
                }
                None => {
                    report.note("study attr `atune:metric_names` not an array; dropped".to_owned());
                }
            },
            "atune:seed_protocol" => match parse_seed_protocol(value) {
                Some(protocol) => config = config.with_seed_protocol(protocol),
                None => report
                    .note("study attr `atune:seed_protocol` unparseable; default kept".to_owned()),
            },
            other if other.starts_with("atune:") => {
                report.note(format!("study attr `{other}` not restorable; dropped"));
            }
            _ => report.note("study user-attr not representable in atune; dropped".to_owned()),
        }
    }

    if let Some(names) = metric_names {
        match config.clone().with_metric_names(names) {
            Ok(updated) => config = updated,
            Err(_) => report
                .note("study attr `atune:metric_names` count != directions; dropped".to_owned()),
        }
    }
    config
}

/// The [`ResourceUnit`] a stored label denotes (the inverse of its `label()`).
fn resource_unit(label: &str) -> ResourceUnit {
    match label {
        "steps" => ResourceUnit::Steps,
        "episodes" => ResourceUnit::Episodes,
        "walltime_ms" => ResourceUnit::Walltime,
        other => ResourceUnit::Custom(other.to_owned()),
    }
}

/// Parses a `atune:seed_protocol` object (the shape `export` writes) back into a
/// [`SeedProtocol`]. `None` if it is not an object.
fn parse_seed_protocol(value: &Value) -> Option<SeedProtocol> {
    let object = value.as_object()?;
    let mut protocol = SeedProtocol::new();
    if let Some(tune) = object.get("tune_seeds").and_then(Value::as_u64) {
        protocol = protocol.with_tune_seeds(u32::try_from(tune).unwrap_or(u32::MAX));
    }
    if let Some(test) = object.get("test_seeds").and_then(Value::as_u64) {
        protocol = protocol.with_test_seeds(u32::try_from(test).unwrap_or(u32::MAX));
    }
    if let Some(pairing) = object.get("pairing").and_then(Value::as_str) {
        protocol = protocol.with_pairing(match pairing {
            "independent" => Pairing::Independent,
            _ => Pairing::Paired,
        });
    }
    if let Some(aggregate) = object.get("aggregate").and_then(Value::as_str) {
        protocol = protocol.with_aggregate(parse_aggregate(aggregate)?);
    }
    Some(protocol)
}

/// Parses an aggregate label (the inverse of `export`'s `aggregate_label`).
fn parse_aggregate(label: &str) -> Option<Aggregate> {
    match label {
        "mean" => Some(Aggregate::Mean),
        "median" => Some(Aggregate::Median),
        "iqm" => Some(Aggregate::Iqm),
        other => {
            let lambda = other
                .strip_prefix("mean_minus_std(")?
                .strip_suffix(')')?
                .parse::<f64>()
                .ok()?;
            Some(Aggregate::MeanMinusStd(lambda))
        }
    }
}

/// Creates one trial, writes its params and curve, and walks it to its terminal
/// state through the legal transitions.
fn reconstruct_trial(
    storage: &dyn Storage,
    study: StudyId,
    trial: &PendingTrial,
    directions: usize,
    report: &mut ImportReport,
) -> Result<()> {
    let id = storage.create_trial(study, None)?.id;

    let batch: Vec<(String, Distribution, ParamValue)> = trial
        .params
        .iter()
        .filter_map(|param| build_param(param, report).map(|(d, v)| (param.name.clone(), d, v)))
        .collect();
    if !batch.is_empty()
        && let Err(err) = storage.write_params(id, &batch)
    {
        report.note(format!(
            "params rejected by storage ({err}); dropped for a trial"
        ));
    }

    for (&step, &value) in &trial.intermediates {
        soft(
            storage.report(id, step, &[value]),
            report,
            "intermediate report",
        );
    }

    let error = trial_error(trial, report);
    match trial.state {
        Some(STATE_COMPLETE) => finish_with_value(storage, id, trial, directions, report, false),
        Some(STATE_PRUNED) => finish_with_value(storage, id, trial, directions, report, true),
        Some(STATE_FAIL) => finish_failed(storage, id, error.as_deref(), report),
        Some(other) => {
            report.note(format!(
                "trial state {other} imported unfinished (left waiting)"
            ));
        }
        // RUNNING (0) / WAITING (4) / no state: leave the created trial waiting.
        None => {}
    }
    Ok(())
}

/// Extracts a trial's `atune:error` (used only when it failed) and counts the
/// rest of its `user_attrs` that atune cannot store.
fn trial_error(trial: &PendingTrial, report: &mut ImportReport) -> Option<String> {
    let mut error = None;
    for (key, value) in &trial.user_attrs {
        match key.as_str() {
            "atune:error" => error = value.as_str().map(str::to_owned),
            // Provenance the round trip re-derives; dropped silently.
            "atune:trial_id" | "atune:aggregate" | "atune:exported_by" => {}
            "atune:retries" | "atune:worker" | "atune:parent_trial_id" => {
                report.note(format!(
                    "trial attr `{key}` is reserved and has no storage writer; dropped"
                ));
            }
            "atune:tune_replicates" | "atune:test_replicates" => {
                report.note(format!(
                    "trial attr `{key}` (multi-seed side-channel) out of scope; dropped"
                ));
            }
            other if other.starts_with("atune:") => {
                report.note(format!("trial attr `{other}` not restorable; dropped"));
            }
            _ => report.note("trial user-attr not representable in atune; dropped".to_owned()),
        }
    }
    error
}

/// Finishes a `Complete` or `Pruned` trial: set its objective values (for a
/// pruned trial only when the journal carried them — otherwise the last
/// intermediate is its value), then transition through `Running`.
fn finish_with_value(
    storage: &dyn Storage,
    id: TrialId,
    trial: &PendingTrial,
    directions: usize,
    report: &mut ImportReport,
    pruned: bool,
) {
    match arity_checked(trial.objective.as_deref(), directions) {
        Some(values) => soft(storage.set_values(id, values), report, "set_values"),
        None if !pruned => {
            report.note(
                "complete trial had no objective of the right arity; no value set".to_owned(),
            );
        }
        None => {}
    }
    let terminal = if pruned {
        TrialState::Pruned
    } else {
        TrialState::Complete
    };
    step(
        storage,
        id,
        TrialState::Waiting,
        TrialState::Running,
        report,
    );
    step(storage, id, TrialState::Running, terminal, report);
}

/// Finishes a failed trial: record its error first (finished trials are
/// immutable), then transition `Waiting → Failed` directly.
fn finish_failed(
    storage: &dyn Storage,
    id: TrialId,
    error: Option<&str>,
    report: &mut ImportReport,
) {
    if let Some(message) = error {
        soft(storage.set_error(id, message), report, "set_error");
    }
    step(storage, id, TrialState::Waiting, TrialState::Failed, report);
}

/// `values` if it is present and its length matches the study's objective
/// count; otherwise `None`.
fn arity_checked(values: Option<&[f64]>, directions: usize) -> Option<&[f64]> {
    values.filter(|values| values.len() == directions)
}

/// Runs one state transition, counting a lost race or a fault rather than
/// aborting the import.
fn step(
    storage: &dyn Storage,
    id: TrialId,
    from: TrialState,
    to: TrialState,
    report: &mut ImportReport,
) {
    match storage.try_transition(id, from, to) {
        Ok(true) => {}
        Ok(false) => report.note(format!(
            "transition {from:?}->{to:?} was rejected during import"
        )),
        Err(err) => report.note(format!(
            "transition {from:?}->{to:?} failed during import ({err})"
        )),
    }
}

/// Counts a soft storage failure (`what`) without aborting the import.
fn soft(result: Result<()>, report: &mut ImportReport, what: &str) {
    if let Err(err) = result {
        report.note(format!("{what} failed during import ({err})"));
    }
}

// -------------------------------------------------------------- value mapping

/// Builds a `(Distribution, ParamValue)` for one recorded param, or counts and
/// drops it. Reads distribution attributes **by name**, never by position (Float
/// and Int key orders differ in Optuna's output).
fn build_param(
    param: &PendingParam,
    report: &mut ImportReport,
) -> Option<(Distribution, ParamValue)> {
    let Some(distribution) = &param.distribution else {
        report.note(format!(
            "param `{}` has an unparseable distribution; dropped",
            param.name
        ));
        return None;
    };
    let Some(internal) = param.internal else {
        report.note(format!(
            "param `{}` has no internal value; dropped",
            param.name
        ));
        return None;
    };
    match map_distribution(distribution, internal) {
        Ok(pair) => Some(pair),
        Err(reason) => {
            report.note(format!("param `{}`: {reason}; dropped", param.name));
            None
        }
    }
}

/// The core distribution/value mapping (Optuna → atune).
fn map_distribution(
    distribution: &Value,
    internal: f64,
) -> core::result::Result<(Distribution, ParamValue), String> {
    let name = distribution
        .get("name")
        .and_then(Value::as_str)
        .ok_or("distribution has no name")?;
    let attributes = distribution
        .get("attributes")
        .and_then(Value::as_object)
        .ok_or("distribution has no attributes")?;
    let attr = |key: &str| attributes.get(key);

    match name {
        "FloatDistribution" => {
            let low = attr("low")
                .and_then(tolerant_f64)
                .ok_or("float low missing")?;
            let high = attr("high")
                .and_then(tolerant_f64)
                .ok_or("float high missing")?;
            let log = attr("log").and_then(Value::as_bool).unwrap_or(false);
            let step = match attr("step") {
                None | Some(Value::Null) => None,
                Some(value) => Some(tolerant_f64(value).ok_or("float step not a number")?),
            };
            let dist = Distribution::new_float(low, high, log, step).map_err(|e| e.to_string())?;
            Ok((dist, ParamValue::F64(internal)))
        }
        "IntDistribution" => {
            let low = attr("low")
                .and_then(tolerant_i64)
                .ok_or("int low missing")?;
            let high = attr("high")
                .and_then(tolerant_i64)
                .ok_or("int high missing")?;
            let log = attr("log").and_then(Value::as_bool).unwrap_or(false);
            let step = attr("step").and_then(tolerant_i64).unwrap_or(1);
            let dist = Distribution::new_int(low, high, log, step).map_err(|e| e.to_string())?;
            Ok((dist, ParamValue::I64(round_to_i64(internal))))
        }
        "CategoricalDistribution" => {
            let choices = attr("choices")
                .and_then(Value::as_array)
                .ok_or("categorical has no choices")?;
            if is_boolean_choices(choices) {
                Ok((
                    Distribution::Bool,
                    ParamValue::Bool(round_to_i64(internal) != 0),
                ))
            } else {
                let labels = choices
                    .iter()
                    .map(scalar_label)
                    .collect::<core::result::Result<Vec<String>, String>>()?;
                let dist = Distribution::cat_labels(labels).map_err(|e| e.to_string())?;
                Ok((dist, ParamValue::Cat(round_to_u32(internal))))
            }
        }
        other => Err(format!("unsupported distribution `{other}`")),
    }
}

/// `true` if the choices are exactly the two JSON booleans `[false, true]` — the
/// idiomatic form atune's `Bool` exports as.
fn is_boolean_choices(choices: &[Value]) -> bool {
    matches!(choices, [Value::Bool(false), Value::Bool(true)])
}

/// A categorical choice as an atune label. atune categoricals are by label
/// so a JSON scalar maps to its text; a
/// non-scalar choice (array/object) is refused, naming why.
fn scalar_label(choice: &Value) -> core::result::Result<String, String> {
    match choice {
        Value::String(s) => Ok(s.clone()),
        Value::Bool(b) => Ok(b.to_string()),
        Value::Number(n) => Ok(n.to_string()),
        Value::Null => Ok("None".to_owned()),
        Value::Array(_) | Value::Object(_) => {
            Err("categorical choice is not a scalar (atune categoricals are by label)".to_owned())
        }
    }
}

// -------------------------------------------------------------- scalar helpers

/// A numeric field, tolerating both JSON numbers and the non-finite sentinels.
fn tolerant_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => match text.as_str() {
            "@@atune_nonfinite:nan@@" => Some(f64::NAN),
            "@@atune_nonfinite:+inf@@" => Some(f64::INFINITY),
            "@@atune_nonfinite:-inf@@" => Some(f64::NEG_INFINITY),
            _ => None,
        },
        _ => None,
    }
}

/// An integer field, accepting a JSON integer or a whole-valued JSON float
/// (Optuna writes int bounds as integers, but a hand-edited journal may not).
fn tolerant_i64(value: &Value) -> Option<i64> {
    value.as_i64().or_else(|| value.as_f64().map(round_to_i64))
}

/// A JSON array of numbers (tolerating the non-finite sentinels) as a `Vec`.
/// `None` if it is not an array, or an entry is not a number.
fn value_vec(value: &Value) -> Option<Vec<f64>> {
    value
        .as_array()?
        .iter()
        .map(tolerant_f64)
        .collect::<Option<Vec<f64>>>()
}

/// Parses a stringified distribution document (the `distribution` field), itself
/// sanitized for non-finite tokens for robustness.
fn parse_distribution_doc(text: &str) -> Option<Value> {
    serde_json::from_str(&sanitize_non_finite(text)).ok()
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Optuna stores a param as a float internal repr; `as` saturates and maps NaN to 0, \
              the total behaviour that mirrors `internal_repr` on the export side"
)]
fn round_to_i64(value: f64) -> i64 {
    value.round() as i64
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a categorical index is a small non-negative integer; `as` saturates an out-of-range \
              float to a clamped index rather than panicking"
)]
fn round_to_u32(value: f64) -> u32 {
    value.round() as u32
}

// ------------------------------------------------------------- non-finite scan

/// Replaces the bare Python-JSON tokens `NaN` / `Infinity` / `-Infinity` with
/// quoted sentinels, **only outside JSON strings**, so `serde_json` (which
/// rejects the bare tokens) can parse the line. Lines with no such token are
/// borrowed unchanged.
fn sanitize_non_finite(line: &str) -> Cow<'_, str> {
    if !line.contains("Infinity") && !line.contains("NaN") {
        return Cow::Borrowed(line);
    }
    let bytes = line.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len() + 16);
    let mut i = 0;
    let mut in_string = false;
    let mut escaped = false;
    while i < bytes.len() {
        let byte = bytes[i];
        if in_string {
            out.push(byte);
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if byte == b'"' {
            in_string = true;
            out.push(byte);
            i += 1;
            continue;
        }
        // Match longest first: `-Infinity` before `Infinity`.
        if let Some((len, sentinel)) = match_non_finite(&bytes[i..]) {
            out.extend_from_slice(sentinel.as_bytes());
            i += len;
        } else {
            out.push(byte);
            i += 1;
        }
    }
    // Every out byte is either a copied UTF-8 byte or ASCII sentinel text, so
    // the result is valid UTF-8; the fallback keeps the function total.
    Cow::Owned(String::from_utf8(out).unwrap_or_else(|_| line.to_owned()))
}

/// If `rest` begins with a bare non-finite token, the token's byte length and
/// the quoted sentinel that replaces it.
fn match_non_finite(rest: &[u8]) -> Option<(usize, &'static str)> {
    if rest.starts_with(b"-Infinity") {
        Some((9, SENTINEL_NEG_INF))
    } else if rest.starts_with(b"Infinity") {
        Some((8, SENTINEL_POS_INF))
    } else if rest.starts_with(b"NaN") {
        Some((3, SENTINEL_NAN))
    } else {
        None
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod tests {
    use super::{import_journal, sanitize_non_finite};
    use atune_core::space::{Distribution, ParamValue};
    use atune_core::storage::{MemStorage, Storage};
    use atune_core::study::Direction;
    use atune_core::trial::TrialState;
    use std::io::Cursor;

    /// Imports a journal string into a fresh `MemStorage`, returning it plus the
    /// report.
    fn import(text: &str) -> (MemStorage, super::ImportReport) {
        let storage = MemStorage::new();
        let report = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();
        (storage, report)
    }

    #[test]
    fn sanitizer_only_touches_tokens_outside_strings() {
        // Bare tokens as values are rewritten; the same words inside a string
        // are left alone.
        let line = r#"{"v":Infinity,"w":-Infinity,"x":NaN,"note":"Infinity NaN"}"#;
        let out = sanitize_non_finite(line);
        assert!(
            out.contains(r#""note":"Infinity NaN""#),
            "string untouched: {out}"
        );
        let value: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["v"], "@@atune_nonfinite:+inf@@");
        assert_eq!(value["w"], "@@atune_nonfinite:-inf@@");
        assert_eq!(value["x"], "@@atune_nonfinite:nan@@");
        // A line with no token is borrowed unchanged.
        assert!(matches!(
            sanitize_non_finite(r#"{"a":1.0}"#),
            std::borrow::Cow::Borrowed(_)
        ));
        // A negative number is not mistaken for `-Infinity`.
        let neg = sanitize_non_finite(r#"{"a":-3.5,"b":Infinity}"#);
        let value: serde_json::Value = serde_json::from_str(&neg).unwrap();
        assert_eq!(value["a"], -3.5);
        assert_eq!(value["b"], "@@atune_nonfinite:+inf@@");
    }

    #[test]
    fn imports_a_granular_optimize_trial() {
        // One study, one empty CREATE_TRIAL then the trial_id-keyed stream.
        let text = concat!(
            r#"{"op_code":0,"study_name":"g","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"datetime_start":"2026-01-01T00:00:00.000000"}"#,
            "\n",
            r#"{"op_code":5,"trial_id":0,"param_name":"opt","param_value_internal":2,"distribution":"{\"name\": \"CategoricalDistribution\", \"attributes\": {\"choices\": [\"adam\", \"sgd\", \"rmsprop\"]}}"}"#,
            "\n",
            r#"{"op_code":7,"trial_id":0,"step":0,"intermediate_value":0.5}"#,
            "\n",
            r#"{"op_code":6,"trial_id":0,"state":1,"values":[0.25]}"#,
            "\n",
        );
        let (storage, report) = import(text);
        assert_eq!(report.studies, 1);
        assert_eq!(report.trials, 1);

        let config = storage
            .study_config(atune_core::id::StudyId::new(0))
            .unwrap();
        assert_eq!(config.name(), "g");
        assert_eq!(config.directions(), [Direction::Minimize]);

        let trial = storage.get_trial(atune_core::id::TrialId::new(0)).unwrap();
        assert_eq!(trial.state, TrialState::Complete);
        assert_eq!(trial.single_objective_value(), Some(0.25));
        // Categorical resolved to the right index (2 = "rmsprop").
        assert_eq!(trial.params.get("opt"), Some(&ParamValue::Cat(2)));
        assert!(matches!(
            trial.distributions.get("opt"),
            Some(Distribution::Cat { .. })
        ));
        assert_eq!(trial.intermediates, vec![(0, vec![0.5])]);
    }

    #[test]
    fn maps_int_bool_and_float_distributions() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"m","directions":[2]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":0.9,"values":null,"distributions":{"units":"{\"name\": \"IntDistribution\", \"attributes\": {\"log\": true, \"step\": 1, \"low\": 1, \"high\": 512}}","norm":"{\"name\": \"CategoricalDistribution\", \"attributes\": {\"choices\": [false, true]}}"},"params":{"units":8,"norm":1},"user_attrs":{},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
        );
        let (storage, _report) = import(text);
        let trial = storage.get_trial(atune_core::id::TrialId::new(0)).unwrap();
        assert_eq!(trial.params.get("units"), Some(&ParamValue::I64(8)));
        assert!(matches!(
            trial.distributions.get("units"),
            Some(Distribution::Int { log: true, .. })
        ));
        assert_eq!(trial.params.get("norm"), Some(&ParamValue::Bool(true)));
        assert!(matches!(
            trial.distributions.get("norm"),
            Some(Distribution::Bool)
        ));
    }

    #[test]
    fn non_finite_value_survives() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"nf","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":Infinity,"values":null,"distributions":{},"params":{},"user_attrs":{},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
        );
        let (storage, _report) = import(text);
        let trial = storage.get_trial(atune_core::id::TrialId::new(0)).unwrap();
        assert_eq!(trial.state, TrialState::Complete);
        assert_eq!(trial.single_objective_value(), Some(f64::INFINITY));
    }

    #[test]
    fn failed_trial_keeps_its_error_and_system_attrs_are_counted() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"f","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"datetime_start":"x"}"#,
            "\n",
            r#"{"op_code":9,"trial_id":0,"system_attr":{"sampler:x":1}}"#,
            "\n",
            r#"{"op_code":8,"trial_id":0,"user_attr":{"atune:error":"boom"}}"#,
            "\n",
            r#"{"op_code":6,"trial_id":0,"state":3,"values":null}"#,
            "\n",
        );
        let (storage, report) = import(text);
        let trial = storage.get_trial(atune_core::id::TrialId::new(0)).unwrap();
        assert_eq!(trial.state, TrialState::Failed);
        assert_eq!(trial.error.as_deref(), Some("boom"));
        assert!(
            report.skipped_total() >= 1,
            "the op-9 system attr is counted"
        );
    }

    #[test]
    fn pruned_trial_takes_the_recorded_value() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"p","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"datetime_start":"x"}"#,
            "\n",
            r#"{"op_code":7,"trial_id":0,"step":0,"intermediate_value":0.9}"#,
            "\n",
            r#"{"op_code":7,"trial_id":0,"step":1,"intermediate_value":0.55}"#,
            "\n",
            r#"{"op_code":6,"trial_id":0,"state":2,"values":[0.55]}"#,
            "\n",
        );
        let (storage, _report) = import(text);
        let trial = storage.get_trial(atune_core::id::TrialId::new(0)).unwrap();
        assert_eq!(trial.state, TrialState::Pruned);
        assert_eq!(trial.single_objective_value(), Some(0.55));
    }

    #[test]
    fn multi_objective_directions_and_values() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"mo","directions":[1,2]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"datetime_start":"x"}"#,
            "\n",
            r#"{"op_code":6,"trial_id":0,"state":1,"values":[1.5,2.5]}"#,
            "\n",
        );
        let (storage, report) = import(text);
        assert_eq!(report.trials, 1);
        let config = storage
            .study_config(atune_core::id::StudyId::new(0))
            .unwrap();
        assert_eq!(
            config.directions(),
            [Direction::Minimize, Direction::Maximize]
        );
        let trial = storage.get_trial(atune_core::id::TrialId::new(0)).unwrap();
        assert_eq!(trial.objective_value(), Some(&[1.5, 2.5][..]));
    }
}
