//! Optuna journal-file **import** — the reader half of `optuna-compat`.
//!
//! Replays an Optuna [`JournalStorage`] op log into any atune
//! [`Storage`](atune_core::storage::Storage).
//! Where [`export_study`](super::export_study) writes the log, this reads it: a
//! study produced by `optuna.optimize` or `study.add_trial` becomes an atune
//! study that `atune best`/`trials`/`report` — and a resumed `atune run` — can
//! use.
//!
//! Verified against Optuna 5.0.0 and rustuna 0.1.1 journal fixtures.
//! Constraint vectors use system attr `constraints`; named `constraints:<key>`
//! entries override matching list indices, as in Optuna 5. Numeric keys (ASCII
//! unsigned decimals of any length) sort by value, with lexical ties; remaining
//! keys sort lexically after them. Every non-empty constraint declaration in a
//! study must have the same key set. The old user attr `atune:constraints` is a
//! read alias, used only when no system constraints are declared.
//! rustuna's `*_attr_str` maps retain user strings and parse decimal constraints;
//! their companion dummy attrs are ignored. Op 10 `DISCARD_TRIALS` is validated,
//! skipped and counted, keeping trials visible like Optuna 5/default rustuna.
//! Empty parameter names return typed `Error::Incompatible` before publication.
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
//! # Reconstruction uses the atomic import capability
//!
//! Import never assembles a trial from partially successful raw CRUD calls.
//! It first stages and semantically validates the complete source model, then
//! submits one [`ImportBatch`](atune_core::storage::ImportBatch) to
//! [`AtomicImportStorage`](atune_core::storage::AtomicImportStorage). The
//! backend owns the one-commit publication boundary; a backend without that
//! capability is rejected as unsupported.
//!
//! # What cannot round-trip losslessly
//!
//! Typed semantic incompatibilities are counted in the returned
//! [`ImportReport`] with a human-readable note. Malformed source data and
//! backend failures abort the import; they are never converted into a lossy
//! success.
//!
//! - **Timestamps are import-time.** Optuna's `datetime_start` /
//!   `datetime_complete` are not settable through the `Storage` seam
//!   (`create_trial` stamps its own clock), so an imported trial carries the
//!   time it was imported, not the time Optuna ran it.
//! - **Optuna `RUNNING`/`WAITING` trials import unfinished** (left `Paused`
//!   with their params and any partial curve). Pausing is the lifecycle-safe
//!   representation: it never leaves an importer-owned `Running` lease.
//!   Optuna's paused-as-`RUNNING` convention is therefore unrecoverable —
//!   atune's own `Paused` was exported as `RUNNING` and cannot be told apart
//!   from a genuinely running trial.
//! - **Sampler/scheduler system attrs** (op 3 `SET_STUDY_SYSTEM_ATTR`, op 9
//!   `SET_TRIAL_SYSTEM_ATTR`, and template `system_attrs`) are skipped apart
//!   from trial constraints:
//!   atune keeps that state as typed [`StateBlob`](atune_core::storage::StateBlob)s,
//!   not a pickled junk drawer, and a foreign sampler's state has no home here.
//! - **Reserved trial fields** atune exports for provenance —
//!   `atune:retries` / `atune:worker` / `atune:parent_trial_id` — have no
//!   `Storage` writer (they are reserved on [`FrozenTrial`](atune_core::trial::FrozenTrial))
//!   and are dropped, as is the multi-seed replicate fan
//!   (`atune:tune_replicates` / `atune:test_replicates`), which is a per-trial
//!   state-blob side channel out of scope for this import. Constraint vectors
//!   (system attrs or the legacy `atune:constraints` alias) restore typed state.
//! - **User attrs** round-trip as portable JSON at study and trial scope.
//!   `atune:` is reserved for bridge-generated provenance; known keys are
//!   interpreted as above and unknown reserved keys are reported as semantic
//!   incompatibilities rather than admitted into user metadata.
//!
//! # Non-finite floats
//!
//! Python's `json` writes the bare tokens `NaN` / `Infinity` / `-Infinity` for
//! non-finite floats (atune's own [`export`](super::export_study) does too), and
//! `serde_json` rejects them by default. The importer sanitizes those bare
//! tokens — **only outside JSON strings** — to quoted sentinels before parsing
//! and maps them back when reading a numeric field, so a diverged `NaN`/`±inf`
//! objective value survives an atune → export → import round trip verbatim.
use std::collections::BTreeMap;
use std::io::BufRead;

use atune_core::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{
    ImportBatch, ImportBatchResult, ImportOutcome as BatchOutcome, ImportStudy, ImportTrial,
    ImportTrialOutcome, Storage,
};
use atune_core::study::{ResourceUnit, StudyConfig};
use serde_json::Value;

mod constraints;
mod input;
mod model;

use constraints::{
    effective_constraints, parse_constraints, source_constraint_width, validate_constraint_keys,
    validate_constraint_widths,
};
use input::{parse_ops, preflight_json_entries, sanitize_non_finite_limited};
use model::{
    ModelAdmission, PendingModel, PendingParam, PendingStudy, PendingTrial, build_model_op,
};

// Optuna `TrialState` integers.
const STATE_COMPLETE: i64 = 1;
const STATE_PRUNED: i64 = 2;
const STATE_FAIL: i64 = 3;

/// The default maximum number of source bytes admitted by an Optuna import.
pub const DEFAULT_IMPORT_MAX_SOURCE_BYTES: usize = 64 * 1024 * 1024;
/// The default maximum content bytes admitted for one JSONL line.
pub const DEFAULT_IMPORT_MAX_LINE_BYTES: usize = 64 * 1024 * 1024;
/// The default maximum number of decoded JSON operations.
pub const DEFAULT_IMPORT_MAX_OPERATIONS: usize = 1_048_576;
/// The default maximum number of entries retained in the pending model.
pub const DEFAULT_IMPORT_MAX_MODEL_ENTRIES: usize = 1_048_576;

const IMPORT_SOURCE_BYTES_RESOURCE: &str = "Optuna import source bytes";
const IMPORT_LINE_BYTES_RESOURCE: &str = "Optuna import line bytes";
const IMPORT_OPERATIONS_RESOURCE: &str = "Optuna import operations";
const IMPORT_MODEL_ENTRIES_RESOURCE: &str = "Optuna import model entries";
const IMPORT_MODEL_BYTES_RESOURCE: &str = "Optuna import model bytes";

/// Finite admission limits for an Optuna journal import.
///
/// The defaults are deliberately finite. Larger finite values may be selected
/// for a trusted source, but zero and `usize::MAX` are rejected when the import
/// starts; there is no unchecked or unlimited sentinel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImportOptions {
    source_bytes: usize,
    line_bytes: usize,
    operations: usize,
    model_entries: usize,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl ImportOptions {
    /// Creates options with the finite default admission limits.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            source_bytes: DEFAULT_IMPORT_MAX_SOURCE_BYTES,
            line_bytes: DEFAULT_IMPORT_MAX_LINE_BYTES,
            operations: DEFAULT_IMPORT_MAX_OPERATIONS,
            model_entries: DEFAULT_IMPORT_MAX_MODEL_ENTRIES,
        }
    }

    /// Sets the cumulative source-byte limit.
    #[must_use]
    pub const fn max_source_bytes(mut self, limit: usize) -> Self {
        self.source_bytes = limit;
        self
    }

    /// Sets the per-line content-byte limit.
    #[must_use]
    pub const fn max_line_bytes(mut self, limit: usize) -> Self {
        self.line_bytes = limit;
        self
    }

    /// Sets the decoded-operation limit.
    #[must_use]
    pub const fn max_operations(mut self, limit: usize) -> Self {
        self.operations = limit;
        self
    }

    /// Sets the pending-model entry limit.
    #[must_use]
    pub const fn max_model_entries(mut self, limit: usize) -> Self {
        self.model_entries = limit;
        self
    }

    /// Validates all limits before the source is read or decoded.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`] when a limit is zero or unbounded.
    pub fn validate(&self) -> Result<()> {
        validate_import_limit(IMPORT_SOURCE_BYTES_RESOURCE, self.source_bytes)?;
        validate_import_limit(IMPORT_LINE_BYTES_RESOURCE, self.line_bytes)?;
        validate_import_limit(IMPORT_OPERATIONS_RESOURCE, self.operations)?;
        validate_import_limit(IMPORT_MODEL_ENTRIES_RESOURCE, self.model_entries)
    }
}

fn validate_import_limit(resource: &str, limit: usize) -> Result<()> {
    if limit == 0 || limit == usize::MAX {
        return Err(Error::ResourceLimit {
            resource: resource.to_owned(),
            limit,
        });
    }
    Ok(())
}

/// The outcome of importing an Optuna journal.
///
/// `parsed` counts source trial records that were decoded. `attempted` counts
/// compatible staged trials included in the submitted batch, `committed`
/// counts durable batch outcomes, and `incompatible` counts only entries
/// skipped because a typed [`Error::Incompatible`] was returned or an atomic
/// backend reported an explicit incompatible outcome. `failed` is retained for
/// compatibility and remains zero on a returned error. Backend and
/// malformed-source failures are returned, never converted into a successful
/// best-effort report.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportReport {
    /// Complete source trial records decoded from the journal.
    pub parsed: usize,
    /// Compatible source trials included in the submitted batch.
    pub attempted: usize,
    /// Trials durably committed by the atomic import capability.
    pub committed: usize,
    /// Entries skipped because of a typed semantic incompatibility.
    pub incompatible: usize,
    /// Retained compatibility field; returned import errors are not reports.
    pub failed: usize,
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

    /// Compatibility alias for callers that used the old trial count.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.committed
    }

    /// Records one typed incompatibility and its human-readable reason.
    ///
    /// Takes the two parts rather than an [`Error`]: every caller either builds
    /// them here or has already destructured an `Error::Incompatible`, so a
    /// signature that could accept any other variant would only be describing a
    /// case that has to be refused at run time. This one cannot be handed the
    /// wrong error at all.
    fn incompatible(&mut self, param: &str, reason: &str) {
        self.incompatible += 1;
        self.note(format!("{param}: {reason}"));
    }
}

/// Replays an Optuna journal op log from `reader` into `storage`.
///
/// Each line is one JSON op. The source is decoded and folded into the pending
/// model first (so a study's user-attr and trial ops are seen regardless of
/// their order relative to `CREATE_STUDY`), then one complete batch is
/// published in source order — which gives each study contiguous, zero-based
/// trial numbers exactly as a native atune run would.
///
/// The `storage` is written through its additive atomic import capability.
/// Pass any backend: `atune import` opens it from a spec string
/// (`:memory:`, a `*.atj` journal, a `*.db` database) with
/// [`open_storage`](crate::open_storage).
///
/// # Errors
///
/// [`Error::Storage`] if a line cannot be read or is malformed, or if the
/// destination backend faults while publishing the batch;
/// [`Error::Unsupported`] if the destination lacks atomic import capability.
/// Empty parameter names and inconsistent non-empty constraint key sets or
/// widths within a non-deleted source study abort with [`Error::Incompatible`]
/// before publication, including schemas on otherwise skipped source rows.
/// Other trial-local typed incompatibilities are counted in [`ImportReport`]
/// and skipped.
pub fn import_journal<R: BufRead>(reader: R, storage: &dyn Storage) -> Result<ImportReport> {
    import_journal_with_options(reader, storage, ImportOptions::default())
}

/// Replays an Optuna journal op log with explicit finite input-admission
/// limits.
///
/// Source decoding and model folding finish before destination
/// reconstruction begins, so a source read/decode failure cannot publish a
/// partial import. The complete staged model is submitted through one
/// [`AtomicImportStorage`](atune_core::storage::AtomicImportStorage) call, so
/// backend publication failures cannot leave a partial import behind.
///
/// # Errors
///
/// Returns [`Error::ResourceLimit`] for an invalid or exceeded input limit,
/// [`Error::Storage`] for malformed source or backend failures, and
/// [`Error::Unsupported`] when the destination lacks atomic import support, or
/// [`Error::Incompatible`] for empty parameter names or inconsistent constraints.
pub fn import_journal_with_options<R: BufRead>(
    reader: R,
    storage: &dyn Storage,
    options: ImportOptions,
) -> Result<ImportReport> {
    options.validate()?;
    let atomic = storage.atomic_import().ok_or_else(|| {
        Error::Unsupported("Optuna import requires AtomicImportStorage".to_owned())
    })?;
    let mut report = ImportReport::default();
    let mut model = PendingModel::new(&options);
    parse_ops(reader, &options, |op| {
        build_model_op(&op, &mut model, &mut report)
    })?;
    report.parsed = model.trials.len();

    // Stage and validate every source trial, including each study's
    // constraint-width schema, before creating any destination record. This
    // makes malformed input a source error, not a partially imported study.
    let staged = stage_trials(
        &model.studies,
        &model.trials,
        &mut report,
        options.model_entries,
    )?;
    let configs = model
        .studies
        .iter()
        .map(|study| build_config(study, &mut report))
        .collect::<Vec<_>>();
    let study_attrs = model
        .studies
        .iter()
        .map(retained_study_user_attrs)
        .collect::<Vec<_>>();

    let batch = import_batch(&model.studies, &configs, &study_attrs, staged)?;
    let result = atomic.import_batch(&batch)?;
    apply_batch_result(result, &batch, &mut report)?;
    Ok(report)
}

fn resource_limit(resource: &str, limit: usize) -> Error {
    Error::ResourceLimit {
        resource: resource.to_owned(),
        limit,
    }
}

/// A completely validated trial ready for atomic batch publication.
#[derive(Debug)]
struct StagedTrial {
    study: usize,
    params: Vec<(String, Distribution, ParamValue)>,
    intermediates: Vec<(u64, Vec<f64>)>,
    user_attrs: UserAttrs,
    constraints: Option<Vec<f64>>,
    outcome: StagedOutcome,
}

/// The lifecycle outcome corresponding to the source Optuna state.
#[derive(Debug)]
enum StagedOutcome {
    Complete(Vec<f64>),
    Pruned,
    Failed(String),
    Unfinished,
}

/// A malformed source is a hard import error, never a semantic skip.
fn malformed(reason: impl Into<String>) -> Error {
    Error::Storage(format!("malformed Optuna journal: {}", reason.into()))
}

/// Builds the typed semantic incompatibility used by the report boundary.
fn incompatible(param: impl Into<String>, reason: impl Into<String>) -> Error {
    Error::Incompatible {
        param: param.into(),
        reason: reason.into(),
    }
}

// -------------------------------------------------------- batch reconstruction

/// Validates every source trial and converts it into lifecycle-ready values.
///
/// The loop deliberately keeps validating the remainder of a trial after its
/// first incompatibility. A malformed field must win over a later semantic
/// incompatibility; otherwise malformed source data would be reported as a
/// harmless skip. Once all trials have been validated, the source rows are
/// checked for one exact non-empty constraint width and key set per non-deleted
/// source study. That schema pass includes rows whose other fields were skipped as
/// typed incompatibilities.
fn stage_trials(
    studies: &[PendingStudy],
    trials: &[PendingTrial],
    report: &mut ImportReport,
    max_model_entries: usize,
) -> Result<Vec<StagedTrial>> {
    let mut staged = Vec::with_capacity(trials.len());
    let mut constraint_widths = Vec::with_capacity(trials.len());
    for (ordinal, trial) in trials.iter().enumerate() {
        match stage_trial(studies, ordinal, trial, report, max_model_entries) {
            Ok(trial) => {
                if let Some(constraints) = &trial.constraints {
                    constraint_widths.push((trial.study, constraints.len()));
                }
                staged.push(trial);
            }
            Err(Error::Incompatible { param, reason }) => {
                // Deleted studies are already excluded by stage_trial and
                // retain their historical skip semantics. Every other
                // incompatible source row still participates in the
                // study-wide constraint schema check.
                if studies.get(trial.study).is_some_and(|study| !study.deleted)
                    && let Some(width) = source_constraint_width(trial, max_model_entries)?
                {
                    constraint_widths.push((trial.study, width));
                }
                report.incompatible(&param, &reason);
            }
            Err(error) => return Err(error),
        }
    }
    validate_constraint_widths(studies, &constraint_widths)?;
    validate_constraint_keys(studies, trials, max_model_entries)?;
    Ok(staged)
}

/// Semantically validates one complete source trial without touching storage.
#[expect(
    clippy::too_many_lines,
    reason = "one staged trial validates all fields before any destination mutation"
)]
fn stage_trial(
    studies: &[PendingStudy],
    ordinal: usize,
    trial: &PendingTrial,
    report: &mut ImportReport,
    max_model_entries: usize,
) -> Result<StagedTrial> {
    let study = studies
        .get(trial.study)
        .ok_or_else(|| malformed(format!("trial {ordinal} references an unknown study")))?;
    if study.deleted {
        return Err(incompatible(
            format!("trial {ordinal}"),
            "its source study was deleted",
        ));
    }

    let mut params = Vec::with_capacity(trial.params.len());
    let mut names = std::collections::BTreeSet::new();
    let mut hard_error = None;
    let mut incompatible_error = None;
    for param in &trial.params {
        if !names.insert(param.name.as_str()) && hard_error.is_none() {
            hard_error = Some(malformed(format!(
                "trial {ordinal} records parameter `{}` more than once",
                param.name
            )));
        }
        match build_param(param) {
            Ok((distribution, value)) => {
                params.push((param.name.clone(), distribution, value));
            }
            Err(error @ Error::Incompatible { .. }) => {
                if incompatible_error.is_none() {
                    incompatible_error = Some(error);
                }
            }
            Err(error) => {
                if hard_error.is_none() {
                    hard_error = Some(error);
                }
            }
        }
    }

    let (error_text, constraints, user_attrs) = trial_metadata(trial, report, max_model_entries)?;
    let outcome = match trial.state {
        Some(STATE_COMPLETE) => {
            let values = trial
                .objective
                .as_ref()
                .ok_or_else(|| malformed(format!("complete trial {ordinal} has no objective")))?;
            if values.len() != study.directions.len() {
                incompatible_error.get_or_insert_with(|| {
                    incompatible(
                        format!("trial {ordinal}"),
                        format!(
                            "objective arity {} does not match study arity {}",
                            values.len(),
                            study.directions.len()
                        ),
                    )
                });
            }
            StagedOutcome::Complete(values.clone())
        }
        Some(STATE_PRUNED) => {
            if let Some(values) = &trial.objective
                && values.len() != study.directions.len()
            {
                incompatible_error.get_or_insert_with(|| {
                    incompatible(
                        format!("trial {ordinal}"),
                        format!(
                            "pruned objective arity {} does not match study arity {}",
                            values.len(),
                            study.directions.len()
                        ),
                    )
                });
            }
            StagedOutcome::Pruned
        }
        Some(STATE_FAIL) => {
            if trial.objective.is_some() {
                hard_error.get_or_insert_with(|| {
                    malformed(format!("failed trial {ordinal} carries objective values"))
                });
            }
            StagedOutcome::Failed(error_text.unwrap_or_else(|| "Optuna trial failed".to_owned()))
        }
        Some(0 | 4) | None => {
            if trial.objective.is_some() {
                hard_error.get_or_insert_with(|| {
                    malformed(format!(
                        "unfinished trial {ordinal} carries objective values"
                    ))
                });
            }
            StagedOutcome::Unfinished
        }
        Some(other) => {
            incompatible_error.get_or_insert_with(|| {
                incompatible(
                    format!("trial {ordinal}"),
                    format!("Optuna state code {other} is not supported"),
                )
            });
            StagedOutcome::Unfinished
        }
    };

    if let Some(error) = hard_error {
        return Err(error);
    }
    if let Some(error) = incompatible_error {
        return Err(error);
    }

    Ok(StagedTrial {
        study: trial.study,
        params,
        intermediates: trial
            .intermediates
            .iter()
            .map(|(&step, &value)| (step, vec![value]))
            .collect(),
        user_attrs,
        constraints,
        outcome,
    })
}

/// Converts the source-indexed staged model into the compact batch accepted by
/// the atomic storage capability. Deleted source studies stay out of the
/// destination, so trial study indices must be remapped before submission.
fn import_batch(
    studies: &[PendingStudy],
    configs: &[StudyConfig],
    study_attrs: &[UserAttrs],
    staged: Vec<StagedTrial>,
) -> Result<ImportBatch> {
    if configs.len() != studies.len() || study_attrs.len() != studies.len() {
        return Err(Error::Storage(
            "Optuna import staging produced mismatched study metadata".to_owned(),
        ));
    }

    let mut source_to_batch = vec![None; studies.len()];
    let mut batch_studies = Vec::with_capacity(studies.len());
    for (source_index, study) in studies.iter().enumerate() {
        if study.deleted {
            continue;
        }
        let batch_index = batch_studies.len();
        source_to_batch[source_index] = Some(batch_index);
        batch_studies.push(ImportStudy {
            config: configs[source_index].clone(),
            user_attrs: study_attrs[source_index].clone(),
        });
    }

    let mut batch_trials = Vec::with_capacity(staged.len());
    for trial in staged {
        let study = source_to_batch
            .get(trial.study)
            .and_then(|index| *index)
            .ok_or_else(|| {
                malformed(format!(
                    "staged trial references an unknown or deleted study {}",
                    trial.study
                ))
            })?;
        batch_trials.push(ImportTrial {
            study,
            params: trial.params,
            intermediates: trial.intermediates,
            user_attrs: trial.user_attrs,
            constraints: trial.constraints,
            outcome: match trial.outcome {
                StagedOutcome::Complete(values) => BatchOutcome::Complete(values),
                StagedOutcome::Pruned => BatchOutcome::Pruned,
                StagedOutcome::Failed(reason) => BatchOutcome::Failed(reason),
                StagedOutcome::Unfinished => BatchOutcome::Unfinished,
            },
        });
    }

    Ok(ImportBatch {
        studies: batch_studies,
        trials: batch_trials,
    })
}

/// Applies one backend publication result to the importer report. A malformed
/// result is rejected rather than silently producing counts that disagree with
/// the submitted batch.
fn apply_batch_result(
    result: ImportBatchResult,
    batch: &ImportBatch,
    report: &mut ImportReport,
) -> Result<()> {
    if result.study_ids.len() != batch.studies.len() {
        return Err(Error::Storage(format!(
            "atomic Optuna import returned {} study ids for {} staged studies",
            result.study_ids.len(),
            batch.studies.len()
        )));
    }
    if result.outcomes.len() != batch.trials.len() {
        return Err(Error::Storage(format!(
            "atomic Optuna import returned {} trial outcomes for {} staged trials",
            result.outcomes.len(),
            batch.trials.len()
        )));
    }

    report.studies = result.study_ids.len();
    for outcome in result.outcomes {
        report.attempted += 1;
        match outcome {
            ImportTrialOutcome::Committed => report.committed += 1,
            ImportTrialOutcome::Incompatible { param, reason } => {
                report.incompatible(&param, &reason);
            }
        }
    }
    report.trials = report.committed;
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
                None => report.incompatible(
                    "study attr `atune:seed`",
                    "value is not an unsigned integer",
                ),
            },
            "atune:resource_unit" => match value.as_str() {
                Some(label) => config = config.with_resource_unit(resource_unit(label)),
                None => {
                    report
                        .incompatible("study attr `atune:resource_unit`", "value is not a string");
                }
            },
            "atune:metric_names" => match value.as_array() {
                Some(array) => {
                    match array
                        .iter()
                        .map(|v| v.as_str().map(str::to_owned))
                        .collect::<Option<Vec<String>>>()
                    {
                        Some(names) => metric_names = Some(names),
                        None => report.incompatible(
                            "study attr `atune:metric_names`",
                            "array contains a non-string entry",
                        ),
                    }
                }
                None => {
                    report.incompatible("study attr `atune:metric_names`", "value is not an array");
                }
            },
            "atune:seed_protocol" => match parse_seed_protocol(value) {
                Some(protocol) => config = config.with_seed_protocol(protocol),
                None => report.incompatible(
                    "study attr `atune:seed_protocol`",
                    "value is not a supported seed protocol",
                ),
            },
            other if other.starts_with("atune:") => {
                report.incompatible(
                    &format!("study attr `{other}`"),
                    "attribute has no atune representation",
                );
            }
            _ => {}
        }
    }

    if let Some(names) = metric_names {
        match config.clone().with_metric_names(names) {
            Ok(updated) => config = updated,
            Err(_) => report.incompatible(
                "study attr `atune:metric_names`",
                "count does not match objective directions",
            ),
        }
    }
    config
}

/// Keeps the portable, user-owned part of an Optuna study's attributes.
fn retained_study_user_attrs(study: &PendingStudy) -> UserAttrs {
    study
        .user_attrs
        .iter()
        .filter(|(key, _)| !key.starts_with("atune:"))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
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

/// Extracts a trial's `atune:error` and typed constraints, and counts the rest
/// of its user attrs that atune cannot store as typed incompatibilities.
fn trial_metadata(
    trial: &PendingTrial,
    report: &mut ImportReport,
    max_model_entries: usize,
) -> Result<(Option<String>, Option<Vec<f64>>, UserAttrs)> {
    let mut error = None;
    let mut constraints = None;
    let mut user_attrs = UserAttrs::new();
    for (key, value) in &trial.user_attrs {
        match key.as_str() {
            "atune:error" => {
                error = Some(
                    value
                        .as_str()
                        .ok_or_else(|| malformed("atune:error is not a string"))?
                        .to_owned(),
                );
            }
            "atune:constraints" => {
                if trial.system_attrs.is_empty() {
                    constraints = parse_constraints(value, max_model_entries)?;
                }
            }
            // Provenance the round trip re-derives; dropped silently.
            "atune:trial_id" | "atune:aggregate" | "atune:exported_by" => {}
            "atune:retries" | "atune:worker" | "atune:parent_trial_id" => {
                report.incompatible(
                    &format!("trial attr `{key}`"),
                    "reserved provenance has no lifecycle storage field",
                );
            }
            "atune:tune_replicates" | "atune:test_replicates" => {
                report.incompatible(
                    &format!("trial attr `{key}`"),
                    "multi-seed side-channel is outside Optuna import scope",
                );
            }
            other if other.starts_with("atune:") => {
                report.incompatible(
                    &format!("trial attr `{other}`"),
                    "attribute has no atune lifecycle representation",
                );
            }
            _ => {
                user_attrs.insert(key.clone(), value.clone());
            }
        }
    }
    if !trial.system_attrs.is_empty() {
        constraints = effective_constraints(trial, max_model_entries)?.map(|(_, values)| values);
    }
    Ok((error, constraints, user_attrs))
}

// -------------------------------------------------------------- value mapping

/// Builds a `(Distribution, ParamValue)` for one recorded param. Every field
/// is validated before a destination reservation is requested.
fn build_param(param: &PendingParam) -> Result<(Distribution, ParamValue)> {
    let distribution = param
        .distribution
        .as_ref()
        .ok_or_else(|| malformed(format!("param `{}` has no distribution", param.name)))?;
    let internal = param
        .internal
        .ok_or_else(|| malformed(format!("param `{}` has no internal value", param.name)))?;
    map_distribution(distribution, internal, &param.name)
}

/// The core distribution/value mapping (Optuna → atune).
fn map_distribution(
    distribution: &Value,
    internal: f64,
    param_name: &str,
) -> Result<(Distribution, ParamValue)> {
    let name = distribution
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| malformed(format!("param `{param_name}` distribution has no name")))?;
    let attributes = distribution
        .get("attributes")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            malformed(format!(
                "param `{param_name}` distribution has no attributes"
            ))
        })?;
    let attr = |key: &str| attributes.get(key);

    let pair = match name {
        "FloatDistribution" => {
            let low = attr("low")
                .and_then(tolerant_f64)
                .ok_or_else(|| malformed(format!("param `{param_name}` float low missing")))?;
            let high = attr("high")
                .and_then(tolerant_f64)
                .ok_or_else(|| malformed(format!("param `{param_name}` float high missing")))?;
            let log = attr("log").and_then(Value::as_bool).unwrap_or(false);
            let step = match attr("step") {
                None | Some(Value::Null) => None,
                Some(value) => Some(tolerant_f64(value).ok_or_else(|| {
                    malformed(format!("param `{param_name}` float step is not numeric"))
                })?),
            };
            let dist = Distribution::new_float(low, high, log, step)?;
            Ok((dist, ParamValue::F64(internal)))
        }
        "IntDistribution" => {
            let low = attr("low")
                .and_then(tolerant_i64)
                .ok_or_else(|| malformed(format!("param `{param_name}` int low missing")))?;
            let high = attr("high")
                .and_then(tolerant_i64)
                .ok_or_else(|| malformed(format!("param `{param_name}` int high missing")))?;
            let log = attr("log").and_then(Value::as_bool).unwrap_or(false);
            let step = match attr("step") {
                None => 1,
                Some(value) => tolerant_i64(value).ok_or_else(|| {
                    malformed(format!("param `{param_name}` int step is not an integer"))
                })?,
            };
            let dist = Distribution::new_int(low, high, log, step)?;
            let value = checked_i64(internal, param_name)?;
            Ok((dist, ParamValue::I64(value)))
        }
        "CategoricalDistribution" => {
            let choices = attr("choices").and_then(Value::as_array).ok_or_else(|| {
                malformed(format!("param `{param_name}` categorical has no choices"))
            })?;
            if is_boolean_choices(choices) {
                let value = checked_index(internal, choices.len(), param_name)?;
                Ok((Distribution::Bool, ParamValue::Bool(value != 0)))
            } else {
                let labels = choices
                    .iter()
                    .map(scalar_label)
                    .collect::<core::result::Result<Vec<String>, String>>()
                    .map_err(|reason| incompatible(param_name, reason))?;
                let dist = Distribution::cat_labels(labels).map_err(|error| {
                    incompatible(
                        param_name,
                        format!("categorical choices cannot be represented: {error}"),
                    )
                })?;
                let value = checked_index(internal, choices.len(), param_name)?;
                Ok((dist, ParamValue::Cat(value)))
            }
        }
        other => Err(incompatible(
            param_name,
            format!("unsupported distribution `{other}"),
        )),
    }?;
    if !pair.0.contains(&pair.1) {
        return Err(Error::OutOfRange {
            param: param_name.to_owned(),
            detail: "recorded internal value is outside its distribution".to_owned(),
        });
    }
    Ok(pair)
}

/// `true` if the choices are exactly the two JSON booleans `[false, true]` — the
/// idiomatic form atune's `Bool` exports as.
fn is_boolean_choices(choices: &[Value]) -> bool {
    matches!(choices, [Value::Bool(false), Value::Bool(true)])
}

/// A categorical choice as an atune label. atune categoricals are by label,
/// so a JSON scalar maps to its text; an array/object is incompatible.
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
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "the bounds are compared as f64 and the cast happens only once the value is a \
              finite whole number inside them"
)]
fn tolerant_i64(value: &Value) -> Option<i64> {
    if let Some(value) = value.as_i64() {
        return Some(value);
    }
    let value = value.as_f64()?;
    if !value.is_finite()
        || value.fract() != 0.0
        || value < i64::MIN as f64
        || value >= i64::MAX as f64
    {
        return None;
    }
    Some(value as i64)
}

/// Parses an optional JSON array of numbers, distinguishing a missing/null
/// objective from a malformed non-array or non-numeric objective.
fn parse_optional_values(
    value: Option<&Value>,
    admission: &mut ModelAdmission,
) -> Result<Option<Vec<f64>>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let values = value
                .as_array()
                .ok_or_else(|| malformed("objective values are not an array"))?;
            admission.admit_json_array(values)?;
            let mut parsed = Vec::with_capacity(values.len());
            for value in values {
                parsed.push(
                    tolerant_f64(value)
                        .ok_or_else(|| malformed("objective values contain a non-number"))?,
                );
            }
            Ok(Some(parsed))
        }
    }
}

/// Parses a stringified distribution document (the `distribution` field),
/// itself sanitized for non-finite tokens for robustness. The replacement is
/// bounded before the sanitizer can allocate an expanded copy.
fn parse_distribution_doc(
    text: &str,
    max_bytes: usize,
    max_entries: usize,
) -> Result<Option<Value>> {
    let sanitized = sanitize_non_finite_limited(text, max_bytes)?;
    preflight_json_entries(sanitized.as_ref(), max_entries)?;
    Ok(serde_json::from_str(&sanitized).ok())
}

/// Converts an Optuna integer internal value without clamping malformed data.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "the bounds are compared as f64 and the cast happens only once the value is a \
              finite whole number inside them"
)]
fn checked_i64(value: f64, param: &str) -> Result<i64> {
    if !value.is_finite()
        || value.fract() != 0.0
        || value < i64::MIN as f64
        || value >= i64::MAX as f64
    {
        return Err(Error::OutOfRange {
            param: param.to_owned(),
            detail: "integer internal value is not representable".to_owned(),
        });
    }
    Ok(value as i64)
}

/// Converts and bounds-checks an Optuna categorical internal index.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is a finite, non-negative whole number before the cast, and the index \
              is bounds-checked against the choices after it"
)]
fn checked_index(value: f64, choices: usize, param: &str) -> Result<u32> {
    if !value.is_finite() || value.fract() != 0.0 || value < 0.0 {
        return Err(Error::OutOfRange {
            param: param.to_owned(),
            detail: "categorical internal value is not an index".to_owned(),
        });
    }
    let index = value as usize;
    if index >= choices || index > u32::MAX as usize {
        return Err(Error::OutOfRange {
            param: param.to_owned(),
            detail: "categorical internal index is outside choices".to_owned(),
        });
    }
    Ok(index as u32)
}

#[cfg(test)]
mod tests {
    use super::input::{JSON_MAX_FRAMES, JsonEntryScanner, JsonScanError, sanitize_non_finite};
    use super::{
        DEFAULT_IMPORT_MAX_LINE_BYTES, DEFAULT_IMPORT_MAX_MODEL_ENTRIES,
        DEFAULT_IMPORT_MAX_OPERATIONS, DEFAULT_IMPORT_MAX_SOURCE_BYTES, ImportOptions,
        import_journal, import_journal_with_options,
    };
    use atune_core::error::{Error, Result};
    use atune_core::id::{StudyId, TrialId};
    use atune_core::objective::{Outcome, TrialCtx};
    use atune_core::space::{Distribution, ParamValue};
    use atune_core::storage::{
        AbandonRequest, AtomicImportStorage, ClaimRequest, Cursor as StorageCursor,
        FailStaleRequest, FencedMutation, FencedMutationRequest, ImportBatch, ImportBatchResult,
        ImportOutcome as BatchOutcome, ImportStudy, ImportTrial, ImportTrialOutcome,
        LeaseObservation, MemStorage, OutboxAdvanceRequest, OutboxKey, OutboxPhase, ParamWrite,
        RenewRequest, ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob, Storage,
        TerminalRequest, TrialLifecycleStorage, TrialOwnerToken, apply_import_batch,
    };
    use atune_core::study::{Budget, Direction, Study, StudyConfig, StudyReader};
    use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
    use serde_json::Value as JsonValue;
    use std::io::{self, BufRead, Cursor, Read};
    use std::sync::{Arc, Mutex};

    /// Imports a journal string into a fresh `MemStorage`, returning it plus the
    /// report.
    fn import(text: &str) -> (MemStorage, super::ImportReport) {
        let storage = MemStorage::new();
        let report = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();
        (storage, report)
    }

    fn bounded_options(
        source_bytes: usize,
        line_bytes: usize,
        operations: usize,
        model_entries: usize,
    ) -> ImportOptions {
        ImportOptions::new()
            .max_source_bytes(source_bytes)
            .max_line_bytes(line_bytes)
            .max_operations(operations)
            .max_model_entries(model_entries)
    }

    fn nested_arrays(depth: usize) -> String {
        format!("{}0{}", "[".repeat(depth), "]".repeat(depth))
    }

    fn interpreter_batch(trials: Vec<ImportTrial>) -> ImportBatch {
        ImportBatch {
            studies: vec![ImportStudy {
                config: StudyConfig::new("interpreter-cleanup"),
                user_attrs: atune_core::UserAttrs::new(),
            }],
            trials,
        }
    }

    fn interpreter_trial(
        params: Vec<ParamWrite>,
        intermediates: Vec<(u64, Vec<f64>)>,
        constraints: Option<Vec<f64>>,
        outcome: BatchOutcome,
    ) -> ImportTrial {
        ImportTrial {
            study: 0,
            params,
            intermediates,
            user_attrs: atune_core::UserAttrs::new(),
            constraints,
            outcome,
        }
    }

    #[test]
    fn import_defaults_are_finite_and_documented() {
        let options = ImportOptions::default();
        assert_eq!(DEFAULT_IMPORT_MAX_SOURCE_BYTES, 64 * 1024 * 1024);
        assert_eq!(DEFAULT_IMPORT_MAX_LINE_BYTES, 64 * 1024 * 1024);
        assert_eq!(DEFAULT_IMPORT_MAX_OPERATIONS, 1_048_576);
        assert_eq!(DEFAULT_IMPORT_MAX_MODEL_ENTRIES, 1_048_576);
        options
            .validate()
            .expect("default import options must be valid");
        ImportOptions::new()
            .max_source_bytes(0)
            .validate()
            .expect_err("zero source byte limit must be rejected");
        ImportOptions::new()
            .max_line_bytes(usize::MAX)
            .validate()
            .expect_err("unbounded line byte limit must be rejected");
    }

    #[test]
    fn exact_line_and_source_boundaries_import() {
        let line = r#"{"op_code":0,"study_name":"exact","directions":[1]}"#;
        let text = format!("{line}\n");
        let storage = MemStorage::new();
        let report = import_journal_with_options(
            Cursor::new(text.as_bytes()),
            &storage,
            bounded_options(text.len(), line.len(), 1, 8),
        )
        .unwrap();
        assert_eq!(report.studies, 1);
        assert_eq!(storage.study_count().unwrap(), 1);
    }

    #[test]
    fn over_line_and_source_are_typed_limits_before_destination_mutation() {
        let line = r#"{"op_code":0,"study_name":"over","directions":[1]}"#;
        let text = format!("{line}\n");
        let storage = MemStorage::new();
        let error = import_journal_with_options(
            Cursor::new(text.as_bytes()),
            &storage,
            bounded_options(text.len(), line.len() - 1, 1, 8),
        )
        .unwrap_err();
        assert!(matches!(error, Error::ResourceLimit { .. }));
        assert_eq!(storage.study_count().unwrap(), 0);

        let extra = format!("{line}\n\n");
        let error = import_journal_with_options(
            Cursor::new(extra.as_bytes()),
            &storage,
            bounded_options(text.len(), line.len(), 2, 8),
        )
        .unwrap_err();
        assert!(matches!(error, Error::ResourceLimit { .. }));
        assert_eq!(storage.study_count().unwrap(), 0);
    }

    #[test]
    fn operation_and_model_entry_limits_reject_many_small_records() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"many","directions":[1]}"#,
            "\n",
            r#"{"op_code":0,"study_name":"second","directions":[1]}"#,
            "\n",
        );
        let storage = MemStorage::new();
        let error = import_journal_with_options(
            Cursor::new(text.as_bytes()),
            &storage,
            bounded_options(text.len(), 256, 1, 8),
        )
        .unwrap_err();
        assert!(matches!(error, Error::ResourceLimit { .. }));
        assert_eq!(storage.study_count().unwrap(), 0);

        let error = import_journal_with_options(
            Cursor::new(text.as_bytes()),
            &storage,
            bounded_options(text.len(), 256, 2, 2),
        )
        .unwrap_err();
        assert!(matches!(error, Error::ResourceLimit { .. }));
        assert_eq!(storage.study_count().unwrap(), 0);
    }

    #[test]
    fn ignored_json_entries_are_admitted_before_value_decode() {
        let ignored = (0..32)
            .map(|value| value.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let line = format!(
            r#"{{"op_code":0,"study_name":"preflight","directions":[1],"ignored":[{ignored}]}}"#
        );
        let text = format!("{line}\n");
        let storage = MemStorage::new();

        let error = import_journal_with_options(
            Cursor::new(text.as_bytes()),
            &storage,
            bounded_options(text.len(), line.len(), 1, 8),
        )
        .unwrap_err();

        assert!(matches!(error, Error::ResourceLimit { .. }));
        assert_eq!(storage.study_count().unwrap(), 0);
    }

    #[test]
    fn nested_distribution_entries_are_admitted_before_value_decode() {
        let ignored = (0..64)
            .map(|value| value.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let distribution = format!(
            r#"{{"name":"FloatDistribution","attributes":{{"low":0.0,"high":2.0,"log":false,"step":null,"ignored":[{ignored}]}}}}"#
        );
        let text = complete_template_journal(&distribution, "1.0");
        let line_bytes = text.lines().map(str::len).max().unwrap();
        let storage = MemStorage::new();

        let error = import_journal_with_options(
            Cursor::new(text.as_bytes()),
            &storage,
            bounded_options(text.len(), line_bytes, 2, 64),
        )
        .unwrap_err();

        assert!(matches!(error, Error::ResourceLimit { .. }));
        assert_eq!(storage.study_count().unwrap(), 0);
    }

    #[test]
    fn lexical_depth_matches_the_current_serde_json_boundary() {
        let accepted = nested_arrays(JSON_MAX_FRAMES);
        serde_json::from_str::<serde_json::Value>(&accepted)
            .expect("accepted JSON frame stream must parse");
        let Ok(()) = JsonEntryScanner::new(accepted.as_bytes(), JSON_MAX_FRAMES + 16).scan() else {
            panic!("accepted JSON frame stream must scan successfully");
        };

        for depth in [JSON_MAX_FRAMES + 1, JSON_MAX_FRAMES + 2] {
            let rejected = nested_arrays(depth);
            assert!(matches!(
                JsonEntryScanner::new(rejected.as_bytes(), JSON_MAX_FRAMES + 16).scan(),
                Err(JsonScanError::Malformed)
            ));
            let error = serde_json::from_str::<serde_json::Value>(&rejected).unwrap_err();
            assert!(error.to_string().contains("recursion limit exceeded"));
        }
    }

    #[test]
    fn deep_json_uses_serde_recursion_error_without_growing_admission_stack() {
        let depth = JSON_MAX_FRAMES + 2;
        let nested = nested_arrays(depth);
        let line =
            format!(r#"{{"op_code":0,"study_name":"deep","directions":[1],"ignored":{nested}}}"#);
        let text = format!("{line}\n");
        let storage = MemStorage::new();

        let error = import_journal_with_options(
            Cursor::new(text.as_bytes()),
            &storage,
            bounded_options(text.len(), line.len(), 1, depth + 16),
        )
        .unwrap_err();

        assert!(matches!(error, Error::Storage(reason) if reason.contains("recursion")));
        assert_eq!(storage.study_count().unwrap(), 0);
    }

    #[test]
    fn invalid_json_and_utf8_are_source_errors_before_destination_mutation() {
        let storage = MemStorage::new();
        let error = import_journal_with_options(
            Cursor::new(br#"{"op_code":0,"study_name":"bad"}"#),
            &storage,
            bounded_options(128, 128, 4, 8),
        )
        .unwrap_err();
        assert!(matches!(error, Error::Storage(_)));
        assert_eq!(storage.study_count().unwrap(), 0);

        let invalid_utf8 = b"{\xff}\n";
        let error = import_journal_with_options(
            Cursor::new(invalid_utf8.as_slice()),
            &storage,
            bounded_options(128, 128, 4, 8),
        )
        .unwrap_err();
        assert!(matches!(error, Error::Storage(reason) if reason.contains("UTF-8")));
        assert_eq!(storage.study_count().unwrap(), 0);
    }

    #[test]
    fn explicit_larger_finite_limits_accept_a_larger_line() {
        let line = format!(
            r#"{{"op_code":0,"study_name":"{}","directions":[1]}}"#,
            "x".repeat(96),
        );
        let text = format!("{line}\n");
        let storage = MemStorage::new();
        let error = import_journal_with_options(
            Cursor::new(text.as_bytes()),
            &storage,
            bounded_options(text.len(), 32, 1, 8),
        )
        .unwrap_err();
        assert!(matches!(error, Error::ResourceLimit { .. }));

        let report = import_journal_with_options(
            Cursor::new(text.as_bytes()),
            &storage,
            bounded_options(text.len(), line.len(), 1, 8),
        )
        .unwrap();
        assert_eq!(report.studies, 1);
    }

    struct ErrorAfterBytes {
        bytes: Vec<u8>,
        position: usize,
    }

    impl Read for ErrorAfterBytes {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.position == self.bytes.len() {
                return Err(io::Error::other("injected source read failure"));
            }
            let count = buf.len().min(self.bytes.len() - self.position);
            buf[..count].copy_from_slice(&self.bytes[self.position..self.position + count]);
            self.position += count;
            Ok(count)
        }
    }

    impl BufRead for ErrorAfterBytes {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            if self.position == self.bytes.len() {
                return Err(io::Error::other("injected source read failure"));
            }
            Ok(&self.bytes[self.position..])
        }

        fn consume(&mut self, amount: usize) {
            self.position = self.position.saturating_add(amount).min(self.bytes.len());
        }
    }

    #[test]
    fn source_read_failure_leaves_destination_unchanged() {
        let line = br#"{"op_code":0,"study_name":"read-error","directions":[1]}"#;
        let reader = ErrorAfterBytes {
            bytes: [line.as_slice(), b"\n"].concat(),
            position: 0,
        };
        let storage = MemStorage::new();
        let error = import_journal_with_options(reader, &storage, bounded_options(256, 256, 4, 8))
            .unwrap_err();
        assert!(matches!(error, Error::Storage(reason) if reason.contains("injected source")));
        assert_eq!(storage.study_count().unwrap(), 0);
    }

    #[test]
    fn imports_unreserved_study_and_trial_user_attrs_as_json() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"attrs","directions":[1]}"#,
            "\n",
            r#"{"op_code":2,"study_id":0,"user_attr":{"dataset":{"sha":"abc","folds":[1,2]}}}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"note":[true,null,3]},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
        );

        let (storage, report) = import(text);
        assert_eq!(report.incompatible, 0);
        assert_eq!(
            storage.study_user_attrs(StudyId::new(0)).unwrap()["dataset"],
            serde_json::json!({"sha": "abc", "folds": [1, 2]})
        );
        assert_eq!(
            storage.get_trial(TrialId::new(0)).unwrap().user_attrs["note"],
            serde_json::json!([true, null, 3])
        );
    }

    #[test]
    fn exported_user_attrs_import_back_without_entering_the_reserved_namespace() {
        let config = StudyConfig::new("attrs-round-trip");
        let mut study_attrs = atune_core::UserAttrs::new();
        study_attrs.insert("dataset".into(), serde_json::json!({"sha": "abc"}));
        let mut trial = FrozenTrial::new(
            TrialId::new(7),
            atune_core::id::TrialNumber::new(0),
            StudyId::new(3),
            0,
        );
        trial.state = TrialState::Complete;
        trial.values = Some(vec![1.0]);
        trial
            .user_attrs
            .insert("note".into(), serde_json::json!({"owner": "user"}));
        let mut journal = Vec::new();
        crate::optuna_compat::write_journal_with_attrs(
            &mut journal,
            &config,
            &study_attrs,
            &[crate::optuna_compat::ExportTrial::new(&trial, None)],
        )
        .unwrap();

        let storage = MemStorage::new();
        let report = import_journal(Cursor::new(journal), &storage).unwrap();
        assert_eq!(report.committed, 1);
        assert_eq!(
            storage.study_user_attrs(StudyId::new(0)).unwrap()["dataset"],
            serde_json::json!({"sha": "abc"})
        );
        let imported = storage.get_trial(TrialId::new(0)).unwrap();
        assert_eq!(
            imported.user_attrs["note"],
            serde_json::json!({"owner": "user"})
        );
        assert!(
            imported
                .user_attrs
                .keys()
                .all(|key| !key.starts_with("atune:"))
        );
    }

    #[test]
    fn exported_constraints_import_as_typed_trial_state() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"constraints","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.5]},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
        );
        let storage = Arc::new(MemStorage::new());
        let report = import_journal(Cursor::new(text.as_bytes()), storage.as_ref()).unwrap();
        assert_eq!(report.committed, 1);
        assert_eq!(report.incompatible, 0);

        let reader = StudyReader::new(storage, StudyId::new(0)).unwrap();
        let trial = reader
            .snapshot()
            .view()
            .get(atune_core::id::TrialNumber::new(0))
            .unwrap();
        assert_eq!(trial.constraints, vec![0.5]);
    }

    #[test]
    fn public_export_import_snapshot_preserves_constraints_best_and_front() {
        let source_storage = Arc::new(MemStorage::new());
        let source = Study::builder()
            .storage(Arc::clone(&source_storage) as Arc<dyn Storage>)
            .budget(Budget::trials(2))
            .create(StudyConfig::new("snapshot-round-trip"))
            .unwrap();
        source
            .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
                let first = ctx.meta().number.get() == 0;
                let constraints: &[f64] = if first { &[1.0] } else { &[-1.0] };
                ctx.record_constraints(constraints)?;
                let value = if first { 0.0 } else { 1.0 };
                Ok(value.into())
            })
            .unwrap();

        let source_snapshot = source.snapshot().unwrap();
        let source_constraints: Vec<Vec<f64>> = source_snapshot
            .view()
            .all()
            .map(|trial| trial.constraints.clone())
            .collect();
        let source_best = source_snapshot.best_trial().map(|trial| trial.number);
        let source_front: Vec<_> = source_snapshot
            .pareto_front()
            .into_iter()
            .map(|trial| trial.number)
            .collect();

        let mut journal = Vec::new();
        crate::optuna_compat::export_study(&source, &mut journal).unwrap();

        let destination_storage = Arc::new(MemStorage::new());
        let report = import_journal(Cursor::new(journal), destination_storage.as_ref()).unwrap();
        assert_eq!(report.committed, 2);
        let destination = StudyReader::new(destination_storage, StudyId::new(0)).unwrap();
        let imported_snapshot = destination.snapshot();
        let imported_constraints: Vec<Vec<f64>> = imported_snapshot
            .view()
            .all()
            .map(|trial| trial.constraints.clone())
            .collect();

        assert_eq!(imported_constraints, source_constraints);
        assert_eq!(
            imported_snapshot.best_trial().map(|trial| trial.number),
            source_best
        );
        assert_eq!(
            imported_snapshot
                .pareto_front()
                .into_iter()
                .map(|trial| trial.number)
                .collect::<Vec<_>>(),
            source_front
        );
    }

    #[test]
    fn empty_constraint_vector_remains_undeclared() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"unconstrained","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[]},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
        );
        let storage = MemStorage::new();
        let report = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();

        assert_eq!(report.committed, 1);
        assert_eq!(
            storage
                .get_state(atune_core::pareto::constraint_scope(
                    StudyId::new(0),
                    TrialId::new(0),
                ))
                .unwrap(),
            None
        );
    }

    #[test]
    fn non_finite_constraint_is_rejected_before_destination_mutation() {
        let text = format!(
            concat!(
                r#"{{"op_code":0,"study_name":"non-finite-constraint","directions":[1]}}"#,
                "\n",
                "{}",
            ),
            template_trial_line(
                "1.0",
                "{}",
                "{}",
                r#"{"atune:constraints":["@@atune_nonfinite:nan@@"]}"#,
            ),
        );
        let storage = MemStorage::new();
        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

        assert!(matches!(error, Error::Storage(reason) if reason.contains("non-finite")));
        assert_eq!(storage.study_count().unwrap(), 0);
        assert_eq!(storage.trial_count().unwrap(), 0);
        assert_eq!(
            storage
                .get_state(atune_core::pareto::constraint_scope(
                    StudyId::new(0),
                    TrialId::new(0),
                ))
                .unwrap(),
            None
        );
    }

    #[test]
    fn ragged_constraint_widths_abort_before_destination_mutation() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"ragged","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.5]},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":2.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.25,0.75]},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
        );
        let storage = MemStorage::new();
        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

        assert!(
            matches!(error, Error::Incompatible { reason, .. } if reason.contains("constraint"))
        );
        assert_eq!(storage.study_count().unwrap(), 0);
        assert_eq!(storage.trial_count().unwrap(), 0);
        assert_eq!(
            storage
                .get_state(atune_core::pareto::constraint_scope(
                    StudyId::new(0),
                    TrialId::new(0),
                ))
                .unwrap(),
            None
        );
    }

    #[test]
    fn incompatible_and_accepted_ragged_rows_abort_before_destination_mutation() {
        let unsupported =
            serde_json::to_string(r#"{"name":"FutureDistribution","attributes":{}}"#).unwrap();
        let text = format!(
            concat!(
                r#"{{"op_code":0,"study_name":"incompatible-ragged","directions":[1]}}"#,
                "\n",
                "{}",
                "{}",
            ),
            template_trial_line(
                "1.0",
                &format!(r#"{{"x":{unsupported}}}"#),
                r#"{"x":0}"#,
                r#"{"atune:constraints":[0.5]}"#,
            ),
            template_trial_line("2.0", "{}", "{}", r#"{"atune:constraints":[0.25,0.75]}"#,),
        );
        let storage = MemStorage::new();
        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

        assert!(
            matches!(error, Error::Incompatible { reason, .. } if reason.contains("ragged constraint widths"))
        );
        assert_eq!(storage.study_count().unwrap(), 0);
        assert_eq!(storage.trial_count().unwrap(), 0);
        assert_eq!(
            storage
                .get_state(atune_core::pareto::constraint_scope(
                    StudyId::new(0),
                    TrialId::new(0),
                ))
                .unwrap(),
            None
        );
    }

    #[test]
    fn two_incompatible_ragged_rows_abort_before_destination_mutation() {
        let unsupported =
            serde_json::to_string(r#"{"name":"FutureDistribution","attributes":{}}"#).unwrap();
        let text = format!(
            concat!(
                r#"{{"op_code":0,"study_name":"only-incompatible-ragged","directions":[1]}}"#,
                "\n",
                "{}",
                "{}",
            ),
            template_trial_line(
                "1.0",
                &format!(r#"{{"x":{unsupported}}}"#),
                r#"{"x":0}"#,
                r#"{"atune:constraints":[0.5]}"#,
            ),
            template_trial_line(
                "2.0",
                &format!(r#"{{"x":{unsupported}}}"#),
                r#"{"x":0}"#,
                r#"{"atune:constraints":[0.25,0.75]}"#,
            ),
        );
        let storage = MemStorage::new();
        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

        assert!(
            matches!(error, Error::Incompatible { reason, .. } if reason.contains("ragged constraint widths"))
        );
        assert_eq!(storage.study_count().unwrap(), 0);
        assert_eq!(storage.trial_count().unwrap(), 0);
        assert_eq!(
            storage
                .get_state(atune_core::pareto::constraint_scope(
                    StudyId::new(0),
                    TrialId::new(0),
                ))
                .unwrap(),
            None
        );
    }

    #[test]
    fn malformed_trial_wins_over_a_later_ragged_constraint_width() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"precedence","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.5]},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":null,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.25,0.75]},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
        );
        let storage = MemStorage::new();
        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

        assert!(matches!(error, Error::Storage(reason) if reason.contains("complete trial 1")));
        assert_eq!(storage.study_count().unwrap(), 0);
        assert_eq!(storage.trial_count().unwrap(), 0);
    }

    #[test]
    fn constraint_widths_are_independent_between_source_studies() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"one-dimensional","directions":[1]}"#,
            "\n",
            r#"{"op_code":0,"study_name":"two-dimensional","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.5]},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
            r#"{"op_code":4,"study_id":1,"state":1,"value":2.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.25,0.75]},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
        );
        let storage = MemStorage::new();
        let report = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();

        assert_eq!(report.studies, 2);
        assert_eq!(report.committed, 2);
        assert_eq!(report.incompatible, 0);
        assert_eq!(
            storage
                .get_state(atune_core::pareto::constraint_scope(
                    StudyId::new(0),
                    TrialId::new(0),
                ))
                .unwrap()
                .unwrap()
                .decode::<atune_core::pareto::TrialConstraints>()
                .unwrap()
                .values,
            vec![0.5]
        );
        assert_eq!(
            storage
                .get_state(atune_core::pareto::constraint_scope(
                    StudyId::new(1),
                    TrialId::new(1),
                ))
                .unwrap()
                .unwrap()
                .decode::<atune_core::pareto::TrialConstraints>()
                .unwrap()
                .values,
            vec![0.25, 0.75]
        );
    }

    #[test]
    fn deleted_study_skips_constraint_metadata_and_width_validation() {
        let text = format!(
            concat!(
                r#"{{"op_code":0,"study_name":"deleted","directions":[1]}}"#,
                "\n",
                "{}",
                "{}",
                "{}",
                r#"{{"op_code":1,"study_id":0}}"#,
                "\n",
                r#"{{"op_code":0,"study_name":"surviving","directions":[1]}}"#,
                "\n",
                "{}",
            ),
            template_trial_line("1.0", "{}", "{}", r#"{"atune:constraints":[0.5]}"#),
            template_trial_line("2.0", "{}", "{}", r#"{"atune:constraints":[0.25,0.75]}"#,),
            template_trial_line("3.0", "{}", "{}", r#"{"atune:constraints":"historical"}"#,),
            template_trial_line_for_study(1, "4.0", "{}", "{}", r#"{"atune:constraints":[-1.0]}"#,),
        );
        let storage = MemStorage::new();
        let report = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();

        assert_eq!(report.parsed, 4);
        assert_eq!(report.studies, 1);
        assert_eq!(report.attempted, 1);
        assert_eq!(report.committed, 1);
        assert_eq!(report.incompatible, 4);
        assert_eq!(storage.study_count().unwrap(), 1);
        assert_eq!(storage.trial_count().unwrap(), 1);
        let surviving = storage.get_trial(TrialId::new(0)).unwrap();
        assert_eq!(surviving.single_objective_value(), Some(4.0));
        assert_eq!(
            storage
                .get_state(atune_core::pareto::constraint_scope(
                    StudyId::new(0),
                    TrialId::new(0),
                ))
                .unwrap()
                .unwrap()
                .decode::<atune_core::pareto::TrialConstraints>()
                .unwrap()
                .values,
            vec![-1.0]
        );
        storage
            .get_trial(TrialId::new(1))
            .expect_err("trial 1 must not exist");
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum FaultPoint {
        Constraints,
        Report,
        Terminal,
        AbandonRace,
    }

    struct FaultState {
        point: FaultPoint,
        fired: bool,
        raw_trial_calls: usize,
        atomic_calls: usize,
        study_create_calls: usize,
    }

    /// A `MemStorage` wrapper used to exercise capability selection and batch
    /// publication without changing production backends.
    struct FaultStorage {
        inner: Arc<MemStorage>,
        lifecycle: FaultLifecycle,
        atomic: bool,
        late_failure: bool,
        study_failure: Option<usize>,
    }

    struct FaultLifecycle {
        inner: Arc<MemStorage>,
        state: Arc<Mutex<FaultState>>,
    }

    impl FaultStorage {
        fn new(point: FaultPoint) -> Self {
            Self::with_atomic(point, false)
        }

        fn with_atomic(point: FaultPoint, atomic: bool) -> Self {
            let inner = Arc::new(MemStorage::new());
            let state = Arc::new(Mutex::new(FaultState {
                point,
                fired: false,
                raw_trial_calls: 0,
                atomic_calls: 0,
                study_create_calls: 0,
            }));
            Self {
                inner: Arc::clone(&inner),
                lifecycle: FaultLifecycle { inner, state },
                atomic,
                late_failure: false,
                study_failure: None,
            }
        }

        fn with_late_failure(point: FaultPoint) -> Self {
            let mut storage = Self::with_atomic(point, true);
            storage.late_failure = true;
            storage
        }

        fn with_study_failure(fail_at: usize) -> Self {
            let mut storage = Self::with_atomic(FaultPoint::Terminal, true);
            storage.study_failure = Some(fail_at);
            storage
        }

        fn raw_trial_calls(&self) -> usize {
            self.lifecycle.state.lock().unwrap().raw_trial_calls
        }

        fn mark_raw_trial_call(&self) {
            self.lifecycle.state.lock().unwrap().raw_trial_calls += 1;
        }

        fn atomic_calls(&self) -> usize {
            self.lifecycle.state.lock().unwrap().atomic_calls
        }
    }

    impl FaultLifecycle {
        fn backend(&self) -> &dyn TrialLifecycleStorage {
            self.inner.trial_lifecycle().unwrap()
        }

        fn take(&self, point: FaultPoint) -> bool {
            let mut state = self.state.lock().unwrap();
            if state.point == point && !state.fired {
                state.fired = true;
                true
            } else {
                false
            }
        }
    }

    impl Storage for FaultStorage {
        fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
            let mut state = self.lifecycle.state.lock().unwrap();
            let index = state.study_create_calls;
            state.study_create_calls += 1;
            let should_fail = self.study_failure == Some(index);
            drop(state);
            if should_fail {
                return Err(Error::Storage(format!(
                    "injected study creation failure at index {index}"
                )));
            }
            self.inner.create_study(cfg)
        }

        fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
            self.inner.study_config(study)
        }

        fn create_trial(
            &self,
            study: StudyId,
            template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            self.mark_raw_trial_call();
            self.inner.create_trial(study, template)
        }

        fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
            self.mark_raw_trial_call();
            self.inner.try_transition(trial, from, to)
        }

        fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
            self.mark_raw_trial_call();
            self.inner.write_params(trial, batch)
        }

        fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
            self.mark_raw_trial_call();
            self.inner.report(trial, step, values)
        }

        fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
            self.mark_raw_trial_call();
            self.inner.set_values(trial, values)
        }

        fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
            self.mark_raw_trial_call();
            self.inner.set_error(trial, message)
        }

        fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
            self.mark_raw_trial_call();
            self.inner.heartbeat(trial, now_millis)
        }

        fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
            self.inner.put_state(scope, blob)
        }

        fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
            self.inner.get_state(scope)
        }

        fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
            Some(&self.lifecycle)
        }

        fn atomic_import(&self) -> Option<&dyn AtomicImportStorage> {
            self.atomic.then_some(self)
        }

        fn sync(
            &self,
            study: StudyId,
            cursor: StorageCursor,
        ) -> Result<(Vec<TrialDelta>, StorageCursor)> {
            self.inner.sync(study, cursor)
        }

        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            self.inner.get_trial(trial)
        }
    }

    impl TrialLifecycleStorage for FaultLifecycle {
        fn reserve_and_create_if_budget(
            &self,
            request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            self.backend().reserve_and_create_if_budget(request)
        }

        fn abandon(&self, request: AbandonRequest) -> Result<bool> {
            if self.take(FaultPoint::AbandonRace) {
                return Ok(false);
            }
            self.backend().abandon(request)
        }

        fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
            self.backend().observe(trial)
        }

        fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
            self.backend().claim(request)
        }

        fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
            self.backend().renew(request)
        }

        fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
            self.backend().fail_stale(request)
        }

        fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
            if matches!(&request.mutation, FencedMutation::PutConstraints { .. })
                && self.take(FaultPoint::Constraints)
            {
                return Err(Error::Incompatible {
                    param: "constraints".to_owned(),
                    reason: "injected post-claim incompatibility".to_owned(),
                });
            }
            if matches!(&request.mutation, FencedMutation::Report { .. })
                && self.take(FaultPoint::Report)
            {
                return Err(Error::Storage("injected fenced report failure".to_owned()));
            }
            self.backend().fenced_mutate(request)
        }

        fn terminal(&self, request: TerminalRequest) -> Result<()> {
            self.backend().terminal(request)
        }

        fn terminal_with_intent(
            &self,
            request: TerminalRequest,
            intent: atune_core::storage::FinalizationIntent,
        ) -> Result<OutboxKey> {
            if self.take(FaultPoint::Terminal) {
                return Err(Error::Storage("injected terminal failure".to_owned()));
            }
            self.backend().terminal_with_intent(request, intent)
        }

        fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
            self.backend().advance_outbox(request)
        }
    }

    impl AtomicImportStorage for FaultStorage {
        fn import_batch(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
            self.lifecycle.state.lock().unwrap().atomic_calls += 1;
            if let Some(fail_at) = self.study_failure {
                // Forward a failure from an isolated faulting shadow. This
                // wrapper probe does not prove a real backend rollback.
                let mut shadow = Self::with_atomic(FaultPoint::Terminal, false);
                shadow.study_failure = Some(fail_at);
                return apply_import_batch(&shadow, batch);
            }
            if !self.late_failure {
                return self.inner.import_batch(batch);
            }

            // Force a backend-only late constraint conflict after the importer
            // has submitted one complete batch. MemStorage must roll back its
            // private shadow, including the newly allocated study/trials.
            let mut late = batch.clone();
            if late.trials.len() < 2 {
                return Err(Error::Storage(
                    "late-failure probe requires two staged trials".to_owned(),
                ));
            }
            late.trials[0].constraints = Some(vec![0.5]);
            late.trials[1].constraints = Some(vec![0.25, 0.75]);
            self.inner.import_batch(&late)
        }
    }

    fn complete_template_journal(distribution: &str, internal: &str) -> String {
        let distribution = serde_json::to_string(distribution).unwrap();
        format!(
            concat!(
                "{{\"op_code\":0,\"study_name\":\"faults\",\"directions\":[1]}}\n",
                "{{\"op_code\":4,\"study_id\":0,\"state\":1,\"value\":1.0,\"values\":null,",
                "\"distributions\":{{\"x\":{distribution}}},\"params\":{{\"x\":{internal}}},",
                "\"user_attrs\":{{}},\"system_attrs\":{{}},\"intermediate_values\":{{}}}}\n"
            ),
            distribution = distribution,
            internal = internal,
        )
    }

    /// Template helper exercising native system constraint attrs.
    fn system_template(system: JsonValue) -> String {
        let mut op: JsonValue =
            serde_json::from_str(&template_trial_line("1.0", "{}", "{}", "{}")).unwrap();
        op["system_attrs"] = system;
        format!("{op}\n")
    }

    #[test]
    fn system_constraint_list_and_named_keys_merge_in_numeric_then_lexical_order() {
        let first = system_template(serde_json::json!({
            "constraints": [-1.0, -2.0], "constraints:1": -3.0,
            "constraints:10": -10.0, "constraints:2": -4.0,
            "constraints:a": -5.0, "constraints:z": -6.0,
            "sampler": {"foreign": true}
        }));
        let text = format!(
            "{{\"op_code\":0,\"study_name\":\"keys\",\"directions\":[1]}}\n{first}{{\"op_code\":9,\"trial_id\":0,\"system_attr\":{{\"constraints:2\":-7.0}}}}\n"
        );
        let storage = Arc::new(MemStorage::new());
        let report = import_journal(Cursor::new(text), storage.as_ref()).unwrap();
        assert_eq!(report.committed, 1);
        assert_eq!(report.skipped_total(), 1);
        let reader = StudyReader::new(storage, StudyId::new(0)).unwrap();
        assert_eq!(
            reader.snapshot().view().all().next().unwrap().constraints,
            vec![-1.0, -3.0, -7.0, -10.0, -5.0, -6.0]
        );
    }

    #[test]
    fn inconsistent_constraint_keys_abort_even_with_equal_width_and_skipped_trial() {
        for incompatible_trial in [false, true] {
            let first = system_template(serde_json::json!({"constraints:a": -1.0}));
            let mut second: JsonValue =
                serde_json::from_str(&system_template(serde_json::json!({"constraints:b": -2.0})))
                    .unwrap();
            if incompatible_trial {
                second["params"] = serde_json::json!({"x": 0});
                second["distributions"] =
                    serde_json::json!({"x": "{\"name\":\"FutureDistribution\",\"attributes\":{}}"});
            }
            let text = format!(
                "{{\"op_code\":0,\"study_name\":\"keys\",\"directions\":[1]}}\n{first}{second}\n"
            );
            let storage = MemStorage::new();
            let error = import_journal(Cursor::new(text), &storage).unwrap_err();
            assert!(
                matches!(error, Error::Incompatible { reason, .. } if reason.contains("constraint key set"))
            );
            assert_eq!(storage.study_count().unwrap(), 0);
            assert_eq!(storage.trial_count().unwrap(), 0);
        }
    }

    #[test]
    fn canonical_constraints_win_over_legacy_alias_and_user_keys_stay_metadata() {
        let mut op: JsonValue =
            serde_json::from_str(&system_template(serde_json::json!({"constraints": [-1.0]})))
                .unwrap();
        op["user_attrs"] = serde_json::json!({"atune:constraints": [99.0, 100.0], "constraints": [5.0], "constraints:metadata": 6.0});
        let text = format!("{{\"op_code\":0,\"study_name\":\"alias\",\"directions\":[1]}}\n{op}\n");
        let storage = Arc::new(MemStorage::new());
        import_journal(Cursor::new(text), storage.as_ref()).unwrap();
        let reader = StudyReader::new(storage, StudyId::new(0)).unwrap();
        let snapshot = reader.snapshot();
        let trial = snapshot.view().all().next().unwrap();
        assert_eq!(trial.constraints, vec![-1.0]);
        assert_eq!(trial.user_attrs["constraints"], serde_json::json!([5.0]));
        assert_eq!(
            trial.user_attrs["constraints:metadata"],
            serde_json::json!(6.0)
        );
        assert!(!trial.user_attrs.contains_key("atune:constraints"));
    }

    #[test]
    fn empty_parameter_names_are_explicit_incompatibilities_in_both_forms() {
        let distribution = "{\"name\":\"FloatDistribution\",\"attributes\":{\"low\":0,\"high\":1,\"step\":null,\"log\":false}}";
        let granular = format!(
            "{{\"op_code\":4,\"study_id\":0}}\n{{\"op_code\":5,\"trial_id\":0,\"param_name\":\"\",\"param_value_internal\":0.5,\"distribution\":{}}}\n",
            serde_json::to_string(distribution).unwrap()
        );
        let template = template_trial_line(
            "1.0",
            &serde_json::json!({"": distribution}).to_string(),
            "{\"\":0.5}",
            "{}",
        );
        let orphan_distribution = template_trial_line(
            "1.0",
            &serde_json::json!({"": distribution}).to_string(),
            "{}",
            "{}",
        );
        for trial in [granular, template, orphan_distribution] {
            let text =
                format!("{{\"op_code\":0,\"study_name\":\"empty\",\"directions\":[1]}}\n{trial}");
            let storage = MemStorage::new();
            let error = import_journal(Cursor::new(text), &storage).unwrap_err();
            assert!(
                matches!(error, Error::Incompatible { reason, .. } if reason.contains("empty parameter names"))
            );
            assert_eq!(storage.study_count().unwrap(), 0);
        }
    }

    #[test]
    fn discard_trials_is_validated_and_counted_without_removing_trials() {
        let start = format!(
            "{{\"op_code\":0,\"study_name\":\"discard\",\"directions\":[1]}}\n{}",
            system_template(serde_json::json!({}))
        );
        let storage = MemStorage::new();
        let report = import_journal(
            Cursor::new(format!("{start}{{\"op_code\":10,\"trial_ids\":[0]}}\n")),
            &storage,
        )
        .unwrap();
        assert_eq!(report.committed, 1);
        assert_eq!(report.skipped_total(), 1);
        assert!(report.skipped_notes()[0].contains("trials kept"));
        for fields in [
            serde_json::json!({}),
            serde_json::json!({"trial_ids": null}),
            serde_json::json!({"trial_ids": ["0"]}),
            serde_json::json!({"trial_ids": [-1]}),
            serde_json::json!({"trial_ids": [1]}),
        ] {
            let mut op = fields;
            op["op_code"] = serde_json::json!(10);
            let storage = MemStorage::new();
            let error =
                import_journal(Cursor::new(format!("{start}{op}\n")), &storage).unwrap_err();
            assert!(matches!(error, Error::Storage(reason) if reason.contains("DISCARD_TRIALS")));
            assert_eq!(storage.study_count().unwrap(), 0);
        }
    }

    #[test]
    fn naive_offset_and_z_datetimes_are_accepted_and_remain_import_time() {
        for timestamp in [
            "2026-10-10T13:09:04.577408+00:00",
            "2026-10-10T15:09:04.577408+02:00",
            "2026-10-10T13:09:04.577408Z",
            "2026-10-10T13:09:04.577408",
        ] {
            let mut op: JsonValue =
                serde_json::from_str(&system_template(serde_json::json!({}))).unwrap();
            op["datetime_start"] = serde_json::json!(timestamp);
            op["datetime_complete"] = serde_json::json!(timestamp);
            let text =
                format!("{{\"op_code\":0,\"study_name\":\"datetime\",\"directions\":[1]}}\n{op}\n");
            let storage = MemStorage::new();
            assert_eq!(
                import_journal(Cursor::new(text), &storage)
                    .unwrap()
                    .committed,
                1
            );
            assert_eq!(
                storage
                    .get_trial(TrialId::new(0))
                    .unwrap()
                    .created_at_millis,
                0
            );
        }
    }

    #[test]
    fn malformed_rustuna_string_attrs_and_constraints_abort_before_mutation() {
        let start = "{\"op_code\":0,\"study_name\":\"strings\",\"directions\":[1]}\n{\"op_code\":4,\"study_id\":0}\n";
        for op in [
            serde_json::json!({"op_code":8,"trial_id":0,"user_attr_str":{"x":null},"user_attr":{"rustuna":null}}),
            serde_json::json!({"op_code":9,"trial_id":0,"system_attr_str":{"constraints:c":"garbage"}}),
            serde_json::json!({"op_code":9,"trial_id":0,"system_attr_str":{"constraints:c":"NaN"}}),
            serde_json::json!({"op_code":9,"trial_id":0,"system_attr":{"constraints:c":"1.0"}}),
            serde_json::json!({"op_code":9,"trial_id":0,"system_attr":{"constraints":[null]}}),
        ] {
            let storage = MemStorage::new();
            assert!(matches!(
                import_journal(Cursor::new(format!("{start}{op}\n")), &storage),
                Err(Error::Storage(_))
            ));
            assert_eq!(storage.study_count().unwrap(), 0);
        }
    }

    fn template_trial_line(
        value: &str,
        distributions: &str,
        params: &str,
        user_attrs: &str,
    ) -> String {
        template_trial_line_for_study(0, value, distributions, params, user_attrs)
    }

    fn template_trial_line_for_study(
        study_id: usize,
        value: &str,
        distributions: &str,
        params: &str,
        user_attrs: &str,
    ) -> String {
        let line = serde_json::json!({
            "op_code": 4,
            "study_id": study_id,
            "state": 1,
            "value": serde_json::from_str::<serde_json::Value>(value).unwrap(),
            "values": serde_json::Value::Null,
            "distributions":
                serde_json::from_str::<serde_json::Value>(distributions).unwrap(),
            "params": serde_json::from_str::<serde_json::Value>(params).unwrap(),
            "user_attrs": serde_json::from_str::<serde_json::Value>(user_attrs).unwrap(),
            "system_attrs": {},
            "intermediate_values": {},
        });
        format!("{}\n", serde_json::to_string(&line).unwrap())
    }

    #[test]
    fn malformed_trial_aborts_before_any_destination_creation() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"malformed","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0}"#,
            "\n",
            r#"{"op_code":5,"trial_id":0,"param_name":"x","param_value_internal":1}"#,
            "\n",
        );
        let storage = MemStorage::new();
        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();
        assert!(matches!(error, Error::Storage(_)));
        assert!(!matches!(error, Error::Incompatible { .. }));
        storage
            .study_config(StudyId::new(0))
            .expect_err("failed import must not publish a study");
        storage
            .get_trial(TrialId::new(0))
            .expect_err("failed import must not publish a trial");
    }

    #[test]
    fn semantic_incompatibility_is_counted_without_a_ghost_trial() {
        let text =
            complete_template_journal(r#"{"name":"FutureDistribution","attributes":{}}"#, "0");
        let storage = MemStorage::new();
        let report = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();
        assert_eq!(report.parsed, 1);
        assert_eq!(report.attempted, 0);
        assert_eq!(report.committed, 0);
        assert_eq!(report.incompatible, 1);
        assert_eq!(report.failed, 0);
        assert_eq!(report.skipped_total(), 1);
        storage
            .get_trial(TrialId::new(0))
            .expect_err("incompatible import must not publish a trial");
    }

    #[test]
    fn importer_calls_atomic_capability_once_without_raw_trial_writes() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"atomic-probe","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0}"#,
            "\n",
            r#"{"op_code":7,"trial_id":0,"step":0,"intermediate_value":0.5}"#,
            "\n",
            r#"{"op_code":6,"trial_id":0,"state":1,"values":[1.0]}"#,
            "\n",
        );
        let storage = FaultStorage::with_atomic(FaultPoint::Report, true);
        let report = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();
        assert_eq!(report.committed, 1);
        assert_eq!(storage.atomic_calls(), 1);
        assert_eq!(storage.raw_trial_calls(), 0);
    }

    #[test]
    fn unsupported_storage_is_rejected_before_any_writes() {
        let text = complete_template_journal(
            r#"{"name":"FloatDistribution","attributes":{"low":0.0,"high":2.0,"log":false,"step":null}}"#,
            "1.0",
        );
        let storage = FaultStorage::new(FaultPoint::Terminal);
        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();
        assert!(
            matches!(error, Error::Unsupported(reason) if reason.contains("AtomicImportStorage"))
        );
        assert_eq!(storage.inner.study_count().unwrap(), 0);
        assert_eq!(storage.inner.trial_count().unwrap(), 0);
        assert_eq!(storage.raw_trial_calls(), 0);
    }

    #[test]
    fn atomic_publication_failure_rolls_back_the_complete_import() {
        let first = complete_template_journal(
            r#"{"name":"FloatDistribution","attributes":{"low":0.0,"high":2.0,"log":false,"step":null}}"#,
            "1.0",
        );
        let second = complete_template_journal(
            r#"{"name":"FloatDistribution","attributes":{"low":0.0,"high":2.0,"log":false,"step":null}}"#,
            "1.5",
        );
        let second_trial = second.split_once('\n').unwrap().1;
        let text = format!("{first}{second_trial}");
        let storage = FaultStorage::with_late_failure(FaultPoint::Constraints);

        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

        assert!(matches!(error, Error::Conflict(_)));
        assert_eq!(storage.atomic_calls(), 1);
        assert_eq!(storage.inner.study_count().unwrap(), 0);
        assert_eq!(storage.inner.trial_count().unwrap(), 0);
        assert_eq!(storage.raw_trial_calls(), 0);
    }

    #[test]
    fn atomic_first_study_failure_forwards_isolated_shadow_error() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"first-failure","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
        );
        let storage = FaultStorage::with_study_failure(0);

        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

        assert!(matches!(error, Error::Storage(reason) if reason.contains("index 0")));
        assert_eq!(storage.atomic_calls(), 1);
        assert_eq!(storage.inner.study_count().unwrap(), 0);
        assert_eq!(storage.inner.trial_count().unwrap(), 0);
    }

    #[test]
    fn atomic_later_study_failure_forwards_isolated_shadow_error() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"first","directions":[1]}"#,
            "\n",
            r#"{"op_code":0,"study_name":"later-failure","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
        );
        let storage = FaultStorage::with_study_failure(1);

        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

        assert!(matches!(error, Error::Storage(reason) if reason.contains("index 1")));
        assert_eq!(storage.atomic_calls(), 1);
        assert_eq!(storage.inner.study_count().unwrap(), 0);
        assert_eq!(storage.inner.trial_count().unwrap(), 0);
    }

    // These tests exercise the doc-hidden core interpreter directly against an
    // isolated fault backend. They prove per-trial lifecycle cleanup, not the
    // all-or-none publication boundary proved by the atomic importer tests.
    #[test]
    fn interpreter_fenced_report_fault_aborts_and_cleans_up_claim() {
        let batch = interpreter_batch(vec![interpreter_trial(
            Vec::new(),
            vec![(0, vec![0.5])],
            None,
            BatchOutcome::Complete(vec![1.0]),
        )]);
        let storage = FaultStorage::new(FaultPoint::Report);

        let error = apply_import_batch(&storage, &batch).unwrap_err();

        assert!(matches!(error, Error::Storage(_)));
        assert_eq!(
            storage.get_trial(TrialId::new(0)).unwrap().state,
            TrialState::Failed
        );
        assert_eq!(storage.raw_trial_calls(), 0);
    }

    #[test]
    fn interpreter_terminal_fault_aborts_and_cleans_up_claim() {
        let batch = interpreter_batch(vec![interpreter_trial(
            vec![(
                "x".to_owned(),
                Distribution::float(0.0, 2.0).unwrap(),
                ParamValue::F64(1.0),
            )],
            Vec::new(),
            None,
            BatchOutcome::Complete(vec![1.0]),
        )]);
        let storage = FaultStorage::new(FaultPoint::Terminal);

        let error = apply_import_batch(&storage, &batch).unwrap_err();

        assert!(matches!(error, Error::Storage(_)));
        assert_eq!(
            storage.get_trial(TrialId::new(0)).unwrap().state,
            TrialState::Failed
        );
        assert_eq!(storage.raw_trial_calls(), 0);
    }

    #[test]
    fn interpreter_post_claim_incompatibility_leaves_failed_tombstone() {
        let batch = interpreter_batch(vec![interpreter_trial(
            Vec::new(),
            Vec::new(),
            Some(vec![0.5]),
            BatchOutcome::Complete(vec![1.0]),
        )]);
        let storage = FaultStorage::new(FaultPoint::Constraints);

        let result = apply_import_batch(&storage, &batch).unwrap();

        assert!(matches!(
            result.outcomes.as_slice(),
            [ImportTrialOutcome::Incompatible { param, reason }]
                if param == "constraints" && reason.contains("injected post-claim incompatibility")
        ));
        let trial = storage.get_trial(TrialId::new(0)).unwrap();
        assert_eq!(trial.state, TrialState::Failed);
        assert!(
            trial
                .error
                .as_deref()
                .is_some_and(|error| error.contains("injected post-claim incompatibility"))
        );
        assert_eq!(storage.raw_trial_calls(), 0);
    }

    #[test]
    fn interpreter_lost_abandon_race_is_a_failure_not_an_incompatible_skip() {
        let batch = interpreter_batch(vec![
            interpreter_trial(
                vec![(
                    "x".to_owned(),
                    Distribution::float(0.0, 2.0).unwrap(),
                    ParamValue::F64(1.0),
                )],
                Vec::new(),
                None,
                BatchOutcome::Complete(vec![1.0]),
            ),
            interpreter_trial(
                vec![(
                    "x".to_owned(),
                    Distribution::int(0, 2).unwrap(),
                    ParamValue::I64(1),
                )],
                Vec::new(),
                None,
                BatchOutcome::Complete(vec![1.0]),
            ),
        ]);
        let storage = FaultStorage::new(FaultPoint::AbandonRace);

        let error = apply_import_batch(&storage, &batch).unwrap_err();

        assert!(matches!(error, Error::LostRace));
        assert_eq!(
            storage.get_trial(TrialId::new(0)).unwrap().state,
            TrialState::Complete
        );
        assert_eq!(
            storage.get_trial(TrialId::new(1)).unwrap().state,
            TrialState::Waiting
        );
        assert_eq!(storage.raw_trial_calls(), 0);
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
        assert_eq!(report.parsed, 1);
        assert_eq!(report.attempted, 1);
        assert_eq!(report.committed, 1);
        assert_eq!(report.incompatible, 0);
        assert_eq!(report.failed, 0);
        assert_eq!(report.count(), report.trials);

        let config = storage.study_config(StudyId::new(0)).unwrap();
        assert_eq!(config.name(), "g");
        assert_eq!(config.directions(), [Direction::Minimize]);

        let trial = storage.get_trial(TrialId::new(0)).unwrap();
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
        let trial = storage.get_trial(TrialId::new(0)).unwrap();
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
        let trial = storage.get_trial(TrialId::new(0)).unwrap();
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
        let trial = storage.get_trial(TrialId::new(0)).unwrap();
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
        let trial = storage.get_trial(TrialId::new(0)).unwrap();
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
        let config = storage.study_config(StudyId::new(0)).unwrap();
        assert_eq!(
            config.directions(),
            [Direction::Minimize, Direction::Maximize]
        );
        let trial = storage.get_trial(TrialId::new(0)).unwrap();
        assert_eq!(trial.objective_value(), Some(&[1.5, 2.5][..]));
    }
}
