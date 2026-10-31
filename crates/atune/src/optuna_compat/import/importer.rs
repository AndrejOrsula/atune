use std::collections::{BTreeMap, BTreeSet};
use std::io::BufRead;

use atune_core::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use atune_core::space::{CatChoiceValue, CatChoices, Distribution, ParamValue, Scale};
use atune_core::storage::{
    ImportBatch, ImportBatchResult, ImportOutcome as BatchOutcome, ImportStudy, ImportTrial,
    ImportTrialOutcome, ParamWrite, Storage,
};
use atune_core::study::{ResourceUnit, StudyConfig};
use serde_json::Value;

use super::constraints;
use super::input;
use super::model;
use super::model::{ModelAdmission, PendingModel, PendingParam, PendingStudy, PendingTrial};

// Optuna `TrialState` integers.
pub(super) const STATE_RUNNING: i64 = 0;
pub(super) const STATE_COMPLETE: i64 = 1;
pub(super) const STATE_PRUNED: i64 = 2;
pub(super) const STATE_FAIL: i64 = 3;

/// The default maximum number of source bytes admitted by an Optuna import.
pub const DEFAULT_IMPORT_MAX_SOURCE_BYTES: usize = 64 * 1024 * 1024;
/// The default maximum content bytes admitted for one JSONL line.
pub const DEFAULT_IMPORT_MAX_LINE_BYTES: usize = 64 * 1024 * 1024;
/// The default maximum number of decoded JSON operations.
pub const DEFAULT_IMPORT_MAX_OPERATIONS: usize = 1_048_576;
/// The default maximum number of entries retained in the pending model.
pub const DEFAULT_IMPORT_MAX_MODEL_ENTRIES: usize = 1_048_576;

pub(super) const IMPORT_SOURCE_BYTES_RESOURCE: &str = "Optuna import source bytes";
pub(super) const IMPORT_LINE_BYTES_RESOURCE: &str = "Optuna import line bytes";
pub(super) const IMPORT_OPERATIONS_RESOURCE: &str = "Optuna import operations";
pub(super) const IMPORT_MODEL_ENTRIES_RESOURCE: &str = "Optuna import model entries";
pub(super) const IMPORT_MODEL_BYTES_RESOURCE: &str = "Optuna import model bytes";

/// Finite admission limits for an Optuna journal import.
///
/// The defaults are deliberately finite. Larger finite values may be selected
/// for a trusted source, but zero and `usize::MAX` are rejected when the import
/// starts; there is no unchecked or unlimited sentinel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImportOptions {
    pub(super) source_bytes: usize,
    pub(super) line_bytes: usize,
    pub(super) operations: usize,
    pub(super) model_entries: usize,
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
    pub(super) fn note(&mut self, reason: impl Into<String>) {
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
    pub(super) fn incompatible(&mut self, param: &str, reason: &str) {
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
    input::parse_ops(reader, &options, |op| {
        model::build_model_op(&op, &mut model, &mut report)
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

pub(super) fn resource_limit(resource: &str, limit: usize) -> Error {
    Error::ResourceLimit {
        resource: resource.to_owned(),
        limit,
    }
}

/// A completely validated trial ready for atomic batch publication.
#[derive(Debug)]
struct StagedTrial {
    study: usize,
    params: Vec<ParamWrite>,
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
pub(super) fn malformed(reason: impl Into<String>) -> Error {
    Error::Storage(format!("malformed Optuna journal: {}", reason.into()))
}

/// Builds the typed semantic incompatibility used by the report boundary.
pub(super) fn incompatible(param: impl Into<String>, reason: impl Into<String>) -> Error {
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
                    && let Some(width) =
                        constraints::source_constraint_width(trial, max_model_entries)?
                {
                    constraint_widths.push((trial.study, width));
                }
                report.incompatible(&param, &reason);
            }
            Err(error) => return Err(error),
        }
    }
    constraints::validate_constraint_widths(studies, &constraint_widths)?;
    constraints::validate_constraint_keys(studies, trials, max_model_entries)?;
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
    let mut names = BTreeSet::new();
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
                params.push(ParamWrite {
                    name: param.name.clone(),
                    distribution,
                    value,
                });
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
                Ok(protocol) => config = config.with_seed_protocol(protocol),
                Err(reason) => report.incompatible("study attr `atune:seed_protocol`", reason),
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
/// [`SeedProtocol`].
///
/// A present field this cannot represent exactly rejects the whole attribute,
/// with the reason the caller records as an incompatibility, rather than being
/// guessed: a `pairing` other than the two labels `export` writes, an
/// `aggregate` that is not one of its labels (a non-string included), or a seed
/// count that is not an integer in `u32` range (never clamped). An absent field
/// keeps its default.
fn parse_seed_protocol(value: &Value) -> std::result::Result<SeedProtocol, &'static str> {
    const UNSUPPORTED: &str = "value is not a supported seed protocol";
    let object = value.as_object().ok_or(UNSUPPORTED)?;
    let mut protocol = SeedProtocol::new();
    if let Some(tune) = object.get("tune_seeds") {
        protocol = protocol.with_tune_seeds(
            seed_count(tune).ok_or("`tune_seeds` is not an integer in the u32 range")?,
        );
    }
    if let Some(test) = object.get("test_seeds") {
        protocol = protocol.with_test_seeds(
            seed_count(test).ok_or("`test_seeds` is not an integer in the u32 range")?,
        );
    }
    if let Some(pairing) = object.get("pairing") {
        protocol = protocol.with_pairing(match pairing.as_str() {
            Some("paired") => Pairing::Paired,
            Some("independent") => Pairing::Independent,
            _ => return Err("`pairing` is neither `paired` nor `independent`"),
        });
    }
    if let Some(aggregate) = object.get("aggregate") {
        let aggregate = aggregate
            .as_str()
            .and_then(parse_aggregate)
            .ok_or("`aggregate` is not a supported aggregate label")?;
        protocol = protocol.with_aggregate(aggregate);
    }
    Ok(protocol)
}

/// A seed count exactly as recorded: a JSON integer that fits `u32`.
fn seed_count(value: &Value) -> Option<u32> {
    value.as_u64().and_then(|count| u32::try_from(count).ok())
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
                    constraints = constraints::parse_constraints(value, max_model_entries)?;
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
        constraints =
            constraints::effective_constraints(trial, max_model_entries)?.map(|(_, values)| values);
    }
    Ok((error, constraints, user_attrs))
}

// -------------------------------------------------------------- value mapping

/// Builds a `(Distribution, ParamValue)` for one recorded param. Every field
/// is validated before a destination reservation is requested.
fn build_param(param: &PendingParam) -> Result<(Distribution, ParamValue)> {
    map_distribution(&param.distribution, param.internal, &param.name)
}

/// A distribution's `log` flag: absent means linear, and anything but a
/// boolean is malformed, as a non-numeric `step` is. Optuna always writes a
/// boolean, so reading another value as `false` would silently turn a
/// log-scale parameter linear.
fn log_attribute(value: Option<&Value>, param_name: &str) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(Value::Bool(log)) => Ok(*log),
        Some(_) => Err(malformed(format!(
            "param `{param_name}` log is not a boolean"
        ))),
    }
}

/// The core distribution/value mapping (Optuna → atune).
pub(super) fn map_distribution(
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
            let log = log_attribute(attr("log"), param_name)?;
            let step = match attr("step") {
                None | Some(Value::Null) => None,
                Some(value) => Some(tolerant_f64(value).ok_or_else(|| {
                    malformed(format!("param `{param_name}` float step is not numeric"))
                })?),
            };
            let dist =
                Distribution::try_new_with_float_options(low, high, Scale::from_log(log), step)?;
            Ok((dist, ParamValue::F64(internal)))
        }
        "IntDistribution" => {
            let low = attr("low")
                .and_then(tolerant_i64)
                .ok_or_else(|| malformed(format!("param `{param_name}` int low missing")))?;
            let high = attr("high")
                .and_then(tolerant_i64)
                .ok_or_else(|| malformed(format!("param `{param_name}` int high missing")))?;
            let log = log_attribute(attr("log"), param_name)?;
            let step = match attr("step") {
                None => 1,
                Some(value) => tolerant_i64(value).ok_or_else(|| {
                    malformed(format!("param `{param_name}` int step is not an integer"))
                })?,
            };
            let dist =
                Distribution::try_new_with_int_options(low, high, Scale::from_log(log), step)?;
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
                let typed = choices
                    .iter()
                    .map(typed_choice)
                    .collect::<core::result::Result<Vec<_>, String>>()
                    .map_err(|reason| incompatible(param_name, reason))?;
                let dist = CatChoices::try_new_with_typed_choices(typed)
                    .map(Distribution::new_with_categorical_choices)
                    .map_err(|error| {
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

/// A categorical choice as atune's typed payload, labelled as Python's `str()`
/// labels it: the label `suggest_categorical` records for the same choice, so
/// imported trials share a schema with the trials a Python study adds.
/// JSON `null` has no payload and stays the string choice `None`; an
/// integer outside `i64`, an array or an object is incompatible.
fn typed_choice(choice: &Value) -> core::result::Result<(String, CatChoiceValue), String> {
    match choice {
        Value::String(text) => Ok((text.clone(), CatChoiceValue::String(text.clone()))),
        Value::Bool(flag) => {
            let label = if *flag { "True" } else { "False" };
            Ok((label.to_owned(), CatChoiceValue::Bool(*flag)))
        }
        Value::Number(number) => {
            if let Some(integer) = number.as_i64() {
                Ok((integer.to_string(), CatChoiceValue::I64(integer)))
            } else if number.is_f64()
                && let Some(float) = number.as_f64()
            {
                Ok((python_float_str(float), CatChoiceValue::F64(float)))
            } else {
                Err(format!(
                    "categorical integer choice {number} is outside i64"
                ))
            }
        }
        Value::Null => Ok(("None".to_owned(), CatChoiceValue::String("None".to_owned()))),
        Value::Array(_) | Value::Object(_) => Err("categorical choice is not a scalar".to_owned()),
    }
}

/// Python's `str()` of a finite float: the shortest digits that read back
/// exactly, the nearer candidate on an exact tie, positional from `1e-04` up to
/// `1e16` with at least one fractional digit, else scientific with a signed
/// exponent of at least two digits (`1e-05`, `1e+16`).
pub(super) fn python_float_str(value: f64) -> String {
    let magnitude = value.abs();
    // `{:e}` gives the shortest digits that round-trip, but breaks an exact tie
    // between two of them upward; the correctly rounded string of the same
    // length breaks it to even, as Python does, whenever it round-trips too.
    let shortest = format!("{magnitude:e}");
    let length = shortest.split('e').next().map_or(1, |mantissa| {
        mantissa.bytes().filter(u8::is_ascii_digit).count()
    });
    let nearest = format!("{magnitude:.*e}", length.saturating_sub(1));
    let formatted = if nearest.parse::<f64>() == Ok(magnitude) {
        nearest
    } else {
        shortest
    };
    let (mantissa, exponent) = formatted.split_once('e').unwrap_or((&formatted, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if !(-5 < exponent && exponent < 16) {
        let (lead, rest) = digits.split_at(1);
        let fraction = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        return format!(
            "{sign}{lead}{fraction}e{exponent_sign}{:02}",
            exponent.unsigned_abs()
        );
    }
    // The decimal point sits `exponent + 1` digits into `digits`, which is in
    // `-3..=16` here.
    let point = exponent + 1;
    if point <= 0 {
        let zeros = "0".repeat(usize::try_from(-point).unwrap_or(0));
        return format!("{sign}0.{zeros}{digits}");
    }
    let point = usize::try_from(point).unwrap_or(0);
    if digits.len() <= point {
        let zeros = "0".repeat(point - digits.len());
        format!("{sign}{digits}{zeros}.0")
    } else {
        let (whole, fraction) = digits.split_at(point);
        format!("{sign}{whole}.{fraction}")
    }
}

// -------------------------------------------------------------- scalar helpers

/// A numeric field, tolerating both JSON numbers and the non-finite sentinels.
pub(super) fn tolerant_f64(value: &Value) -> Option<f64> {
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
pub(super) fn parse_optional_values(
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
pub(super) fn parse_distribution_doc(
    text: &str,
    max_bytes: usize,
    max_entries: usize,
) -> Result<Option<Value>> {
    let sanitized = input::sanitize_non_finite_limited(text, max_bytes)?;
    input::preflight_json_entries(sanitized.as_ref(), max_entries)?;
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
