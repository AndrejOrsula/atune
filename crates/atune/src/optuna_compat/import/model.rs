//! The pending source model the Optuna journal importer folds operations
//! into: studies, trials and parameters as recorded, with the admission
//! accounting that bounds their growth before destination reconstruction.

use std::collections::{BTreeMap, BTreeSet};

use atune_core::error::Result;
use atune_core::study::Direction;
use serde_json::Value;

use super::super::mapping::{
    self, OP_CREATE_STUDY, OP_CREATE_TRIAL, OP_SET_STUDY_USER_ATTR, STATE_COMPLETE, STATE_FAIL,
    STATE_PRUNED, STATE_RUNNING,
};
use super::importer::{
    IMPORT_MODEL_BYTES_RESOURCE, IMPORT_MODEL_ENTRIES_RESOURCE, ImportOptions, ImportReport,
};
use super::{importer, input};

// Optuna `JournalOperation` op codes (verified against Optuna 5.0.0). The
// codes the export also writes (0, 2, 4) are shared with `mapping`.
const OP_DELETE_STUDY: i64 = 1;
const OP_SET_STUDY_SYSTEM_ATTR: i64 = 3;
const OP_SET_TRIAL_PARAM: i64 = 5;
const OP_SET_TRIAL_STATE_VALUES: i64 = 6;
const OP_SET_TRIAL_INTERMEDIATE_VALUE: i64 = 7;
const OP_SET_TRIAL_USER_ATTR: i64 = 8;
const OP_SET_TRIAL_SYSTEM_ATTR: i64 = 9;
const OP_DISCARD_TRIALS: i64 = 10;

/// A study being reconstructed: its journal identity, config seeds and the
/// `atune:`-prefixed provenance attrs to restore.
#[derive(Debug)]
pub(super) struct PendingStudy {
    pub(super) name: String,
    pub(super) directions: Vec<Direction>,
    pub(super) user_attrs: Vec<(String, Value)>,
    pub(super) deleted: bool,
}

/// A trial being reconstructed, in whichever op-4 form produced it.
#[derive(Debug)]
pub(super) struct PendingTrial {
    /// The journal study this trial belongs to (0-based, creation order).
    pub(super) study: usize,
    /// The Optuna `TrialState` integer, once a `SET_TRIAL_STATE_VALUES` (or a
    /// template `CREATE_TRIAL`) has supplied one. `None` = still unfinished.
    pub(super) state: Option<i64>,
    /// The objective vector, once known (op 6 `values`, or template
    /// `value`/`values`).
    pub(super) objective: Option<Vec<f64>>,
    pub(super) params: Vec<PendingParam>,
    /// Intermediate reports, keyed by step (last write wins), so iteration is
    /// ascending by step.
    pub(super) intermediates: BTreeMap<u64, f64>,
    pub(super) user_attrs: Vec<(String, Value)>,
    pub(super) system_attrs: Vec<(String, Value)>,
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
            system_attrs: Vec::new(),
        }
    }
}

/// The source model folded incrementally while the journal is decoded.
///
/// It replays the journal as Optuna 5.0.0's `JournalStorageReplayResult`
/// (`optuna/storages/journal/_storage.py`) does: Optuna appends an
/// operation before replaying it, so a journal it wrote holds operations its
/// own replay rejects, and every rejection rule is mirrored here. `studies` and
/// `trials` are indexed by Optuna's study and trial ids, so an operation Optuna
/// rejects must not take an index.
#[derive(Debug)]
pub(super) struct PendingModel {
    pub(super) studies: Vec<PendingStudy>,
    pub(super) trials: Vec<PendingTrial>,
    /// The names of the studies not deleted. Their bytes are admitted once,
    /// with the study.
    live_study_names: BTreeSet<String>,
    /// Per (study, parameter name), the lowest trial index holding the
    /// parameter: the trial whose distribution `_apply_set_trial_param` checks
    /// a new one against. One key per admitted parameter name at most.
    param_holders: BTreeMap<(usize, String), usize>,
    admission: ModelAdmission,
}

impl PendingModel {
    pub(super) fn new(options: &ImportOptions) -> Self {
        Self {
            studies: Vec::new(),
            trials: Vec::new(),
            live_study_names: BTreeSet::new(),
            param_holders: BTreeMap::new(),
            admission: ModelAdmission {
                max_entries: options.model_entries,
                entries: 0,
                max_json_bytes: options.source_bytes,
                json_bytes: 0,
            },
        }
    }
}

/// Accounts model collection growth and retained JSON values before a clone or
/// typed collection allocation is performed.
#[derive(Debug)]
pub(super) struct ModelAdmission {
    max_entries: usize,
    entries: usize,
    max_json_bytes: usize,
    json_bytes: usize,
}

impl ModelAdmission {
    fn admit_entries(&mut self, count: usize) -> Result<()> {
        self.entries = checked_admission(
            self.entries,
            count,
            self.max_entries,
            IMPORT_MODEL_ENTRIES_RESOURCE,
        )?;
        Ok(())
    }

    fn admit_bytes(&mut self, count: usize) -> Result<()> {
        self.json_bytes = checked_admission(
            self.json_bytes,
            count,
            self.max_json_bytes,
            IMPORT_MODEL_BYTES_RESOURCE,
        )?;
        Ok(())
    }

    fn admit_json(&mut self, value: &Value) -> Result<()> {
        let (bytes, entries) = json_shape(
            value,
            self.max_entries.saturating_sub(self.entries),
            self.max_json_bytes.saturating_sub(self.json_bytes),
        )?;
        self.admit_shape(bytes, entries)
    }

    pub(super) fn admit_json_array(&mut self, values: &[Value]) -> Result<()> {
        let mut bytes = 2usize;
        let mut entries = values.len();
        if entries > self.max_entries.saturating_sub(self.entries) {
            return Err(importer::resource_limit(
                IMPORT_MODEL_ENTRIES_RESOURCE,
                self.max_entries,
            ));
        }
        for (index, value) in values.iter().enumerate() {
            let (value_bytes, value_entries) = json_shape(
                value,
                self.max_entries
                    .saturating_sub(self.entries)
                    .saturating_sub(entries),
                self.max_json_bytes
                    .saturating_sub(self.json_bytes)
                    .saturating_sub(bytes),
            )?;
            bytes = bytes
                .checked_add(value_bytes)
                .and_then(|bytes| bytes.checked_add(usize::from(index > 0)))
                .ok_or_else(|| {
                    importer::resource_limit(IMPORT_MODEL_BYTES_RESOURCE, self.max_json_bytes)
                })?;
            entries = entries.checked_add(value_entries).ok_or_else(|| {
                importer::resource_limit(IMPORT_MODEL_ENTRIES_RESOURCE, self.max_entries)
            })?;
        }
        self.admit_shape(bytes, entries)
    }

    fn admit_shape(&mut self, bytes: usize, entries: usize) -> Result<()> {
        let next_entries = checked_admission(
            self.entries,
            entries,
            self.max_entries,
            IMPORT_MODEL_ENTRIES_RESOURCE,
        )?;
        let next_bytes = checked_admission(
            self.json_bytes,
            bytes,
            self.max_json_bytes,
            IMPORT_MODEL_BYTES_RESOURCE,
        )?;
        self.entries = next_entries;
        self.json_bytes = next_bytes;
        Ok(())
    }
}

/// Adds `count` to `current`, failing with a resource-limit error for
/// `resource` when the sum overflows or exceeds `max`.
fn checked_admission(current: usize, count: usize, max: usize, resource: &str) -> Result<usize> {
    let next = current
        .checked_add(count)
        .ok_or_else(|| importer::resource_limit(resource, max))?;
    if next > max {
        return Err(importer::resource_limit(resource, max));
    }
    Ok(next)
}

/// Computes a checked upper bound for a JSON value's encoded size and the
/// number of entries in its arrays/objects. The traversal uses an explicit
/// stack so deeply nested source JSON cannot consume the Rust call stack. The
/// supplied limits stop traversal before an oversized collection is expanded.
fn json_shape(value: &Value, max_entries: usize, max_bytes: usize) -> Result<(usize, usize)> {
    let mut bytes = 0usize;
    let mut entries = 0usize;
    let mut pending = vec![value];
    while let Some(value) = pending.pop() {
        shape_value(
            value,
            &mut pending,
            &mut bytes,
            &mut entries,
            max_entries,
            max_bytes,
        )?;
    }
    Ok((bytes, entries))
}

fn shape_value<'value>(
    value: &'value Value,
    pending: &mut Vec<&'value Value>,
    bytes: &mut usize,
    entries: &mut usize,
    max_entries: usize,
    max_bytes: usize,
) -> Result<()> {
    match value {
        Value::Null => checked_shape_bytes(bytes, 4, max_bytes),
        Value::Bool(value) => checked_shape_bytes(bytes, if *value { 4 } else { 5 }, max_bytes),
        Value::Number(value) => checked_shape_bytes(bytes, value.to_string().len(), max_bytes),
        Value::String(value) => checked_shape_bytes(bytes, json_string_len(value)?, max_bytes),
        Value::Array(values) => {
            shape_array(values, pending, bytes, entries, max_entries, max_bytes)
        }
        Value::Object(values) => {
            shape_object(values, pending, bytes, entries, max_entries, max_bytes)
        }
    }
}

fn shape_array<'value>(
    values: &'value [Value],
    pending: &mut Vec<&'value Value>,
    bytes: &mut usize,
    entries: &mut usize,
    max_entries: usize,
    max_bytes: usize,
) -> Result<()> {
    shape_container_header(values.len(), bytes, entries, max_entries, max_bytes)?;
    pending.extend(values.iter());
    Ok(())
}

fn shape_object<'value>(
    values: &'value serde_json::Map<String, Value>,
    pending: &mut Vec<&'value Value>,
    bytes: &mut usize,
    entries: &mut usize,
    max_entries: usize,
    max_bytes: usize,
) -> Result<()> {
    shape_container_header(values.len(), bytes, entries, max_entries, max_bytes)?;
    for (key, value) in values {
        checked_shape_bytes(bytes, json_string_len(key)?, max_bytes)?;
        checked_shape_bytes(bytes, 1, max_bytes)?;
        pending.push(value);
    }
    Ok(())
}

fn shape_container_header(
    len: usize,
    bytes: &mut usize,
    entries: &mut usize,
    max_entries: usize,
    max_bytes: usize,
) -> Result<()> {
    checked_shape_bytes(bytes, 2, max_bytes)?;
    *entries = checked_admission(*entries, len, max_entries, IMPORT_MODEL_ENTRIES_RESOURCE)?;
    checked_shape_bytes(bytes, len.saturating_sub(1), max_bytes)
}

fn checked_shape_bytes(bytes: &mut usize, added: usize, limit: usize) -> Result<()> {
    *bytes = bytes
        .checked_add(added)
        .ok_or_else(|| importer::resource_limit(IMPORT_MODEL_BYTES_RESOURCE, limit))?;
    if *bytes > limit {
        return Err(importer::resource_limit(IMPORT_MODEL_BYTES_RESOURCE, limit));
    }
    Ok(())
}

fn json_string_len(value: &str) -> Result<usize> {
    let mut length = 2usize;
    for byte in value.bytes() {
        let added = match byte {
            b'"' | b'\\' => 2,
            0x00..=0x1f => 6,
            _ => 1,
        };
        length = length
            .checked_add(added)
            .ok_or_else(|| importer::resource_limit(IMPORT_MODEL_BYTES_RESOURCE, usize::MAX))?;
    }
    Ok(length)
}

/// One recorded parameter: its name, its parsed distribution document (the
/// stringified `distribution` field), and Optuna's float internal value.
#[derive(Debug)]
pub(super) struct PendingParam {
    pub(super) name: String,
    pub(super) distribution: Value,
    pub(super) internal: f64,
}

/// Folds one decoded operation into the pending study/trial model, dispatching
/// on the op code as Optuna's `JournalStorageReplayResult.apply_logs` does.
pub(super) fn build_model_op(
    op: &Value,
    model: &mut PendingModel,
    report: &mut ImportReport,
) -> Result<()> {
    match op.get("op_code").and_then(Value::as_i64) {
        Some(OP_CREATE_STUDY) => apply_create_study(op, model),
        Some(OP_DELETE_STUDY) => apply_delete_study(op, model, report),
        Some(OP_SET_STUDY_USER_ATTR) => apply_set_study_user_attr(op, model),
        Some(OP_SET_STUDY_SYSTEM_ATTR) => apply_set_study_system_attr(op, model, report),
        Some(OP_CREATE_TRIAL) => apply_create_trial(op, model, report),
        Some(OP_SET_TRIAL_PARAM) => apply_set_trial_param(op, model, report),
        Some(OP_SET_TRIAL_STATE_VALUES) => apply_set_trial_state_values(op, model, report),
        Some(OP_SET_TRIAL_INTERMEDIATE_VALUE) => {
            apply_set_trial_intermediate_value(op, model, report)
        }
        Some(OP_SET_TRIAL_USER_ATTR) => apply_set_trial_user_attr(op, model, report),
        Some(OP_SET_TRIAL_SYSTEM_ATTR) => apply_set_trial_system_attr(op, model, report),
        Some(OP_DISCARD_TRIALS) => apply_discard_trials(op, model, report),
        Some(other) => {
            report.incompatible(
                &format!("op code {other}"),
                "Optuna operation is not represented by atune",
            );
            Ok(())
        }
        None => Err(importer::malformed("operation has no integer op_code")),
    }
}

/// `CREATE_STUDY` (op 0).
fn apply_create_study(op: &Value, model: &mut PendingModel) -> Result<()> {
    let name = op
        .get("study_name")
        .and_then(Value::as_str)
        .ok_or_else(|| importer::malformed("CREATE_STUDY has no string study_name"))?
        .to_owned();
    let directions = parse_directions(op.get("directions"), &mut model.admission)?;
    // `_apply_create_study`: a name a live study holds is a
    // `create_study(load_if_exists=True)` resume or a lost creation race, and
    // takes no study id.
    if model.live_study_names.contains(&name) {
        return Ok(());
    }
    model.admission.admit_entries(1)?;
    model.admission.admit_bytes(name.len())?;
    model.live_study_names.insert(name.clone());
    model.studies.push(PendingStudy {
        name,
        directions,
        user_attrs: Vec::new(),
        deleted: false,
    });
    Ok(())
}

/// `DELETE_STUDY` (op 1).
fn apply_delete_study(
    op: &Value,
    model: &mut PendingModel,
    report: &mut ImportReport,
) -> Result<()> {
    let index =
        study_index(op).ok_or_else(|| importer::malformed("DELETE_STUDY has no valid study_id"))?;
    let study = model
        .studies
        .get_mut(index)
        .ok_or_else(|| importer::malformed("DELETE_STUDY references an unknown study_id"))?;
    if !study.deleted {
        model.live_study_names.remove(&study.name);
    }
    study.deleted = true;
    report.incompatible(&format!("study {index}"), "deleted study is not imported");
    Ok(())
}

/// `SET_STUDY_USER_ATTR` (op 2).
fn apply_set_study_user_attr(op: &Value, model: &mut PendingModel) -> Result<()> {
    let index = study_index(op)
        .ok_or_else(|| importer::malformed("SET_STUDY_USER_ATTR has no valid study_id"))?;
    let study = model
        .studies
        .get_mut(index)
        .ok_or_else(|| importer::malformed("SET_STUDY_USER_ATTR references an unknown study_id"))?;
    let attrs = attr_map(op, "user_attr", "user_attr_str")?;
    retain_user_attrs(&mut study.user_attrs, attrs, &mut model.admission)
}

/// `SET_STUDY_SYSTEM_ATTR` (op 3): validated, then skipped.
fn apply_set_study_system_attr(
    op: &Value,
    model: &PendingModel,
    report: &mut ImportReport,
) -> Result<()> {
    let index = study_index(op)
        .ok_or_else(|| importer::malformed("SET_STUDY_SYSTEM_ATTR has no valid study_id"))?;
    if model.studies.get(index).is_none() {
        return Err(importer::malformed(
            "SET_STUDY_SYSTEM_ATTR references an unknown study_id",
        ));
    }
    attr_map(op, "system_attr", "system_attr_str")?;
    report.incompatible(
        "study system attr",
        "Optuna sampler state has no atune representation",
    );
    Ok(())
}

/// `CREATE_TRIAL` (op 4), in either form.
fn apply_create_trial(
    op: &Value,
    model: &mut PendingModel,
    report: &mut ImportReport,
) -> Result<()> {
    let study =
        study_index(op).ok_or_else(|| importer::malformed("CREATE_TRIAL has no valid study_id"))?;
    // `_apply_create_trial`: a trial of a deleted study takes no trial id, so
    // later trial ids stay Optuna's.
    if model.studies.get(study).is_some_and(|study| study.deleted) {
        report.note("CREATE_TRIAL for a deleted study skipped, as Optuna 5 replays it");
        return Ok(());
    }
    model.admission.admit_entries(1)?;
    let mut trial = PendingTrial::new(study);
    if is_template_form(op) {
        populate_template(&mut trial, op, report, &mut model.admission)?;
    }
    let trial_id = model.trials.len();
    for param in &trial.params {
        hold_param(&mut model.param_holders, study, &param.name, trial_id);
    }
    model.trials.push(trial);
    Ok(())
}

/// `SET_TRIAL_PARAM` (op 5).
fn apply_set_trial_param(
    op: &Value,
    model: &mut PendingModel,
    report: &mut ImportReport,
) -> Result<()> {
    let Some(trial_id) = updatable_trial(op, &model.trials, "SET_TRIAL_PARAM", report)? else {
        return Ok(());
    };
    let param = param_from_op(op, &mut model.admission)?;
    let study = model.trials[trial_id].study;
    if !param_is_compatible(model, study, &param) {
        report.note(
            "SET_TRIAL_PARAM incompatible with the study's distribution skipped, \
             as Optuna 5 replays it",
        );
        return Ok(());
    }
    model.admission.admit_entries(1)?;
    hold_param(&mut model.param_holders, study, &param.name, trial_id);
    model.trials[trial_id].params.push(param);
    Ok(())
}

/// `SET_TRIAL_STATE_VALUES` (op 6).
fn apply_set_trial_state_values(
    op: &Value,
    model: &mut PendingModel,
    report: &mut ImportReport,
) -> Result<()> {
    let Some(trial_id) = updatable_trial(op, &model.trials, "SET_TRIAL_STATE_VALUES", report)?
    else {
        return Ok(());
    };
    let state = op
        .get("state")
        .and_then(Value::as_i64)
        .ok_or_else(|| importer::malformed("SET_TRIAL_STATE_VALUES has no integer state"))?;
    // `_apply_set_trial_state_values`: RUNNING on a running trial is the pop of
    // a trial another worker already runs, rejected whole. A trial
    // created without a state is running.
    let running = model.trials[trial_id]
        .state
        .is_none_or(|current| current == STATE_RUNNING);
    if state == STATE_RUNNING && running {
        report.note("SET_TRIAL_STATE_VALUES re-RUNNING skipped, as Optuna 5 replays it");
        return Ok(());
    }
    let objective = importer::parse_optional_values(op.get("values"), &mut model.admission)?;
    let trial = &mut model.trials[trial_id];
    trial.state = Some(state);
    // Optuna assigns `values` only when the operation carries some.
    if objective.is_some() {
        trial.objective = objective;
    }
    Ok(())
}

/// `SET_TRIAL_INTERMEDIATE_VALUE` (op 7).
fn apply_set_trial_intermediate_value(
    op: &Value,
    model: &mut PendingModel,
    report: &mut ImportReport,
) -> Result<()> {
    if updatable_trial(op, &model.trials, "SET_TRIAL_INTERMEDIATE_VALUE", report)?.is_some() {
        apply_intermediate_op(op, &mut model.trials, &mut model.admission)?;
    }
    Ok(())
}

/// `SET_TRIAL_USER_ATTR` (op 8).
fn apply_set_trial_user_attr(
    op: &Value,
    model: &mut PendingModel,
    report: &mut ImportReport,
) -> Result<()> {
    let Some(trial_id) = updatable_trial(op, &model.trials, "SET_TRIAL_USER_ATTR", report)? else {
        return Ok(());
    };
    let attrs = attr_map(op, "user_attr", "user_attr_str")?;
    retain_user_attrs(
        &mut model.trials[trial_id].user_attrs,
        attrs,
        &mut model.admission,
    )
}

/// `SET_TRIAL_SYSTEM_ATTR` (op 9): constraints kept, other keys skipped.
fn apply_set_trial_system_attr(
    op: &Value,
    model: &mut PendingModel,
    report: &mut ImportReport,
) -> Result<()> {
    let Some(trial_id) = updatable_trial(op, &model.trials, "SET_TRIAL_SYSTEM_ATTR", report)?
    else {
        return Ok(());
    };
    let attrs = attr_map(op, "system_attr", "system_attr_str")?;
    retain_system_attrs(
        &mut model.trials[trial_id],
        attrs,
        op.get("system_attr_str").is_some(),
        report,
        &mut model.admission,
    )
}

/// `DISCARD_TRIALS` (op 10, rustuna only): validated, then skipped.
fn apply_discard_trials(op: &Value, model: &PendingModel, report: &mut ImportReport) -> Result<()> {
    validate_discard_trials(op, model.trials.len())?;
    report.note(
        "DISCARD_TRIALS (op 10) skipped; trials kept, matching Optuna 5 and rustuna default replay",
    );
    Ok(())
}

/// Admits and appends one user-attr map, in source order.
fn retain_user_attrs(
    retained: &mut Vec<(String, Value)>,
    attrs: &serde_json::Map<String, Value>,
    admission: &mut ModelAdmission,
) -> Result<()> {
    for (key, value) in attrs {
        admission.admit_entries(1)?;
        admission.admit_bytes(key.len())?;
        admission.admit_json(value)?;
        retained.push((key.clone(), value.clone()));
    }
    Ok(())
}

/// Optuna's `_trial_exists_and_updatable`: the index of the trial an update
/// names, or `None` once that trial finished, when Optuna's replay ignores the
/// update. An unknown trial id stays malformed source data.
fn updatable_trial(
    op: &Value,
    trials: &[PendingTrial],
    op_name: &str,
    report: &mut ImportReport,
) -> Result<Option<usize>> {
    let trial_id = trial_index(op)
        .filter(|&trial_id| trial_id < trials.len())
        .ok_or_else(|| importer::malformed(format!("{op_name} references an unknown trial_id")))?;
    if matches!(
        trials[trial_id].state,
        Some(STATE_COMPLETE | STATE_PRUNED | STATE_FAIL)
    ) {
        report.note(format!(
            "{op_name} after the trial finished skipped, as Optuna 5 replays it"
        ));
        return Ok(None);
    }
    Ok(Some(trial_id))
}

/// Records `trial_id` as holding `name` in `study` if no earlier trial does.
fn hold_param(
    holders: &mut BTreeMap<(usize, String), usize>,
    study: usize,
    name: &str,
    trial_id: usize,
) {
    holders
        .entry((study, name.to_owned()))
        .and_modify(|holder| *holder = (*holder).min(trial_id))
        .or_insert(trial_id);
}

/// `_apply_set_trial_param`: a parameter is set only if its distribution is
/// compatible (`check_distribution_compatibility`) with the one recorded by the
/// study's earliest trial that holds the parameter.
fn param_is_compatible(model: &PendingModel, study: usize, param: &PendingParam) -> bool {
    let Some(&holder) = model.param_holders.get(&(study, param.name.clone())) else {
        return true;
    };
    // The holder records the name by construction; its last write wins, as
    // Optuna's params dict keeps it.
    model.trials[holder]
        .params
        .iter()
        .rev()
        .find(|recorded| recorded.name == param.name)
        .is_none_or(|recorded| {
            distributions_compatible(&recorded.distribution, &param.distribution)
        })
}

/// Optuna 5.0.0's `check_distribution_compatibility` over two distribution
/// documents: the same class, the same `log` for a float or int, and equal
/// choices for a categorical. A field this cannot read counts as compatible,
/// so the malformed document still fails its own validation.
fn distributions_compatible(old: &Value, new: &Value) -> bool {
    let (Some(name), Some(new_name)) = (
        old.get("name").and_then(Value::as_str),
        new.get("name").and_then(Value::as_str),
    ) else {
        return true;
    };
    if name != new_name {
        return false;
    }
    match name {
        "FloatDistribution" | "IntDistribution" => {
            equal_where_readable(log_flag(old), log_flag(new), |old, new| old == new)
        }
        "CategoricalDistribution" => {
            equal_where_readable(choices(old), choices(new), choices_equal)
        }
        _ => true,
    }
}

/// `equal` over two readable fields; an unreadable one counts as equal.
fn equal_where_readable<T>(
    old: Option<T>,
    new: Option<T>,
    equal: impl FnOnce(T, T) -> bool,
) -> bool {
    match (old, new) {
        (Some(old), Some(new)) => equal(old, new),
        _ => true,
    }
}

/// `CategoricalDistribution.__eq__` over the choices.
fn choices_equal(old: &[Value], new: &[Value]) -> bool {
    old.len() == new.len() && old.iter().zip(new).all(|(old, new)| python_equal(old, new))
}

/// A float or int distribution document's `log`: absent is the constructor
/// default `False`; `None` if unreadable.
fn log_flag(document: &Value) -> Option<bool> {
    match document.get("attributes")?.get("log") {
        None => Some(false),
        Some(Value::Bool(log)) => Some(*log),
        Some(_) => None,
    }
}

/// A categorical distribution document's choices, if readable.
fn choices(document: &Value) -> Option<&[Value]> {
    document
        .get("attributes")?
        .get("choices")?
        .as_array()
        .map(Vec::as_slice)
}

/// Python `==` between two JSON scalar choices, as `_categorical_choice_equal`
/// applies it: `True == 1 == 1.0`, an integer equals a float only exactly, and
/// the sanitized non-finite markers (NaN equal to NaN there) compare as strings.
fn python_equal(left: &Value, right: &Value) -> bool {
    match (python_number(left), python_number(right)) {
        (Some(left), Some(right)) => numbers_equal(left, right),
        (None, None) => left == right,
        _ => false,
    }
}

/// A bool or number choice as Python's numeric tower sees it: its integer
/// value, if integral in JSON, and its float value.
fn python_number(value: &Value) -> Option<(Option<i128>, f64)> {
    match value {
        Value::Bool(flag) => Some((Some(i128::from(*flag)), f64::from(u8::from(*flag)))),
        Value::Number(number) => Some((
            number
                .as_i64()
                .map(i128::from)
                .or_else(|| number.as_u64().map(i128::from)),
            number.as_f64()?,
        )),
        _ => None,
    }
}

/// Python `==` between two [`python_number`]s.
///
/// Python's `int == float` is exact. A JSON number is finite, and the integer
/// is an `i64` or `u64`: a whole float outside that range saturates the cast
/// to an `i128` bound no such integer reaches.
#[expect(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    reason = "Python's `==` between two floats is exact, and so is choice equality; \
              a saturating cast of a whole float is exact inside the integer's range"
)]
fn numbers_equal(left: (Option<i128>, f64), right: (Option<i128>, f64)) -> bool {
    match (left, right) {
        ((Some(left), _), (Some(right), _)) => left == right,
        ((Some(integer), _), (None, float)) | ((None, float), (Some(integer), _)) => {
            float.fract() == 0.0 && float as i128 == integer
        }
        ((None, left), (None, right)) => left == right,
    }
}

/// Selects rustuna string attrs in preference to its JSON dummy map.
fn attr_map<'a>(
    op: &'a Value,
    field: &str,
    string_field: &str,
) -> Result<&'a serde_json::Map<String, Value>> {
    let string_values = op.get(string_field);
    let attrs = string_values
        .or_else(|| op.get(field))
        .and_then(Value::as_object)
        .ok_or_else(|| {
            importer::malformed(format!("operation has no object {field}/{string_field}"))
        })?;
    if string_values.is_some() && attrs.values().any(|value| !value.is_string()) {
        return Err(importer::malformed(format!(
            "{string_field} contains a non-string value"
        )));
    }
    Ok(attrs)
}

fn validate_param_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(importer::incompatible(
            "parameter name",
            "empty parameter names are unsupported by atune's search space",
        ));
    }
    Ok(())
}

fn validate_discard_trials(op: &Value, trials: usize) -> Result<()> {
    let ids = op
        .get("trial_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| importer::malformed("DISCARD_TRIALS has no array trial_ids"))?;
    for id in ids {
        let id = id
            .as_u64()
            .and_then(|id| usize::try_from(id).ok())
            .ok_or_else(|| importer::malformed("DISCARD_TRIALS has an invalid trial id"))?;
        if id >= trials {
            return Err(importer::malformed(
                "DISCARD_TRIALS references an unknown trial_id",
            ));
        }
    }
    Ok(())
}

fn retain_system_attrs(
    trial: &mut PendingTrial,
    attrs: &serde_json::Map<String, Value>,
    string_values: bool,
    report: &mut ImportReport,
    admission: &mut ModelAdmission,
) -> Result<()> {
    for (key, value) in attrs {
        retain_system_attr(trial, key, value, string_values, report, admission)?;
    }
    Ok(())
}

fn retain_system_attr(
    trial: &mut PendingTrial,
    key: &str,
    value: &Value,
    string_values: bool,
    report: &mut ImportReport,
    admission: &mut ModelAdmission,
) -> Result<()> {
    if !is_constraint_attr(key) {
        report.incompatible(
            "trial system attr",
            "Optuna sampler state has no atune representation",
        );
        return Ok(());
    }
    admission.admit_entries(1)?;
    admission.admit_bytes(key.len())?;
    admission.admit_json(value)?;
    let retained = if string_values {
        parse_system_constraint(key, value, admission)?
    } else {
        value.clone()
    };
    trial.system_attrs.push((key.to_owned(), retained));
    Ok(())
}

fn is_constraint_attr(key: &str) -> bool {
    key == "constraints" || key.starts_with("constraints:")
}

fn parse_system_constraint(
    key: &str,
    value: &Value,
    admission: &mut ModelAdmission,
) -> Result<Value> {
    let text = value
        .as_str()
        .ok_or_else(|| importer::malformed("constraint attr is not a string"))?;
    let parsed = if key == "constraints" {
        input::preflight_json_entries(
            text,
            admission.max_entries.saturating_sub(admission.entries),
        )?;
        serde_json::from_str(text)
            .map_err(|_| importer::malformed("constraints string is not a JSON list"))?
    } else {
        parse_named_constraint(text)?
    };
    admission.admit_json(&parsed)?;
    Ok(parsed)
}

fn parse_named_constraint(text: &str) -> Result<Value> {
    let number = text
        .parse::<f64>()
        .map_err(|_| importer::malformed("named constraint is not a decimal number"))?;
    serde_json::Number::from_f64(number)
        .map(Value::Number)
        .ok_or_else(|| importer::malformed("named constraint is non-finite"))
}

/// Builds a [`PendingParam`] from a `SET_TRIAL_PARAM` op's fields.
fn param_from_op(op: &Value, admission: &mut ModelAdmission) -> Result<PendingParam> {
    let name = op
        .get("param_name")
        .and_then(Value::as_str)
        .ok_or_else(|| importer::malformed("SET_TRIAL_PARAM has no string param_name"))?;
    validate_param_name(name)?;
    let distribution = op_distribution(op, name, admission)?;
    let internal = op
        .get("param_value_internal")
        .and_then(importer::tolerant_f64)
        .ok_or_else(|| {
            importer::malformed(format!("param `{name}` has no numeric internal value"))
        })?;
    admission.admit_bytes(name.len())?;
    if let Some(internal) = op.get("param_value_internal") {
        admission.admit_json(internal)?;
    }
    Ok(PendingParam {
        name: name.to_owned(),
        distribution,
        internal,
    })
}

/// Parses and admits a `SET_TRIAL_PARAM` op's stringified distribution.
fn op_distribution(op: &Value, name: &str, admission: &mut ModelAdmission) -> Result<Value> {
    let distribution_text = op
        .get("distribution")
        .and_then(Value::as_str)
        .ok_or_else(|| importer::malformed(format!("param `{name}` has no distribution string")))?;
    let distribution = importer::parse_distribution_doc(
        distribution_text,
        admission
            .max_json_bytes
            .saturating_sub(admission.json_bytes),
        admission.max_entries.saturating_sub(admission.entries),
    )?
    .ok_or_else(|| {
        importer::malformed(format!(
            "param `{name}` has an invalid distribution document"
        ))
    })?;
    admission.admit_json(&distribution)?;
    Ok(distribution)
}

/// Applies a `SET_TRIAL_INTERMEDIATE_VALUE` op and rejects malformed fields.
fn apply_intermediate_op(
    op: &Value,
    trials: &mut [PendingTrial],
    admission: &mut ModelAdmission,
) -> Result<()> {
    let trial = trial_index(op)
        .and_then(|trial_id| trials.get_mut(trial_id))
        .ok_or_else(|| {
            importer::malformed("SET_TRIAL_INTERMEDIATE_VALUE references an unknown trial_id")
        })?;
    let step = op
        .get("step")
        .and_then(Value::as_u64)
        .ok_or_else(|| importer::malformed("intermediate value has no unsigned step"))?;
    let value = op
        .get("intermediate_value")
        .and_then(importer::tolerant_f64)
        .ok_or_else(|| importer::malformed("intermediate value is not numeric"))?;
    let replaces = trial.intermediates.contains_key(&step);
    if !replaces {
        admission.admit_entries(1)?;
        if let Some(value) = op.get("intermediate_value") {
            admission.admit_json(value)?;
        }
    }
    trial.intermediates.insert(step, value);
    Ok(())
}

/// Fills a template-form `CREATE_TRIAL` (the whole trial in one op).
fn populate_template(
    trial: &mut PendingTrial,
    op: &Value,
    report: &mut ImportReport,
    admission: &mut ModelAdmission,
) -> Result<()> {
    trial.state = template_state(op)?;
    trial.objective = template_objective(op, admission)?;
    let (distributions, params) = template_params(op)?;
    populate_template_params(trial, distributions, params, admission)?;
    populate_template_intermediates(trial, op.get("intermediate_values"), admission)?;
    populate_template_user_attrs(trial, op.get("user_attrs"), admission)?;
    populate_template_system_attrs(trial, op.get("system_attrs"), report, admission)
}

fn template_state(op: &Value) -> Result<Option<i64>> {
    Ok(match op.get("state") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_i64()
                .ok_or_else(|| importer::malformed("template trial state is not an integer"))?,
        ),
    })
}

fn template_objective(op: &Value, admission: &mut ModelAdmission) -> Result<Option<Vec<f64>>> {
    // Template objective: `values` (multi-objective) wins, else `value`.
    Ok(match op.get("values") {
        None | Some(Value::Null) => match op.get("value") {
            None | Some(Value::Null) => None,
            Some(value) => {
                admission.admit_json(value)?;
                Some(vec![importer::tolerant_f64(value).ok_or_else(|| {
                    importer::malformed("template trial value is not numeric")
                })?])
            }
        },
        Some(values) => importer::parse_optional_values(Some(values), admission)?,
    })
}

type TemplateParamMaps<'value> = (
    &'value serde_json::Map<String, Value>,
    &'value serde_json::Map<String, Value>,
);

fn template_params(op: &Value) -> Result<TemplateParamMaps<'_>> {
    let distributions = op
        .get("distributions")
        .and_then(Value::as_object)
        .ok_or_else(|| importer::malformed("template trial has no object distributions"))?;
    let params = op
        .get("params")
        .and_then(Value::as_object)
        .ok_or_else(|| importer::malformed("template trial has no object params"))?;
    for name in distributions.keys().chain(params.keys()) {
        validate_param_name(name)?;
    }
    Ok((distributions, params))
}

fn populate_template_params(
    trial: &mut PendingTrial,
    distributions: &serde_json::Map<String, Value>,
    params: &serde_json::Map<String, Value>,
    admission: &mut ModelAdmission,
) -> Result<()> {
    for (name, internal) in params {
        trial
            .params
            .push(template_param(name, internal, distributions, admission)?);
    }
    validate_template_distribution_names(distributions, params)
}

fn template_param(
    name: &str,
    internal: &Value,
    distributions: &serde_json::Map<String, Value>,
    admission: &mut ModelAdmission,
) -> Result<PendingParam> {
    let distribution_text = distributions
        .get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| {
            importer::malformed(format!("template param `{name}` has no distribution"))
        })?;
    let distribution = importer::parse_distribution_doc(
        distribution_text,
        admission
            .max_json_bytes
            .saturating_sub(admission.json_bytes),
        admission.max_entries.saturating_sub(admission.entries),
    )?
    .ok_or_else(|| {
        importer::malformed(format!(
            "template param `{name}` has an invalid distribution document"
        ))
    })?;
    admission.admit_entries(1)?;
    admission.admit_bytes(name.len())?;
    admission.admit_json(&distribution)?;
    admission.admit_json(internal)?;
    let internal = importer::tolerant_f64(internal).ok_or_else(|| {
        importer::malformed(format!(
            "template param `{name}` has no numeric internal value"
        ))
    })?;
    Ok(PendingParam {
        name: name.to_owned(),
        distribution,
        internal,
    })
}

fn validate_template_distribution_names(
    distributions: &serde_json::Map<String, Value>,
    params: &serde_json::Map<String, Value>,
) -> Result<()> {
    if distributions.keys().any(|name| !params.contains_key(name)) {
        return Err(importer::malformed(
            "template distributions contain a parameter absent from params",
        ));
    }
    Ok(())
}

fn populate_template_intermediates(
    trial: &mut PendingTrial,
    source: Option<&Value>,
    admission: &mut ModelAdmission,
) -> Result<()> {
    if let Some(intermediates) = source {
        let intermediates = intermediates
            .as_object()
            .ok_or_else(|| importer::malformed("template intermediate_values is not an object"))?;
        for (step, value) in intermediates {
            admission.admit_entries(1)?;
            admission.admit_bytes(step.len())?;
            admission.admit_json(value)?;
            let step = step.parse::<u64>().map_err(|_| {
                importer::malformed("template intermediate step is not an unsigned integer")
            })?;
            let value = importer::tolerant_f64(value)
                .ok_or_else(|| importer::malformed("template intermediate value is not numeric"))?;
            trial.intermediates.insert(step, value);
        }
    }
    Ok(())
}

fn populate_template_user_attrs(
    trial: &mut PendingTrial,
    source: Option<&Value>,
    admission: &mut ModelAdmission,
) -> Result<()> {
    if let Some(attrs) = source {
        let attrs = attrs
            .as_object()
            .ok_or_else(|| importer::malformed("template user_attrs is not an object"))?;
        for (key, value) in attrs {
            admission.admit_entries(1)?;
            admission.admit_bytes(key.len())?;
            admission.admit_json(value)?;
            trial.user_attrs.push((key.clone(), value.clone()));
        }
    }
    Ok(())
}

fn populate_template_system_attrs(
    trial: &mut PendingTrial,
    source: Option<&Value>,
    report: &mut ImportReport,
    admission: &mut ModelAdmission,
) -> Result<()> {
    if let Some(system) = source {
        let system = system
            .as_object()
            .ok_or_else(|| importer::malformed("template system_attrs is not an object"))?;
        retain_system_attrs(trial, system, false, report, admission)?;
    }
    Ok(())
}

/// `true` if a `CREATE_TRIAL` carries the whole trial (template form).
fn is_template_form(op: &Value) -> bool {
    op.get("state").is_some() || op.get("params").is_some() || op.get("distributions").is_some()
}

/// The journal `study_id` of an op as a `Vec` index, if present and in range.
fn study_index(op: &Value) -> Option<usize> {
    usize::try_from(op.get("study_id").and_then(Value::as_i64)?).ok()
}

/// The global, 0-based trial index an op's `trial_id` refers to.
fn trial_index(op: &Value) -> Option<usize> {
    usize::try_from(op.get("trial_id").and_then(Value::as_i64)?).ok()
}

/// Maps Optuna's `directions` array to atune directions (1 → Minimize,
/// 2 → Maximize). Missing, empty, or unknown direction data is malformed
/// source input rather than a silent default.
fn parse_directions(
    value: Option<&Value>,
    admission: &mut ModelAdmission,
) -> Result<Vec<Direction>> {
    let array = value
        .and_then(Value::as_array)
        .ok_or_else(|| importer::malformed("study has no directions array"))?;
    if array.is_empty() {
        return Err(importer::malformed("study has an empty directions array"));
    }
    admission.admit_json_array(array)?;
    let mut directions = Vec::with_capacity(array.len());
    for entry in array {
        let code = entry
            .as_i64()
            .ok_or_else(|| importer::malformed("study direction is not an integer"))?;
        directions.push(mapping::direction_from_code(code).ok_or_else(|| {
            importer::incompatible(
                "study direction",
                format!("unknown Optuna direction code {code}"),
            )
        })?);
    }
    Ok(directions)
}

#[cfg(test)]
mod tests {
    use atune_core::error::{Error, Result};
    use atune_core::storage::MemStorage;
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::io::Cursor;

    use super::{ModelAdmission, PendingTrial};

    fn admission(max_entries: usize, max_json_bytes: usize) -> ModelAdmission {
        ModelAdmission {
            max_entries,
            entries: 0,
            max_json_bytes,
            json_bytes: 0,
        }
    }

    fn import_with_options(
        journal: &str,
        options: super::super::importer::ImportOptions,
    ) -> Result<super::super::importer::ImportReport> {
        let storage = MemStorage::new();
        super::super::importer::import_journal_with_options(
            Cursor::new(journal.as_bytes()),
            &storage,
            options,
        )
    }

    #[test]
    fn intermediate_ops_need_a_known_trial_and_keep_the_last_value_per_step() {
        let mut trials = vec![PendingTrial::new(0)];
        let mut admission = ModelAdmission {
            max_entries: 10,
            entries: 0,
            max_json_bytes: 1 << 10,
            json_bytes: 0,
        };
        let op = |trial_id: i64, step: u64, value: f64| -> Value {
            json!({"trial_id": trial_id, "step": step, "intermediate_value": value})
        };
        for unknown in [
            json!({"step": 0, "intermediate_value": 1.0}),
            op(1, 0, 1.0),
            op(-1, 0, 1.0),
        ] {
            let error =
                super::apply_intermediate_op(&unknown, &mut trials, &mut admission).unwrap_err();
            assert!(
                matches!(&error, Error::Storage(message)
                    if message.ends_with("SET_TRIAL_INTERMEDIATE_VALUE references an unknown trial_id")),
                "{error}"
            );
        }
        super::apply_intermediate_op(&op(0, 3, 0.5), &mut trials, &mut admission).unwrap();
        super::apply_intermediate_op(&op(0, 3, 0.25), &mut trials, &mut admission).unwrap();
        assert_eq!(trials[0].intermediates, BTreeMap::from([(3, 0.25)]));
        assert_eq!(admission.entries, 1, "a replaced step admits no new entry");
    }

    #[test]
    fn admission_accepts_a_sum_equal_to_the_cap_and_refuses_one_past_it() {
        assert_eq!(super::checked_admission(2, 3, 5, "entries").unwrap(), 5);
        assert!(matches!(
            super::checked_admission(2, 4, 5, "entries"),
            Err(Error::ResourceLimit { resource, limit: 5 }) if resource == "entries"
        ));
        assert!(matches!(
            super::checked_admission(usize::MAX, 1, usize::MAX, "bytes"),
            Err(Error::ResourceLimit { resource, limit: usize::MAX }) if resource == "bytes"
        ));
    }

    #[test]
    fn json_object_member_colon_counts_toward_the_byte_limit() {
        let mut admission = admission(8, 5);
        let error = admission.admit_json(&json!({"x": 0})).unwrap_err();

        assert!(matches!(error, Error::ResourceLimit { resource, limit: 5 }
            if resource == super::super::importer::IMPORT_MODEL_BYTES_RESOURCE));
    }

    #[test]
    fn json_object_member_colon_is_counted_at_the_exact_byte_limit() {
        let mut admission = admission(8, 6);
        let error = admission.admit_json(&json!({"x": 0})).unwrap_err();

        assert!(matches!(error, Error::ResourceLimit { resource, limit: 6 }
            if resource == super::super::importer::IMPORT_MODEL_BYTES_RESOURCE));
    }

    #[test]
    fn json_object_nested_values_count_toward_the_entry_limit() {
        let mut admission = admission(1, 64);
        let error = admission.admit_json(&json!({"x": [0]})).unwrap_err();

        assert!(matches!(error, Error::ResourceLimit { resource, limit: 1 }
            if resource == super::super::importer::IMPORT_MODEL_ENTRIES_RESOURCE));
    }

    #[test]
    fn json_array_separator_counts_toward_the_byte_limit() {
        let mut admission = admission(8, 4);
        let error = admission.admit_json(&json!([0, 1])).unwrap_err();

        assert!(matches!(error, Error::ResourceLimit { resource, limit: 4 }
            if resource == super::super::importer::IMPORT_MODEL_BYTES_RESOURCE));
    }

    #[test]
    fn json_array_separator_is_counted_at_the_exact_byte_limit() {
        let mut admission = admission(8, 5);

        admission.admit_json(&json!([0, 1])).unwrap();
        assert_eq!(admission.json_bytes, 5);
    }

    #[test]
    fn retained_constraint_system_attr_is_charged_as_a_model_entry() {
        let journal = concat!(
            r#"{"op_code":0,"study_name":"s","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0}"#,
            "\n",
            r#"{"op_code":9,"trial_id":0,"system_attr":{"constraints":[]}}"#,
            "\n",
        );
        let error = import_with_options(
            journal,
            super::super::importer::ImportOptions::new().max_model_entries(3),
        )
        .unwrap_err();

        assert!(matches!(error, Error::ResourceLimit { resource, limit: 3 }
            if resource == super::super::importer::IMPORT_MODEL_ENTRIES_RESOURCE));
    }

    #[test]
    fn retained_constraint_system_attr_admits_its_entry_before_retaining() {
        let mut trial = PendingTrial::new(0);
        let mut admission = admission(0, 64);
        let mut report = super::super::importer::ImportReport::default();
        let attrs = serde_json::Map::from_iter([("constraints".to_owned(), json!([]))]);

        let error =
            super::retain_system_attrs(&mut trial, &attrs, false, &mut report, &mut admission)
                .unwrap_err();

        assert!(matches!(error, Error::ResourceLimit { resource, limit: 0 }
            if resource == super::super::importer::IMPORT_MODEL_ENTRIES_RESOURCE));
        assert_eq!(
            trial.system_attrs.len(),
            0,
            "rejected attrs are not retained"
        );
    }

    #[test]
    fn string_constraints_parse_as_a_json_list() {
        let journal = concat!(
            r#"{"op_code":0,"study_name":"s","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0}"#,
            "\n",
            r#"{"op_code":9,"trial_id":0,"system_attr_str":{"constraints":"[0.5,-0.25]"}}"#,
            "\n",
            r#"{"op_code":6,"trial_id":0,"state":1,"values":[1.0]}"#,
            "\n",
        );
        let report =
            import_with_options(journal, super::super::importer::ImportOptions::new()).unwrap();

        assert_eq!(report.parsed, 1);
        assert_eq!(report.attempted, 1);
        assert_eq!(report.committed, 1);
        assert_eq!(report.incompatible, 0);
    }

    #[test]
    fn template_param_record_is_charged_as_a_model_entry() {
        let journal = concat!(
            r#"{"op_code":0,"study_name":"s","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"distributions":{"x":"{\"name\":\"FloatDistribution\",\"attributes\":{\"low\":0.0,\"high\":1.0,\"log\":false,\"step\":null}}"},"params":{"x":0.5}}"#,
            "\n",
        );
        let error = import_with_options(
            journal,
            super::super::importer::ImportOptions::new().max_model_entries(9),
        )
        .unwrap_err();

        assert!(
            matches!(&error, Error::ResourceLimit { resource, .. }
            if resource == super::super::importer::IMPORT_MODEL_ENTRIES_RESOURCE),
            "{error}"
        );

        let report = import_with_options(
            journal,
            super::super::importer::ImportOptions::new().max_model_entries(10),
        )
        .unwrap();
        assert_eq!(report.parsed, 1);
        assert_eq!(report.committed, 1);
    }
}
