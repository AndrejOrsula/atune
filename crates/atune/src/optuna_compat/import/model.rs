//! The pending source model the Optuna journal importer folds operations
//! into: studies, trials and parameters as recorded, with the admission
//! accounting that bounds their growth before destination reconstruction.

use std::collections::BTreeMap;

use atune_core::error::Result;
use atune_core::study::Direction;
use serde_json::Value;

use super::super::mapping::{OP_CREATE_STUDY, OP_CREATE_TRIAL, OP_SET_STUDY_USER_ATTR};
use super::importer;
use super::importer::{
    IMPORT_MODEL_BYTES_RESOURCE, IMPORT_MODEL_ENTRIES_RESOURCE, ImportOptions, ImportReport,
};
use super::input;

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
#[derive(Debug)]
pub(super) struct PendingModel {
    pub(super) studies: Vec<PendingStudy>,
    pub(super) trials: Vec<PendingTrial>,
    admission: ModelAdmission,
}

impl PendingModel {
    pub(super) fn new(options: &ImportOptions) -> Self {
        Self {
            studies: Vec::new(),
            trials: Vec::new(),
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
        let next = self.entries.checked_add(count).ok_or_else(|| {
            importer::resource_limit(IMPORT_MODEL_ENTRIES_RESOURCE, self.max_entries)
        })?;
        if next > self.max_entries {
            return Err(importer::resource_limit(
                IMPORT_MODEL_ENTRIES_RESOURCE,
                self.max_entries,
            ));
        }
        self.entries = next;
        Ok(())
    }

    fn admit_bytes(&mut self, count: usize) -> Result<()> {
        let next = self.json_bytes.checked_add(count).ok_or_else(|| {
            importer::resource_limit(IMPORT_MODEL_BYTES_RESOURCE, self.max_json_bytes)
        })?;
        if next > self.max_json_bytes {
            return Err(importer::resource_limit(
                IMPORT_MODEL_BYTES_RESOURCE,
                self.max_json_bytes,
            ));
        }
        self.json_bytes = next;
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
        let next_entries = self.entries.checked_add(entries).ok_or_else(|| {
            importer::resource_limit(IMPORT_MODEL_ENTRIES_RESOURCE, self.max_entries)
        })?;
        if next_entries > self.max_entries {
            return Err(importer::resource_limit(
                IMPORT_MODEL_ENTRIES_RESOURCE,
                self.max_entries,
            ));
        }
        let next_bytes = self.json_bytes.checked_add(bytes).ok_or_else(|| {
            importer::resource_limit(IMPORT_MODEL_BYTES_RESOURCE, self.max_json_bytes)
        })?;
        if next_bytes > self.max_json_bytes {
            return Err(importer::resource_limit(
                IMPORT_MODEL_BYTES_RESOURCE,
                self.max_json_bytes,
            ));
        }
        self.entries = next_entries;
        self.json_bytes = next_bytes;
        Ok(())
    }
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
        match value {
            Value::Null => checked_shape_bytes(&mut bytes, 4, max_bytes)?,
            Value::Bool(value) => {
                checked_shape_bytes(&mut bytes, if *value { 4 } else { 5 }, max_bytes)?;
            }
            Value::Number(value) => {
                checked_shape_bytes(&mut bytes, value.to_string().len(), max_bytes)?;
            }
            Value::String(value) => {
                checked_shape_bytes(&mut bytes, json_string_len(value)?, max_bytes)?;
            }
            Value::Array(values) => {
                checked_shape_bytes(&mut bytes, 2, max_bytes)?;
                let next_entries = entries.checked_add(values.len()).ok_or_else(|| {
                    importer::resource_limit(IMPORT_MODEL_ENTRIES_RESOURCE, max_entries)
                })?;
                if next_entries > max_entries {
                    return Err(importer::resource_limit(
                        IMPORT_MODEL_ENTRIES_RESOURCE,
                        max_entries,
                    ));
                }
                entries = next_entries;
                checked_shape_bytes(&mut bytes, values.len().saturating_sub(1), max_bytes)?;
                pending.extend(values.iter());
            }
            Value::Object(values) => {
                checked_shape_bytes(&mut bytes, 2, max_bytes)?;
                let next_entries = entries.checked_add(values.len()).ok_or_else(|| {
                    importer::resource_limit(IMPORT_MODEL_ENTRIES_RESOURCE, max_entries)
                })?;
                if next_entries > max_entries {
                    return Err(importer::resource_limit(
                        IMPORT_MODEL_ENTRIES_RESOURCE,
                        max_entries,
                    ));
                }
                entries = next_entries;
                checked_shape_bytes(&mut bytes, values.len().saturating_sub(1), max_bytes)?;
                for (key, value) in values {
                    checked_shape_bytes(&mut bytes, json_string_len(key)?, max_bytes)?;
                    checked_shape_bytes(&mut bytes, 1, max_bytes)?;
                    pending.push(value);
                }
            }
        }
    }
    Ok((bytes, entries))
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
    pub(super) distribution: Option<Value>,
    pub(super) internal: Option<f64>,
}

/// Folds one decoded operation into the pending study/trial model.
#[expect(
    clippy::too_many_lines,
    reason = "the parser performs one ordered pass over dependent Optuna journal records"
)]
pub(super) fn build_model_op(
    op: &Value,
    model: &mut PendingModel,
    report: &mut ImportReport,
) -> Result<()> {
    match op.get("op_code").and_then(Value::as_i64) {
        Some(OP_CREATE_STUDY) => {
            let name = op
                .get("study_name")
                .and_then(Value::as_str)
                .ok_or_else(|| importer::malformed("CREATE_STUDY has no string study_name"))?
                .to_owned();
            let directions = parse_directions(op.get("directions"), &mut model.admission)?;
            model.admission.admit_entries(1)?;
            model.admission.admit_bytes(name.len())?;
            model.studies.push(PendingStudy {
                name,
                directions,
                user_attrs: Vec::new(),
                deleted: false,
            });
        }
        Some(OP_DELETE_STUDY) => {
            let index = study_index(op)
                .ok_or_else(|| importer::malformed("DELETE_STUDY has no valid study_id"))?;
            let study = model.studies.get_mut(index).ok_or_else(|| {
                importer::malformed("DELETE_STUDY references an unknown study_id")
            })?;
            study.deleted = true;
            report.incompatible(&format!("study {index}"), "deleted study is not imported");
        }
        Some(OP_SET_STUDY_USER_ATTR) => {
            let index = study_index(op)
                .ok_or_else(|| importer::malformed("SET_STUDY_USER_ATTR has no valid study_id"))?;
            let study = model.studies.get_mut(index).ok_or_else(|| {
                importer::malformed("SET_STUDY_USER_ATTR references an unknown study_id")
            })?;
            let attrs = attr_map(op, "user_attr", "user_attr_str")?;
            for (key, value) in attrs {
                model.admission.admit_entries(1)?;
                model.admission.admit_bytes(key.len())?;
                model.admission.admit_json(value)?;
                study.user_attrs.push((key.clone(), value.clone()));
            }
        }
        Some(OP_SET_STUDY_SYSTEM_ATTR) => {
            let index = study_index(op).ok_or_else(|| {
                importer::malformed("SET_STUDY_SYSTEM_ATTR has no valid study_id")
            })?;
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
        }
        Some(OP_CREATE_TRIAL) => {
            let study = study_index(op)
                .ok_or_else(|| importer::malformed("CREATE_TRIAL has no valid study_id"))?;
            model.admission.admit_entries(1)?;
            let mut trial = PendingTrial::new(study);
            if is_template_form(op) {
                populate_template(&mut trial, op, report, &mut model.admission)?;
            }
            model.trials.push(trial);
        }
        Some(OP_SET_TRIAL_PARAM) => {
            let trial_id = trial_index(op).ok_or_else(|| {
                importer::malformed("SET_TRIAL_PARAM references an unknown trial_id")
            })?;
            let param = param_from_op(op, &mut model.admission)?;
            model.admission.admit_entries(1)?;
            let trial = model.trials.get_mut(trial_id).ok_or_else(|| {
                importer::malformed("SET_TRIAL_PARAM references an unknown trial_id")
            })?;
            trial.params.push(param);
        }
        Some(OP_SET_TRIAL_STATE_VALUES) => {
            let trial_id = trial_index(op).ok_or_else(|| {
                importer::malformed("SET_TRIAL_STATE_VALUES references an unknown trial_id")
            })?;
            let state = op.get("state").and_then(Value::as_i64).ok_or_else(|| {
                importer::malformed("SET_TRIAL_STATE_VALUES has no integer state")
            })?;
            let objective =
                importer::parse_optional_values(op.get("values"), &mut model.admission)?;
            let trial = model.trials.get_mut(trial_id).ok_or_else(|| {
                importer::malformed("SET_TRIAL_STATE_VALUES references an unknown trial_id")
            })?;
            trial.state = Some(state);
            trial.objective = objective;
        }
        Some(OP_SET_TRIAL_INTERMEDIATE_VALUE) => {
            apply_intermediate_op(op, &mut model.trials, &mut model.admission)?;
        }
        Some(OP_SET_TRIAL_USER_ATTR) => {
            let trial_id = trial_index(op).ok_or_else(|| {
                importer::malformed("SET_TRIAL_USER_ATTR references an unknown trial_id")
            })?;
            let trial = model.trials.get_mut(trial_id).ok_or_else(|| {
                importer::malformed("SET_TRIAL_USER_ATTR references an unknown trial_id")
            })?;
            let attrs = attr_map(op, "user_attr", "user_attr_str")?;
            for (key, value) in attrs {
                model.admission.admit_entries(1)?;
                model.admission.admit_bytes(key.len())?;
                model.admission.admit_json(value)?;
                trial.user_attrs.push((key.clone(), value.clone()));
            }
        }
        Some(OP_SET_TRIAL_SYSTEM_ATTR) => {
            let trial_id = trial_index(op).ok_or_else(|| {
                importer::malformed("SET_TRIAL_SYSTEM_ATTR references an unknown trial_id")
            })?;
            let trial = model.trials.get_mut(trial_id).ok_or_else(|| {
                importer::malformed("SET_TRIAL_SYSTEM_ATTR references an unknown trial_id")
            })?;
            let attrs = attr_map(op, "system_attr", "system_attr_str")?;
            retain_system_attrs(
                trial,
                attrs,
                op.get("system_attr_str").is_some(),
                report,
                &mut model.admission,
            )?;
        }
        Some(OP_DISCARD_TRIALS) => {
            validate_discard_trials(op, model.trials.len())?;
            report.note("DISCARD_TRIALS (op 10) skipped; trials kept, matching Optuna 5 and rustuna default replay");
        }
        Some(other) => report.incompatible(
            &format!("op code {other}"),
            "Optuna operation is not represented by atune",
        ),
        None => return Err(importer::malformed("operation has no integer op_code")),
    }
    Ok(())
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
        if key == "constraints" || key.starts_with("constraints:") {
            admission.admit_entries(1)?;
            admission.admit_bytes(key.len())?;
            admission.admit_json(value)?;
            let value = if string_values {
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
                    let number = text.parse::<f64>().map_err(|_| {
                        importer::malformed("named constraint is not a decimal number")
                    })?;
                    serde_json::Number::from_f64(number)
                        .map(Value::Number)
                        .ok_or_else(|| importer::malformed("named constraint is non-finite"))?
                };
                admission.admit_json(&parsed)?;
                parsed
            } else {
                value.clone()
            };
            trial.system_attrs.push((key.clone(), value));
        } else {
            report.incompatible(
                "trial system attr",
                "Optuna sampler state has no atune representation",
            );
        }
    }
    Ok(())
}

/// Builds a [`PendingParam`] from a `SET_TRIAL_PARAM` op's fields.
fn param_from_op(op: &Value, admission: &mut ModelAdmission) -> Result<PendingParam> {
    let name = op
        .get("param_name")
        .and_then(Value::as_str)
        .ok_or_else(|| importer::malformed("SET_TRIAL_PARAM has no string param_name"))?;
    validate_param_name(name)?;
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
        distribution: Some(distribution),
        internal: Some(internal),
    })
}

/// Applies a `SET_TRIAL_INTERMEDIATE_VALUE` op and rejects malformed fields.
fn apply_intermediate_op(
    op: &Value,
    trials: &mut [PendingTrial],
    admission: &mut ModelAdmission,
) -> Result<()> {
    let trial_id = trial_index(op).ok_or_else(|| {
        importer::malformed("SET_TRIAL_INTERMEDIATE_VALUE references an unknown trial_id")
    })?;
    if trials.get(trial_id).is_none() {
        return Err(importer::malformed(
            "SET_TRIAL_INTERMEDIATE_VALUE references an unknown trial_id",
        ));
    }
    let step = op
        .get("step")
        .and_then(Value::as_u64)
        .ok_or_else(|| importer::malformed("intermediate value has no unsigned step"))?;
    let value = op
        .get("intermediate_value")
        .and_then(importer::tolerant_f64)
        .ok_or_else(|| importer::malformed("intermediate value is not numeric"))?;
    let replaces = trials[trial_id].intermediates.contains_key(&step);
    if !replaces {
        admission.admit_entries(1)?;
        if let Some(value) = op.get("intermediate_value") {
            admission.admit_json(value)?;
        }
    }
    trials[trial_id].intermediates.insert(step, value);
    Ok(())
}

/// Fills a template-form `CREATE_TRIAL` (the whole trial in one op).
#[expect(
    clippy::too_many_lines,
    reason = "template conversion validates every retained field before publication"
)]
fn populate_template(
    trial: &mut PendingTrial,
    op: &Value,
    report: &mut ImportReport,
    admission: &mut ModelAdmission,
) -> Result<()> {
    trial.state = match op.get("state") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_i64()
                .ok_or_else(|| importer::malformed("template trial state is not an integer"))?,
        ),
    };
    // Template objective: `values` (multi-objective) wins, else `value`.
    trial.objective = match op.get("values") {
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
    };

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
    for (name, internal) in params {
        let distribution_text =
            distributions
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
        trial.params.push(PendingParam {
            name: name.clone(),
            distribution: Some(distribution),
            internal: Some(importer::tolerant_f64(internal).ok_or_else(|| {
                importer::malformed(format!(
                    "template param `{name}` has no numeric internal value"
                ))
            })?),
        });
    }
    if distributions.keys().any(|name| !params.contains_key(name)) {
        return Err(importer::malformed(
            "template distributions contain a parameter absent from params",
        ));
    }

    if let Some(intermediates) = op.get("intermediate_values") {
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
    if let Some(attrs) = op.get("user_attrs") {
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
    if let Some(system) = op.get("system_attrs") {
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
        directions.push(match entry.as_i64() {
            Some(2) => Direction::Maximize,
            Some(1) => Direction::Minimize,
            Some(other) => {
                return Err(importer::incompatible(
                    "study direction",
                    format!("unknown Optuna direction code {other}"),
                ));
            }
            None => return Err(importer::malformed("study direction is not an integer")),
        });
    }
    Ok(directions)
}
