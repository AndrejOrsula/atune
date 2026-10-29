use std::io::{self, Write};

use atune_core::UserAttrs;
use atune_core::attrs;
use atune_core::error::{Error, Result};
use atune_core::seed_protocol::{Aggregate, Pairing, ReplicateFan, ReplicateResult, SeedProtocol};
use atune_core::study::{Study, StudyConfig, StudyReader};
use atune_core::trial::FrozenTrial;

use super::json::Json;
use super::mapping::{OP_CREATE_STUDY, OP_CREATE_TRIAL, OP_SET_STUDY_USER_ATTR};

use super::mapping::EXPORT_WORKER_ID;

/// One trial to export, paired with its multi-seed fan (if it has one).
///
/// The fan holds the per-seed sub-results Optuna has no field for; the writer
/// flattens it into the trial's Optuna `user_attrs`. When [`fan`](Self::fan) is
/// `None`, the writer falls back to
/// [`FrozenTrial::replicates`](atune_core::trial::FrozenTrial::replicates) (the
/// tune replicates a fan-aware reader may already have attached).
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct ExportTrial<'trial_data> {
    /// The trial snapshot.
    pub trial: &'trial_data FrozenTrial,
    /// Its full replicate fan (tune + test), if one was stored.
    pub fan: Option<&'trial_data ReplicateFan>,
}

impl<'trial_data> ExportTrial<'trial_data> {
    /// An export item for `trial` with an explicit `fan`.
    #[must_use]
    pub const fn new(
        trial: &'trial_data FrozenTrial,
        fan: Option<&'trial_data ReplicateFan>,
    ) -> Self {
        Self { trial, fan }
    }

    /// The tune replicates to flatten: the fan's, else the trial's own attached
    /// replicates.
    pub(super) fn tune(&self) -> &[ReplicateResult] {
        self.fan
            .map_or(self.trial.replicates.as_slice(), |fan| fan.tune.as_slice())
    }

    /// The held-out test replicates, if the re-evaluation stage has run.
    pub(super) fn test(&self) -> &[ReplicateResult] {
        self.fan.map_or(&[], |fan| fan.test.as_slice())
    }
}

/// Reads a study through its handle and writes it as an Optuna journal file.
///
/// Loads the study's configuration and one canonical hydrated snapshot (each
/// trial carries its persisted constraints and per-seed fan) and streams the
/// op log to `writer`. This is the convenience most callers want — the CLI's
/// `atune export --optuna` is a thin shell over it.
///
/// # Errors
///
/// [`Error::Storage`] on a backend read fault or if the write fails;
/// [`Error::NotFound`] if the study or a trial vanished mid-export.
pub fn export_study<W: Write>(study: &Study, writer: W) -> Result<()> {
    let config = study.config();
    let user_attrs = study.user_attrs()?;
    let snapshot = study.snapshot()?;
    let view = snapshot.view();

    // `all()` is already ordered by trial number; the writer borrows each trial
    // and its fan straight from the snapshot.
    let exports: Vec<ExportTrial<'_>> = view
        .all()
        .map(|trial| ExportTrial::new(trial, snapshot.trial_fan(trial.id)))
        .collect();

    write_journal_with_attrs(writer, config, &user_attrs, &exports)
        .map_err(|err| Error::Storage(format!("optuna export write failed: {err}")))
}

/// Reads a non-recovering [`StudyReader`] and writes it as an Optuna journal.
///
/// This is the observer counterpart to [`export_study`]. It uses only the
/// reader's already-hydrated snapshot, so an incomplete terminal finalization
/// remains pending in its source journal.
///
/// # Errors
///
/// [`Error::Storage`] on a source read fault or if the write fails.
pub fn export_reader<W: Write>(reader: &StudyReader, writer: W) -> Result<()> {
    let config = reader.config();
    let user_attrs = reader.user_attrs()?;
    let snapshot = reader.snapshot();
    let view = snapshot.view();
    let exports: Vec<ExportTrial<'_>> = view
        .all()
        .map(|trial| ExportTrial::new(trial, snapshot.trial_fan(trial.id)))
        .collect();

    write_journal_with_attrs(writer, config, &user_attrs, &exports)
        .map_err(|err| Error::Storage(format!("optuna export write failed: {err}")))
}

/// Writes an Optuna journal file for a study's `config` and `trials`.
///
/// The pure, storage-free half of the export: given a study configuration and a
/// prepared list of trials (each with its fan), it emits the whole op log to
/// `writer`. Callers that already hold the data — tests, or a caller assembling
/// trials from somewhere other than a [`Study`] — use this directly;
/// [`export_study`] is the convenience that reads them from storage first.
///
/// The `trials` must be in the order they should receive Optuna trial numbers
/// (ascending atune trial number); a study's trial numbers are contiguous and
/// zero-based, so they line up one-for-one.
///
/// # Errors
///
/// Propagates any [`io::Error`] from `writer`.
pub fn write_journal<W: Write>(
    writer: W,
    config: &StudyConfig,
    trials: &[ExportTrial<'_>],
) -> io::Result<()> {
    write_journal_with_attrs(writer, config, &UserAttrs::new(), trials)
}

/// Writes an Optuna journal while preserving user-owned study attributes.
///
/// Keys in the generated `atune:` namespace are rejected before any bytes are
/// written. Trial attributes are read from each [`FrozenTrial`].
///
/// # Errors
///
/// Returns [`io::ErrorKind::InvalidInput`] for a reserved user-attribute key,
/// or propagates an [`io::Error`] from `writer`.
pub fn write_journal_with_attrs<W: Write>(
    mut writer: W,
    config: &StudyConfig,
    user_attrs: &UserAttrs,
    trials: &[ExportTrial<'_>],
) -> io::Result<()> {
    validate_export_attrs(user_attrs, trials)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error.to_string()))?;
    write_line(&mut writer, &create_study_op(config))?;
    for (key, value) in study_user_attrs(config, user_attrs) {
        write_line(&mut writer, &study_user_attr_op(&key, value))?;
    }
    for export in trials {
        write_line(&mut writer, &create_trial_op(config, export))?;
    }
    writer.flush()
}

/// Renders one op and writes it as a line.
fn write_line<W: Write>(writer: &mut W, op: &Json) -> io::Result<()> {
    let mut line = op.to_line();
    line.push('\n');
    writer.write_all(line.as_bytes())
}

/// The `CREATE_STUDY` op.
fn create_study_op(config: &StudyConfig) -> Json {
    let directions = config
        .directions()
        .iter()
        .map(|direction| Json::Int(super::mapping::direction_code(*direction)))
        .collect();
    Json::Object(vec![
        ("op_code".into(), Json::Int(OP_CREATE_STUDY)),
        ("worker_id".into(), Json::Str(EXPORT_WORKER_ID.into())),
        ("study_name".into(), Json::Str(config.name().into())),
        ("directions".into(), Json::Array(directions)),
    ])
}

/// A single `SET_STUDY_USER_ATTR` op (Optuna requires exactly one key per op).
fn study_user_attr_op(key: &str, value: Json) -> Json {
    Json::Object(vec![
        ("op_code".into(), Json::Int(OP_SET_STUDY_USER_ATTR)),
        ("worker_id".into(), Json::Str(EXPORT_WORKER_ID.into())),
        ("study_id".into(), Json::Int(0)),
        ("user_attr".into(), Json::Object(vec![(key.into(), value)])),
    ])
}

/// The study-level provenance attrs, as `(key, value)` pairs.
pub(super) fn study_user_attrs(
    config: &StudyConfig,
    user_attrs: &UserAttrs,
) -> Vec<(String, Json)> {
    let mut attrs = user_attrs
        .iter()
        .map(|(key, value)| (key.clone(), serde_value_to_json(value)))
        .collect::<Vec<_>>();
    attrs.extend([
        (
            "atune:exported_by".into(),
            Json::Str("atune optuna-compat".into()),
        ),
        // The seed is a `u64`; render as a string so a value above `i64::MAX`
        // neither overflows nor loses precision.
        ("atune:seed".into(), Json::Str(config.seed().to_string())),
        (
            "atune:resource_unit".into(),
            Json::Str(config.resource_unit().label().into()),
        ),
    ]);
    if let Some(names) = config.metric_names() {
        let names = names.iter().map(|name| Json::Str(name.clone())).collect();
        attrs.push(("atune:metric_names".into(), Json::Array(names)));
    }
    let protocol = config.seed_protocol();
    if !protocol.is_single_seed_default() {
        attrs.push(("atune:seed_protocol".into(), seed_protocol_json(&protocol)));
    }
    attrs
}

/// The `CREATE_TRIAL` op for one trial (the whole trial in a template record).
fn create_trial_op(config: &StudyConfig, export: &ExportTrial<'_>) -> Json {
    let trial = export.trial;
    let (value, values) = objective_fields(trial, config.is_multi_objective());

    let mut distributions = Vec::new();
    let mut params = Vec::new();
    for (name, param) in &trial.params {
        // A param without a recorded distribution, or whose kind disagrees with
        // it, cannot be reconstructed by Optuna; drop it rather than emit an
        // inconsistent record. An atune-produced study never hits this.
        let Some(dist) = trial.distributions.get(name) else {
            continue;
        };
        let Some(internal) = super::mapping::internal_repr(dist, param) else {
            continue;
        };
        distributions.push((
            name.clone(),
            Json::Str(super::mapping::distribution_json(dist)),
        ));
        params.push((name.clone(), Json::Float(internal)));
    }

    let mut fields = vec![
        ("op_code".into(), Json::Int(OP_CREATE_TRIAL)),
        ("worker_id".into(), Json::Str(EXPORT_WORKER_ID.into())),
        ("study_id".into(), Json::Int(0)),
        (
            "datetime_start".into(),
            Json::Str(super::datetime::millis_to_journal_datetime(
                trial.created_at_millis,
            )),
        ),
        (
            "state".into(),
            Json::Int(if nan_objective_degrade(trial).is_some() {
                super::mapping::state_code(atune_core::trial::TrialState::Failed)
            } else {
                super::mapping::state_code(trial.state)
            }),
        ),
        ("value".into(), value),
        ("values".into(), values),
    ];
    if trial.state.is_finished()
        && let Some(finished) = trial.finished_at_millis
    {
        fields.push((
            "datetime_complete".into(),
            Json::Str(super::datetime::millis_to_journal_datetime(finished)),
        ));
    }
    fields.push(("distributions".into(), Json::Object(distributions)));
    fields.push(("params".into(), Json::Object(params)));
    fields.push((
        "user_attrs".into(),
        Json::Object(trial_user_attrs(config, export)),
    ));
    fields.push((
        "system_attrs".into(),
        Json::Object(trial_system_attrs(trial)),
    ));
    fields.push((
        "intermediate_values".into(),
        Json::Object(intermediate_values(&trial.intermediates)),
    ));
    Json::Object(fields)
}

/// The `(value, values)` pair for a trial, per Optuna's single/multi convention.
///
/// Single-objective: `value` is the number, `values` is `null`. Multi-objective:
/// `value` is `null`, `values` is the vector. A trial with no objective value
/// (running, waiting, failed, or a pruned trial with no intermediate) gets two
/// `null`s. The value itself is
/// [`objective_value`](atune_core::trial::FrozenTrial::objective_value), so a
/// pruned trial contributes its last intermediate value.
fn objective_fields(trial: &FrozenTrial, multi: bool) -> (Json, Json) {
    if nan_objective_degrade(trial).is_some() {
        return (Json::Null, Json::Null);
    }
    match trial.objective_value() {
        None => (Json::Null, Json::Null),
        // Exactly one value in a single-objective study: Optuna's `value`.
        Some([single]) if !multi => (Json::Float(*single), Json::Null),
        // Multi-objective, or (defensively) a single-objective trial carrying
        // more than one value: Optuna's `values`, never losing data.
        Some(values) => (Json::Null, float_array(values)),
    }
}

/// The real state label of a trial whose objective vector contains a `NaN`, or
/// `None` when the trial exports normally.
///
/// A `NaN` objective cannot be represented in Optuna's RDB `trial_values`
/// table, and Optuna's own `tell` marks such a trial `FAIL` rather than
/// writing a value. Both writers do the same: the journal and RDB exports
/// write the trial as `FAIL` with no value and record the degradation in
/// `atune:original_state` / `atune:objective_not_finite`. Only `Complete` and
/// `Pruned` trials have an objective vector, so the label is `"complete"` or
/// `"pruned"`.
pub(super) fn nan_objective_degrade(trial: &FrozenTrial) -> Option<&'static str> {
    let values = trial.objective_value()?;
    values
        .iter()
        .any(|value| value.is_nan())
        .then_some(match trial.state {
            atune_core::trial::TrialState::Pruned => "pruned",
            _ => "complete",
        })
}

/// A trial's intermediate values as Optuna's `{step_string: value}` map.
///
/// Optuna stores one float per step; for a multi-objective study only objective
/// 0's curve is kept (Optuna has no multi-objective intermediate values).
fn intermediate_values(intermediates: &[(u64, Vec<f64>)]) -> Vec<(String, Json)> {
    intermediates
        .iter()
        .filter_map(|(step, values)| {
            values
                .first()
                .map(|first| (step.to_string(), Json::Float(*first)))
        })
        .collect()
}

/// Optuna's canonical constraints, shared by journal and RDB exports.
pub(super) fn trial_system_attrs(trial: &FrozenTrial) -> Vec<(String, Json)> {
    trial
        .declared_constraints()
        .map_or_else(Vec::new, |constraints| {
            vec![("constraints".into(), float_array(constraints))]
        })
}

/// A trial's user attrs and bridge provenance; fan payloads stay unchanged.
pub(super) fn trial_user_attrs(
    config: &StudyConfig,
    export: &ExportTrial<'_>,
) -> Vec<(String, Json)> {
    let trial = export.trial;
    let mut attrs = trial
        .user_attrs
        .iter()
        .map(|(key, value)| (key.clone(), serde_value_to_json(value)))
        .collect::<Vec<_>>();
    attrs.push((
        // atune's storage-global id (distinct from the per-study number Optuna
        // uses as its own trial id), for cross-referencing the source journal.
        "atune:trial_id".into(),
        Json::Str(trial.id.get().to_string()),
    ));

    if let Some(error) = &trial.error {
        attrs.push(("atune:error".into(), Json::Str(error.clone())));
    }
    if trial.retries > 0 {
        attrs.push(("atune:retries".into(), Json::Int(i64::from(trial.retries))));
    }
    if let Some(worker) = trial.worker {
        attrs.push(("atune:worker".into(), Json::Str(worker.get().to_string())));
    }
    if let Some(parent) = trial.parent {
        attrs.push((
            "atune:parent_trial_id".into(),
            Json::Str(parent.get().to_string()),
        ));
    }

    if let Some(original_state) = nan_objective_degrade(trial) {
        attrs.push((
            "atune:original_state".into(),
            Json::Str(original_state.into()),
        ));
        attrs.push(("atune:objective_not_finite".into(), Json::Bool(true)));
    }

    let tune = export.tune();
    if !tune.is_empty() {
        attrs.push((
            "atune:aggregate".into(),
            Json::Str(aggregate_label(config.seed_protocol().aggregate())),
        ));
        attrs.push(("atune:tune_replicates".into(), replicates_json(tune)));
    }
    let test = export.test();
    if !test.is_empty() {
        attrs.push(("atune:test_replicates".into(), replicates_json(test)));
    }
    attrs
}

/// Validates the user namespace before an export mutates its destination.
pub(super) fn validate_export_attrs(
    user_attrs: &UserAttrs,
    trials: &[ExportTrial<'_>],
) -> Result<()> {
    for key in user_attrs.keys() {
        attrs::validate_user_attr_key(key)?;
    }
    for export in trials {
        for key in export.trial.user_attrs.keys() {
            attrs::validate_user_attr_key(key)?;
        }
    }
    Ok(())
}

/// Converts portable serde JSON into the insertion-ordered export representation.
fn serde_value_to_json(value: &serde_json::Value) -> Json {
    match value {
        serde_json::Value::Null => Json::Null,
        serde_json::Value::Bool(value) => Json::Bool(*value),
        serde_json::Value::Number(value) => {
            if let Some(value) = value.as_i64() {
                Json::Int(value)
            } else if let Some(value) = value.as_u64() {
                Json::UInt(value)
            } else {
                // A `Number` that is neither `i64` nor `u64` was built from a
                // finite `f64` and answers `as_f64`, *while* serde_json's
                // arbitrary-precision feature is off. That premise is not local:
                // cargo unifies features across a graph, so any crate downstream
                // may turn `arbitrary-precision` on, and then a `Number` holds
                // the literal's own text and declines the ones it cannot render
                // finitely. What flows through here is a foreign database being
                // imported, so the number is not ours to have assumed about.
                //
                // Parsing the literal back is total and needs no assumption:
                // Rust's `f64` parser accepts every JSON number, and maps one
                // that overflows to an infinity — which this writer renders as
                // Python's bare `Infinity`, exactly the value Optuna's own
                // `json.loads` reader would have produced for that text.
                Json::Float(
                    value
                        .as_f64()
                        .unwrap_or_else(|| value.to_string().parse::<f64>().unwrap_or(f64::NAN)),
                )
            }
        }
        serde_json::Value::String(value) => Json::Str(value.clone()),
        serde_json::Value::Array(values) => {
            Json::Array(values.iter().map(serde_value_to_json).collect())
        }
        serde_json::Value::Object(values) => Json::Object(
            values
                .iter()
                .map(|(key, value)| (key.clone(), serde_value_to_json(value)))
                .collect(),
        ),
    }
}

/// A fan of replicates as a JSON array of
/// `{replicate, seed, values[, constraints, intermediates]}`.
fn replicates_json(replicates: &[ReplicateResult]) -> Json {
    Json::Array(
        replicates
            .iter()
            .map(|replicate| {
                let mut fields = vec![
                    (
                        "replicate".into(),
                        Json::Int(i64::from(replicate.replicate)),
                    ),
                    // The seed is a `u64`; render as a string (see the study seed).
                    ("seed".into(), Json::Str(replicate.seed.to_string())),
                    ("values".into(), float_array(&replicate.values)),
                ];
                if !replicate.constraints.is_empty() {
                    fields.push(("constraints".into(), float_array(&replicate.constraints)));
                }
                if !replicate.intermediates.is_empty() {
                    fields.push((
                        "intermediates".into(),
                        Json::Array(
                            replicate
                                .intermediates
                                .iter()
                                .map(|(step, values)| {
                                    Json::Object(vec![
                                        (
                                            "step".into(),
                                            Json::Int(i64::try_from(*step).unwrap_or(i64::MAX)),
                                        ),
                                        ("values".into(), float_array(values)),
                                    ])
                                })
                                .collect(),
                        ),
                    ));
                }
                Json::Object(fields)
            })
            .collect(),
    )
}

/// The seed protocol as a JSON object, for the study user attrs.
fn seed_protocol_json(protocol: &SeedProtocol) -> Json {
    Json::Object(vec![
        (
            "tune_seeds".into(),
            Json::Int(i64::from(protocol.tune_seeds())),
        ),
        (
            "test_seeds".into(),
            Json::Int(i64::from(protocol.test_seeds())),
        ),
        (
            "pairing".into(),
            Json::Str(pairing_label(protocol.pairing()).into()),
        ),
        (
            "aggregate".into(),
            Json::Str(aggregate_label(protocol.aggregate())),
        ),
    ])
}

/// A `Vec<f64>` as a JSON array (non-finite values keep their Python tokens).
fn float_array(values: &[f64]) -> Json {
    Json::Array(values.iter().map(|value| Json::Float(*value)).collect())
}

/// A short label for a [`Pairing`].
const fn pairing_label(pairing: Pairing) -> &'static str {
    match pairing {
        Pairing::Paired => "paired",
        Pairing::Independent => "independent",
    }
}

/// A short label for an [`Aggregate`].
fn aggregate_label(aggregate: Aggregate) -> String {
    match aggregate {
        Aggregate::Mean => "mean".into(),
        Aggregate::Median => "median".into(),
        Aggregate::Iqm => "iqm".into(),
        Aggregate::MeanMinusStd(lambda) => format!("mean_minus_std({lambda})"),
    }
}
