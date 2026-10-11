//! Optuna journal-file interop — a GUI with zero GUI code.
//!
//! The `optuna-compat` feature ([interoperate with
//! Optuna](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/)) is a two-way bridge to
//! Optuna's **journal file**: the append-only op-code log that
//! [`optuna.storages.JournalStorage`](https://optuna.readthedocs.io) reads and
//! writes.
//!
//! - [`export_study`] is the **writer** half: it turns an atune study
//!   into an Optuna journal file, so an existing `optuna-dashboard` (or
//!   `optuna.load_study`, the whole Optuna viz stack) opens an atune study
//!   directly — the first real study is viewable without atune shipping a single
//!   line of dashboard code.
//! - The **reader** half is [the `import_journal`
//!   function](crate::optuna_compat::import_journal): it replays an Optuna
//!   journal op log into an atune [storage backend](crate::Storage) with the
//!   additive atomic-import capability, so a
//!   study produced by `optuna.optimize` (or `study.add_trial`) can be read,
//!   resumed and tuned by atune (`atune import`). Backends without that
//!  capability are rejected before mutation. It closes.
//!
//! ```no_run
//! use atune::optuna_compat;
//! use atune::study::Study;
//! # fn demo(study: &Study) -> Result<(), Box<dyn std::error::Error>> {
//! let mut file = std::fs::File::create("study.optuna.log")?;
//! optuna_compat::export_study(study, &mut file)?;
//! // $ optuna-dashboard study.optuna.log
//! # Ok(())
//! # }
//! ```
//!
//! The other writer — the RDB-sqlite writer `export_study_rdb` (`atune export
//! --optuna-rdb`) — ships behind the `optuna-rdb` feature (`= ["optuna-compat",
//! "sqlite"]`): it writes Optuna's *relational* on-disk form (the `sqlite:///…`
//! `RDBStorage` database) instead of the journal, mirrored from Optuna 5.0.0's
//! own schema. Its exact
//! mapping lives on the (feature-gated) `rdb` module.
//!
//! # The op log this writes
//!
//! One JSON object per line, `separators=(",", ":")`, exactly as Optuna's
//! `JournalFileBackend` frames it. The whole study is:
//!
//! 1. one `CREATE_STUDY` op (op code 0) carrying the study name and directions;
//! 2. `SET_STUDY_USER_ATTR` ops (op code 2) preserving user JSON plus provenance
//!    (the atune seed, resource unit, metric names and — if the study fans —
//!    its multi-seed protocol);
//! 3. one `CREATE_TRIAL` op (op code 4) per trial, in trial-number order,
//!    carrying its state, value(s), distributions, params, user attrs and
//!    intermediate values in a single "template trial" record (the same shape
//!    `optuna.study.Study.add_trial` writes).
//!
//! Writing each trial as one template `CREATE_TRIAL` — rather than a
//! `CREATE_TRIAL` + per-param `SET_TRIAL_PARAM` stream — is deliberate: Optuna's
//! `SET_TRIAL_PARAM` replay runs a *cross-trial* distribution-compatibility check
//! and silently drops a param whose distribution "disagrees" with an earlier
//! trial's. atune keeps a distribution **per trial** (a define-by-run space may
//! drift), so the template form preserves every trial's own recorded
//! distribution verbatim.
//!
//! # The exact mapping
//!
//! The guide's [what does not survive the round trip](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/)
//! is the reader-facing summary; this is the table it is drawn from.
//!
//! **Distributions** (the `distribution_to_json` shape Optuna stores):
//!
//! | atune | Optuna |
//! |---|---|
//! | `Float { log, step }` | `FloatDistribution` (`log`/`step` preserved) |
//! | `Int { log, step }` | `IntDistribution` (`log`/`step` preserved) |
//! | `Cat` | `CategoricalDistribution`, **by label** (atune choices are labels) |
//! | `Bool` | `CategoricalDistribution([false, true])` |
//!
//! **Trial states** — `Waiting→WAITING`, `Running→RUNNING`, `Complete→COMPLETE`,
//! `Pruned→PRUNED`, `Failed→FAIL`. atune's `Paused` has no Optuna equivalent and
//! maps to `RUNNING` (it carries partial results a dashboard should show). A
//! **pruned** trial's value is its last intermediate value — atune's
//! [`FrozenTrial::objective_value`](atune_core::trial::FrozenTrial::objective_value)
//! already applies that rule, which is also exactly what Optuna's `tell` does.
//!
//! **Intermediate values** are keyed by step. Optuna stores one float per step,
//! so a single-objective curve maps exactly; for a multi-objective study only the
//! first objective's curve is written to `intermediate_values` (Optuna has no
//! multi-objective intermediates), and nothing is lost that the aggregate value
//! does not already carry.
//!
//! **Timestamps** use UTC-aware journal strings ending in `+00:00`, with six
//! fractional digits. RDB stores naive UTC; Optuna 5 loads both as local naive
//! datetimes representing the original instant.
//!
//! **Directions** map straight across (`Minimize→MINIMIZE`, `Maximize→MAXIMIZE`),
//! single- or multi-objective.
//!
//! **Constraints** export as the system attr `constraints`, a list of floats.
//! Per-replicate constraints stay in their existing fan user-attr payloads.
//!
//! **User metadata and other typed side-tables share `user_attrs`.** User-owned JSON
//! is preserved under its original keys. atune records data Optuna's
//! model has no field for; the export flattens it into a trial's Optuna
//! `user_attrs` under `atune:`-prefixed keys:
//!
//! - the **multi-seed fan** — per-seed sub-results have no Optuna equivalent
//!   (the trial *value* is the [`Aggregate`] over the fan, and that is what
//!   Optuna sees). The per-seed tune replicates
//!   (and, once the re-evaluation stage has run, the held-out test replicates),
//!   each with its seed, value(s) and own intermediate curve, are flattened into
//!   `atune:tune_replicates` / `atune:test_replicates`;
//! - a **failed trial's error text** (Optuna's `FrozenTrial` has no error field)
//!   → `atune:error`;
//! - retry count, worker id, fork parent → `atune:retries` / `atune:worker` /
//!   `atune:parent_trial_id` when set.
//!
//! # What cannot round-trip losslessly (reported honestly)
//!
//! - **`Paused`** collapses to `RUNNING` (Optuna has no paused state).
//! - **Multi-objective intermediate values** keep only objective 0's curve.
//! - **A stepped distribution's `high`** may be adjusted differently by atune and
//!   by Optuna when the range is not an exact multiple of the step (each snaps to
//!   its own grid); grid-aligned ranges agree.
//! - **The per-seed fan** lands in `user_attrs`, not as first-class Optuna trials
//!   — Optuna has no multi-seed concept to receive it.

mod datetime;
mod import;
mod json;
mod mapping;
#[cfg(feature = "optuna-rdb")]
mod rdb;

use std::io::{self, Write};

use atune_core::error::{Error, Result};
use atune_core::seed_protocol::{Aggregate, Pairing, ReplicateFan, ReplicateResult, SeedProtocol};
use atune_core::study::{Study, StudyConfig, StudyReader};
use atune_core::trial::FrozenTrial;
use atune_core::{UserAttrs, validate_user_attr_key};

use datetime::millis_to_journal_datetime;
use json::Json;
use mapping::{
    OP_CREATE_STUDY, OP_CREATE_TRIAL, OP_SET_STUDY_USER_ATTR, direction_code, distribution_json,
    internal_repr, state_code,
};

pub use import::{
    DEFAULT_IMPORT_MAX_LINE_BYTES, DEFAULT_IMPORT_MAX_MODEL_ENTRIES, DEFAULT_IMPORT_MAX_OPERATIONS,
    DEFAULT_IMPORT_MAX_SOURCE_BYTES, ImportOptions, ImportReport, import_journal,
    import_journal_with_options,
};
pub use mapping::EXPORT_WORKER_ID;
#[cfg(feature = "optuna-rdb")]
pub use rdb::{export_reader_rdb, export_study_rdb};

/// One trial to export, paired with its multi-seed fan (if it has one).
///
/// The fan holds the per-seed sub-results Optuna has no field for; the writer
/// flattens it into the trial's Optuna `user_attrs`. When [`fan`](Self::fan) is
/// `None`, the writer falls back to
/// [`FrozenTrial::replicates`](atune_core::trial::FrozenTrial::replicates) (the
/// tune replicates a fan-aware reader may already have attached).
#[derive(Debug)]
pub struct ExportTrial<'a> {
    /// The trial snapshot.
    pub trial: &'a FrozenTrial,
    /// Its full replicate fan (tune + test), if one was stored.
    pub fan: Option<&'a ReplicateFan>,
}

impl<'a> ExportTrial<'a> {
    /// An export item for `trial` with an explicit `fan`.
    #[must_use]
    pub const fn new(trial: &'a FrozenTrial, fan: Option<&'a ReplicateFan>) -> Self {
        Self { trial, fan }
    }

    /// The tune replicates to flatten: the fan's, else the trial's own attached
    /// replicates.
    fn tune(&self) -> &[ReplicateResult] {
        self.fan
            .map_or(self.trial.replicates.as_slice(), |fan| fan.tune.as_slice())
    }

    /// The held-out test replicates, if the re-evaluation stage has run.
    fn test(&self) -> &[ReplicateResult] {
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

    // `all()` is already ordered by trial number; collect owned snapshots so the
    // fans can be fetched and then borrowed by the writer.
    let trials: Vec<FrozenTrial> = view.all().cloned().collect();
    let fans: Vec<Option<ReplicateFan>> = trials
        .iter()
        .map(|trial| snapshot.trial_fan(trial.id).cloned())
        .collect();

    let exports: Vec<ExportTrial<'_>> = trials
        .iter()
        .zip(fans.iter())
        .map(|(trial, fan)| ExportTrial::new(trial, fan.as_ref()))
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
    let trials: Vec<FrozenTrial> = snapshot.view().all().cloned().collect();
    let fans: Vec<Option<ReplicateFan>> = trials
        .iter()
        .map(|trial| snapshot.trial_fan(trial.id).cloned())
        .collect();
    let exports: Vec<ExportTrial<'_>> = trials
        .iter()
        .zip(fans.iter())
        .map(|(trial, fan)| ExportTrial::new(trial, fan.as_ref()))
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
        .map(|direction| Json::Int(direction_code(*direction)))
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
fn study_user_attrs(config: &StudyConfig, user_attrs: &UserAttrs) -> Vec<(String, Json)> {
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
        let Some(internal) = internal_repr(dist, param) else {
            continue;
        };
        distributions.push((name.clone(), Json::Str(distribution_json(dist))));
        params.push((name.clone(), Json::Float(internal)));
    }

    let mut fields = vec![
        ("op_code".into(), Json::Int(OP_CREATE_TRIAL)),
        ("worker_id".into(), Json::Str(EXPORT_WORKER_ID.into())),
        ("study_id".into(), Json::Int(0)),
        (
            "datetime_start".into(),
            Json::Str(millis_to_journal_datetime(trial.created_at_millis)),
        ),
        ("state".into(), Json::Int(state_code(trial.state))),
        ("value".into(), value),
        ("values".into(), values),
    ];
    if trial.state.is_finished()
        && let Some(finished) = trial.finished_at_millis
    {
        fields.push((
            "datetime_complete".into(),
            Json::Str(millis_to_journal_datetime(finished)),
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
    match trial.objective_value() {
        None => (Json::Null, Json::Null),
        // Exactly one value in a single-objective study: Optuna's `value`.
        Some([single]) if !multi => (Json::Float(*single), Json::Null),
        // Multi-objective, or (defensively) a single-objective trial carrying
        // more than one value: Optuna's `values`, never losing data.
        Some(values) => (Json::Null, float_array(values)),
    }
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
fn trial_system_attrs(trial: &FrozenTrial) -> Vec<(String, Json)> {
    trial
        .declared_constraints()
        .map_or_else(Vec::new, |constraints| {
            vec![("constraints".into(), float_array(constraints))]
        })
}

/// A trial's user attrs and bridge provenance; fan payloads stay unchanged.
fn trial_user_attrs(config: &StudyConfig, export: &ExportTrial<'_>) -> Vec<(String, Json)> {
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
fn validate_export_attrs(user_attrs: &UserAttrs, trials: &[ExportTrial<'_>]) -> Result<()> {
    for key in user_attrs.keys() {
        validate_user_attr_key(key)?;
    }
    for export in trials {
        for key in export.trial.user_attrs.keys() {
            validate_user_attr_key(key)?;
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

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod tests {
    use super::{EXPORT_WORKER_ID, ExportTrial, write_journal, write_journal_with_attrs};
    use atune_core::UserAttrs;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::seed_protocol::{ReplicateFan, ReplicateResult};
    use atune_core::space::{Assignment, CatChoices, Distribution, ParamValue};
    use atune_core::study::{Direction, StudyConfig};
    use atune_core::trial::{FrozenTrial, TrialState};
    use serde_json::Value;

    fn trial(number: u64, id: u64) -> FrozenTrial {
        FrozenTrial::new(
            TrialId::new(id),
            TrialNumber::new(number),
            StudyId::new(0),
            1_609_459_200_000,
        )
    }

    fn lines(config: &StudyConfig, exports: &[ExportTrial<'_>]) -> Vec<Value> {
        let mut buf = Vec::new();
        write_journal(&mut buf, config, exports).unwrap();
        let text = String::from_utf8(buf).unwrap();
        text.lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn create_study_op_carries_name_and_directions() {
        let config = StudyConfig::new("demo")
            .with_seed(7)
            .with_directions([Direction::Maximize])
            .unwrap();
        let ops = lines(&config, &[]);
        // CREATE_STUDY + three provenance user attrs (no fan).
        assert_eq!(ops[0]["op_code"], 0);
        assert_eq!(ops[0]["study_name"], "demo");
        assert_eq!(ops[0]["directions"], serde_json::json!([2]));
        assert_eq!(ops[0]["worker_id"], EXPORT_WORKER_ID);
        // Provenance attrs each carry exactly one key (Optuna asserts this).
        for op in &ops[1..] {
            assert_eq!(op["op_code"], 2);
            assert_eq!(op["user_attr"].as_object().unwrap().len(), 1);
        }
        let seed = ops
            .iter()
            .find_map(|op| op["user_attr"].get("atune:seed"))
            .unwrap();
        assert_eq!(seed, "7");
    }

    #[test]
    fn complete_trial_maps_all_distribution_kinds() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Minimize])
            .unwrap();
        let mut params = Assignment::new();
        params.insert("lr", ParamValue::F64(0.001));
        params.insert("units", ParamValue::I64(128));
        params.insert("opt", ParamValue::Cat(1));
        params.insert("norm", ParamValue::Bool(true));

        let mut t = trial(0, 10);
        t.state = TrialState::Complete;
        t.params = params;
        t.distributions
            .insert("lr".into(), Distribution::float_log(1e-5, 1e-1).unwrap());
        t.distributions
            .insert("units".into(), Distribution::int(1, 512).unwrap());
        t.distributions.insert(
            "opt".into(),
            Distribution::cat(CatChoices::new(["adam", "sgd"]).unwrap()),
        );
        t.distributions.insert("norm".into(), Distribution::Bool);
        t.values = Some(vec![0.25]);
        t.finished_at_millis = Some(1_609_459_260_000);

        let ops = lines(&config, &[ExportTrial::new(&t, None)]);
        let create = ops.last().unwrap();
        assert_eq!(create["op_code"], 4);
        assert_eq!(create["state"], 1);
        assert_eq!(create["value"], 0.25);
        assert!(create["values"].is_null());
        assert_eq!(create["datetime_start"], "2021-01-01T00:00:00.000000+00:00");
        assert_eq!(
            create["datetime_complete"],
            "2021-01-01T00:01:00.000000+00:00"
        );

        // Params carry Optuna's internal (float) repr; distributions are JSON strings.
        assert_eq!(create["params"]["lr"], 0.001);
        assert_eq!(create["params"]["units"], 128.0);
        assert_eq!(create["params"]["opt"], 1.0); // index of "sgd"
        assert_eq!(create["params"]["norm"], 1.0); // true
        let opt_dist: Value =
            serde_json::from_str(create["distributions"]["opt"].as_str().unwrap()).unwrap();
        assert_eq!(opt_dist["name"], "CategoricalDistribution");
        assert_eq!(
            opt_dist["attributes"]["choices"],
            serde_json::json!(["adam", "sgd"])
        );
        let norm_dist: Value =
            serde_json::from_str(create["distributions"]["norm"].as_str().unwrap()).unwrap();
        assert_eq!(
            norm_dist["attributes"]["choices"],
            serde_json::json!([false, true])
        );
    }

    #[test]
    fn pruned_trial_takes_its_last_intermediate_as_value() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Maximize])
            .unwrap();
        let mut t = trial(0, 1);
        t.state = TrialState::Pruned;
        t.intermediates.push((10, vec![0.4]));
        t.intermediates.push((20, vec![0.6]));

        let create = lines(&config, &[ExportTrial::new(&t, None)]).pop().unwrap();
        assert_eq!(create["state"], 2);
        assert_eq!(create["value"], 0.6);
        assert_eq!(create["intermediate_values"]["10"], 0.4);
        assert_eq!(create["intermediate_values"]["20"], 0.6);
    }

    #[test]
    fn failed_trial_keeps_its_error_in_user_attrs() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Minimize])
            .unwrap();
        let mut t = trial(0, 3);
        t.state = TrialState::Failed;
        t.error = Some("child exited 1".into());

        let create = lines(&config, &[ExportTrial::new(&t, None)]).pop().unwrap();
        assert_eq!(create["state"], 3);
        assert!(create["value"].is_null());
        assert_eq!(create["user_attrs"]["atune:error"], "child exited 1");
    }

    #[test]
    fn multi_objective_trial_uses_values_not_value() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Minimize, Direction::Maximize])
            .unwrap();
        let mut t = trial(0, 5);
        t.state = TrialState::Complete;
        t.values = Some(vec![1.5, 2.5]);

        let create = lines(&config, &[ExportTrial::new(&t, None)]).pop().unwrap();
        assert!(create["value"].is_null());
        assert_eq!(create["values"], serde_json::json!([1.5, 2.5]));
    }

    #[test]
    fn fan_flattens_into_user_attrs() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Maximize])
            .unwrap();
        let mut t = trial(0, 9);
        t.state = TrialState::Complete;
        t.values = Some(vec![383.0]); // the aggregate the sampler ranks
        t.constraints = vec![0.5];

        let mut fan = ReplicateFan::from_tune(vec![
            ReplicateResult {
                constraints: vec![-1.0],
                ..ReplicateResult::new(0, 111, vec![380.0])
            },
            ReplicateResult {
                constraints: vec![0.5],
                ..ReplicateResult::new(1, 222, vec![386.0])
            },
        ]);
        fan.test = vec![ReplicateResult::new(0, 999, vec![370.0])];

        let create = lines(&config, &[ExportTrial::new(&t, Some(&fan))])
            .pop()
            .unwrap();
        // The trial value is the aggregate, not a per-seed value.
        assert_eq!(create["value"], 383.0);
        let tune = create["user_attrs"]["atune:tune_replicates"]
            .as_array()
            .unwrap();
        assert_eq!(tune.len(), 2);
        assert_eq!(tune[0]["seed"], "111");
        assert_eq!(tune[0]["values"], serde_json::json!([380.0]));
        assert_eq!(
            create["user_attrs"]["atune:test_replicates"][0]["seed"],
            "999"
        );
        assert_eq!(
            create["system_attrs"]["constraints"],
            serde_json::json!([0.5])
        );
        assert_eq!(
            tune[1]["constraints"],
            serde_json::json!([0.5]),
            "per-seed constraint evidence must remain in the exported fan"
        );
    }

    #[test]
    fn trials_receive_numbers_in_order() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Minimize])
            .unwrap();
        let a = trial(0, 100);
        let b = trial(1, 101);
        let ops = lines(
            &config,
            &[ExportTrial::new(&a, None), ExportTrial::new(&b, None)],
        );
        let creates: Vec<&Value> = ops.iter().filter(|op| op["op_code"] == 4).collect();
        assert_eq!(creates.len(), 2);
        assert_eq!(creates[0]["user_attrs"]["atune:trial_id"], "100");
        assert_eq!(creates[1]["user_attrs"]["atune:trial_id"], "101");
    }

    #[test]
    fn user_attrs_round_trip_through_journal_json_without_colliding_with_provenance() {
        let config = StudyConfig::new("s")
            .with_directions([Direction::Minimize])
            .unwrap();
        let mut study_attrs = UserAttrs::new();
        study_attrs.insert(
            "dataset".into(),
            serde_json::json!({"sha": "abc", "folds": [1, 2, 3]}),
        );
        let mut t = trial(0, 100);
        t.user_attrs.insert(
            "note".into(),
            serde_json::json!([true, null, 9_223_372_036_854_775_808_u64]),
        );

        let mut buf = Vec::new();
        write_journal_with_attrs(
            &mut buf,
            &config,
            &study_attrs,
            &[ExportTrial::new(&t, None)],
        )
        .unwrap();
        let ops = String::from_utf8(buf)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();

        let dataset = ops
            .iter()
            .find_map(|op| op["user_attr"].get("dataset"))
            .unwrap();
        assert_eq!(dataset, &study_attrs["dataset"]);
        assert_eq!(
            ops.last().unwrap()["user_attrs"]["note"],
            t.user_attrs["note"]
        );
        assert_eq!(ops.last().unwrap()["user_attrs"]["atune:trial_id"], "100");
    }

    #[test]
    fn export_rejects_user_attrs_in_the_reserved_atune_namespace() {
        let config = StudyConfig::new("s");
        let mut study_attrs = UserAttrs::new();
        study_attrs.insert("atune:seed".into(), serde_json::json!("spoofed"));

        let error = write_journal_with_attrs(Vec::new(), &config, &study_attrs, &[]).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);

        let mut t = trial(0, 1);
        t.user_attrs
            .insert("atune:error".into(), serde_json::json!("spoofed"));
        let error = write_journal_with_attrs(
            Vec::new(),
            &config,
            &UserAttrs::new(),
            &[ExportTrial::new(&t, None)],
        )
        .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    }
}
