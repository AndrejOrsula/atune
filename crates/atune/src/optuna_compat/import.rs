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
//! # Reconstruction uses the lifecycle capability
//!
//! Import never assembles a trial from partially successful raw CRUD calls.
//! It first stages and semantically validates a complete source trial, then
//! uses [`TrialLifecycleStorage`](atune_core::storage::TrialLifecycleStorage)
//! to reserve/create, claim with its parameters, write fenced intermediate
//! reports, and commit the terminal outcome together with its durable outbox
//! intent. A backend without that capability is rejected as unsupported.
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
//!   `SET_TRIAL_SYSTEM_ATTR`, and any template `system_attrs`) are skipped:
//!   atune keeps that state as typed [`StateBlob`](atune_core::storage::StateBlob)s,
//!   not a pickled junk drawer, and a foreign sampler's state has no home here.
//! - **Reserved trial fields** atune exports for provenance —
//!   `atune:retries` / `atune:worker` / `atune:parent_trial_id` — have no
//!   `Storage` writer (they are reserved on [`FrozenTrial`](atune_core::trial::FrozenTrial))
//!   and are dropped, as is the multi-seed replicate fan
//!   (`atune:tune_replicates` / `atune:test_replicates`), which is a per-trial
//!   state-blob side channel out of scope for this slice. Constraint vectors
//!   (`atune:constraints`) are restored as typed constraint state.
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
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::BufRead;

use atune_core::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, WorkerId};
use atune_core::pareto::{
    CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, TrialConstraints, constraint_scope,
};
use atune_core::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest,
    FinalizationIntent, OutboxAdvanceRequest, OutboxPhase, ReservationOutcome,
    ReserveAndCreateRequest, StateBlob, Storage, TerminalOutcome, TerminalRequest,
    TrialLifecycleStorage,
};
use atune_core::study::{Direction, ResourceUnit, StudyConfig};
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
/// `parsed` counts source trial records that were decoded. `attempted` counts
/// compatible staged trials for which destination reconstruction began,
/// `committed` counts durable lifecycle commits, and `incompatible` counts
/// only entries skipped because a typed [`Error::Incompatible`] was returned.
/// `failed` counts a non-incompatible reconstruction failure before import
/// aborts. Backend and malformed-source failures are returned, never converted
/// into a successful best-effort report.
#[derive(Debug, Clone, Default)]
pub struct ImportReport {
    /// Complete source trial records decoded from the journal.
    pub parsed: usize,
    /// Compatible source trials for which destination reconstruction began.
    pub attempted: usize,
    /// Trials durably committed through the lifecycle capability.
    pub committed: usize,
    /// Entries skipped because of a typed semantic incompatibility.
    pub incompatible: usize,
    /// Non-incompatible reconstruction failures observed before aborting.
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
/// [`Error::Storage`] if a line cannot be read or is malformed (including a
/// ragged non-empty constraint width within one non-deleted source study, even
/// when a row with that width would otherwise be skipped as incompatible), or
/// if the destination backend faults while a study or trial is being written;
/// [`Error::Unsupported`] if the destination lacks the atomic lifecycle
/// capability. Only typed [`Error::Incompatible`] entries are counted in the
/// returned [`ImportReport`] and skipped.
pub fn import_journal<R: BufRead>(reader: R, storage: &dyn Storage) -> Result<ImportReport> {
    let mut report = ImportReport::default();
    let ops = parse_ops(reader)?;

    let mut studies: Vec<PendingStudy> = Vec::new();
    let mut trials: Vec<PendingTrial> = Vec::new();
    build_model(&ops, &mut studies, &mut trials, &mut report)?;
    report.parsed = trials.len();

    // Stage and validate every source trial, including each study's
    // constraint-width schema, before creating any destination record. This
    // makes malformed input a source error, not a partially imported study.
    let staged = stage_trials(&studies, &trials, &mut report)?;
    let configs = studies
        .iter()
        .map(|study| build_config(study, &mut report))
        .collect::<Vec<_>>();
    let study_attrs = studies
        .iter()
        .map(retained_study_user_attrs)
        .collect::<Vec<_>>();

    reconstruct(
        storage,
        &studies,
        &configs,
        &study_attrs,
        &staged,
        &mut report,
    )?;
    Ok(report)
}

/// Reads every line, sanitizing non-finite tokens and parsing one op per line.
/// A malformed line aborts before destination creation.
fn parse_ops<R: BufRead>(reader: R) -> Result<Vec<Value>> {
    let mut ops = Vec::new();
    for (line_number, line) in reader.lines().enumerate() {
        let line = line.map_err(|err| Error::Storage(format!("reading journal: {err}")))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let value = serde_json::from_str::<Value>(&sanitize_non_finite(trimmed))
            .map_err(|err| malformed(format!("journal line {}: {err}", line_number + 1)))?;
        if !value.is_object() {
            return Err(malformed(format!(
                "journal line {} is not an object",
                line_number + 1
            )));
        }
        ops.push(value);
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

/// A completely validated trial ready for lifecycle reconstruction.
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

/// The short-lived worker identity used by an import lease.
const IMPORT_WORKER: WorkerId = WorkerId::new(0);
/// Imports do not execute an objective; zero is a deterministic valid stamp.
const IMPORT_HEARTBEAT_MILLIS: u64 = 0;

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

/// Folds the op stream into the study/trial model.
#[allow(
    clippy::too_many_lines,
    reason = "the parser performs one ordered pass over dependent Optuna journal records"
)]
fn build_model(
    ops: &[Value],
    studies: &mut Vec<PendingStudy>,
    trials: &mut Vec<PendingTrial>,
    report: &mut ImportReport,
) -> Result<()> {
    for op in ops {
        match op.get("op_code").and_then(Value::as_i64) {
            Some(OP_CREATE_STUDY) => {
                let name = op
                    .get("study_name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| malformed("CREATE_STUDY has no string study_name"))?
                    .to_owned();
                let directions = parse_directions(op.get("directions"))?;
                studies.push(PendingStudy {
                    name,
                    directions,
                    user_attrs: Vec::new(),
                    deleted: false,
                });
            }
            Some(OP_DELETE_STUDY) => {
                let index = study_index(op)
                    .ok_or_else(|| malformed("DELETE_STUDY has no valid study_id"))?;
                let study = studies
                    .get_mut(index)
                    .ok_or_else(|| malformed("DELETE_STUDY references an unknown study_id"))?;
                study.deleted = true;
                report.incompatible(&format!("study {index}"), "deleted study is not imported");
            }
            Some(OP_SET_STUDY_USER_ATTR) => {
                let index = study_index(op)
                    .ok_or_else(|| malformed("SET_STUDY_USER_ATTR has no valid study_id"))?;
                let study = studies.get_mut(index).ok_or_else(|| {
                    malformed("SET_STUDY_USER_ATTR references an unknown study_id")
                })?;
                let attrs = op
                    .get("user_attr")
                    .and_then(Value::as_object)
                    .ok_or_else(|| malformed("SET_STUDY_USER_ATTR has no object user_attr"))?;
                for (key, value) in attrs {
                    study.user_attrs.push((key.clone(), value.clone()));
                }
            }
            Some(OP_SET_STUDY_SYSTEM_ATTR) => {
                let index = study_index(op)
                    .ok_or_else(|| malformed("SET_STUDY_SYSTEM_ATTR has no valid study_id"))?;
                if studies.get(index).is_none() {
                    return Err(malformed(
                        "SET_STUDY_SYSTEM_ATTR references an unknown study_id",
                    ));
                }
                op.get("system_attr")
                    .and_then(Value::as_object)
                    .ok_or_else(|| malformed("SET_STUDY_SYSTEM_ATTR has no object system_attr"))?;
                report.incompatible(
                    "study system attr",
                    "Optuna sampler state has no atune representation",
                );
            }
            Some(OP_CREATE_TRIAL) => {
                let study = study_index(op)
                    .ok_or_else(|| malformed("CREATE_TRIAL has no valid study_id"))?;
                let mut trial = PendingTrial::new(study);
                if is_template_form(op) {
                    populate_template(&mut trial, op, report)?;
                }
                trials.push(trial);
            }
            Some(OP_SET_TRIAL_PARAM) => {
                let trial = trial_of(op, trials)
                    .ok_or_else(|| malformed("SET_TRIAL_PARAM references an unknown trial_id"))?;
                trial.params.push(param_from_op(op)?);
            }
            Some(OP_SET_TRIAL_STATE_VALUES) => {
                let trial = trial_of(op, trials).ok_or_else(|| {
                    malformed("SET_TRIAL_STATE_VALUES references an unknown trial_id")
                })?;
                trial.state = Some(
                    op.get("state")
                        .and_then(Value::as_i64)
                        .ok_or_else(|| malformed("SET_TRIAL_STATE_VALUES has no integer state"))?,
                );
                trial.objective = parse_optional_values(op.get("values"))?;
            }
            Some(OP_SET_TRIAL_INTERMEDIATE_VALUE) => apply_intermediate_op(op, trials)?,
            Some(OP_SET_TRIAL_USER_ATTR) => {
                let trial = trial_of(op, trials).ok_or_else(|| {
                    malformed("SET_TRIAL_USER_ATTR references an unknown trial_id")
                })?;
                let attrs = op
                    .get("user_attr")
                    .and_then(Value::as_object)
                    .ok_or_else(|| malformed("SET_TRIAL_USER_ATTR has no object user_attr"))?;
                for (key, value) in attrs {
                    trial.user_attrs.push((key.clone(), value.clone()));
                }
            }
            Some(OP_SET_TRIAL_SYSTEM_ATTR) => {
                let _trial = trial_of(op, trials).ok_or_else(|| {
                    malformed("SET_TRIAL_SYSTEM_ATTR references an unknown trial_id")
                })?;
                op.get("system_attr")
                    .and_then(Value::as_object)
                    .ok_or_else(|| malformed("SET_TRIAL_SYSTEM_ATTR has no object system_attr"))?;
                report.incompatible(
                    "trial system attr",
                    "Optuna sampler state has no atune representation",
                );
            }
            Some(other) => report.incompatible(
                &format!("op code {other}"),
                "Optuna operation is not represented by atune",
            ),
            None => return Err(malformed("operation has no integer op_code")),
        }
    }
    Ok(())
}

/// Builds a [`PendingParam`] from a `SET_TRIAL_PARAM` op's fields.
fn param_from_op(op: &Value) -> Result<PendingParam> {
    let name = op
        .get("param_name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| malformed("SET_TRIAL_PARAM has no non-empty param_name"))?;
    let distribution_text = op
        .get("distribution")
        .and_then(Value::as_str)
        .ok_or_else(|| malformed(format!("param `{name}` has no distribution string")))?;
    let distribution = parse_distribution_doc(distribution_text).ok_or_else(|| {
        malformed(format!(
            "param `{name}` has an invalid distribution document"
        ))
    })?;
    let internal = op
        .get("param_value_internal")
        .and_then(tolerant_f64)
        .ok_or_else(|| malformed(format!("param `{name}` has no numeric internal value")))?;
    Ok(PendingParam {
        name: name.to_owned(),
        distribution: Some(distribution),
        internal: Some(internal),
    })
}

/// Applies a `SET_TRIAL_INTERMEDIATE_VALUE` op and rejects malformed fields.
fn apply_intermediate_op(op: &Value, trials: &mut [PendingTrial]) -> Result<()> {
    let trial = trial_of(op, trials)
        .ok_or_else(|| malformed("SET_TRIAL_INTERMEDIATE_VALUE references an unknown trial_id"))?;
    let step = op
        .get("step")
        .and_then(Value::as_u64)
        .ok_or_else(|| malformed("intermediate value has no unsigned step"))?;
    let value = op
        .get("intermediate_value")
        .and_then(tolerant_f64)
        .ok_or_else(|| malformed("intermediate value is not numeric"))?;
    trial.intermediates.insert(step, value);
    Ok(())
}

/// Fills a template-form `CREATE_TRIAL` (the whole trial in one op).
fn populate_template(
    trial: &mut PendingTrial,
    op: &Value,
    report: &mut ImportReport,
) -> Result<()> {
    trial.state = match op.get("state") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_i64()
                .ok_or_else(|| malformed("template trial state is not an integer"))?,
        ),
    };
    // Template objective: `values` (multi-objective) wins, else `value`.
    trial.objective = match op.get("values") {
        None | Some(Value::Null) => match op.get("value") {
            None | Some(Value::Null) => None,
            Some(value) => {
                Some(vec![tolerant_f64(value).ok_or_else(|| {
                    malformed("template trial value is not numeric")
                })?])
            }
        },
        Some(values) => parse_optional_values(Some(values))?,
    };

    let distributions = op
        .get("distributions")
        .and_then(Value::as_object)
        .ok_or_else(|| malformed("template trial has no object distributions"))?;
    let params = op
        .get("params")
        .and_then(Value::as_object)
        .ok_or_else(|| malformed("template trial has no object params"))?;
    for (name, internal) in params {
        let distribution_text = distributions
            .get(name)
            .and_then(Value::as_str)
            .ok_or_else(|| malformed(format!("template param `{name}` has no distribution")))?;
        let distribution = parse_distribution_doc(distribution_text).ok_or_else(|| {
            malformed(format!(
                "template param `{name}` has an invalid distribution document"
            ))
        })?;
        trial.params.push(PendingParam {
            name: name.clone(),
            distribution: Some(distribution),
            internal: Some(tolerant_f64(internal).ok_or_else(|| {
                malformed(format!(
                    "template param `{name}` has no numeric internal value"
                ))
            })?),
        });
    }
    if distributions.keys().any(|name| !params.contains_key(name)) {
        return Err(malformed(
            "template distributions contain a parameter absent from params",
        ));
    }

    if let Some(intermediates) = op.get("intermediate_values") {
        let intermediates = intermediates
            .as_object()
            .ok_or_else(|| malformed("template intermediate_values is not an object"))?;
        for (step, value) in intermediates {
            let step = step
                .parse::<u64>()
                .map_err(|_| malformed("template intermediate step is not an unsigned integer"))?;
            let value = tolerant_f64(value)
                .ok_or_else(|| malformed("template intermediate value is not numeric"))?;
            trial.intermediates.insert(step, value);
        }
    }
    if let Some(attrs) = op.get("user_attrs") {
        let attrs = attrs
            .as_object()
            .ok_or_else(|| malformed("template user_attrs is not an object"))?;
        trial.user_attrs.extend(
            attrs
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
    }
    if let Some(system) = op.get("system_attrs") {
        let system = system
            .as_object()
            .ok_or_else(|| malformed("template system_attrs is not an object"))?;
        if !system.is_empty() {
            report.incompatible(
                "trial system attr",
                "Optuna sampler state has no atune representation",
            );
        }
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

/// The `PendingTrial` an op's `trial_id` refers to (the global, 0-based id).
fn trial_of<'a>(op: &Value, trials: &'a mut [PendingTrial]) -> Option<&'a mut PendingTrial> {
    let id = usize::try_from(op.get("trial_id").and_then(Value::as_i64)?).ok()?;
    trials.get_mut(id)
}

/// Maps Optuna's `directions` array to atune directions (1 → Minimize,
/// 2 → Maximize). Missing, empty, or unknown direction data is malformed
/// source input rather than a silent default.
fn parse_directions(value: Option<&Value>) -> Result<Vec<Direction>> {
    let array = value
        .and_then(Value::as_array)
        .ok_or_else(|| malformed("study has no directions array"))?;
    if array.is_empty() {
        return Err(malformed("study has an empty directions array"));
    }
    array
        .iter()
        .map(|entry| match entry.as_i64() {
            Some(2) => Ok(Direction::Maximize),
            Some(1) => Ok(Direction::Minimize),
            Some(other) => Err(incompatible(
                "study direction",
                format!("unknown Optuna direction code {other}"),
            )),
            None => Err(malformed("study direction is not an integer")),
        })
        .collect()
}

// -------------------------------------------------------------- reconstruction

/// Validates every source trial and converts it into lifecycle-ready values.
///
/// The loop deliberately keeps validating the remainder of a trial after its
/// first incompatibility. A malformed field must win over a later semantic
/// incompatibility; otherwise malformed source data would be reported as a
/// harmless skip. Once all trials have been validated, the source rows are
/// checked for one exact non-empty constraint width per non-deleted source
/// study. That schema pass includes rows whose other fields were skipped as
/// typed incompatibilities.
fn stage_trials(
    studies: &[PendingStudy],
    trials: &[PendingTrial],
    report: &mut ImportReport,
) -> Result<Vec<StagedTrial>> {
    let mut staged = Vec::with_capacity(trials.len());
    let mut constraint_widths = Vec::with_capacity(trials.len());
    for (ordinal, trial) in trials.iter().enumerate() {
        match stage_trial(studies, ordinal, trial, report) {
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
                    && let Some(width) = source_constraint_width(trial)?
                {
                    constraint_widths.push((trial.study, width));
                }
                report.incompatible(&param, &reason);
            }
            Err(error) => return Err(error),
        }
    }
    validate_constraint_widths(studies, &constraint_widths)?;
    Ok(staged)
}

/// Validates the study-wide constraint schema before destination creation.
///
/// An empty vector is represented by `None` and remains undeclared. The first
/// non-empty vector in each source study establishes that study's width; a
/// later non-empty vector with another width is malformed source data rather
/// than a trial-local incompatibility. Widths come from every non-deleted
/// source row, including rows whose other fields returned
/// `Error::Incompatible`. Keeping this pass after per-trial staging lets any
/// malformed field win over a cross-trial incompatibility.
fn validate_constraint_widths(
    studies: &[PendingStudy],
    constraint_widths: &[(usize, usize)],
) -> Result<()> {
    let mut widths = vec![None; studies.len()];
    for &(study, width) in constraint_widths {
        let expected = widths.get_mut(study).ok_or_else(|| {
            malformed(format!(
                "trial references unknown study {study} while validating constraints"
            ))
        })?;
        match expected {
            Some(expected) if *expected != width => {
                return Err(malformed(format!(
                    "study {study} has ragged constraint widths: expected {expected}, got {width}"
                )));
            }
            None => *expected = Some(width),
            Some(_) => {}
        }
    }
    Ok(())
}

/// Reads the effective constraint width from a source row that was not staged.
///
/// `stage_trial` has already parsed this metadata before returning an
/// incompatibility, so this second pass only retains the width and does not
/// change report accounting. Repeating the last-write-wins walk keeps duplicate
/// source attrs consistent with `trial_metadata`.
fn source_constraint_width(trial: &PendingTrial) -> Result<Option<usize>> {
    let mut width = None;
    for (key, value) in &trial.user_attrs {
        if key == "atune:constraints" {
            width = parse_constraints(value)?.map(|constraints| constraints.len());
        }
    }
    Ok(width)
}

/// Semantically validates one complete source trial without touching storage.
#[allow(
    clippy::too_many_lines,
    reason = "one staged trial validates all fields before any destination mutation"
)]
fn stage_trial(
    studies: &[PendingStudy],
    ordinal: usize,
    trial: &PendingTrial,
    report: &mut ImportReport,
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

    let (error_text, constraints, user_attrs) = trial_metadata(trial, report)?;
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

/// Creates every study and reconstructs every trial into `storage`.
fn reconstruct(
    storage: &dyn Storage,
    studies: &[PendingStudy],
    configs: &[StudyConfig],
    study_attrs: &[UserAttrs],
    trials: &[StagedTrial],
    report: &mut ImportReport,
) -> Result<()> {
    let lifecycle = storage.trial_lifecycle().ok_or_else(|| {
        Error::Unsupported("Optuna import requires TrialLifecycleStorage".to_owned())
    })?;
    let mut ids: Vec<Option<StudyId>> = Vec::with_capacity(studies.len());
    for ((study, config), user_attrs) in studies.iter().zip(configs).zip(study_attrs) {
        if study.deleted {
            ids.push(None);
            continue;
        }
        let id = storage.create_study(config.clone())?;
        for (key, value) in user_attrs {
            storage.set_study_user_attr(id, key, value.clone())?;
        }
        ids.push(Some(id));
        report.studies += 1;
    }

    for trial in trials {
        let Some(&Some(study)) = ids.get(trial.study) else {
            return Err(malformed(format!(
                "staged trial references an unknown or deleted study {}",
                trial.study
            )));
        };
        report.attempted += 1;
        match reconstruct_trial(lifecycle, study, trial) {
            Ok(TrialImportOutcome::Committed) => {
                report.committed += 1;
                report.trials = report.committed;
            }
            Ok(TrialImportOutcome::Incompatible { param, reason }) => {
                report.incompatible(&param, &reason);
            }
            Err(error) => {
                report.failed += 1;
                return Err(error);
            }
        }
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

/// The result of one destination reconstruction attempt.
enum TrialImportOutcome {
    Committed,
    /// The trial was skipped for a reason the report names.
    ///
    /// Carries the two parts of an `Error::Incompatible` rather than the error
    /// itself. The variant then *is* the classification: there is no second
    /// place — a `was_incompatible` bool, a `matches!` at the boundary — that
    /// can disagree with it, and the report cannot be handed a variant it has
    /// no rule for.
    Incompatible {
        /// What could not be imported.
        param: String,
        /// Why, in the words the report prints.
        reason: String,
    },
}

/// Reconstructs one staged trial through the atomic lifecycle capability.
fn reconstruct_trial(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    trial: &StagedTrial,
) -> Result<TrialImportOutcome> {
    let reservation =
        match lifecycle.reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None)) {
            Ok(ReservationOutcome::Created(reservation)) => reservation,
            Ok(ReservationOutcome::Exhausted) => {
                return Err(Error::Conflict(
                    "unbounded Optuna import reservation was exhausted".to_owned(),
                ));
            }
            Err(Error::Incompatible { param, reason }) => {
                return Ok(TrialImportOutcome::Incompatible { param, reason });
            }
            Err(error) => return Err(error),
        };

    let claim = ClaimRequest::new(
        ClaimTarget::Reservation(reservation),
        IMPORT_WORKER,
        IMPORT_HEARTBEAT_MILLIS,
    )
    .with_params(trial.params.clone());
    let token = match lifecycle.claim(claim) {
        Ok(token) => token,
        Err(error) => return after_reservation_failure(lifecycle, reservation, error),
    };

    if let Some(values) = &trial.constraints {
        let Ok(arity) = u32::try_from(values.len()) else {
            return after_claim_failure(
                lifecycle,
                token,
                Error::OutOfRange {
                    param: "constraints".to_owned(),
                    detail: "constraint vector has more than u32::MAX dimensions".to_owned(),
                },
            );
        };
        let blob = match StateBlob::encode(
            CONSTRAINT_BLOB_KIND,
            CONSTRAINT_BLOB_VERSION,
            &TrialConstraints::new(values.clone()),
        ) {
            Ok(blob) => blob,
            Err(error) => return after_claim_failure(lifecycle, token, error),
        };
        let request = FencedMutationRequest::new(
            token,
            FencedMutation::PutConstraints {
                scope: constraint_scope(study, token.trial_id()),
                blob,
                arity,
            },
        );
        if let Err(error) = lifecycle.fenced_mutate(request) {
            return after_claim_failure(lifecycle, token, error);
        }
    }

    for (key, value) in &trial.user_attrs {
        let request = FencedMutationRequest::new(
            token,
            FencedMutation::SetUserAttr {
                key: key.clone(),
                value: value.clone(),
            },
        );
        if let Err(error) = lifecycle.fenced_mutate(request) {
            return after_claim_failure(lifecycle, token, error);
        }
    }

    for (step, values) in &trial.intermediates {
        let request = FencedMutationRequest::new(
            token,
            FencedMutation::Report {
                step: *step,
                values: values.clone(),
            },
        );
        if let Err(error) = lifecycle.fenced_mutate(request) {
            return after_claim_failure(lifecycle, token, error);
        }
    }

    // One match over the outcome, not two. The pair this replaced decided
    // "pause or finalize" in the first and then re-read the same field in the
    // second, where the paused case had already returned — so the second match
    // needed an arm for a value that could not arrive, and said so with a panic.
    // Returning from inside the arm that handles it leaves nothing to assert.
    let outcome = match &trial.outcome {
        StagedOutcome::Unfinished => {
            let pause = FencedMutationRequest::new(token, FencedMutation::Pause);
            if let Err(error) = lifecycle.fenced_mutate(pause) {
                return after_claim_failure(lifecycle, token, error);
            }
            return Ok(TrialImportOutcome::Committed);
        }
        StagedOutcome::Complete(values) => TerminalOutcome::Complete(values.clone()),
        StagedOutcome::Pruned => TerminalOutcome::Pruned,
        StagedOutcome::Failed(reason) => TerminalOutcome::Failed(reason.clone()),
    };
    let request = TerminalRequest::new(token, outcome);
    let key = match lifecycle.terminal_with_intent(request, FinalizationIntent::default()) {
        Ok(key) => key,
        Err(error) => return after_claim_failure(lifecycle, token, error),
    };
    finish_empty_outbox(lifecycle, key)?;
    Ok(TrialImportOutcome::Committed)
}

/// Import has no sampler/scheduler callbacks or external effects. Advance its
/// empty atomic outbox to `Done` so a later read-only study load does not try to
/// recover an importer-owned callback against a read-only backend.
fn finish_empty_outbox(
    lifecycle: &dyn TrialLifecycleStorage,
    key: atune_core::storage::OutboxKey,
) -> Result<()> {
    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
        OutboxPhase::Effects,
    ] {
        lifecycle.advance_outbox(OutboxAdvanceRequest::new(key, phase))?;
    }
    Ok(())
}

/// Abandons a reservation after a claim attempt failed. `Ok(false)` is a lost
/// race and therefore a failure, never a successful skip.
fn after_reservation_failure(
    lifecycle: &dyn TrialLifecycleStorage,
    reservation: atune_core::storage::TrialReservation,
    error: Error,
) -> Result<TrialImportOutcome> {
    let cleanup_result = lifecycle.abandon(AbandonRequest::new(
        reservation,
        format!("Optuna import claim failed: {error}"),
    ));
    match cleanup_result {
        Ok(true) => {}
        Ok(false) => return Err(Error::LostRace),
        Err(cleanup) => return Err(cleanup_failure(&error, &cleanup)),
    }
    classify(error)
}

/// Converts a post-claim failure into a terminal cleanup, so an injected fault
/// cannot strand the destination in `Running`. Cleanup itself must succeed.
///
/// The built-in fresh-destination path preflights source semantics and the
/// study-wide constraint schema before creating any destination record, so a
/// post-claim `Error::Incompatible` is not expected there. An injected or
/// custom backend can still return one; after successful cleanup it is
/// classified as a skipped incompatibility, with an explicit `Failed`
/// tombstone left in the destination.
fn after_claim_failure(
    lifecycle: &dyn TrialLifecycleStorage,
    token: atune_core::storage::TrialOwnerToken,
    error: Error,
) -> Result<TrialImportOutcome> {
    let cleanup = TerminalRequest::new(
        token,
        TerminalOutcome::Failed(format!("Optuna import aborted: {error}")),
    );
    if let Err(cleanup_error) =
        lifecycle.terminal_with_intent(cleanup, FinalizationIntent::default())
    {
        return Err(cleanup_failure(&error, &cleanup_error));
    }
    classify(error)
}

/// Preserves both the original operation error and a cleanup failure.
fn cleanup_failure(original: &Error, cleanup: &Error) -> Error {
    Error::Storage(format!(
        "Optuna import failed ({original}); cleanup failed ({cleanup})"
    ))
}

/// Decides whether a failure is a skip or the end of the import.
///
/// Only `Error::Incompatible` becomes a skip; every other error stops the run.
/// The two cleanup helpers both end here, so the decision is written once and
/// they cannot drift — which is what the pair of `was_incompatible` booleans it
/// replaced could do, each classifying an error before its own cleanup and
/// rebuilding the outcome afterwards.
fn classify(error: Error) -> Result<TrialImportOutcome> {
    match error {
        Error::Incompatible { param, reason } => {
            Ok(TrialImportOutcome::Incompatible { param, reason })
        }
        other => Err(other),
    }
}

/// Extracts a trial's `atune:error` and typed constraints, and counts the rest
/// of its user attrs that atune cannot store as typed incompatibilities.
fn trial_metadata(
    trial: &PendingTrial,
    report: &mut ImportReport,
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
                constraints = parse_constraints(value)?;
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
    Ok((error, constraints, user_attrs))
}

/// Parses the finite constraint vector emitted by atune's exporters.
///
/// An empty vector means that no constraint was declared and therefore does
/// not create a typed state blob. Non-finite values are rejected: atune's
/// objective API never emits them, and accepting one here would make a
/// malformed source look feasible after a lossy conversion.
fn parse_constraints(value: &Value) -> Result<Option<Vec<f64>>> {
    let values = value
        .as_array()
        .ok_or_else(|| malformed("atune:constraints is not an array"))?;
    let mut constraints = Vec::with_capacity(values.len());
    for value in values {
        let constraint = tolerant_f64(value)
            .ok_or_else(|| malformed("atune:constraints contains a non-number"))?;
        if !constraint.is_finite() {
            return Err(malformed("atune:constraints contains a non-finite value"));
        }
        constraints.push(constraint);
    }
    if constraints.is_empty() {
        return Ok(None);
    }
    if u32::try_from(constraints.len()).is_err() {
        return Err(Error::OutOfRange {
            param: "constraints".to_owned(),
            detail: "constraint vector has more than u32::MAX dimensions".to_owned(),
        });
    }
    Ok(Some(constraints))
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
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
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
fn parse_optional_values(value: Option<&Value>) -> Result<Option<Vec<f64>>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let values = value
                .as_array()
                .ok_or_else(|| malformed("objective values are not an array"))?;
            let values = values
                .iter()
                .map(|value| {
                    tolerant_f64(value)
                        .ok_or_else(|| malformed("objective values contain a non-number"))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Some(values))
        }
    }
}

/// Parses a stringified distribution document (the `distribution` field), itself
/// sanitized for non-finite tokens for robustness.
fn parse_distribution_doc(text: &str) -> Option<Value> {
    serde_json::from_str(&sanitize_non_finite(text)).ok()
}

/// Converts an Optuna integer internal value without clamping malformed data.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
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
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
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
    use atune_core::error::{Error, Result};
    use atune_core::id::{StudyId, TrialId};
    use atune_core::objective::{Outcome, TrialCtx};
    use atune_core::space::{Distribution, ParamValue};
    use atune_core::storage::{
        AbandonRequest, ClaimRequest, Cursor as StorageCursor, FailStaleRequest, FencedMutation,
        FencedMutationRequest, LeaseObservation, MemStorage, OutboxAdvanceRequest, OutboxKey,
        OutboxPhase, ParamWrite, RenewRequest, ReservationOutcome, ReserveAndCreateRequest, Scope,
        StateBlob, Storage, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
    };
    use atune_core::study::{Budget, Direction, Study, StudyConfig, StudyReader};
    use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
    use std::io::Cursor;
    use std::sync::{Arc, Mutex};

    /// Imports a journal string into a fresh `MemStorage`, returning it plus the
    /// report.
    fn import(text: &str) -> (MemStorage, super::ImportReport) {
        let storage = MemStorage::new();
        let report = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();
        (storage, report)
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

        assert!(matches!(error, Error::Storage(reason) if reason.contains("constraint")));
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
            matches!(error, Error::Storage(reason) if reason.contains("ragged constraint widths"))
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
            matches!(error, Error::Storage(reason) if reason.contains("ragged constraint widths"))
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
        assert!(storage.get_trial(TrialId::new(1)).is_err());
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
    }

    /// A lifecycle-capable `MemStorage` whose one-shot failures exercise the
    /// importer cleanup boundary without changing production backends.
    struct FaultStorage {
        inner: Arc<MemStorage>,
        lifecycle: FaultLifecycle,
    }

    struct FaultLifecycle {
        inner: Arc<MemStorage>,
        state: Arc<Mutex<FaultState>>,
    }

    impl FaultStorage {
        fn new(point: FaultPoint) -> Self {
            let inner = Arc::new(MemStorage::new());
            let state = Arc::new(Mutex::new(FaultState {
                point,
                fired: false,
                raw_trial_calls: 0,
            }));
            Self {
                inner: Arc::clone(&inner),
                lifecycle: FaultLifecycle { inner, state },
            }
        }

        fn raw_trial_calls(&self) -> usize {
            self.lifecycle.state.lock().unwrap().raw_trial_calls
        }

        fn mark_raw_trial_call(&self) {
            self.lifecycle.state.lock().unwrap().raw_trial_calls += 1;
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
        assert!(storage.study_config(StudyId::new(0)).is_err());
        assert!(storage.get_trial(TrialId::new(0)).is_err());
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
        assert!(storage.get_trial(TrialId::new(0)).is_err());
    }

    #[test]
    fn fenced_report_fault_aborts_and_cleans_up_the_claim() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"fault-report","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0}"#,
            "\n",
            r#"{"op_code":7,"trial_id":0,"step":0,"intermediate_value":0.5}"#,
            "\n",
            r#"{"op_code":6,"trial_id":0,"state":1,"values":[1.0]}"#,
            "\n",
        );
        let storage = FaultStorage::new(FaultPoint::Report);
        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();
        assert!(matches!(error, Error::Storage(_)));
        assert_eq!(
            storage.get_trial(TrialId::new(0)).unwrap().state,
            TrialState::Failed
        );
        assert_eq!(storage.raw_trial_calls(), 0);
    }

    #[test]
    fn terminal_fault_aborts_and_cleans_up_the_claim() {
        let text = complete_template_journal(
            r#"{"name":"FloatDistribution","attributes":{"low":0.0,"high":2.0,"log":false,"step":null}}"#,
            "1.0",
        );
        let storage = FaultStorage::new(FaultPoint::Terminal);
        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();
        assert!(matches!(error, Error::Storage(_)));
        assert_eq!(
            storage.get_trial(TrialId::new(0)).unwrap().state,
            TrialState::Failed
        );
        assert_eq!(storage.raw_trial_calls(), 0);
    }

    #[test]
    fn post_claim_incompatibility_leaves_a_failed_tombstone_after_cleanup() {
        let text = concat!(
            r#"{"op_code":0,"study_name":"fault-constraints","directions":[1]}"#,
            "\n",
            r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{"atune:constraints":[0.5]},"system_attrs":{},"intermediate_values":{}}"#,
            "\n",
        );
        let storage = FaultStorage::new(FaultPoint::Constraints);
        let report = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();

        assert_eq!(report.studies, 1);
        assert_eq!(report.attempted, 1);
        assert_eq!(report.trials, 0);
        assert_eq!(report.committed, 0);
        assert_eq!(report.incompatible, 1);
        assert_eq!(report.failed, 0);
        let trial = storage.get_trial(TrialId::new(0)).unwrap();
        assert_eq!(trial.state, TrialState::Failed);
        assert!(
            trial
                .error
                .as_deref()
                .is_some_and(|error| error.contains("injected post-claim incompatibility"))
        );
    }

    #[test]
    fn lost_abandon_race_is_a_failure_not_an_incompatible_skip() {
        let first = complete_template_journal(
            r#"{"name":"FloatDistribution","attributes":{"low":0.0,"high":2.0,"log":false,"step":null}}"#,
            "1.0",
        );
        let second = complete_template_journal(
            r#"{"name":"IntDistribution","attributes":{"low":0,"high":2,"log":false,"step":1}}"#,
            "1",
        );
        let second_trial = second.split_once('\n').unwrap().1;
        let text = format!("{first}{second_trial}");
        let storage = FaultStorage::new(FaultPoint::AbandonRace);
        let error = import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();
        assert!(matches!(error, Error::LostRace));
        assert_eq!(
            storage.get_trial(TrialId::new(0)).unwrap().state,
            TrialState::Complete
        );
        assert_eq!(
            storage.get_trial(TrialId::new(1)).unwrap().state,
            TrialState::Waiting
        );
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
