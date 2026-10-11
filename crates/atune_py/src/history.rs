//! Detached terminal trials and lifecycle-backed history ingestion.

use std::collections::BTreeMap;

use atune_facade::clock::{Clock, SystemClock};
use atune_facade::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_facade::pareto::{
    CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, TrialConstraints, constraint_scope,
};
use atune_facade::space::{CatChoices, Distribution, ParamValue};
use atune_facade::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest,
    FinalizationAcquireRequest, FinalizationIntent, FinalizationToken, OutboxAdvanceRequest,
    OutboxPhase, ReservationOutcome, ReserveAndCreateRequest, StateBlob, Storage, TerminalOutcome,
    TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
};
use atune_facade::trial::TrialState;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::constraints::{KEYS_ATTR, from_dict, ordered};
use crate::convert::{categorical_choice, state_from_str};
use crate::dto::json_from_py;
use crate::errors::{AtuneError, err_to_py};
use crate::frozen::FrozenTrial;

fn required<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| AtuneError::new_err(format!("distribution requires {key:?}")))
}

/// The inverse of the public `FrozenTrial` distribution description.
/// Unknown fields fail closed rather than silently changing a specification.
pub(crate) fn distribution_from_py(value: &Bound<'_, PyAny>) -> PyResult<Distribution> {
    let dict = value.cast::<PyDict>()?;
    let kind: String = required(dict, "kind")?.extract()?;
    let allowed: &[&str] = match kind.as_str() {
        "float" | "int" => &["kind", "low", "high", "log", "step"],
        "categorical" => &["kind", "choices"],
        "bool" => &["kind"],
        _ => {
            return Err(AtuneError::new_err(format!(
                "unknown distribution kind {kind:?}"
            )));
        }
    };
    for key in dict.keys() {
        let key: String = key.extract()?;
        if !allowed.contains(&key.as_str()) {
            return Err(AtuneError::new_err(format!(
                "unexpected {kind} distribution field {key:?}"
            )));
        }
    }
    let log = dict
        .get_item("log")?
        .map(|v| v.extract::<bool>())
        .transpose()?
        .unwrap_or(false);
    let result = match kind.as_str() {
        "float" => Distribution::new_float(
            required(dict, "low")?.extract()?,
            required(dict, "high")?.extract()?,
            log,
            dict.get_item("step")?
                .map(|v| v.extract::<Option<f64>>())
                .transpose()?
                .flatten(),
        ),
        "int" => Distribution::new_int(
            required(dict, "low")?.extract()?,
            required(dict, "high")?.extract()?,
            log,
            dict.get_item("step")?
                .map(|v| v.extract::<i64>())
                .transpose()?
                .unwrap_or(1),
        ),
        "categorical" => {
            let choices = required(dict, "choices")?
                .try_iter()?
                .map(|choice| categorical_choice(&choice?))
                .collect::<PyResult<Vec<_>>>()?;
            CatChoices::from_typed(choices).map(Distribution::cat)
        }
        "bool" => Ok(Distribution::Bool),
        _ => return Err(AtuneError::new_err("invalid distribution kind")),
    };
    result.map_err(err_to_py)
}

/// An insertion-ordered description dict as a fixed core space.
pub(crate) fn space_from_py(
    search_space: &Bound<'_, PyDict>,
) -> PyResult<atune_facade::space::SpaceSchema> {
    let mut specs = Vec::with_capacity(search_space.len());
    for (name, description) in search_space {
        specs.push(
            atune_facade::space::ParamSpec::new(
                name.extract::<String>()?,
                distribution_from_py(&description)?,
            )
            .map_err(err_to_py)?,
        );
    }
    atune_facade::space::SpaceSchema::new(specs).map_err(err_to_py)
}

pub(crate) fn parameter_from_py(
    value: &Bound<'_, PyAny>,
    distribution: &Distribution,
) -> PyResult<ParamValue> {
    let value = match distribution {
        Distribution::Float { .. } => ParamValue::F64(value.extract()?),
        Distribution::Int { .. } => ParamValue::I64(value.extract()?),
        Distribution::Bool => ParamValue::Bool(value.extract()?),
        Distribution::Cat { choices } => {
            let (label, payload) = categorical_choice(value)?;
            ParamValue::Cat(choices.index_of_typed(&label, &payload).ok_or_else(|| {
                AtuneError::new_err("parameter is not in its categorical choices")
            })?)
        }
    };
    if !distribution.contains(&value) {
        return Err(AtuneError::new_err("parameter is outside its distribution"));
    }
    Ok(value)
}

/// Creates immutable terminal history without evaluating an objective.
///
/// `value` and `values` are mutually exclusive. Complete trials require a
/// nonempty, non-NaN objective vector. `params` and `distributions` must have
/// identical keys; distributions use atune description dicts, not Optuna
/// objects. Named `constraints` are finite and use numeric-then-lexical order.
/// Only complete, pruned, and failed states are supported. A pruned value is
/// derived from the last intermediate; explicit values on pruned/failed
/// records are refused. User attributes are JSON-compatible; there is no
/// `system_attrs` junk drawer. The detached number is -1; adding assigns new
/// destination numbers and timestamps. The returned object stays immutable.
#[pyfunction]
#[pyo3(signature = (*, state="complete", value=None, values=None, params=None, distributions=None, user_attrs=None, intermediate_values=None, constraints=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Optuna-familiar trial construction keywords"
)]
pub(crate) fn create_trial(
    state: &str,
    value: Option<f64>,
    values: Option<Vec<f64>>,
    params: Option<&Bound<'_, PyDict>>,
    distributions: Option<&Bound<'_, PyDict>>,
    user_attrs: Option<&Bound<'_, PyDict>>,
    intermediate_values: Option<&Bound<'_, PyDict>>,
    constraints: Option<&Bound<'_, PyDict>>,
) -> PyResult<FrozenTrial> {
    let state = state_from_str(state)?;
    if !matches!(
        state,
        TrialState::Complete | TrialState::Pruned | TrialState::Failed
    ) {
        return Err(AtuneError::new_err(
            "create_trial supports only complete, pruned, and failed terminal states",
        ));
    }
    if value.is_some() && values.is_some() {
        return Err(AtuneError::new_err(
            "value= and values= are mutually exclusive",
        ));
    }
    let values = value.map(|v| vec![v]).or(values);
    if state == TrialState::Complete {
        if values
            .as_ref()
            .is_none_or(|v| v.is_empty() || v.iter().any(|v| v.is_nan()))
        {
            return Err(AtuneError::new_err(
                "a complete trial requires nonempty, non-NaN values",
            ));
        }
    } else if values.is_some() {
        return Err(AtuneError::new_err(
            "pruned/failed trials cannot carry explicit values; pruned values come from intermediate_values",
        ));
    }
    let now = SystemClock::new().now_millis();
    let mut trial = atune_facade::trial::FrozenTrial::new(
        TrialId::new(0),
        TrialNumber::new(0),
        StudyId::new(0),
        now,
    );
    trial.state = state;
    trial.values = values;
    trial.finished_at_millis = Some(now);
    if let Some(distributions) = distributions {
        for spec in &space_from_py(distributions)? {
            trial
                .distributions
                .insert(spec.name().to_owned(), spec.distribution().clone());
        }
    }
    if let Some(params) = params {
        for (name, value) in params {
            let name: String = name.extract()?;
            let distribution = trial.distributions.get(&name).ok_or_else(|| {
                AtuneError::new_err(format!("parameter {name:?} has no distribution"))
            })?;
            trial
                .params
                .insert(name, parameter_from_py(&value, distribution)?);
        }
    }
    if trial.params.len() != trial.distributions.len() {
        return Err(AtuneError::new_err(
            "params and distributions must have identical keys",
        ));
    }
    if let Some(attrs) = user_attrs {
        for (key, value) in attrs {
            let key: String = key.extract()?;
            atune_facade::atune_core::attrs::validate_user_attr_key(&key).map_err(err_to_py)?;
            if key == KEYS_ATTR {
                return Err(AtuneError::new_err(
                    "atune_py.constraint_keys is binding-owned metadata",
                ));
            }
            trial.user_attrs.insert(key, json_from_py(&value)?);
        }
    }
    if let Some(intermediates) = intermediate_values {
        let mut sorted = BTreeMap::new();
        for (step, value) in intermediates {
            sorted.insert(step.extract::<u64>()?, vec![value.extract::<f64>()?]);
        }
        trial.intermediates = sorted.into_iter().collect();
    }
    let (keys, values) = ordered(&from_dict(constraints)?);
    if !keys.is_empty() {
        trial
            .user_attrs
            .insert(KEYS_ATTR.to_owned(), serde_json::json!(keys));
        trial.constraints = values;
    }
    Ok(FrozenTrial::detached(trial))
}

/// Named schema retained on a copied Python trial, or positional decimal keys
/// for a canonical Rust/imported vector that carries no Python names.
pub(crate) fn constraint_keys(trial: &atune_facade::trial::FrozenTrial) -> PyResult<Vec<String>> {
    let keys = match trial.user_attrs.get(KEYS_ATTR) {
        Some(value) => serde_json::from_value::<Vec<String>>(value.clone())
            .map_err(|_| AtuneError::new_err("invalid trial constraint-key metadata"))?,
        None => (0..trial.constraints.len())
            .map(|i| i.to_string())
            .collect(),
    };
    if keys.len() != trial.constraints.len() {
        return Err(AtuneError::new_err(
            "constraint-key metadata does not match the canonical vector",
        ));
    }
    Ok(keys)
}

/// Appends via reserve/claim/fenced writes/terminal intent. No sampler draws,
/// queue consumption, scheduler reports, or objective evaluations occur.
pub(crate) fn append(
    storage: &dyn Storage,
    study: StudyId,
    trial: &atune_facade::trial::FrozenTrial,
) -> atune_facade::Result<()> {
    let lifecycle = storage.trial_lifecycle().ok_or_else(|| {
        atune_facade::Error::Unsupported("add_trial requires lifecycle storage".into())
    })?;
    let owner = lifecycle.acquire_finalization(FinalizationAcquireRequest::new(study))?;
    let result = append_owned(storage, lifecycle, owner, study, trial);
    // No return before release, even if reservation, writes, cleanup, or outbox
    // advancement failed. Report both errors when release also fails.
    let release = lifecycle.release_finalization(owner);
    match (result, release) {
        (Ok(()), result) | (result, Ok(())) => result,
        (Err(error), Err(cleanup)) => Err(cleanup_error(&error, &cleanup)),
    }
}

fn append_owned(
    storage: &dyn Storage,
    lifecycle: &dyn TrialLifecycleStorage,
    owner: FinalizationToken,
    study: StudyId,
    trial: &atune_facade::trial::FrozenTrial,
) -> atune_facade::Result<()> {
    let params = trial
        .params
        .iter()
        .map(|(name, value)| {
            let distribution = trial.distributions.get(name).ok_or_else(|| {
                atune_facade::Error::Conflict(format!(
                    "history parameter {name:?} has no distribution"
                ))
            })?;
            Ok((name.clone(), distribution.clone(), *value))
        })
        .collect::<atune_facade::Result<Vec<_>>>()?;
    let reservation =
        match lifecycle.reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))? {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => {
                return Err(atune_facade::Error::Conflict(
                    "unbounded history reservation was exhausted".into(),
                ));
            }
        };
    let token = match lifecycle.claim(
        ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(0),
            SystemClock::new().now_millis(),
        )
        .with_params(params),
    ) {
        Ok(token) => token,
        Err(error) => {
            let cleanup = lifecycle.abandon(AbandonRequest::new(
                reservation,
                format!("add_trial claim failed: {error}"),
            ));
            return match cleanup {
                Ok(true) => Err(error),
                Ok(false) => Err(atune_facade::Error::LostRace),
                Err(cleanup) => Err(cleanup_error(&error, &cleanup)),
            };
        }
    };
    if let Err(error) = write_history(lifecycle, owner, token, study, trial) {
        // A terminal operation can have committed before outbox advancement
        // fails. Never overwrite a committed complete/pruned record with Failed.
        let cleanup = || -> atune_facade::Result<()> {
            if storage.get_trial(token.trial_id())?.state == TrialState::Running {
                let key = lifecycle.terminal_with_intent_owned(
                    owner,
                    TerminalRequest::new(
                        token,
                        TerminalOutcome::Failed(format!("add_trial aborted: {error}")),
                    ),
                    FinalizationIntent::default(),
                )?;
                finish_empty_outbox(lifecycle, owner, key)?;
            }
            Ok(())
        };
        return match cleanup() {
            Ok(()) => Err(error),
            Err(cleanup) => Err(cleanup_error(&error, &cleanup)),
        };
    }
    Ok(())
}

fn write_history(
    lifecycle: &dyn TrialLifecycleStorage,
    owner: FinalizationToken,
    token: TrialOwnerToken,
    study: StudyId,
    trial: &atune_facade::trial::FrozenTrial,
) -> atune_facade::Result<()> {
    if !trial.constraints.is_empty() {
        let blob = StateBlob::encode(
            CONSTRAINT_BLOB_KIND,
            CONSTRAINT_BLOB_VERSION,
            &TrialConstraints::new(trial.constraints.clone()),
        )?;
        let arity = u32::try_from(trial.constraints.len())
            .map_err(|_| atune_facade::Error::Conflict("too many constraints".into()))?;
        lifecycle.mutate_owned(
            owner,
            FencedMutationRequest::new(
                token,
                FencedMutation::PutConstraints {
                    scope: constraint_scope(study, token.trial_id()),
                    blob,
                    arity,
                },
            ),
        )?;
    }
    for (key, value) in &trial.user_attrs {
        lifecycle.mutate_owned(
            owner,
            FencedMutationRequest::new(
                token,
                FencedMutation::SetUserAttr {
                    key: key.clone(),
                    value: value.clone(),
                },
            ),
        )?;
    }
    for (step, values) in &trial.intermediates {
        lifecycle.mutate_owned(
            owner,
            FencedMutationRequest::new(
                token,
                FencedMutation::Report {
                    step: *step,
                    values: values.clone(),
                },
            ),
        )?;
    }
    let outcome = match trial.state {
        TrialState::Complete => {
            TerminalOutcome::Complete(trial.values.clone().ok_or_else(|| {
                atune_facade::Error::Conflict("complete history requires values".into())
            })?)
        }
        TrialState::Pruned => TerminalOutcome::Pruned,
        TrialState::Failed => TerminalOutcome::Failed(trial.error.clone().unwrap_or_default()),
        _ => {
            return Err(atune_facade::Error::Conflict(
                "history must be terminal".into(),
            ));
        }
    };
    let key = lifecycle.terminal_with_intent_owned(
        owner,
        TerminalRequest::new(token, outcome),
        FinalizationIntent::default(),
    )?;
    finish_empty_outbox(lifecycle, owner, key)
}

fn finish_empty_outbox(
    lifecycle: &dyn TrialLifecycleStorage,
    owner: FinalizationToken,
    key: atune_facade::storage::OutboxKey,
) -> atune_facade::Result<()> {
    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
        OutboxPhase::Effects,
    ] {
        lifecycle.advance_outbox_owned(
            owner,
            OutboxAdvanceRequest::new(key, phase),
            atune_facade::telemetry::OperationId::NONE,
        )?;
    }
    Ok(())
}

fn cleanup_error(
    error: &atune_facade::Error,
    cleanup: &atune_facade::Error,
) -> atune_facade::Error {
    atune_facade::Error::Storage(format!(
        "add_trial failed ({error}); cleanup failed ({cleanup})"
    ))
}
