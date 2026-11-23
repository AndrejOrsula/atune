//! Private lifecycle-v1 DTOs: the wire-isolated reprs of every lifecycle,
//! outbox, and finalization type, and the versioned lifecycle request and
//! response envelopes.

use super::{
    LIFECYCLE_OPERATION_VERSION, LifecycleAttempt, MAX_OUTBOX_PAGE_BYTES, MAX_OUTBOX_PAGE_RECORDS,
    TrialTemplateRepr, WireF64,
};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::scheduler::RestartMode;
use atune_core::space::{CatChoiceValue, CatChoices, Distribution, ParamValue, Scale};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizationAcquireRequest, FinalizationHold, FinalizationIntent,
    FinalizationObservation, FinalizationToken, FinalizedStateRequest, LeaseObservation,
    OutboxAdvanceRequest, OutboxCursor, OutboxEffect, OutboxEffectCompletion, OutboxEffectIntent,
    OutboxEffectKey, OutboxKey, OutboxPage, OutboxPageItem, OutboxPageRequest, OutboxPhase,
    OutboxRecord, ParamWrite, RenewRequest, ReplacementOutcome, ReplacementSpec,
    ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob, TerminalOutcome,
    TerminalRequest, TrialOwnerToken, TrialReservation,
};
use atune_core::telemetry::OperationId;
use atune_core::trial::TrialState;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// A lifecycle parameter value. This is intentionally separate from the
/// public `ParamValue` enum so a future trait shape does not silently become a
/// wire grammar change.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) enum LifecycleParamValueRepr {
    /// A floating-point value, including the non-finite spellings.
    F64(WireF64),
    /// A signed integer value.
    I64(i64),
    /// A categorical index.
    Cat(u32),
    /// A boolean value.
    Bool(bool),
}

impl From<ParamValue> for LifecycleParamValueRepr {
    fn from(value: ParamValue) -> Self {
        match value {
            ParamValue::F64(value) => Self::F64(WireF64(value)),
            ParamValue::I64(value) => Self::I64(value),
            ParamValue::Cat(value) => Self::Cat(value),
            ParamValue::Bool(value) => Self::Bool(value),
        }
    }
}

impl From<LifecycleParamValueRepr> for ParamValue {
    fn from(value: LifecycleParamValueRepr) -> Self {
        match value {
            LifecycleParamValueRepr::F64(value) => Self::F64(value.0),
            LifecycleParamValueRepr::I64(value) => Self::I64(value),
            LifecycleParamValueRepr::Cat(value) => Self::Cat(value),
            LifecycleParamValueRepr::Bool(value) => Self::Bool(value),
        }
    }
}

/// A tagged categorical scalar in the lifecycle grammar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub(crate) enum LifecycleChoiceValueRepr {
    /// A boolean choice.
    Bool(bool),
    /// An integer choice.
    I64(i64),
    /// A finite floating-point choice.
    F64(WireF64),
    /// A string choice.
    String(String),
}

impl From<CatChoiceValue> for LifecycleChoiceValueRepr {
    fn from(value: CatChoiceValue) -> Self {
        match value {
            CatChoiceValue::Bool(value) => Self::Bool(value),
            CatChoiceValue::I64(value) => Self::I64(value),
            CatChoiceValue::F64(value) => Self::F64(WireF64(value)),
            CatChoiceValue::String(value) => Self::String(value),
        }
    }
}

impl From<LifecycleChoiceValueRepr> for CatChoiceValue {
    fn from(value: LifecycleChoiceValueRepr) -> Self {
        match value {
            LifecycleChoiceValueRepr::Bool(value) => Self::Bool(value),
            LifecycleChoiceValueRepr::I64(value) => Self::I64(value),
            LifecycleChoiceValueRepr::F64(value) => Self::F64(value.0),
            LifecycleChoiceValueRepr::String(value) => Self::String(value),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct LifecycleChoiceRepr {
    label: String,
    value: LifecycleChoiceValueRepr,
}

/// Versioned categorical payload kept inside lifecycle distributions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleChoicesRepr {
    pub(super) version: u32,
    pub(super) choices: Vec<LifecycleChoiceRepr>,
}

const LIFECYCLE_CATEGORICAL_VERSION: u32 = 1;

impl From<CatChoices> for LifecycleChoicesRepr {
    fn from(choices: CatChoices) -> Self {
        let records: Vec<LifecycleChoiceRepr> = choices
            .as_slice()
            .iter()
            .cloned()
            .zip(choices.values().iter().cloned())
            .map(|(label, value)| LifecycleChoiceRepr {
                label,
                value: value.into(),
            })
            .collect();
        Self {
            version: LIFECYCLE_CATEGORICAL_VERSION,
            choices: records,
        }
    }
}

impl TryFrom<LifecycleChoicesRepr> for CatChoices {
    type Error = Error;

    fn try_from(repr: LifecycleChoicesRepr) -> Result<Self> {
        if repr.version != LIFECYCLE_CATEGORICAL_VERSION {
            return Err(Error::Incompatible {
                param: "<categorical>".to_owned(),
                reason: format!(
                    "lifecycle categorical schema version {} is not supported",
                    repr.version
                ),
            });
        }
        Self::try_new_with_typed_choices(
            repr.choices
                .into_iter()
                .map(|choice| (choice.label, choice.value.into())),
        )
    }
}

/// A distribution translated into lifecycle-owned wire fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleDistributionRepr {
    /// A float range.
    Float {
        low: WireF64,
        high: WireF64,
        log: bool,
        step: Option<WireF64>,
    },
    /// An integer range.
    Int {
        low: i64,
        high: i64,
        log: bool,
        step: i64,
    },
    /// A versioned categorical range.
    Cat { choices: LifecycleChoicesRepr },
    /// A boolean range.
    Bool,
}

impl From<Distribution> for LifecycleDistributionRepr {
    fn from(distribution: Distribution) -> Self {
        match distribution {
            Distribution::Float {
                low,
                high,
                log,
                step,
            } => Self::Float {
                low: WireF64(low),
                high: WireF64(high),
                log,
                step: step.map(WireF64),
            },
            Distribution::Int {
                low,
                high,
                log,
                step,
            } => Self::Int {
                low,
                high,
                log,
                step,
            },
            Distribution::Cat { choices } => Self::Cat {
                choices: choices.into(),
            },
            Distribution::Bool => Self::Bool,
        }
    }
}

impl TryFrom<LifecycleDistributionRepr> for Distribution {
    type Error = Error;

    fn try_from(repr: LifecycleDistributionRepr) -> Result<Self> {
        match repr {
            LifecycleDistributionRepr::Float {
                low,
                high,
                log,
                step,
            } => Self::try_new_with_float_options(
                low.0,
                high.0,
                Scale::from_log(log),
                step.map(|value| value.0),
            ),
            LifecycleDistributionRepr::Int {
                low,
                high,
                log,
                step,
            } => Self::try_new_with_int_options(low, high, Scale::from_log(log), step),
            LifecycleDistributionRepr::Cat { choices } => {
                Ok(Self::new_with_categorical_choices(choices.try_into()?))
            }
            LifecycleDistributionRepr::Bool => Ok(Self::new_with_boolean()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleParamEntryRepr {
    name: String,
    distribution: LifecycleDistributionRepr,
    value: LifecycleParamValueRepr,
}

impl From<ParamWrite> for LifecycleParamEntryRepr {
    fn from(param: ParamWrite) -> Self {
        Self {
            name: param.name,
            distribution: param.distribution.into(),
            value: param.value.into(),
        }
    }
}

pub(crate) fn lifecycle_batch_to_repr(batch: Vec<ParamWrite>) -> Vec<LifecycleParamEntryRepr> {
    batch.into_iter().map(Into::into).collect()
}

pub(crate) fn lifecycle_batch_from_repr(
    batch: Vec<LifecycleParamEntryRepr>,
) -> Result<Vec<ParamWrite>> {
    batch
        .into_iter()
        .map(|entry| {
            Ok(ParamWrite {
                name: entry.name,
                distribution: entry.distribution.try_into()?,
                value: entry.value.into(),
            })
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum LifecycleScopeRepr {
    /// Study-scoped state.
    Study(u64),
    /// Sampler-scoped state.
    Sampler(u64),
    /// Scheduler-scoped state.
    Scheduler(u64),
    /// Trial-scoped state.
    Trial(u64),
    /// Named study state.
    Named { study: u64, name: String },
}

impl From<Scope> for LifecycleScopeRepr {
    fn from(scope: Scope) -> Self {
        match scope {
            Scope::Study(study) => Self::Study(study.get()),
            Scope::Sampler(study) => Self::Sampler(study.get()),
            Scope::Scheduler(study) => Self::Scheduler(study.get()),
            Scope::Trial(trial) => Self::Trial(trial.get()),
            Scope::Named(study, name) => Self::Named {
                study: study.get(),
                name,
            },
        }
    }
}

impl From<LifecycleScopeRepr> for Scope {
    fn from(scope: LifecycleScopeRepr) -> Self {
        match scope {
            LifecycleScopeRepr::Study(study) => Self::Study(StudyId::new(study)),
            LifecycleScopeRepr::Sampler(study) => Self::Sampler(StudyId::new(study)),
            LifecycleScopeRepr::Scheduler(study) => Self::Scheduler(StudyId::new(study)),
            LifecycleScopeRepr::Trial(trial) => Self::Trial(TrialId::new(trial)),
            LifecycleScopeRepr::Named { study, name } => Self::Named(StudyId::new(study), name),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleStateBlobRepr {
    kind: String,
    version: u32,
    data: serde_json::Value,
}

impl From<StateBlob> for LifecycleStateBlobRepr {
    fn from(blob: StateBlob) -> Self {
        Self {
            kind: blob.kind,
            version: blob.version,
            data: blob.data,
        }
    }
}

impl From<LifecycleStateBlobRepr> for StateBlob {
    fn from(blob: LifecycleStateBlobRepr) -> Self {
        Self {
            kind: blob.kind,
            version: blob.version,
            data: blob.data,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleStateWriteRepr {
    scope: LifecycleScopeRepr,
    blob: LifecycleStateBlobRepr,
}

impl LifecycleStateWriteRepr {
    pub(crate) fn into_core(self) -> (Scope, StateBlob) {
        (self.scope.into(), self.blob.into())
    }
}

/// A private, explicit representation of one terminal-finalization key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxKeyRepr {
    pub(super) trial: u64,
    pub(super) worker: u64,
    pub(super) epoch: u64,
}

impl From<OutboxKey> for LifecycleOutboxKeyRepr {
    fn from(key: OutboxKey) -> Self {
        Self {
            trial: key.trial_id().get(),
            worker: key.worker().get(),
            epoch: key.epoch(),
        }
    }
}

impl From<LifecycleOutboxKeyRepr> for OutboxKey {
    fn from(key: LifecycleOutboxKeyRepr) -> Self {
        Self::new(
            TrialId::new(key.trial),
            WorkerId::new(key.worker),
            key.epoch,
        )
    }
}

/// One effect in the version-one finalization grammar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub(crate) enum LifecycleOutboxEffectRepr {
    /// Resume a paused trial.
    Resume { trial: u64 },
    /// Create a retry/fork replacement exactly once.
    CreateReplacement {
        template: TrialTemplateRepr,
        attempt: u32,
        retry_of: Option<u64>,
        max_trials: Option<u64>,
        /// Additive v5 field: present only for a restart replacement.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        restart: Option<LifecycleReplacementRestartRepr>,
    },
}

/// The donor and mode of a restart replacement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleReplacementRestartRepr {
    donor: u64,
    mode: RestartMode,
}

impl From<OutboxEffect> for LifecycleOutboxEffectRepr {
    fn from(effect: OutboxEffect) -> Self {
        match effect {
            OutboxEffect::Resume { trial } => Self::Resume { trial: trial.get() },
            OutboxEffect::CreateReplacement(replacement) => Self::CreateReplacement {
                template: replacement.template.into(),
                attempt: replacement.attempt,
                retry_of: replacement.retry_of.map(TrialId::get),
                max_trials: replacement.max_trials,
                restart: replacement
                    .restart
                    .map(|restart| LifecycleReplacementRestartRepr {
                        donor: restart.donor.get(),
                        mode: restart.mode,
                    }),
            },
        }
    }
}

impl From<LifecycleOutboxEffectRepr> for OutboxEffect {
    fn from(effect: LifecycleOutboxEffectRepr) -> Self {
        match effect {
            LifecycleOutboxEffectRepr::Resume { trial } => Self::Resume {
                trial: TrialId::new(trial),
            },
            LifecycleOutboxEffectRepr::CreateReplacement {
                template,
                attempt,
                retry_of,
                max_trials,
                restart,
            } => {
                let replacement =
                    ReplacementSpec::new(template.into(), attempt, retry_of.map(TrialId::new))
                        .with_max_trials(max_trials);
                Self::CreateReplacement(match restart {
                    Some(restart) => {
                        replacement.with_restart(TrialId::new(restart.donor), restart.mode)
                    }
                    None => replacement,
                })
            }
        }
    }
}

/// A stable effect id and action in the version-one finalization grammar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxEffectIntentRepr {
    id: u32,
    effect: LifecycleOutboxEffectRepr,
}

impl From<OutboxEffectIntent> for LifecycleOutboxEffectIntentRepr {
    fn from(intent: OutboxEffectIntent) -> Self {
        Self {
            id: intent.id,
            effect: intent.effect.into(),
        }
    }
}

impl From<LifecycleOutboxEffectIntentRepr> for OutboxEffectIntent {
    fn from(intent: LifecycleOutboxEffectIntentRepr) -> Self {
        Self::new(intent.id, intent.effect.into())
    }
}

/// The initial callback state and effect set committed with a terminal result.
///
/// Conversion intentionally preserves effect order and duplicate ids. The
/// lifecycle planner owns duplicate validation, and must see the original
/// payload so it can return its typed `Conflict` (including for terminal and
/// stale-failure requests).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleFinalizationIntentRepr {
    #[serde(default)]
    sampler_state: Option<LifecycleStateBlobRepr>,
    #[serde(default)]
    scheduler_state: Option<LifecycleStateBlobRepr>,
    #[serde(default)]
    effects: Vec<LifecycleOutboxEffectIntentRepr>,
}

impl From<FinalizationIntent> for LifecycleFinalizationIntentRepr {
    fn from(intent: FinalizationIntent) -> Self {
        Self {
            sampler_state: intent.sampler_state.map(Into::into),
            scheduler_state: intent.scheduler_state.map(Into::into),
            effects: intent.effects.into_iter().map(Into::into).collect(),
        }
    }
}

impl TryFrom<LifecycleFinalizationIntentRepr> for FinalizationIntent {
    type Error = Error;

    fn try_from(intent: LifecycleFinalizationIntentRepr) -> Result<Self> {
        let mut converted = Self::new();
        if let Some(state) = intent.sampler_state {
            converted = converted.with_sampler_state(state.into());
        }
        if let Some(state) = intent.scheduler_state {
            converted = converted.with_scheduler_state(state.into());
        }
        for effect in intent.effects {
            let id = effect.id;
            let action: OutboxEffect = effect.effect.into();
            converted = converted.with_effect(OutboxEffectIntent::new(id, action));
        }
        Ok(converted)
    }
}

/// The explicit phase tag used by lifecycle-v1 outbox operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum LifecycleOutboxPhaseRepr {
    Initial,
    Sampler,
    Scheduler,
    Resume,
    Effects,
    Done,
}

impl From<OutboxPhase> for LifecycleOutboxPhaseRepr {
    fn from(phase: OutboxPhase) -> Self {
        match phase {
            OutboxPhase::Initial => Self::Initial,
            OutboxPhase::Sampler => Self::Sampler,
            OutboxPhase::Scheduler => Self::Scheduler,
            OutboxPhase::Resume => Self::Resume,
            OutboxPhase::Effects => Self::Effects,
            OutboxPhase::Done => Self::Done,
        }
    }
}

impl From<LifecycleOutboxPhaseRepr> for OutboxPhase {
    fn from(phase: LifecycleOutboxPhaseRepr) -> Self {
        match phase {
            LifecycleOutboxPhaseRepr::Initial => Self::Initial,
            LifecycleOutboxPhaseRepr::Sampler => Self::Sampler,
            LifecycleOutboxPhaseRepr::Scheduler => Self::Scheduler,
            LifecycleOutboxPhaseRepr::Resume => Self::Resume,
            LifecycleOutboxPhaseRepr::Effects => Self::Effects,
            LifecycleOutboxPhaseRepr::Done => Self::Done,
        }
    }
}

/// A stable effect key, including its parent terminal-finalization key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxEffectKeyRepr {
    outbox: LifecycleOutboxKeyRepr,
    effect: u32,
}

impl From<OutboxEffectKey> for LifecycleOutboxEffectKeyRepr {
    fn from(key: OutboxEffectKey) -> Self {
        Self {
            outbox: key.outbox().into(),
            effect: key.effect_id(),
        }
    }
}

impl From<LifecycleOutboxEffectKeyRepr> for OutboxEffectKey {
    fn from(key: LifecycleOutboxEffectKeyRepr) -> Self {
        Self::new(key.outbox.into(), key.effect)
    }
}

/// A durable outbox record in the private lifecycle-v1 grammar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxRecordRepr {
    key: LifecycleOutboxKeyRepr,
    terminal: LifecycleTerminalOutcomeRepr,
    phase: LifecycleOutboxPhaseRepr,
    intent: LifecycleFinalizationIntentRepr,
    #[serde(default)]
    completed_effects: Vec<LifecycleOutboxEffectKeyRepr>,
}

impl From<OutboxRecord> for LifecycleOutboxRecordRepr {
    fn from(record: OutboxRecord) -> Self {
        Self {
            key: record.key.into(),
            terminal: LifecycleTerminalOutcomeRepr::outbox_projection(record.terminal),
            phase: record.phase.into(),
            intent: record.intent.into(),
            completed_effects: record
                .completed_effects
                .into_iter()
                .map(Into::into)
                .collect(),
        }
    }
}

impl TryFrom<LifecycleOutboxRecordRepr> for OutboxRecord {
    type Error = Error;

    fn try_from(record: LifecycleOutboxRecordRepr) -> Result<Self> {
        let key: OutboxKey = record.key.into();
        let intent: FinalizationIntent = record.intent.try_into()?;
        let mut completed = Vec::new();
        let mut completed_ids = BTreeSet::new();
        for effect in record.completed_effects {
            let effect: OutboxEffectKey = effect.into();
            if effect.outbox() != key {
                return Err(Error::Conflict(
                    "remote outbox completion key has the wrong parent".into(),
                ));
            }
            if !completed_ids.insert(effect) {
                return Err(Error::Conflict(
                    "remote outbox record repeats a completed effect".into(),
                ));
            }
            if !intent
                .effects
                .iter()
                .any(|candidate| candidate.id() == effect.effect_id())
            {
                return Err(Error::Conflict(
                    "remote outbox record completes an unknown effect".into(),
                ));
            }
            completed.push(effect);
        }
        Ok(Self {
            key,
            terminal: record.terminal.into(),
            phase: record.phase.into(),
            intent,
            completed_effects: completed,
        })
    }
}

/// The opaque study-scoped cursor used by bounded outbox traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxCursorRepr {
    pub(super) study: u64,
    pub(super) horizon: u64,
    pub(super) position: u64,
    pub(super) key: LifecycleOutboxKeyRepr,
}

impl From<OutboxCursor> for LifecycleOutboxCursorRepr {
    fn from(cursor: OutboxCursor) -> Self {
        Self {
            study: cursor.study().get(),
            horizon: cursor.horizon(),
            position: cursor.position(),
            key: cursor.key().into(),
        }
    }
}

impl From<LifecycleOutboxCursorRepr> for OutboxCursor {
    fn from(cursor: LifecycleOutboxCursorRepr) -> Self {
        Self::new(
            StudyId::new(cursor.study),
            cursor.horizon,
            cursor.position,
            cursor.key.into(),
        )
    }
}

/// A bounded outbox page request in the private lifecycle grammar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxPageRequestRepr {
    pub(super) study: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) after: Option<LifecycleOutboxCursorRepr>,
    pub(super) max_records: u64,
    pub(super) max_bytes: u64,
}

impl From<OutboxPageRequest> for LifecycleOutboxPageRequestRepr {
    fn from(request: OutboxPageRequest) -> Self {
        Self {
            study: request.study().get(),
            after: request.after().map(Into::into),
            max_records: request.max_records() as u64,
            max_bytes: request.max_bytes() as u64,
        }
    }
}

impl TryFrom<LifecycleOutboxPageRequestRepr> for OutboxPageRequest {
    type Error = Error;

    fn try_from(request: LifecycleOutboxPageRequestRepr) -> Result<Self> {
        let max_records =
            usize::try_from(request.max_records).map_err(|_| Error::ResourceLimit {
                resource: "outbox page records".to_owned(),
                limit: usize::MAX,
            })?;
        let max_bytes = usize::try_from(request.max_bytes).map_err(|_| Error::ResourceLimit {
            resource: "outbox page bytes".to_owned(),
            limit: usize::MAX,
        })?;
        if max_records > MAX_OUTBOX_PAGE_RECORDS {
            return Err(Error::ResourceLimit {
                resource: "outbox page records".to_owned(),
                limit: MAX_OUTBOX_PAGE_RECORDS,
            });
        }
        if max_bytes > MAX_OUTBOX_PAGE_BYTES {
            return Err(Error::ResourceLimit {
                resource: "outbox page bytes".to_owned(),
                limit: MAX_OUTBOX_PAGE_BYTES,
            });
        }
        let after = request.after;
        let request = Self::try_new(StudyId::new(request.study), max_records, max_bytes)?;
        Ok(match after {
            Some(after) => request.with_after(after.into()),
            None => request,
        })
    }
}

/// One bounded outbox record and its post-record cursor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxPageItemRepr {
    pub(super) cursor: LifecycleOutboxCursorRepr,
    record: LifecycleOutboxRecordRepr,
}

impl From<OutboxPageItem> for LifecycleOutboxPageItemRepr {
    fn from(item: OutboxPageItem) -> Self {
        Self {
            cursor: item.cursor.into(),
            record: item.record.into(),
        }
    }
}

impl TryFrom<LifecycleOutboxPageItemRepr> for OutboxPageItem {
    type Error = Error;

    fn try_from(item: LifecycleOutboxPageItemRepr) -> Result<Self> {
        Ok(Self::new(item.cursor.into(), item.record.try_into()?))
    }
}

/// A bounded outbox page returned by the private lifecycle grammar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxPageRepr {
    pub(super) items: Vec<LifecycleOutboxPageItemRepr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) next: Option<LifecycleOutboxCursorRepr>,
    pub(super) horizon: u64,
    pub(super) more: bool,
}

impl From<OutboxPage> for LifecycleOutboxPageRepr {
    fn from(page: OutboxPage) -> Self {
        Self {
            items: page.items.into_iter().map(Into::into).collect(),
            next: page.next.map(Into::into),
            horizon: page.horizon,
            more: page.more,
        }
    }
}

impl TryFrom<LifecycleOutboxPageRepr> for OutboxPage {
    type Error = Error;

    fn try_from(page: LifecycleOutboxPageRepr) -> Result<Self> {
        let items: Vec<_> = page
            .items
            .into_iter()
            .map(TryInto::try_into)
            .collect::<Result<_>>()?;
        Ok(Self::new(
            items,
            page.next.map(Into::into),
            page.horizon,
            page.more,
        ))
    }
}

/// A phase advance with optional seam-state replacement and newly discovered
/// effects.
///
/// Conversion intentionally performs no effect-id validation. The backend
/// planner first checks whether the requested phase already passed; in that
/// case even malformed or conflicting payload is an idempotent no-op. If the
/// phase is current, the planner validates the preserved payload itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxAdvanceRepr {
    key: LifecycleOutboxKeyRepr,
    phase: LifecycleOutboxPhaseRepr,
    #[serde(default)]
    sampler_state: Option<LifecycleStateBlobRepr>,
    #[serde(default)]
    scheduler_state: Option<LifecycleStateBlobRepr>,
    #[serde(default)]
    effects: Vec<LifecycleOutboxEffectIntentRepr>,
}

impl From<OutboxAdvanceRequest> for LifecycleOutboxAdvanceRepr {
    fn from(request: OutboxAdvanceRequest) -> Self {
        Self {
            key: request.key.into(),
            phase: request.phase.into(),
            sampler_state: request.sampler_state.map(Into::into),
            scheduler_state: request.scheduler_state.map(Into::into),
            effects: request.effects.into_iter().map(Into::into).collect(),
        }
    }
}

impl TryFrom<LifecycleOutboxAdvanceRepr> for OutboxAdvanceRequest {
    type Error = Error;

    fn try_from(request: LifecycleOutboxAdvanceRepr) -> Result<Self> {
        let mut converted = Self::new(request.key.into(), request.phase.into());
        if let Some(state) = request.sampler_state {
            converted = converted.with_sampler_state(state.into());
        }
        if let Some(state) = request.scheduler_state {
            converted = converted.with_scheduler_state(state.into());
        }
        for effect in request.effects {
            converted = converted.with_effect(effect.into());
        }
        Ok(converted)
    }
}

/// A request to complete one externally executed effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleOutboxEffectCompletionRepr {
    key: LifecycleOutboxEffectKeyRepr,
}

impl From<OutboxEffectCompletion> for LifecycleOutboxEffectCompletionRepr {
    fn from(request: OutboxEffectCompletion) -> Self {
        Self {
            key: request.key.into(),
        }
    }
}

impl From<LifecycleOutboxEffectCompletionRepr> for OutboxEffectCompletion {
    fn from(request: LifecycleOutboxEffectCompletionRepr) -> Self {
        Self::new(request.key.into())
    }
}

/// A terminal trial state replacement that is not owner-fenced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LifecycleFinalizedStateRepr {
    trial: u64,
    scope: LifecycleScopeRepr,
    blob: LifecycleStateBlobRepr,
}

impl From<FinalizedStateRequest> for LifecycleFinalizedStateRepr {
    fn from(request: FinalizedStateRequest) -> Self {
        Self {
            trial: request.trial.get(),
            scope: request.scope.into(),
            blob: request.blob.into(),
        }
    }
}

impl From<LifecycleFinalizedStateRepr> for FinalizedStateRequest {
    fn from(request: LifecycleFinalizedStateRepr) -> Self {
        Self::new(
            TrialId::new(request.trial),
            request.scope.into(),
            request.blob.into(),
        )
    }
}

/// An idempotent replacement-creation result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum LifecycleReplacementOutcomeRepr {
    Created(LifecycleReservationRepr),
    AlreadyCreated(LifecycleReservationRepr),
    Exhausted,
}

impl From<ReplacementOutcome> for LifecycleReplacementOutcomeRepr {
    fn from(outcome: ReplacementOutcome) -> Self {
        match outcome {
            ReplacementOutcome::Created(reservation) => Self::Created(reservation.into()),
            ReplacementOutcome::AlreadyCreated(reservation) => {
                Self::AlreadyCreated(reservation.into())
            }
            ReplacementOutcome::Exhausted => Self::Exhausted,
        }
    }
}

impl From<LifecycleReplacementOutcomeRepr> for ReplacementOutcome {
    fn from(outcome: LifecycleReplacementOutcomeRepr) -> Self {
        match outcome {
            LifecycleReplacementOutcomeRepr::Created(reservation) => {
                Self::Created(reservation.into())
            }
            LifecycleReplacementOutcomeRepr::AlreadyCreated(reservation) => {
                Self::AlreadyCreated(reservation.into())
            }
            LifecycleReplacementOutcomeRepr::Exhausted => Self::Exhausted,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleReservationRepr {
    trial: u64,
}

impl From<TrialReservation> for LifecycleReservationRepr {
    fn from(reservation: TrialReservation) -> Self {
        Self {
            trial: reservation.trial_id().get(),
        }
    }
}

impl From<LifecycleReservationRepr> for TrialReservation {
    fn from(reservation: LifecycleReservationRepr) -> Self {
        Self::new(TrialId::new(reservation.trial))
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct LifecycleOwnerTokenRepr {
    trial: u64,
    worker: u64,
    epoch: u64,
}

impl From<TrialOwnerToken> for LifecycleOwnerTokenRepr {
    fn from(token: TrialOwnerToken) -> Self {
        Self {
            trial: token.trial_id().get(),
            worker: token.worker().get(),
            epoch: token.epoch(),
        }
    }
}

impl From<LifecycleOwnerTokenRepr> for TrialOwnerToken {
    fn from(token: LifecycleOwnerTokenRepr) -> Self {
        Self::new(
            TrialId::new(token.trial),
            WorkerId::new(token.worker),
            token.epoch,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum LifecycleTrialStateRepr {
    /// Waiting for a worker.
    Waiting,
    /// Owned by a worker.
    Running,
    /// Paused and eligible for reclaim.
    Paused,
    /// Successfully complete.
    Complete,
    /// Pruned by a scheduler.
    Pruned,
    /// Failed.
    Failed,
}

impl From<TrialState> for LifecycleTrialStateRepr {
    fn from(state: TrialState) -> Self {
        match state {
            TrialState::Waiting => Self::Waiting,
            TrialState::Running => Self::Running,
            TrialState::Paused => Self::Paused,
            TrialState::Complete => Self::Complete,
            TrialState::Pruned => Self::Pruned,
            TrialState::Failed => Self::Failed,
        }
    }
}

impl From<LifecycleTrialStateRepr> for TrialState {
    fn from(state: LifecycleTrialStateRepr) -> Self {
        match state {
            LifecycleTrialStateRepr::Waiting => Self::Waiting,
            LifecycleTrialStateRepr::Running => Self::Running,
            LifecycleTrialStateRepr::Paused => Self::Paused,
            LifecycleTrialStateRepr::Complete => Self::Complete,
            LifecycleTrialStateRepr::Pruned => Self::Pruned,
            LifecycleTrialStateRepr::Failed => Self::Failed,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct LifecycleObservationRepr {
    trial: u64,
    state: LifecycleTrialStateRepr,
    owner: Option<u64>,
    epoch: u64,
    heartbeat_millis: Option<u64>,
    heartbeat_seq: u64,
}

impl From<LeaseObservation> for LifecycleObservationRepr {
    fn from(observation: LeaseObservation) -> Self {
        Self {
            trial: observation.trial_id().get(),
            state: observation.state().into(),
            owner: observation.owner().map(WorkerId::get),
            epoch: observation.epoch(),
            heartbeat_millis: observation.heartbeat_millis(),
            heartbeat_seq: observation.heartbeat_seq(),
        }
    }
}

impl From<LifecycleObservationRepr> for LeaseObservation {
    fn from(observation: LifecycleObservationRepr) -> Self {
        Self::new(
            TrialId::new(observation.trial),
            observation.state.into(),
            observation.owner.map(WorkerId::new),
            observation.epoch,
            observation.heartbeat_millis,
            observation.heartbeat_seq,
        )
    }
}

/// The opaque study-wide finalization owner token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleFinalizationTokenRepr {
    study: u64,
    fence: u64,
}

impl From<FinalizationToken> for LifecycleFinalizationTokenRepr {
    fn from(token: FinalizationToken) -> Self {
        Self {
            study: token.study().get(),
            fence: token.fence(),
        }
    }
}

impl From<LifecycleFinalizationTokenRepr> for FinalizationToken {
    fn from(token: LifecycleFinalizationTokenRepr) -> Self {
        Self::new(StudyId::new(token.study), token.fence)
    }
}

/// One read-only observation of a study-wide finalization claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleFinalizationObservationRepr {
    study: u64,
    fence: u64,
    heartbeat_seq: u64,
    held: bool,
}

impl From<FinalizationObservation> for LifecycleFinalizationObservationRepr {
    fn from(observation: FinalizationObservation) -> Self {
        Self {
            study: observation.study().get(),
            fence: observation.fence(),
            heartbeat_seq: observation.heartbeat_seq(),
            held: observation.held(),
        }
    }
}

impl From<LifecycleFinalizationObservationRepr> for FinalizationObservation {
    fn from(observation: LifecycleFinalizationObservationRepr) -> Self {
        Self::new(
            StudyId::new(observation.study),
            observation.fence,
            observation.heartbeat_seq,
            FinalizationHold::from_held(observation.held),
        )
    }
}

/// A finalization claim acquisition request, including an optional exact stale
/// observation used for reclaim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LifecycleFinalizationAcquireRepr {
    study: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stale_observation: Option<LifecycleFinalizationObservationRepr>,
}

impl From<FinalizationAcquireRequest> for LifecycleFinalizationAcquireRepr {
    fn from(request: FinalizationAcquireRequest) -> Self {
        Self {
            study: request.study.get(),
            stale_observation: request.stale_observation.map(Into::into),
        }
    }
}

impl From<LifecycleFinalizationAcquireRepr> for FinalizationAcquireRequest {
    fn from(request: LifecycleFinalizationAcquireRepr) -> Self {
        let request = Self::new(StudyId::new(request.study));
        request.stale_observation.map_or(request, |observation| {
            request.with_stale_observation(observation)
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleClaimTargetRepr {
    /// A newly reserved trial.
    Reservation(LifecycleReservationRepr),
    /// A paused trial being reclaimed.
    Paused { trial: u64 },
}

impl From<ClaimTarget> for LifecycleClaimTargetRepr {
    fn from(target: ClaimTarget) -> Self {
        match target {
            ClaimTarget::Reservation(reservation) => Self::Reservation(reservation.into()),
            ClaimTarget::Paused(trial) => Self::Paused { trial: trial.get() },
        }
    }
}

impl From<LifecycleClaimTargetRepr> for ClaimTarget {
    fn from(target: LifecycleClaimTargetRepr) -> Self {
        match target {
            LifecycleClaimTargetRepr::Reservation(reservation) => {
                Self::Reservation(reservation.into())
            }
            LifecycleClaimTargetRepr::Paused { trial } => Self::Paused(TrialId::new(trial)),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleMutationRepr {
    /// Write sampled parameters and distributions.
    WriteParams { batch: Vec<LifecycleParamEntryRepr> },
    /// Write one intermediate report with safe floats.
    Report { step: u64, values: Vec<WireF64> },
    /// Insert or replace one trial user attribute.
    SetUserAttr {
        key: String,
        value: serde_json::Value,
    },
    /// Write a trial-owned state blob.
    PutState {
        scope: LifecycleScopeRepr,
        blob: LifecycleStateBlobRepr,
    },
    /// Write the canonical constraint blob while establishing/checking study
    /// arity atomically in the backend.
    PutConstraints {
        scope: LifecycleScopeRepr,
        blob: LifecycleStateBlobRepr,
        arity: u32,
    },
    /// Pause the current owner.
    Pause,
    /// Pause the current owner while replacing both study seam states.
    PauseWithState {
        #[serde(default)]
        sampler_state: Option<LifecycleStateBlobRepr>,
        #[serde(default)]
        scheduler_state: Option<LifecycleStateBlobRepr>,
    },
}

impl TryFrom<FencedMutation> for LifecycleMutationRepr {
    type Error = Error;

    fn try_from(mutation: FencedMutation) -> Result<Self> {
        match mutation {
            FencedMutation::WriteParams(batch) => Ok(Self::WriteParams {
                batch: lifecycle_batch_to_repr(batch),
            }),
            FencedMutation::Report { step, values } => Ok(Self::Report {
                step,
                values: WireF64::wrap_all(&values),
            }),
            FencedMutation::SetUserAttr { key, value } => Ok(Self::SetUserAttr { key, value }),
            FencedMutation::PutState { scope, blob } => Ok(Self::PutState {
                scope: scope.into(),
                blob: blob.into(),
            }),
            FencedMutation::PutConstraints { scope, blob, arity } => Ok(Self::PutConstraints {
                scope: scope.into(),
                blob: blob.into(),
                arity,
            }),
            FencedMutation::Pause => Ok(Self::Pause),
            FencedMutation::PauseWithState {
                sampler_state,
                scheduler_state,
            } => Ok(Self::PauseWithState {
                sampler_state: sampler_state.map(Into::into),
                scheduler_state: scheduler_state.map(Into::into),
            }),
            _ => Err(Error::Unsupported(
                "unsupported fenced mutation for lifecycle wire protocol".to_owned(),
            )),
        }
    }
}

impl TryFrom<LifecycleMutationRepr> for FencedMutation {
    type Error = Error;

    fn try_from(mutation: LifecycleMutationRepr) -> Result<Self> {
        match mutation {
            LifecycleMutationRepr::WriteParams { batch } => {
                Ok(Self::WriteParams(lifecycle_batch_from_repr(batch)?))
            }
            LifecycleMutationRepr::Report { step, values } => Ok(Self::Report {
                step,
                values: WireF64::unwrap_all(&values),
            }),
            LifecycleMutationRepr::SetUserAttr { key, value } => {
                Ok(Self::SetUserAttr { key, value })
            }
            LifecycleMutationRepr::PutState { scope, blob } => Ok(Self::PutState {
                scope: scope.into(),
                blob: blob.into(),
            }),
            LifecycleMutationRepr::PutConstraints { scope, blob, arity } => {
                Ok(Self::PutConstraints {
                    scope: scope.into(),
                    blob: blob.into(),
                    arity,
                })
            }
            LifecycleMutationRepr::Pause => Ok(Self::Pause),
            LifecycleMutationRepr::PauseWithState {
                sampler_state,
                scheduler_state,
            } => Ok(Self::PauseWithState {
                sampler_state: sampler_state.map(Into::into),
                scheduler_state: scheduler_state.map(Into::into),
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum LifecycleTerminalOutcomeRepr {
    /// Complete with safe objective values.
    Complete { values: Vec<WireF64> },
    /// Prune the trial.
    Pruned,
    /// Fail the trial with a durable reason.
    Failed { reason: String },
}

impl LifecycleTerminalOutcomeRepr {
    /// An outbox's terminal as lifecycle V4 reports it. V4 has no pruned
    /// payload, so a value-bearing pruned outbox reads as `Pruned`: the outbox
    /// only drives finalization, and the trial itself keeps the vector for
    /// trial reads. Refusing here would make every outbox read of the study
    /// fail and stall its remote drainer. Writes still refuse (`TryFrom`).
    pub(crate) fn outbox_projection(outcome: TerminalOutcome) -> Self {
        match outcome {
            TerminalOutcome::Complete(values) => Self::Complete {
                values: WireF64::wrap_all(&values),
            },
            TerminalOutcome::Pruned(_) => Self::Pruned,
            TerminalOutcome::Failed(reason) => Self::Failed { reason },
        }
    }
}

impl TryFrom<TerminalOutcome> for LifecycleTerminalOutcomeRepr {
    type Error = Error;

    fn try_from(outcome: TerminalOutcome) -> Result<Self> {
        Ok(match outcome {
            TerminalOutcome::Complete(values) => Self::Complete {
                values: WireF64::wrap_all(&values),
            },
            TerminalOutcome::Pruned(None) => Self::Pruned,
            TerminalOutcome::Pruned(Some(_)) => return Err(Error::Unsupported(
                "remote lifecycle V4 cannot preserve pruned objective values; use atomic-import V2"
                    .to_owned(),
            )),
            TerminalOutcome::Failed(reason) => Self::Failed { reason },
        })
    }
}

impl From<LifecycleTerminalOutcomeRepr> for TerminalOutcome {
    fn from(outcome: LifecycleTerminalOutcomeRepr) -> Self {
        match outcome {
            LifecycleTerminalOutcomeRepr::Complete { values } => {
                Self::Complete(WireF64::unwrap_all(&values))
            }
            LifecycleTerminalOutcomeRepr::Pruned => Self::Pruned(None),
            LifecycleTerminalOutcomeRepr::Failed { reason } => Self::Failed(reason),
        }
    }
}

/// A private V1 operation identity. The server keeps the completed response
/// under this key so a client can reconnect and replay the exact same
/// mutation after losing its response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct LifecycleOperationId {
    /// The operation-id grammar version.
    pub(crate) version: u32,
    /// A client-process namespace, unique for the lifetime of the server in
    /// normal operation.
    pub(crate) client: u64,
    /// A monotonically increasing operation number within that namespace.
    pub(crate) sequence: u64,
}

impl LifecycleOperationId {
    /// Builds a V1 operation identity.
    pub(crate) const fn new(client: u64, sequence: u64) -> Self {
        Self {
            version: LIFECYCLE_OPERATION_VERSION,
            client,
            sequence,
        }
    }

    /// Whether this id uses the operation-id grammar understood by this build.
    pub(crate) const fn is_v1(self) -> bool {
        self.version == LIFECYCLE_OPERATION_VERSION
    }

    /// Reduces the private three-part replay identity to the telemetry
    /// contract's single `u64` operation field without discarding the client
    /// namespace. The reduction is for joining bounded diagnostics, not an
    /// authentication value; unlike using `sequence` alone, two clients that
    /// issue the same sequence do not intentionally share one correlation.
    pub(crate) const fn telemetry_operation(self) -> OperationId {
        let mut mixed = 0x9e37_79b9_7f4a_7c15_u64 ^ self.version as u64;
        mixed = mixed
            .wrapping_add(self.client)
            .rotate_left(27)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ self.sequence.rotate_left(31)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^= mixed >> 31;
        mixed = mixed.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed ^= mixed >> 27;
        OperationId::new(if mixed == 0 { 1 } else { mixed })
    }
}

/// The request body paired with its private V1 operation identity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LifecycleV1RequestEnvelope {
    /// The idempotency key for this logical operation.
    pub(crate) operation_id: LifecycleOperationId,
    /// Whether this frame starts execution or retries after a lost response.
    #[serde(default)]
    pub(crate) attempt: LifecycleAttempt,
    /// The caller's lifecycle correlation id.
    ///
    /// Deliberately *not* the same thing as `operation_id`, which exists to
    /// make a replayed mutation idempotent and is minted per call. This one is
    /// minted per trial lifecycle by the study that owns it, so a claim, its
    /// renewals and its terminal commit all arrive at the server carrying the
    /// id the worker's own events carry — which is what makes a log on one
    /// machine joinable to a log on the other. Defaulted so a frame written
    /// before it existed decodes as [`OperationId::NONE`] rather than failing.
    /// The core outbox/finalized-state request bodies remain source-compatible
    /// and carry no durable operation field. Their additive lifecycle context
    /// methods supply this envelope value when a live caller has one; legacy
    /// and recovery calls leave it as `NONE`, while `operation_id` remains the
    /// replay identity.
    #[serde(default)]
    pub(crate) correlation: OperationId,
    /// The version-one lifecycle request DTO.
    pub(crate) request: LifecycleV1Request,
}

/// The only lifecycle request envelope. The version is explicit and separate
/// from the existing CRUD request grammar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleRequestEnvelope {
    /// Version one of the lifecycle grammar.
    #[serde(rename = "LifecycleV1")]
    LifecycleV1(LifecycleV1RequestEnvelope),
}

/// Version-one lifecycle operations. These fields are private DTOs rather
/// than a serialization of `TrialLifecycleStorage` itself.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleV1Request {
    /// Reserve and create if the durable budget allows it.
    ReserveAndCreate {
        study: u64,
        max_trials: Option<u64>,
        #[serde(default)]
        template: Option<TrialTemplateRepr>,
    },
    /// Conditionally abandon an unclaimed reservation.
    Abandon {
        reservation: LifecycleReservationRepr,
        reason: String,
    },
    /// Read the complete lease observation.
    Observe { trial: u64 },
    /// Read the study-wide finalization ownership observation.
    ObserveFinalization { study: u64 },
    /// Acquire or reclaim the study-wide finalization owner.
    AcquireFinalization {
        request: LifecycleFinalizationAcquireRepr,
    },
    /// Renew a held study-wide finalization owner.
    RenewFinalization {
        token: LifecycleFinalizationTokenRepr,
    },
    /// Release a held study-wide finalization owner.
    ReleaseFinalization {
        token: LifecycleFinalizationTokenRepr,
    },
    /// Claim a reservation or paused trial with initial data.
    Claim {
        target: LifecycleClaimTargetRepr,
        worker: u64,
        heartbeat_millis: u64,
        #[serde(default)]
        params: Vec<LifecycleParamEntryRepr>,
        #[serde(default)]
        state: Option<LifecycleStateWriteRepr>,
    },
    /// Renew an owner token.
    Renew {
        token: LifecycleOwnerTokenRepr,
        heartbeat_millis: u64,
    },
    /// Conditionally fail a stale owner.
    FailStale {
        observation: LifecycleObservationRepr,
        now_millis: u64,
        grace_millis: u64,
        reason: String,
        #[serde(default)]
        intent: LifecycleFinalizationIntentRepr,
    },
    /// Apply one fenced mutation.
    FencedMutate {
        token: LifecycleOwnerTokenRepr,
        mutation: LifecycleMutationRepr,
    },
    /// Apply one fenced terminal outcome.
    Terminal {
        token: LifecycleOwnerTokenRepr,
        outcome: LifecycleTerminalOutcomeRepr,
    },
    /// Atomically commit a terminal outcome and its initial outbox intent.
    TerminalWithIntent {
        token: LifecycleOwnerTokenRepr,
        outcome: LifecycleTerminalOutcomeRepr,
        intent: LifecycleFinalizationIntentRepr,
    },
    /// Atomically commit a terminal result and initial intent under a
    /// study-wide finalization owner.
    TerminalWithIntentOwned {
        owner: LifecycleFinalizationTokenRepr,
        token: LifecycleOwnerTokenRepr,
        outcome: LifecycleTerminalOutcomeRepr,
        intent: LifecycleFinalizationIntentRepr,
    },
    /// Apply one fenced mutation under a study-wide finalization owner.
    MutateOwned {
        owner: LifecycleFinalizationTokenRepr,
        token: LifecycleOwnerTokenRepr,
        mutation: LifecycleMutationRepr,
    },
    /// Advance one outbox phase under a study-wide finalization owner.
    AdvanceOutboxOwned {
        owner: LifecycleFinalizationTokenRepr,
        request: LifecycleOutboxAdvanceRepr,
    },
    /// Atomically advance one outbox phase and any current-phase payload.
    AdvanceOutbox { request: LifecycleOutboxAdvanceRepr },
    /// Read one outbox record.
    GetOutbox { key: LifecycleOutboxKeyRepr },
    /// List all outbox records in key order.
    ListOutbox,
    /// Read one bounded study-scoped outbox page.
    ListOutboxPage {
        request: LifecycleOutboxPageRequestRepr,
    },
    /// Acknowledge one externally executed effect.
    CompleteOutboxEffect {
        request: LifecycleOutboxEffectCompletionRepr,
    },
    /// Idempotently create a replacement for one effect key.
    CreateReplacement { key: LifecycleOutboxEffectKeyRepr },
    /// Replace state on a terminal lifecycle-managed trial.
    PutFinalizedState {
        request: LifecycleFinalizedStateRepr,
    },
}

impl LifecycleV1Request {
    /// Stable operation name used only for tracing.
    ///
    /// Each wire variant has one stable, reviewable name.
    pub(crate) const fn method(&self) -> &'static str {
        match self {
            Self::ReserveAndCreate { .. } => "lifecycle.reserve_and_create",
            Self::Abandon { .. } => "lifecycle.abandon",
            Self::Observe { .. } => "lifecycle.observe",
            Self::ObserveFinalization { .. } => "lifecycle.observe_finalization",
            Self::AcquireFinalization { .. } => "lifecycle.acquire_finalization",
            Self::RenewFinalization { .. } => "lifecycle.renew_finalization",
            Self::ReleaseFinalization { .. } => "lifecycle.release_finalization",
            Self::Claim { .. } => "lifecycle.claim",
            Self::Renew { .. } => "lifecycle.renew",
            Self::FailStale { .. } => "lifecycle.fail_stale",
            Self::FencedMutate { .. } => "lifecycle.fenced_mutate",
            Self::Terminal { .. } => "lifecycle.terminal",
            Self::TerminalWithIntent { .. } => "lifecycle.terminal_with_intent",
            Self::TerminalWithIntentOwned { .. } => "lifecycle.terminal_with_intent_owned",
            Self::MutateOwned { .. } => "lifecycle.mutate_owned",
            Self::AdvanceOutboxOwned { .. } => "lifecycle.advance_outbox_owned",
            Self::AdvanceOutbox { .. } => "lifecycle.advance_outbox",
            Self::GetOutbox { .. } => "lifecycle.get_outbox",
            Self::ListOutbox => "lifecycle.list_outbox",
            Self::ListOutboxPage { .. } => "lifecycle.list_outbox_page",
            Self::CompleteOutboxEffect { .. } => "lifecycle.complete_outbox_effect",
            Self::CreateReplacement { .. } => "lifecycle.create_replacement",
            Self::PutFinalizedState { .. } => "lifecycle.put_finalized_state",
        }
    }

    /// Whether executing this request can change durable lifecycle state and
    /// therefore must be retained in the server replay ledger.
    pub(crate) const fn is_mutation(&self) -> bool {
        !matches!(
            self,
            Self::Observe { .. }
                | Self::ObserveFinalization { .. }
                | Self::GetOutbox { .. }
                | Self::ListOutbox
                | Self::ListOutboxPage { .. }
        )
    }

    /// Whether this request uses the optional study-wide finalization owner.
    pub(crate) const fn requires_finalization_ownership(&self) -> bool {
        matches!(
            self,
            Self::ObserveFinalization { .. }
                | Self::AcquireFinalization { .. }
                | Self::RenewFinalization { .. }
                | Self::ReleaseFinalization { .. }
                | Self::TerminalWithIntentOwned { .. }
                | Self::MutateOwned { .. }
                | Self::AdvanceOutboxOwned { .. }
        )
    }
}

impl From<ReserveAndCreateRequest> for LifecycleV1Request {
    fn from(request: ReserveAndCreateRequest) -> Self {
        Self::ReserveAndCreate {
            study: request.study.get(),
            max_trials: request.max_trials,
            template: request.template.map(Into::into),
        }
    }
}

impl From<AbandonRequest> for LifecycleV1Request {
    fn from(request: AbandonRequest) -> Self {
        Self::Abandon {
            reservation: request.reservation.into(),
            reason: request.reason,
        }
    }
}

impl From<ClaimRequest> for LifecycleV1Request {
    fn from(request: ClaimRequest) -> Self {
        Self::Claim {
            target: request.target.into(),
            worker: request.worker.get(),
            heartbeat_millis: request.heartbeat_millis,
            params: lifecycle_batch_to_repr(request.params),
            state: request.state.map(|(scope, blob)| LifecycleStateWriteRepr {
                scope: scope.into(),
                blob: blob.into(),
            }),
        }
    }
}

impl From<RenewRequest> for LifecycleV1Request {
    fn from(request: RenewRequest) -> Self {
        Self::Renew {
            token: request.token.into(),
            heartbeat_millis: request.heartbeat_millis,
        }
    }
}

impl From<FailStaleRequest> for LifecycleV1Request {
    fn from(request: FailStaleRequest) -> Self {
        Self::FailStale {
            observation: request.observation.into(),
            now_millis: request.now_millis,
            grace_millis: request.grace_millis,
            reason: request.reason,
            intent: request.intent.into(),
        }
    }
}

impl TryFrom<FencedMutationRequest> for LifecycleV1Request {
    type Error = Error;

    fn try_from(request: FencedMutationRequest) -> Result<Self> {
        Ok(Self::FencedMutate {
            token: request.token.into(),
            mutation: request.mutation.try_into()?,
        })
    }
}

impl TryFrom<TerminalRequest> for LifecycleV1Request {
    type Error = Error;

    fn try_from(request: TerminalRequest) -> Result<Self> {
        Ok(Self::Terminal {
            token: request.token.into(),
            outcome: request.outcome.try_into()?,
        })
    }
}

impl TryFrom<(TerminalRequest, FinalizationIntent)> for LifecycleV1Request {
    type Error = Error;

    fn try_from((request, intent): (TerminalRequest, FinalizationIntent)) -> Result<Self> {
        Ok(Self::TerminalWithIntent {
            token: request.token.into(),
            outcome: request.outcome.try_into()?,
            intent: intent.into(),
        })
    }
}

impl From<OutboxAdvanceRequest> for LifecycleV1Request {
    fn from(request: OutboxAdvanceRequest) -> Self {
        Self::AdvanceOutbox {
            request: request.into(),
        }
    }
}

impl From<OutboxKey> for LifecycleV1Request {
    fn from(key: OutboxKey) -> Self {
        Self::GetOutbox { key: key.into() }
    }
}

impl From<OutboxEffectCompletion> for LifecycleV1Request {
    fn from(request: OutboxEffectCompletion) -> Self {
        Self::CompleteOutboxEffect {
            request: request.into(),
        }
    }
}

impl From<OutboxEffectKey> for LifecycleV1Request {
    fn from(key: OutboxEffectKey) -> Self {
        Self::CreateReplacement { key: key.into() }
    }
}

impl From<FinalizedStateRequest> for LifecycleV1Request {
    fn from(request: FinalizedStateRequest) -> Self {
        Self::PutFinalizedState {
            request: request.into(),
        }
    }
}

/// A private result envelope matching [`LifecycleRequestEnvelope`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleResponseEnvelope {
    /// Version one of the lifecycle grammar.
    #[serde(rename = "LifecycleV1")]
    LifecycleV1(LifecycleV1Response),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleReservationOutcomeRepr {
    /// The budget was exhausted.
    Exhausted,
    /// A waiting trial was created.
    Created(LifecycleReservationRepr),
}

impl From<ReservationOutcome> for LifecycleReservationOutcomeRepr {
    fn from(outcome: ReservationOutcome) -> Self {
        match outcome {
            ReservationOutcome::Exhausted => Self::Exhausted,
            ReservationOutcome::Created(reservation) => Self::Created(reservation.into()),
        }
    }
}

impl From<LifecycleReservationOutcomeRepr> for ReservationOutcome {
    fn from(outcome: LifecycleReservationOutcomeRepr) -> Self {
        match outcome {
            LifecycleReservationOutcomeRepr::Exhausted => Self::Exhausted,
            LifecycleReservationOutcomeRepr::Created(reservation) => {
                Self::Created(reservation.into())
            }
        }
    }
}

/// Version-one lifecycle results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum LifecycleV1Response {
    /// A unit result.
    Unit,
    /// A reservation result.
    Reservation(LifecycleReservationOutcomeRepr),
    /// A boolean race result.
    Bool(bool),
    /// A complete lease observation.
    Observation(LifecycleObservationRepr),
    /// A study-wide finalization ownership observation.
    FinalizationObservation(LifecycleFinalizationObservationRepr),
    /// A newly issued owner token.
    OwnerToken(LifecycleOwnerTokenRepr),
    /// A newly issued study-wide finalization token.
    FinalizationToken(LifecycleFinalizationTokenRepr),
    /// The key of a newly committed initial outbox record.
    OutboxKey(LifecycleOutboxKeyRepr),
    /// The current outbox phase.
    OutboxPhase(LifecycleOutboxPhaseRepr),
    /// One optional outbox record.
    Outbox(Option<LifecycleOutboxRecordRepr>),
    /// All outbox records in key order.
    Outboxes(Vec<LifecycleOutboxRecordRepr>),
    /// One bounded study-scoped outbox page.
    OutboxPage(LifecycleOutboxPageRepr),
    /// The result of idempotent replacement creation.
    Replacement(LifecycleReplacementOutcomeRepr),
}
