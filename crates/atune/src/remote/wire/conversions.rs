//! DTO conversions between protocol representations and core values.

use atune_core::attrs::UserAttrs;
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::seed_protocol::ReplicateResult;
use atune_core::space::{Assignment, Distribution, ParamValue};
use atune_core::storage::{
    Cursor, ParamWrite, Scope, SnapshotConsistency, SnapshotRequest, StateBlob,
};
use atune_core::trial::{FrozenTrial, Intermediate, TrialDelta, TrialState, TrialTemplate};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use super::{LifecycleOutboxRecordRepr, PageToken, TrialDeltaChunkRepr, WireF64};

/// A [`ParamValue`] whose float arm survives JSON. Shape matches `ParamValue`'s
/// own derived form (`{"F64": 0.5}`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) enum ParamValueRepr {
    /// A floating-point value.
    F64(WireF64),
    /// An integer value.
    I64(i64),
    /// A categorical choice index.
    Cat(u32),
    /// A boolean value.
    Bool(bool),
}

impl From<ParamValue> for ParamValueRepr {
    fn from(value: ParamValue) -> Self {
        match value {
            ParamValue::F64(v) => Self::F64(WireF64(v)),
            ParamValue::I64(v) => Self::I64(v),
            ParamValue::Cat(v) => Self::Cat(v),
            ParamValue::Bool(v) => Self::Bool(v),
        }
    }
}

impl From<ParamValueRepr> for ParamValue {
    fn from(value: ParamValueRepr) -> Self {
        match value {
            ParamValueRepr::F64(v) => Self::F64(v.0),
            ParamValueRepr::I64(v) => Self::I64(v),
            ParamValueRepr::Cat(v) => Self::Cat(v),
            ParamValueRepr::Bool(v) => Self::Bool(v),
        }
    }
}

/// An [`Assignment`] in wire form: a name-sorted map of JSON-safe values.
type AssignmentRepr = BTreeMap<String, ParamValueRepr>;

fn assignment_to_repr(assignment: &Assignment) -> AssignmentRepr {
    assignment
        .iter()
        .map(|(name, value)| (name.clone(), (*value).into()))
        .collect()
}

fn assignment_from_repr(repr: &AssignmentRepr) -> Assignment {
    repr.iter()
        .map(|(name, value)| (name.clone(), (*value).into()))
        .collect()
}

/// A [`TrialTemplate`] in wire form (its fixed params may hold non-finite
/// floats, so they go through [`ParamValueRepr`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct TrialTemplateRepr {
    #[serde(default)]
    fixed: AssignmentRepr,
    #[serde(default)]
    parent: Option<TrialId>,
}

impl From<TrialTemplate> for TrialTemplateRepr {
    fn from(template: TrialTemplate) -> Self {
        Self {
            fixed: assignment_to_repr(&template.fixed),
            parent: template.parent,
        }
    }
}

impl From<TrialTemplateRepr> for TrialTemplate {
    fn from(repr: TrialTemplateRepr) -> Self {
        let mut template = Self::new_with_fixed_params(assignment_from_repr(&repr.fixed));
        template.parent = repr.parent;
        template
    }
}

/// One entry of a `write_params` batch. The distribution's bounds are finite by
/// construction (its constructors reject non-finite ones), so it ships plain;
/// only the value needs [`ParamValueRepr`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ParamEntryRepr {
    name: String,
    dist: Distribution,
    value: ParamValueRepr,
}

/// Converts a `write_params` batch for the wire.
pub(crate) fn batch_to_repr(batch: &[ParamWrite]) -> Vec<ParamEntryRepr> {
    batch
        .iter()
        .map(|write| ParamEntryRepr {
            name: write.name.clone(),
            dist: write.distribution.clone(),
            value: write.value.into(),
        })
        .collect()
}

/// Converts a `write_params` batch that came off the wire.
pub(crate) fn batch_from_repr(batch: Vec<ParamEntryRepr>) -> Vec<ParamWrite> {
    batch
        .into_iter()
        .map(|entry| ParamWrite {
            name: entry.name,
            distribution: entry.dist,
            value: entry.value.into(),
        })
        .collect()
}

/// A [`FrozenTrial`] in wire form: every float field goes through [`WireF64`].
///
/// `replicates` is a `Vec<ReplicateResult>` verbatim — that type already carries
/// its own non-finite-safe serde — and it (like `constraints`) is empty on a
/// snapshot read straight from storage anyway.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct FrozenTrialRepr {
    pub(super) id: TrialId,
    pub(super) number: TrialNumber,
    pub(super) study: StudyId,
    pub(super) state: TrialState,
    pub(super) params: AssignmentRepr,
    pub(super) distributions: BTreeMap<String, Distribution>,
    pub(super) values: Option<Vec<WireF64>>,
    pub(super) intermediates: Vec<(u64, Vec<WireF64>)>,
    pub(super) created_at_millis: u64,
    pub(super) finished_at_millis: Option<u64>,
    pub(super) heartbeat_millis: Option<u64>,
    pub(super) retries: u32,
    pub(super) error: Option<String>,
    pub(super) worker: Option<WorkerId>,
    pub(super) parent: Option<TrialId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) replicates: Vec<ReplicateResult>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) constraints: Vec<WireF64>,
    #[serde(default, skip_serializing_if = "UserAttrs::is_empty")]
    pub(super) user_attrs: UserAttrs,
}

impl FrozenTrialRepr {
    /// Builds the immutable trial head without copying any intermediate
    /// reports. Paging uses this as the fixed portion of every chunk; report
    /// rows are copied only after their encoded size admits them.
    pub(super) fn from_trial_head(trial: &FrozenTrial) -> Self {
        Self {
            id: trial.id,
            number: trial.number,
            study: trial.study,
            state: trial.state,
            params: assignment_to_repr(&trial.params),
            distributions: trial.distributions.clone(),
            values: trial
                .values
                .as_ref()
                .map(|values| WireF64::wrap_all(values)),
            intermediates: Vec::new(),
            created_at_millis: trial.created_at_millis,
            finished_at_millis: trial.finished_at_millis,
            heartbeat_millis: trial.heartbeat_millis,
            retries: trial.retries,
            error: trial.error.clone(),
            worker: trial.worker,
            parent: trial.parent,
            replicates: trial.replicates.clone(),
            constraints: WireF64::wrap_all(&trial.constraints),
            user_attrs: trial.user_attrs.clone(),
        }
    }

    /// Compares all immutable trial metadata while ignoring the report window
    /// carried by a page. This is the client-side guard against combining
    /// chunks from two revisions when a peer violates the session contract.
    pub(crate) fn same_head(&self, other: &Self) -> bool {
        same_trial_identity(self, other)
            && same_trial_metadata(self, other)
            && same_trial_content(self, other)
    }
}

fn same_trial_content(left: &FrozenTrialRepr, right: &FrozenTrialRepr) -> bool {
    assignment_bits_eq(&left.params, &right.params)
        && distributions_bits_eq(&left.distributions, &right.distributions)
        && option_wire_f64s_eq(left.values.as_deref(), right.values.as_deref())
        && replicate_results_bits_eq(&left.replicates, &right.replicates)
        && wire_f64s_eq(&left.constraints, &right.constraints)
        && left.user_attrs == right.user_attrs
}

fn same_trial_identity(left: &FrozenTrialRepr, right: &FrozenTrialRepr) -> bool {
    left.id == right.id
        && left.number == right.number
        && left.study == right.study
        && left.state == right.state
}

fn same_trial_metadata(left: &FrozenTrialRepr, right: &FrozenTrialRepr) -> bool {
    left.created_at_millis == right.created_at_millis
        && left.finished_at_millis == right.finished_at_millis
        && left.heartbeat_millis == right.heartbeat_millis
        && left.retries == right.retries
        && left.error == right.error
        && left.worker == right.worker
        && left.parent == right.parent
}

/// `WireF64` deliberately keeps ordinary `f64` equality for the public wire
/// DTO: callers may still inspect it as a float and NaN retains Rust's usual
/// semantics. Continuation validation is different. It needs an identity
/// relation, so equal NaNs and the two signed zero spellings must remain
/// distinguishable by their exact IEEE bits.
fn wire_f64_bits_eq(left: WireF64, right: WireF64) -> bool {
    left.0.to_bits() == right.0.to_bits()
}

fn wire_f64s_eq(left: &[WireF64], right: &[WireF64]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .copied()
            .zip(right.iter().copied())
            .all(|(left, right)| wire_f64_bits_eq(left, right))
}

fn option_wire_f64s_eq(left: Option<&[WireF64]>, right: Option<&[WireF64]>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => wire_f64s_eq(left, right),
        _ => false,
    }
}

fn param_value_bits_eq(left: ParamValueRepr, right: ParamValueRepr) -> bool {
    match (left, right) {
        (ParamValueRepr::F64(left), ParamValueRepr::F64(right)) => wire_f64_bits_eq(left, right),
        (ParamValueRepr::I64(left), ParamValueRepr::I64(right)) => left == right,
        (ParamValueRepr::Cat(left), ParamValueRepr::Cat(right)) => left == right,
        (ParamValueRepr::Bool(left), ParamValueRepr::Bool(right)) => left == right,
        _ => false,
    }
}

fn assignment_bits_eq(left: &AssignmentRepr, right: &AssignmentRepr) -> bool {
    left.len() == right.len()
        && left.iter().all(|(name, value)| {
            right
                .get(name)
                .copied()
                .is_some_and(|other| param_value_bits_eq(*value, other))
        })
}

fn distributions_bits_eq(
    left: &BTreeMap<String, Distribution>,
    right: &BTreeMap<String, Distribution>,
) -> bool {
    left.len() == right.len()
        && left.iter().all(|(name, distribution)| {
            right
                .get(name)
                .is_some_and(|other| distribution_bits_eq(distribution, other))
        })
}

fn distribution_bits_eq(left: &Distribution, right: &Distribution) -> bool {
    match (left, right) {
        (
            Distribution::Float {
                low: left_lower,
                high: left_high,
                log: left_log_scale,
                step: left_step,
            },
            Distribution::Float {
                low: right_lower,
                high: right_high,
                log: right_log_scale,
                step: right_step,
            },
        ) => float_distribution_bits_eq(
            (*left_lower, *left_high, *left_log_scale, *left_step),
            (*right_lower, *right_high, *right_log_scale, *right_step),
        ),
        (
            Distribution::Int {
                low: left_lower,
                high: left_high,
                log: left_log_scale,
                step: left_step,
            },
            Distribution::Int {
                low: right_lower,
                high: right_high,
                log: right_log_scale,
                step: right_step,
            },
        ) => {
            left_lower == right_lower
                && left_high == right_high
                && left_log_scale == right_log_scale
                && left_step == right_step
        }
        (Distribution::Cat { choices: left }, Distribution::Cat { choices: right }) => {
            left == right
        }
        (Distribution::Bool, Distribution::Bool) => true,
        _ => false,
    }
}

fn float_distribution_bits_eq(
    left: (f64, f64, bool, Option<f64>),
    right: (f64, f64, bool, Option<f64>),
) -> bool {
    left.0.to_bits() == right.0.to_bits()
        && left.1.to_bits() == right.1.to_bits()
        && left.2 == right.2
        && option_float_bits_eq(left.3, right.3)
}

fn option_float_bits_eq(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => left.to_bits() == right.to_bits(),
        _ => false,
    }
}

fn replicate_results_bits_eq(left: &[ReplicateResult], right: &[ReplicateResult]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            left.replicate == right.replicate
                && left.seed == right.seed
                && wire_values_bits_eq(&left.values, &right.values)
                && wire_steps_bits_eq(&left.intermediates, &right.intermediates)
                && wire_values_bits_eq(&left.constraints, &right.constraints)
        })
}

fn wire_values_bits_eq(left: &[f64], right: &[f64]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

fn wire_steps_bits_eq(left: &[Intermediate], right: &[Intermediate]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            left.step == right.step && wire_values_bits_eq(&left.values, &right.values)
        })
}

impl From<FrozenTrial> for FrozenTrialRepr {
    fn from(trial: FrozenTrial) -> Self {
        // Keep this owned conversion move-based.  Page sizing uses the
        // borrowed `from_trial_head` helper, but a complete response must not
        // clone every immutable trial field before serializing it.
        let params: BTreeMap<String, ParamValueRepr> = trial
            .params
            .into_iter()
            .map(|(name, value)| (name, value.into()))
            .collect();
        Self {
            id: trial.id,
            number: trial.number,
            study: trial.study,
            state: trial.state,
            params,
            distributions: trial.distributions,
            values: trial
                .values
                .map(|values| values.into_iter().map(WireF64).collect::<Vec<_>>()),
            intermediates: trial
                .intermediates
                .into_iter()
                .map(|report| {
                    (
                        report.step,
                        report.values.into_iter().map(WireF64).collect::<Vec<_>>(),
                    )
                })
                .collect(),
            created_at_millis: trial.created_at_millis,
            finished_at_millis: trial.finished_at_millis,
            heartbeat_millis: trial.heartbeat_millis,
            retries: trial.retries,
            error: trial.error,
            worker: trial.worker,
            parent: trial.parent,
            replicates: trial.replicates,
            constraints: trial.constraints.into_iter().map(WireF64).collect(),
            user_attrs: trial.user_attrs,
        }
    }
}

impl From<FrozenTrialRepr> for FrozenTrial {
    fn from(repr: FrozenTrialRepr) -> Self {
        let mut trial = Self::new(repr.id, repr.number, repr.study, repr.created_at_millis);
        trial.state = repr.state;
        trial.params = assignment_from_repr(&repr.params);
        trial.distributions = repr.distributions;
        trial.values = repr.values.map(|values| WireF64::unwrap_all(&values));
        trial.intermediates = repr
            .intermediates
            .into_iter()
            .map(|(step, values)| Intermediate {
                step,
                values: WireF64::unwrap_all(&values),
            })
            .collect();
        trial.finished_at_millis = repr.finished_at_millis;
        trial.heartbeat_millis = repr.heartbeat_millis;
        trial.retries = repr.retries;
        trial.error = repr.error;
        trial.worker = repr.worker;
        trial.parent = repr.parent;
        trial.replicates = repr.replicates;
        trial.constraints = WireF64::unwrap_all(&repr.constraints);
        trial.user_attrs = repr.user_attrs;
        trial
    }
}

/// A [`TrialDelta`] in wire form.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TrialDeltaRepr {
    pub(super) seq: u64,
    pub(super) trial: FrozenTrialRepr,
}

/// The source-compatible storage snapshot request in v5 wire form.
///
/// `SnapshotRequest` intentionally keeps its selectors private so callers use
/// its builder/getter API. The transport owns this versioned representation,
/// including deterministic vectors for the ordered selector sets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SnapshotRequestRepr {
    pub(crate) study: StudyId,
    pub(crate) cursor: Cursor,
    #[serde(default)]
    pub(crate) scopes: Vec<Scope>,
    #[serde(default)]
    pub(crate) trial_state_kinds: Vec<String>,
    #[serde(default)]
    pub(crate) named_prefixes: Vec<String>,
    #[serde(default)]
    pub(crate) include_trial_scopes: bool,
    #[serde(default)]
    pub(crate) include_outbox: bool,
}

impl From<&SnapshotRequest> for SnapshotRequestRepr {
    fn from(request: &SnapshotRequest) -> Self {
        Self {
            study: request.study(),
            cursor: request.cursor(),
            scopes: request.scopes().cloned().collect(),
            trial_state_kinds: request.trial_state_kinds().map(str::to_owned).collect(),
            named_prefixes: request.named_prefixes().map(str::to_owned).collect(),
            include_trial_scopes: request.includes_trial_scopes(),
            include_outbox: request.includes_outbox(),
        }
    }
}

impl From<SnapshotRequestRepr> for SnapshotRequest {
    fn from(repr: SnapshotRequestRepr) -> Self {
        let mut request = Self::new(repr.study).after(repr.cursor);
        request = request.with_scopes(repr.scopes);
        for kind in repr.trial_state_kinds {
            request = request.with_trial_state_kind(kind);
        }
        for prefix in repr.named_prefixes {
            request = request.with_named_prefix(prefix);
        }
        if repr.include_trial_scopes {
            request = request.with_trial_scopes();
        }
        if repr.include_outbox {
            request = request.with_outbox();
        }
        request
    }
}

/// The consistency marker carried on every page of one snapshot walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum SnapshotConsistencyRepr {
    Atomic,
    BestEffort,
}

impl From<SnapshotConsistency> for SnapshotConsistencyRepr {
    fn from(consistency: SnapshotConsistency) -> Self {
        match consistency {
            SnapshotConsistency::Atomic => Self::Atomic,
            SnapshotConsistency::BestEffort => Self::BestEffort,
        }
    }
}

impl From<SnapshotConsistencyRepr> for SnapshotConsistency {
    fn from(consistency: SnapshotConsistencyRepr) -> Self {
        match consistency {
            SnapshotConsistencyRepr::Atomic => Self::Atomic,
            SnapshotConsistencyRepr::BestEffort => Self::BestEffort,
        }
    }
}

/// Keeps `StorageSnapshot`'s in-memory representation out of the public wire
/// grammar while retaining every requested component in deterministic order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SnapshotPageRepr {
    pub(crate) deltas: Vec<TrialDeltaChunkRepr>,
    pub(crate) cursor: Cursor,
    pub(crate) states: Vec<(Scope, StateBlob)>,
    pub(crate) outboxes: Vec<LifecycleOutboxRecordRepr>,
    pub(crate) consistency: SnapshotConsistencyRepr,
    pub(crate) more: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) session: Option<PageToken>,
}

impl From<TrialDelta> for TrialDeltaRepr {
    fn from(delta: TrialDelta) -> Self {
        Self {
            seq: delta.seq,
            trial: delta.trial.into(),
        }
    }
}

impl From<TrialDeltaRepr> for TrialDelta {
    fn from(repr: TrialDeltaRepr) -> Self {
        Self::new(repr.seq, repr.trial.into())
    }
}
