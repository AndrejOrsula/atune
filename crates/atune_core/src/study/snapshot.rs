//! Canonical, hydrated study observations.

use super::estimate::{ESTIMATE_BLOB_KIND, ESTIMATE_STATE, TrialEstimates};
use super::ledger::ResourceLedger;
use super::lineage::{ForkOrigin, LINEAGE_BLOB_KIND, LineageEntry, Recipe};
use super::space_policy::{self, SPACE_POLICY_SCOPE_PREFIX};
use super::{ResourceUnit, StudyConfig, StudyView};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::pareto::Point;
use crate::pareto::constraint::{CONSTRAINT_BLOB_KIND, CONSTRAINT_STATE, TrialConstraints};
use crate::seed_protocol::{FAN_BLOB_KIND, FAN_STATE, ReplicateFan};
use crate::space::{Open, SpacePolicy};
use crate::storage::trial_state::TrialStateSpec;
use crate::storage::{
    OutboxRecord, Scope, SnapshotConsistency, SnapshotRequest, StateBlob, Storage, StorageSnapshot,
    lifecycle,
};
use crate::telemetry::{Metric, OperationId, Outcome};
use crate::trial::FrozenTrial;
use crate::{pareto, telemetry};
use core::cmp::Ordering;
use serde::de::DeserializeOwned;
use std::collections::{BTreeMap, BTreeSet};

/// One immutable, presentation-neutral study observation.
///
/// Unlike the sampler-facing [`StudyView`], every trial in this snapshot has
/// its recorded constraints and tune replicate fan attached. Full fans,
/// open-space policies, pending finalizations, and the backend's consistency
/// guarantee stay alongside that view. Exact built-in backends (`Memory`, `Journal`,
/// and `SQLite`), and a remote wrapper over one of them, batch the requested
/// components through one storage snapshot read. A source-compatible custom
/// backend uses the default
/// [`Storage::read_snapshot`](crate::storage::Storage::read_snapshot) fallback:
/// it is explicitly [`SnapshotConsistency::BestEffort`] and may perform one
/// bounded second pass when trial parameters reveal policy names missing from
/// the immutable configuration. The type deliberately does not implement
/// `Deref`: callers choose the canonical read explicitly. Raw storage snapshots
/// keep explicitly requested scopes verbatim, including foreign study scopes;
/// this typed boundary filters foreign trials, side state, and outbox records
/// before hydration.
#[derive(Debug, Clone, PartialEq)]
pub struct StudySnapshot {
    view: StudyView,
    fans: BTreeMap<TrialId, ReplicateFan>,
    origins: BTreeMap<TrialId, ForkOrigin>,
    estimates: BTreeMap<TrialId, TrialEstimates>,
    unit: ResourceUnit,
    policies: SpacePolicy,
    pending_finalizations: Vec<OutboxRecord>,
    consistency: SnapshotConsistency,
}

impl StudySnapshot {
    /// Reads and hydrates one study through the storage snapshot seam.
    ///
    /// Exact backends complete this through one storage read. A source-compatible
    /// [`Storage`] fallback can require one additional bounded read when trial
    /// parameters reveal policy names not present in the immutable config; the
    /// resulting observation remains [`SnapshotConsistency::BestEffort`].
    pub(crate) fn read(
        storage: &dyn Storage,
        study: StudyId,
        config: &StudyConfig,
    ) -> Result<Self> {
        let mut policy_names = BTreeSet::new();
        if let Some(space) = config.space() {
            policy_names.extend(space.names().map(str::to_owned));
        }
        let request = snapshot_request(study, &policy_names);
        let mut snapshot = storage.read_snapshot(&request)?;

        // Exact backends enumerate the policy prefix in that single read. The
        // source-compatible fallback cannot enumerate Named state, so discover
        // policy names from its returned trials and repeat with those concrete
        // scopes. A concurrent new name can still race this sequence; the
        // returned BestEffort marker makes that limitation explicit.
        if snapshot.consistency() == SnapshotConsistency::BestEffort {
            let before = policy_names.len();
            for delta in snapshot.deltas() {
                if delta.trial.study != study {
                    continue;
                }
                policy_names.extend(delta.trial.params.iter().map(|(name, _)| name.to_owned()));
            }
            if policy_names.len() != before {
                snapshot = storage.read_snapshot(&snapshot_request(study, &policy_names))?;
            }
        }
        Self::try_new_with_storage(study, config, snapshot)
    }

    fn try_new_with_storage(
        study: StudyId,
        config: &StudyConfig,
        snapshot: StorageSnapshot,
    ) -> Result<Self> {
        let StorageSnapshot {
            deltas,
            cursor,
            states,
            outboxes,
            consistency,
        } = snapshot;
        let deltas: Vec<_> = deltas
            .into_iter()
            .filter(|delta| delta.trial.study == study)
            .collect();
        let mut view = StudyView::new(study, config.directions().to_vec(), config.space().cloned());
        view.apply(deltas, cursor)?;

        let trials: Vec<FrozenTrial> = view.all().cloned().collect();
        let trial_ids: BTreeSet<TrialId> = trials.iter().map(|trial| trial.id).collect();
        let state_entry_count = states
            .keys()
            .filter(|scope| scope_belongs_to_study(scope, study, &trial_ids))
            .count();
        let origins =
            decode_per_trial::<ForkOrigin>(&states, super::lineage::LINEAGE_STATE, study, &trials)?;
        let estimates =
            decode_per_trial::<TrialEstimates>(&states, ESTIMATE_STATE, study, &trials)?;
        let fans = attach_trial_state(&mut view, &states, study, config, trials)?;
        let policies = decode_policies(states, study)?;
        let pending_finalizations = pending_outboxes(&view, outboxes)?;
        record_snapshot_metrics(view.len(), state_entry_count, pending_finalizations.len());

        Ok(Self {
            view,
            fans,
            origins,
            estimates,
            unit: config.resource_unit().clone(),
            policies,
            pending_finalizations,
            consistency,
        })
    }

    /// The hydrated trial view used by ranking and presentation consumers.
    #[must_use]
    pub const fn view(&self) -> &StudyView {
        &self.view
    }

    /// The canonical single-objective winner, feasibility first.
    #[must_use]
    pub fn best_trial(&self) -> Option<&FrozenTrial> {
        self.view.best()
    }

    /// The canonical constrained Pareto front in trial-number order.
    ///
    /// Single-objective snapshots use the scalar form of the canonical
    /// relation: one ordered scan retains every trial tied with the best
    /// comparable quality. The raw [`StudyView`] keeps its generic
    /// multi-objective implementation unchanged.
    #[must_use]
    pub fn pareto_front(&self) -> Vec<&FrozenTrial> {
        let directions = self.view.directions();
        if directions.len() != 1 {
            return self.view.pareto_front();
        }

        scalar_pareto_front(&self.view, |candidate, incumbent| {
            // Use equal tie-break inputs: the front is a set of all trials
            // tied under the canonical relation, not the total trial-number
            // order used when selecting one best trial.
            pareto::quality_cmp(candidate, 0, incumbent, 0, directions)
        })
    }

    /// The canonical nadir point of comparable trials.
    #[must_use]
    pub fn nadir_point(&self) -> Option<Vec<f64>> {
        self.view.nadir_point()
    }

    /// Hypervolume of the canonical feasible front.
    ///
    /// # Errors
    ///
    /// Everything [`crate::pareto::hypervolume`] reports, including an
    /// unsupported objective dimension.
    pub fn hypervolume(&self, reference: &[f64]) -> Result<f64> {
        self.view.hypervolume(reference)
    }

    /// One trial's full tune/test replicate fan, if recorded.
    #[must_use]
    pub fn trial_fan(&self, trial: TrialId) -> Option<&ReplicateFan> {
        self.fans.get(&trial)
    }

    /// Every hydrated fan, in trial-id order.
    pub fn fans(&self) -> impl Iterator<Item = (TrialId, &ReplicateFan)> {
        self.fans.iter().map(|(trial, fan)| (*trial, fan))
    }

    /// One trial's `atune.lineage` record, if it is a fork or restart child
    /// that recorded one.
    #[must_use]
    pub fn fork_origin(&self, trial: TrialId) -> Option<&ForkOrigin> {
        self.origins.get(&trial)
    }

    /// The study's fork genealogy with every trial's `atune.lineage` record
    /// applied, in trial-number order — the tree
    /// [`Study::lineage`](crate::study::Study::lineage) returns.
    #[must_use]
    pub fn lineage(&self) -> Vec<LineageEntry> {
        super::lineage::fork_lineage_with(&self.view, &self.origins)
    }

    /// The [`Recipe`] that produced `leaf`.
    ///
    /// # Errors
    ///
    /// As [`Study::recipe`](crate::study::Study::recipe).
    pub fn recipe(&self, leaf: TrialId) -> Result<Recipe> {
        super::lineage::build_recipe(&self.view, &self.origins, leaf)
    }

    /// One trial's `atune.estimate` record: the final-stage estimates
    /// [`Study::evaluate_checkpoints`](crate::study::Study::evaluate_checkpoints)
    /// and [`Study::replay_recipes`](crate::study::Study::replay_recipes)
    /// stored, if either ran for it.
    #[must_use]
    pub fn estimate(&self, trial: TrialId) -> Option<&TrialEstimates> {
        self.estimates.get(&trial)
    }

    /// The study's [`ResourceLedger`] — the rows
    /// [`Study::resource_ledger`](crate::study::Study::resource_ledger)
    /// returns.
    #[must_use]
    pub fn resource_ledger(&self) -> ResourceLedger {
        super::ledger::build_ledger(
            &self.view,
            &self.unit,
            &self.origins,
            &self.fans,
            &self.estimates,
        )
    }

    /// One persisted open-space policy, if recorded.
    #[must_use]
    pub fn policy_for(&self, name: &str) -> Option<&Open> {
        self.policies.get(name)
    }

    /// All persisted open-space policies.
    #[must_use]
    pub const fn policies(&self) -> &SpacePolicy {
        &self.policies
    }

    /// Pending terminal finalizations, in durable key order.
    #[must_use]
    pub fn pending_finalizations(&self) -> &[OutboxRecord] {
        &self.pending_finalizations
    }

    /// The backend consistency guarantee for this observation.
    #[must_use]
    pub const fn consistency(&self) -> SnapshotConsistency {
        self.consistency
    }
}

fn validate_constraint_arity(
    constraint_arity: &mut Option<usize>,
    number: TrialNumber,
    values: &[f64],
) -> Result<()> {
    if values.is_empty() {
        return Ok(());
    }
    if let Some(expected) = *constraint_arity
        && values.len() != expected
    {
        return Err(Error::Conflict(format!(
            "canonical constraint arity mismatch at {number}: expected {expected}, got {}",
            values.len()
        )));
    }
    *constraint_arity = Some(values.len());
    Ok(())
}

/// The linear single-objective front scan used by hydrated snapshots.
///
/// `compare` is passed points without a trial-number tie-break. The callback
/// keeps this traversal testable without changing the production comparator or
/// adding a work counter to the public API.
fn scalar_pareto_front<'a, Compare>(
    view: &'a StudyView,
    mut compare: Compare,
) -> Vec<&'a FrozenTrial>
where
    Compare: FnMut(Point<'a>, Point<'a>) -> Ordering,
{
    let directions = view.directions();
    let mut best = None;
    let mut front = Vec::new();
    for trial in view.visible() {
        let Some(values) = trial.objective_value() else {
            continue;
        };
        if values.len() != directions.len() || values.iter().any(|value| value.is_nan()) {
            continue;
        }

        let candidate = Point::new(values, trial.constraints.as_slice());
        let Some(incumbent) = best else {
            best = Some(candidate);
            front.push(trial);
            continue;
        };
        match compare(candidate, incumbent) {
            Ordering::Less => {
                best = Some(candidate);
                front.clear();
                front.push(trial);
            }
            Ordering::Equal => front.push(trial),
            Ordering::Greater => {}
        }
    }
    front
}

/// Each trial's decoded constraint values and the one arity they share.
type DecodedConstraints = (BTreeMap<TrialId, Vec<f64>>, Option<usize>);

/// Decodes each trial's canonical constraint state, checking one arity.
fn decode_constraints(
    states: &BTreeMap<Scope, StateBlob>,
    study: StudyId,
    trials: &[FrozenTrial],
) -> Result<DecodedConstraints> {
    let mut constraint_values = BTreeMap::new();
    let mut constraint_arity = None;
    for trial in trials {
        let Some(blob) = states.get(&CONSTRAINT_STATE.scope(study, trial.id)) else {
            continue;
        };
        let values = CONSTRAINT_STATE.decode::<TrialConstraints>(blob)?.values;
        validate_constraint_arity(&mut constraint_arity, trial.number, &values)?;
        constraint_values.insert(trial.id, values);
    }
    Ok((constraint_values, constraint_arity))
}

/// Attaches constraints and tune fans to each trial in `view`; returns the fans.
fn attach_trial_state(
    view: &mut StudyView,
    states: &BTreeMap<Scope, StateBlob>,
    study: StudyId,
    config: &StudyConfig,
    trials: Vec<FrozenTrial>,
) -> Result<BTreeMap<TrialId, ReplicateFan>> {
    let (mut constraint_values, mut constraint_arity) = decode_constraints(states, study, &trials)?;
    let mut fans = BTreeMap::new();
    for mut trial in trials {
        if let Some(values) = constraint_values.remove(&trial.id) {
            trial.constraints = values;
        }

        // Canonical state is authoritative when present; validate the
        // resulting effective row as well as the decoded state rows above
        // so inline legacy/custom snapshots cannot leave ragged widths in
        // the hydrated view.
        validate_constraint_arity(&mut constraint_arity, trial.number, &trial.constraints)?;

        if let Some(fan) = decode_fan(states, study, trial.id, config.directions().len())? {
            trial.replicates.clone_from(&fan.tune);
            fans.insert(trial.id, fan);
        }
        view.upsert(trial);
    }
    Ok(fans)
}

/// Decodes this study's open-space policies from its named state.
fn decode_policies(states: BTreeMap<Scope, StateBlob>, study: StudyId) -> Result<SpacePolicy> {
    let mut policies = SpacePolicy::new();
    for (scope, blob) in states {
        let Scope::Named(owner, key) = scope else {
            continue;
        };
        if owner != study {
            continue;
        }
        let Some(name) = key.strip_prefix(SPACE_POLICY_SCOPE_PREFIX) else {
            continue;
        };
        let open: Open = space_policy::decode(name, blob)?;
        policies = policies.insert(name, open)?;
    }
    Ok(policies)
}

/// This study's unfinished outboxes in key order.
///
/// Every outbox of a hydrated trial must agree with it, so recovery never
/// finalizes values the view does not hold; records of other studies'
/// trials are dropped unchecked.
fn pending_outboxes(view: &StudyView, outboxes: Vec<OutboxRecord>) -> Result<Vec<OutboxRecord>> {
    let trials: BTreeMap<TrialId, &FrozenTrial> =
        view.all().map(|trial| (trial.id, trial)).collect();
    let mut pending = Vec::new();
    for record in outboxes {
        let Some(trial) = trials.get(&record.key.trial_id()) else {
            continue;
        };
        lifecycle::validate_outbox_trial(&record, trial)?;
        if !record.phase.is_done() {
            pending.push(record);
        }
    }
    pending.sort_by_key(|record| record.key);
    Ok(pending)
}

fn record_snapshot_metrics(trials: usize, state_entries: usize, pending_outboxes: usize) {
    let as_metric_value = |count: usize| u64::try_from(count).unwrap_or(u64::MAX);
    for (metric, count) in [
        (Metric::SnapshotTrials, trials),
        (Metric::SnapshotStateEntries, state_entries),
        (Metric::SnapshotPendingOutbox, pending_outboxes),
    ] {
        telemetry::record(
            metric,
            Outcome::Ok,
            as_metric_value(count),
            OperationId::NONE,
        );
    }
}

fn scope_belongs_to_study(scope: &Scope, study: StudyId, trial_ids: &BTreeSet<TrialId>) -> bool {
    match scope {
        Scope::Study(owner)
        | Scope::Sampler(owner)
        | Scope::Scheduler(owner)
        | Scope::Named(owner, _) => *owner == study,
        Scope::Trial(trial) => trial_ids.contains(trial),
    }
}

fn snapshot_request(study: StudyId, policy_names: &BTreeSet<String>) -> SnapshotRequest {
    SnapshotRequest::new(study)
        .with_scopes(
            policy_names
                .iter()
                .map(|name| space_policy::scope(study, name)),
        )
        .with_trial_state_kind(CONSTRAINT_BLOB_KIND)
        .with_trial_state_kind(FAN_BLOB_KIND)
        .with_trial_state_kind(LINEAGE_BLOB_KIND)
        .with_trial_state_kind(ESTIMATE_BLOB_KIND)
        .with_trial_scopes()
        .with_named_prefix(SPACE_POLICY_SCOPE_PREFIX)
        .with_outbox()
}

/// Decodes one per-trial resource for every trial that stored it.
fn decode_per_trial<T: DeserializeOwned>(
    states: &BTreeMap<Scope, StateBlob>,
    spec: TrialStateSpec,
    study: StudyId,
    trials: &[FrozenTrial],
) -> Result<BTreeMap<TrialId, T>> {
    let mut decoded = BTreeMap::new();
    for trial in trials {
        if let Some(blob) = states.get(&spec.scope(study, trial.id)) {
            decoded.insert(trial.id, spec.decode::<T>(blob)?);
        }
    }
    Ok(decoded)
}

fn decode_fan(
    states: &BTreeMap<Scope, StateBlob>,
    study: StudyId,
    trial: TrialId,
    objective_arity: usize,
) -> Result<Option<ReplicateFan>> {
    if let Some(blob) = states.get(&FAN_STATE.scope(study, trial)) {
        let fan: ReplicateFan = FAN_STATE.decode(blob)?;
        fan.validate_for_study(objective_arity)?;
        return Ok(Some(fan));
    }
    let Some(blob) = states.get(&Scope::Trial(trial)) else {
        return Ok(None);
    };
    if blob.kind == FAN_BLOB_KIND {
        let fan: ReplicateFan = FAN_STATE.decode(blob)?;
        fan.validate_for_study(objective_arity)?;
        return Ok(Some(fan));
    }
    if matches!(blob.kind.as_str(), "atune.retry" | "atune.fan") {
        return Ok(None);
    }
    Err(Error::Incompatible {
        param: format!("legacy trial state `{FAN_BLOB_KIND}`"),
        reason: format!("found unknown state kind `{}`", blob.kind),
    })
}

#[cfg(test)]
mod tests {
    use super::{CONSTRAINT_BLOB_KIND, CONSTRAINT_STATE, StudySnapshot, scalar_pareto_front};
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::pareto::TrialConstraints;
    use crate::storage::{
        Cursor, Scope, SnapshotConsistency, StateBlob, StorageSnapshot, TerminalOutcome,
    };
    use crate::study::{Direction, StudyConfig, StudyView};
    use crate::trial::{FrozenTrial, Intermediate, TrialDelta, TrialState};
    use crate::{error, pareto};
    use std::collections::BTreeMap;

    #[test]
    fn typed_snapshot_ignores_foreign_trials_and_state() {
        let study = StudyId::new(1);
        let foreign_study = StudyId::new(2);
        let foreign_trial = TrialId::new(20);
        let mut trial = FrozenTrial::new(foreign_trial, TrialNumber::new(0), foreign_study, 0);
        trial.values = Some(vec![0.0]);
        let foreign_scope = Scope::Named(foreign_study, "atune.constraints.20".to_owned());
        let snapshot = StorageSnapshot::new(
            vec![TrialDelta::new(1, trial)],
            Cursor::new(1),
            BTreeMap::from([(
                foreign_scope,
                StateBlob::new("atune.constraints", 1, serde_json::json!(null)),
            )]),
            Vec::new(),
            SnapshotConsistency::BestEffort,
        );

        let hydrated =
            StudySnapshot::try_new_with_storage(study, &StudyConfig::new("target"), snapshot)
                .expect("foreign state must not be decoded");
        assert!(hydrated.view().is_empty());
        assert!(hydrated.policies().is_empty());
    }

    #[test]
    fn typed_snapshot_keeps_malformed_objective_width_in_view_but_out_of_ranking() {
        let study = StudyId::new(1);
        let mut trial = FrozenTrial::new(TrialId::new(7), TrialNumber::new(0), study, 0);
        trial.state = TrialState::Complete;
        trial.values = Some(vec![1.0, 2.0]);
        let snapshot = StorageSnapshot::new(
            vec![TrialDelta::new(1, trial.clone())],
            Cursor::new(1),
            BTreeMap::new(),
            Vec::new(),
            SnapshotConsistency::BestEffort,
        );

        let hydrated =
            StudySnapshot::try_new_with_storage(study, &StudyConfig::new("malformed"), snapshot)
                .expect("malformed objective width is a stored observation");
        assert_eq!(hydrated.view().all().next(), Some(&trial));
        assert!(hydrated.best_trial().is_none());
        assert_eq!(hydrated.pareto_front(), [] as [&FrozenTrial; 0]);
    }

    fn trial(
        number: u64,
        state: TrialState,
        values: Option<Vec<f64>>,
        constraints: Vec<f64>,
    ) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(number + 1),
            TrialNumber::new(number),
            StudyId::new(1),
            0,
        );
        trial.state = state;
        trial.values = values;
        trial.constraints = constraints;
        trial
    }

    fn hydrated(config: &StudyConfig, trials: Vec<FrozenTrial>) -> StudySnapshot {
        let deltas: Vec<TrialDelta> = trials
            .into_iter()
            .enumerate()
            .map(|(index, trial)| {
                TrialDelta::new(u64::try_from(index).expect("fixture index") + 1, trial)
            })
            .collect();
        StudySnapshot::try_new_with_storage(
            StudyId::new(1),
            config,
            StorageSnapshot::new(
                deltas,
                Cursor::new(64),
                BTreeMap::new(),
                Vec::new(),
                SnapshotConsistency::Atomic,
            ),
        )
        .expect("hydrate fixture")
    }

    fn numbers(front: Vec<&FrozenTrial>) -> Vec<u64> {
        front.into_iter().map(|trial| trial.number.get()).collect()
    }

    #[test]
    fn scalar_snapshot_front_matches_generic_front_and_keeps_canonical_ties() {
        let config = StudyConfig::new("scalar")
            .with_directions([Direction::Minimize])
            .expect("one direction");

        let unconstrained = hydrated(
            &config,
            vec![
                trial(0, TrialState::Complete, Some(vec![3.0]), Vec::new()),
                trial(1, TrialState::Complete, Some(vec![2.0]), Vec::new()),
                trial(2, TrialState::Complete, Some(vec![2.0]), Vec::new()),
                trial(3, TrialState::Complete, Some(vec![4.0]), Vec::new()),
            ],
        );
        assert_eq!(numbers(unconstrained.pareto_front()), [1, 2]);
        assert_eq!(
            numbers(unconstrained.pareto_front()),
            numbers(unconstrained.view().pareto_front()),
            "scalar specialization must equal the generic oracle"
        );

        let constrained = hydrated(
            &config,
            vec![
                // Declared constraints outrank an undeclared objective, even
                // when the undeclared objective is more attractive.
                trial(0, TrialState::Complete, Some(vec![-100.0]), Vec::new()),
                // Feasible declared trials tie on objective and both survive.
                trial(1, TrialState::Complete, Some(vec![5.0]), vec![-1.0]),
                trial(2, TrialState::Complete, Some(vec![5.0]), vec![-1.0]),
                // Infeasible declared trials lose to feasible trials regardless
                // of objective, including equal least-violation ties.
                trial(3, TrialState::Complete, Some(vec![-200.0]), vec![1.0]),
                trial(4, TrialState::Complete, Some(vec![200.0]), vec![1.0]),
            ],
        );
        assert_eq!(numbers(constrained.pareto_front()), [1, 2]);
        assert_eq!(
            numbers(constrained.pareto_front()),
            numbers(constrained.view().pareto_front()),
            "constraint ordering must equal the generic oracle"
        );

        let least_violating = hydrated(
            &config,
            vec![
                trial(0, TrialState::Complete, Some(vec![-100.0]), vec![2.0]),
                trial(1, TrialState::Complete, Some(vec![100.0]), vec![1.0]),
                trial(2, TrialState::Complete, Some(vec![-200.0]), vec![1.0]),
            ],
        );
        assert_eq!(numbers(least_violating.pareto_front()), [1, 2]);
        assert_eq!(
            numbers(least_violating.pareto_front()),
            numbers(least_violating.view().pareto_front()),
            "equal least violations stay tied regardless of objective"
        );
    }

    #[test]
    fn scalar_snapshot_front_keeps_pruned_and_float_edge_semantics() {
        let config = StudyConfig::new("scalar-edges")
            .with_directions([Direction::Minimize])
            .expect("one direction");

        let mut pruned = trial(1, TrialState::Pruned, None, Vec::new());
        pruned.intermediates.push(Intermediate {
            step: 7,
            values: vec![1.0],
        });
        let snapshot = hydrated(
            &config,
            vec![
                trial(0, TrialState::Complete, Some(vec![2.0]), Vec::new()),
                pruned,
            ],
        );
        assert_eq!(numbers(snapshot.pareto_front()), [1]);

        let signed_zero = hydrated(
            &config,
            vec![
                trial(0, TrialState::Complete, Some(vec![-0.0]), Vec::new()),
                trial(1, TrialState::Complete, Some(vec![0.0]), Vec::new()),
            ],
        );
        assert_eq!(numbers(signed_zero.pareto_front()), [0, 1]);

        let infinities = hydrated(
            &config,
            vec![
                trial(
                    0,
                    TrialState::Complete,
                    Some(vec![f64::INFINITY]),
                    Vec::new(),
                ),
                trial(
                    1,
                    TrialState::Complete,
                    Some(vec![f64::NEG_INFINITY]),
                    Vec::new(),
                ),
            ],
        );
        assert_eq!(numbers(infinities.pareto_front()), [1]);

        let invalid = hydrated(
            &config,
            vec![
                trial(0, TrialState::Complete, Some(vec![f64::NAN]), Vec::new()),
                trial(1, TrialState::Complete, Some(vec![1.0, 2.0]), Vec::new()),
            ],
        );
        assert_eq!(invalid.pareto_front(), [] as [&FrozenTrial; 0]);
    }

    #[test]
    fn hydrated_snapshot_rejects_ragged_effective_inline_constraints() {
        let config = StudyConfig::new("inline-ragged")
            .with_directions([Direction::Minimize])
            .expect("one direction");
        let first = trial(0, TrialState::Complete, Some(vec![10.0]), vec![-1.0]);
        let second = trial(1, TrialState::Complete, Some(vec![1.0]), vec![-1.0, -1.0]);
        let third = trial(2, TrialState::Complete, Some(vec![5.0]), vec![-1.0]);
        let deltas: Vec<TrialDelta> = vec![first, second, third]
            .into_iter()
            .enumerate()
            .map(|(index, trial)| {
                TrialDelta::new(u64::try_from(index).expect("fixture index") + 1, trial)
            })
            .collect();
        let error = StudySnapshot::try_new_with_storage(
            StudyId::new(1),
            &config,
            StorageSnapshot::new(
                deltas,
                Cursor::new(3),
                BTreeMap::new(),
                Vec::new(),
                SnapshotConsistency::Atomic,
            ),
        )
        .expect_err("ragged effective inline constraints must be rejected");
        assert!(
            matches!(error, error::Error::Conflict(message) if message.contains("arity mismatch"))
        );
    }

    #[test]
    fn canonical_constraint_state_overrides_inline_width_before_validation() {
        let config = StudyConfig::new("inline-override")
            .with_directions([Direction::Minimize])
            .expect("one direction");
        let first = trial(0, TrialState::Complete, Some(vec![0.0]), vec![-1.0]);
        let second = trial(1, TrialState::Complete, Some(vec![-1.0]), vec![-1.0, -1.0]);
        let states = BTreeMap::from([(
            CONSTRAINT_STATE.scope(StudyId::new(1), second.id),
            StateBlob::encode(CONSTRAINT_BLOB_KIND, 1, &TrialConstraints::new(vec![-1.0]))
                .expect("encode canonical override"),
        )]);
        let hydrated = StudySnapshot::try_new_with_storage(
            StudyId::new(1),
            &config,
            StorageSnapshot::new(
                vec![TrialDelta::new(1, first), TrialDelta::new(2, second)],
                Cursor::new(2),
                states,
                Vec::new(),
                SnapshotConsistency::Atomic,
            ),
        )
        .expect("canonical state width replaces inline legacy width");
        assert_eq!(
            hydrated
                .view()
                .get(TrialNumber::new(1))
                .expect("overridden trial")
                .constraints,
            vec![-1.0]
        );
        assert_eq!(numbers(hydrated.pareto_front()), [1]);
    }

    #[test]
    fn scalar_snapshot_front_matches_generic_maximize_and_nonfinite_constraints() {
        let maximize = StudyConfig::new("maximize-edges")
            .with_directions([Direction::Maximize])
            .expect("one direction");
        let best = hydrated(
            &maximize,
            vec![
                trial(0, TrialState::Complete, Some(vec![1.0]), vec![-1.0]),
                trial(
                    1,
                    TrialState::Complete,
                    Some(vec![f64::INFINITY]),
                    vec![-1.0],
                ),
                // A malformed objective remains out of both fronts.
                trial(2, TrialState::Complete, Some(vec![f64::NAN]), vec![-1.0]),
                trial(3, TrialState::Complete, Some(vec![100.0]), vec![1.0]),
            ],
        );
        assert_eq!(numbers(best.pareto_front()), [1]);
        assert_eq!(
            numbers(best.pareto_front()),
            numbers(best.view().pareto_front()),
            "maximization and nonfinite objectives follow the generic oracle"
        );

        let negative_infinity_is_feasible = hydrated(
            &maximize,
            vec![
                // Negative infinity is deep inside the feasible region and
                // still outranks a better-looking but violated objective.
                trial(
                    0,
                    TrialState::Complete,
                    Some(vec![-100.0]),
                    vec![f64::NEG_INFINITY],
                ),
                trial(1, TrialState::Complete, Some(vec![100.0]), vec![1.0]),
            ],
        );
        assert_eq!(numbers(negative_infinity_is_feasible.pareto_front()), [0]);

        let all_infinite_violation_ties = hydrated(
            &maximize,
            vec![
                trial(
                    0,
                    TrialState::Complete,
                    Some(vec![f64::NEG_INFINITY]),
                    vec![f64::NAN],
                ),
                trial(
                    1,
                    TrialState::Complete,
                    Some(vec![f64::INFINITY]),
                    vec![f64::INFINITY],
                ),
                trial(
                    2,
                    TrialState::Complete,
                    Some(vec![0.0]),
                    vec![f64::INFINITY],
                ),
            ],
        );
        assert_eq!(
            numbers(all_infinite_violation_ties.pareto_front()),
            [0, 1, 2]
        );
        assert_eq!(
            numbers(all_infinite_violation_ties.pareto_front()),
            numbers(all_infinite_violation_ties.view().pareto_front()),
            "all infinite violations remain tied with the generic oracle"
        );

        let nonfinite_constraints = hydrated(
            &maximize,
            vec![
                trial(0, TrialState::Complete, Some(vec![1.0]), vec![f64::NAN]),
                trial(
                    1,
                    TrialState::Complete,
                    Some(vec![2.0]),
                    vec![f64::INFINITY],
                ),
                trial(2, TrialState::Complete, Some(vec![3.0]), vec![1.0]),
                trial(3, TrialState::Complete, Some(vec![4.0]), vec![1.0]),
            ],
        );
        // NaN and +∞ constraints both carry infinite violation; equal finite
        // violation ties remain a front tie, and objective is not consulted.
        assert_eq!(numbers(nonfinite_constraints.pareto_front()), [2, 3]);
        assert_eq!(
            numbers(nonfinite_constraints.pareto_front()),
            numbers(nonfinite_constraints.view().pareto_front()),
            "nonfinite violation ordering follows the generic oracle"
        );
    }

    #[test]
    fn scalar_front_comparison_count_is_linear_in_comparable_trials() {
        let directions = [Direction::Minimize];
        let mut view = StudyView::new(StudyId::new(1), directions.to_vec(), None);
        for number in 0_u32..64 {
            view.upsert(trial(
                u64::from(number),
                TrialState::Complete,
                Some(vec![f64::from(64 - number)]),
                Vec::new(),
            ));
        }

        let mut comparisons = 0;
        let front = scalar_pareto_front(&view, |candidate, incumbent| {
            comparisons += 1;
            pareto::quality_cmp(candidate, 0, incumbent, 0, &directions)
        });
        assert_eq!(comparisons, 63, "one canonical comparison per later trial");
        assert_eq!(numbers(front), [63]);
    }

    #[test]
    fn hydrated_snapshot_rejects_ragged_constraint_widths() {
        let config = StudyConfig::new("ragged")
            .with_directions([Direction::Minimize])
            .expect("one direction");
        let first = trial(0, TrialState::Complete, Some(vec![1.0]), Vec::new());
        let second = trial(1, TrialState::Complete, Some(vec![2.0]), Vec::new());
        let states = BTreeMap::from([
            (
                CONSTRAINT_STATE.scope(StudyId::new(1), first.id),
                StateBlob::encode(CONSTRAINT_BLOB_KIND, 1, &TrialConstraints::new(vec![1.0]))
                    .expect("encode first constraints"),
            ),
            (
                CONSTRAINT_STATE.scope(StudyId::new(1), second.id),
                StateBlob::encode(
                    CONSTRAINT_BLOB_KIND,
                    1,
                    &TrialConstraints::new(vec![1.0, 2.0]),
                )
                .expect("encode second constraints"),
            ),
        ]);
        let error = StudySnapshot::try_new_with_storage(
            StudyId::new(1),
            &config,
            StorageSnapshot::new(
                vec![TrialDelta::new(1, first), TrialDelta::new(2, second)],
                Cursor::new(2),
                states,
                Vec::new(),
                SnapshotConsistency::Atomic,
            ),
        )
        .expect_err("ragged hydrated constraints must be rejected");
        assert!(
            matches!(error, error::Error::Conflict(message) if message.contains("arity mismatch"))
        );
    }

    /// Hydrates one finished trial with one pending outbox record.
    fn hydrate_with_outbox(
        trial: FrozenTrial,
        terminal: TerminalOutcome,
    ) -> error::Result<StudySnapshot> {
        use crate::id::WorkerId;
        use crate::storage::{FinalizationIntent, OutboxKey, OutboxPhase, OutboxRecord};
        let record = OutboxRecord {
            key: OutboxKey::new(trial.id, WorkerId::new(1), 1),
            terminal,
            phase: OutboxPhase::Initial,
            intent: FinalizationIntent::new(),
            completed_effects: Vec::new(),
        };
        StudySnapshot::try_new_with_storage(
            StudyId::new(1),
            &StudyConfig::new("outbox"),
            StorageSnapshot::new(
                vec![TrialDelta::new(1, trial)],
                Cursor::new(1),
                BTreeMap::new(),
                vec![record],
                SnapshotConsistency::Atomic,
            ),
        )
    }

    #[test]
    fn hydrated_snapshot_refuses_outbox_values_that_disagree_with_their_trial() {
        use crate::storage::TerminalOutcome;
        for (state, values, terminal) in [
            (
                TrialState::Complete,
                Some(vec![1.0]),
                TerminalOutcome::Complete(vec![2.0]),
            ),
            (
                TrialState::Complete,
                None,
                TerminalOutcome::Complete(vec![1.0]),
            ),
            (
                TrialState::Pruned,
                Some(vec![1.0]),
                TerminalOutcome::Pruned(Some(vec![3.0])),
            ),
            (
                TrialState::Pruned,
                None,
                TerminalOutcome::Pruned(Some(vec![3.0])),
            ),
            (
                TrialState::Failed,
                None,
                TerminalOutcome::Complete(vec![1.0]),
            ),
            (
                TrialState::Complete,
                Some(vec![1.0, 2.0]),
                TerminalOutcome::Complete(vec![1.0]),
            ),
            (
                TrialState::Complete,
                Some(vec![f64::NAN]),
                TerminalOutcome::Complete(vec![1.0]),
            ),
            (
                TrialState::Complete,
                Some(vec![1.0]),
                TerminalOutcome::Complete(vec![f64::NAN]),
            ),
        ] {
            let error = hydrate_with_outbox(
                trial(0, state, values.clone(), Vec::new()),
                terminal.clone(),
            )
            .expect_err("a disagreeing outbox must be refused");
            assert!(
                matches!(&error, error::Error::Conflict(message) if message.contains("with trial")),
                "{state:?} {values:?} {terminal:?}: {error:?}"
            );
        }
    }

    #[test]
    fn hydrated_snapshot_keeps_outbox_that_agrees_with_its_trial() {
        use crate::storage::TerminalOutcome;
        for (state, values, terminal) in [
            (
                TrialState::Complete,
                Some(vec![1.0]),
                TerminalOutcome::Complete(vec![1.0]),
            ),
            (
                TrialState::Complete,
                Some(vec![f64::NAN]),
                TerminalOutcome::Complete(vec![f64::NAN]),
            ),
            (
                TrialState::Pruned,
                Some(vec![1.0]),
                TerminalOutcome::Pruned(None),
            ),
            (TrialState::Pruned, None, TerminalOutcome::Pruned(None)),
            (
                TrialState::Pruned,
                Some(vec![-0.0]),
                TerminalOutcome::Pruned(Some(vec![-0.0])),
            ),
            (
                TrialState::Complete,
                Some(vec![0.0]),
                TerminalOutcome::Complete(vec![-0.0]),
            ),
            (
                TrialState::Failed,
                None,
                TerminalOutcome::Failed("boom".into()),
            ),
        ] {
            let hydrated = hydrate_with_outbox(
                trial(0, state, values.clone(), Vec::new()),
                terminal.clone(),
            )
            .unwrap_or_else(|error| panic!("{state:?} {values:?} {terminal:?}: {error:?}"));
            let [pending] = hydrated.pending_finalizations.as_slice() else {
                panic!("expected one pending finalization");
            };
            assert_eq!(format!("{:?}", pending.terminal), format!("{terminal:?}"));
        }
    }

    #[test]
    fn hydrated_snapshot_drops_foreign_outboxes_unchecked() {
        use crate::id::WorkerId;
        use crate::storage::{
            FinalizationIntent, OutboxKey, OutboxPhase, OutboxRecord, TerminalOutcome,
        };
        let record = |trial: TrialId, values: Vec<f64>| OutboxRecord {
            key: OutboxKey::new(trial, WorkerId::new(1), 1),
            terminal: TerminalOutcome::Complete(values),
            phase: OutboxPhase::Initial,
            intent: FinalizationIntent::new(),
            completed_effects: Vec::new(),
        };
        let own = trial(0, TrialState::Complete, Some(vec![1.0]), Vec::new());
        let hydrated = StudySnapshot::try_new_with_storage(
            StudyId::new(1),
            &StudyConfig::new("outbox"),
            StorageSnapshot::new(
                vec![TrialDelta::new(1, own.clone())],
                Cursor::new(1),
                BTreeMap::new(),
                // A record whose trial is not in this study's view: neither
                // checked against a trial nor pending here.
                vec![
                    record(TrialId::new(99), vec![5.0]),
                    record(own.id, vec![1.0]),
                ],
                SnapshotConsistency::Atomic,
            ),
        )
        .expect("a foreign outbox must not fail this study's hydration");
        let [pending] = hydrated.pending_finalizations.as_slice() else {
            panic!("expected one pending finalization");
        };
        assert_eq!(pending.key.trial_id(), own.id);
    }
}
