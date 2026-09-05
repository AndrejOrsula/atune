//! Canonical, hydrated study observations.

use super::space_policy::{self, SPACE_POLICY_SCOPE_PREFIX};
use super::{StudyConfig, StudyView};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::pareto::constraint::{CONSTRAINT_BLOB_KIND, CONSTRAINT_STATE, TrialConstraints};
use crate::seed_protocol::{FAN_BLOB_KIND, FAN_STATE, ReplicateFan};
use crate::space::{Open, SpacePolicy};
use crate::storage::{
    OutboxRecord, Scope, SnapshotConsistency, SnapshotRequest, Storage, StorageSnapshot,
};
use crate::telemetry::{Metric, OperationId, Outcome, record};
use crate::trial::FrozenTrial;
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
        Self::from_storage(study, config, snapshot)
    }

    fn from_storage(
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
        let mut constraint_values = BTreeMap::new();
        let mut constraint_arity = None;
        for trial in &trials {
            let Some(blob) = states.get(&CONSTRAINT_STATE.scope(study, trial.id)) else {
                continue;
            };
            let values = CONSTRAINT_STATE.decode::<TrialConstraints>(blob)?.values;
            if !values.is_empty() {
                if let Some(expected) = constraint_arity
                    && values.len() != expected
                {
                    return Err(Error::Conflict(format!(
                        "canonical constraint arity mismatch at {}: expected {expected}, got {}",
                        trial.number,
                        values.len()
                    )));
                }
                constraint_arity = Some(values.len());
            }
            constraint_values.insert(trial.id, values);
        }

        let mut fans = BTreeMap::new();
        for mut trial in trials {
            if let Some(values) = constraint_values.remove(&trial.id) {
                trial.constraints = values;
            }

            if let Some(fan) = decode_fan(&states, study, trial.id, config.directions().len())? {
                trial.replicates.clone_from(&fan.tune);
                fans.insert(trial.id, fan);
            }
            view.upsert(trial);
        }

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

        let mut pending_finalizations: Vec<OutboxRecord> = outboxes
            .into_iter()
            .filter(|record| !record.phase.is_done() && trial_ids.contains(&record.key.trial_id()))
            .collect();
        pending_finalizations.sort_by_key(|record| record.key);

        let as_metric_value = |count: usize| u64::try_from(count).unwrap_or(u64::MAX);
        record(
            Metric::SnapshotTrials,
            Outcome::Ok,
            as_metric_value(view.len()),
            OperationId::NONE,
        );
        record(
            Metric::SnapshotStateEntries,
            Outcome::Ok,
            as_metric_value(state_entry_count),
            OperationId::NONE,
        );
        record(
            Metric::SnapshotPendingOutbox,
            Outcome::Ok,
            as_metric_value(pending_finalizations.len()),
            OperationId::NONE,
        );

        Ok(Self {
            view,
            fans,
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
    #[must_use]
    pub fn pareto_front(&self) -> Vec<&FrozenTrial> {
        self.view.pareto_front()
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
        .with_trial_scopes()
        .with_named_prefix(SPACE_POLICY_SCOPE_PREFIX)
        .with_outbox()
}

fn decode_fan(
    states: &BTreeMap<Scope, crate::storage::StateBlob>,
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
#[allow(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "snapshot tests use exact assertions"
)]
mod tests {
    use super::StudySnapshot;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::storage::{Cursor, Scope, SnapshotConsistency, StateBlob, StorageSnapshot};
    use crate::study::StudyConfig;
    use crate::trial::{FrozenTrial, TrialDelta};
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

        let hydrated = StudySnapshot::from_storage(study, &StudyConfig::new("target"), snapshot)
            .expect("foreign state must not be decoded");
        assert!(hydrated.view().is_empty());
        assert!(hydrated.policies().is_empty());
    }

    #[test]
    fn typed_snapshot_keeps_malformed_objective_width_in_view_but_out_of_ranking() {
        let study = StudyId::new(1);
        let mut trial = FrozenTrial::new(TrialId::new(7), TrialNumber::new(0), study, 0);
        trial.state = crate::trial::TrialState::Complete;
        trial.values = Some(vec![1.0, 2.0]);
        let snapshot = StorageSnapshot::new(
            vec![TrialDelta::new(1, trial.clone())],
            Cursor::new(1),
            BTreeMap::new(),
            Vec::new(),
            SnapshotConsistency::BestEffort,
        );

        let hydrated = StudySnapshot::from_storage(study, &StudyConfig::new("malformed"), snapshot)
            .expect("malformed objective width is a stored observation");
        assert_eq!(hydrated.view().all().next(), Some(&trial));
        assert!(hydrated.best_trial().is_none());
        assert!(hydrated.pareto_front().is_empty());
    }
}
