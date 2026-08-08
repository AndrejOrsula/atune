//! Backend-independent stale-worker fail-over.

use super::{
    Cursor, FailStaleRequest, FinalizationIntent, LeaseObservation, OutboxEffectIntent,
    OutboxEffectKey, OutboxKey, ReplacementOutcome, ReplacementSpec, Storage,
};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, WorkerId};
use crate::telemetry::{Metric, OperationId, Outcome, record};
use crate::trial::{FrozenTrial, TrialDelta, TrialState, TrialTemplate};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// The result of failing over one stale trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FailedOver {
    /// The trial that was found stale and moved to [`TrialState::Failed`].
    pub trial: TrialId,
    /// The worker that owned it, if it was ever recorded.
    pub previous_owner: Option<WorkerId>,
    /// The trial created to retry the same configuration, if the policy's
    /// [`FailoverPolicy::with_requeue`] setting is on.
    pub replacement: Option<TrialId>,
}

/// One sweeper's first sighting of a complete lease observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FailoverProbe {
    observation: LeaseObservation,
    first_seen_millis: u64,
}

/// Stateful stale-owner policy for repeated [`fail_over_stale`] sweeps.
///
/// A policy must be reused across sweeps. Staleness is proved by observing the
/// same complete lease twice, at least `grace_millis` apart on the sweeper's
/// local monotonic clock. Owner and sweeper wall clocks are never compared.
/// This deliberately adds one grace interval after a sweeper first discovers
/// an abandoned lease; a clock-skewed healthy owner cannot be stolen merely
/// because its heartbeat timestamp is far behind another node's clock.
/// The worker is used in the explanatory error, and `requeue` controls whether
/// the failed configuration is created again as a waiting trial.
///
/// ```
/// use atune_core::id::WorkerId;
/// use atune_core::storage::FailoverPolicy;
///
/// let policy = FailoverPolicy::new(60_000, WorkerId::new(7)).with_requeue(true);
/// assert_eq!(policy.grace_millis(), 60_000);
/// assert_eq!(policy.worker(), WorkerId::new(7));
/// assert!(policy.requeue());
/// ```
#[derive(Debug)]
pub struct FailoverPolicy {
    grace_millis: u64,
    worker: WorkerId,
    requeue: bool,
    probes: Mutex<BTreeMap<(StudyId, TrialId), FailoverProbe>>,
}

impl FailoverPolicy {
    /// Creates a policy with requeueing disabled.
    #[must_use]
    pub fn new(grace_millis: u64, worker: WorkerId) -> Self {
        Self {
            grace_millis,
            worker,
            requeue: false,
            probes: Mutex::new(BTreeMap::new()),
        }
    }

    /// Sets whether successfully failed-over configurations are re-enqueued.
    #[must_use]
    pub fn with_requeue(mut self, requeue: bool) -> Self {
        self.requeue = requeue;
        self
    }

    /// Returns the heartbeat grace period in milliseconds.
    #[must_use]
    pub const fn grace_millis(&self) -> u64 {
        self.grace_millis
    }

    /// Returns the worker identity written into fail-over messages.
    #[must_use]
    pub const fn worker(&self) -> WorkerId {
        self.worker
    }

    /// Returns whether failed-over configurations are re-enqueued.
    #[must_use]
    pub const fn requeue(&self) -> bool {
        self.requeue
    }

    fn retain_candidates(&self, study: StudyId, candidates: &BTreeSet<TrialId>) -> Result<()> {
        self.probes
            .lock()
            .map_err(|_| Error::Storage("stale-failover probe lock poisoned".into()))?
            .retain(|(probe_study, trial), _| *probe_study != study || candidates.contains(trial));
        Ok(())
    }

    fn proves_stale(
        &self,
        study: StudyId,
        observation: LeaseObservation,
        observed_at_millis: u64,
    ) -> Result<bool> {
        let key = (study, observation.trial_id());
        let mut probes = self
            .probes
            .lock()
            .map_err(|_| Error::Storage("stale-failover probe lock poisoned".into()))?;
        let Some(probe) = probes.get_mut(&key) else {
            probes.insert(
                key,
                FailoverProbe {
                    observation,
                    first_seen_millis: observed_at_millis,
                },
            );
            return Ok(false);
        };
        if probe.observation != observation || observed_at_millis < probe.first_seen_millis {
            *probe = FailoverProbe {
                observation,
                first_seen_millis: observed_at_millis,
            };
            return Ok(false);
        }
        Ok(observed_at_millis.saturating_sub(probe.first_seen_millis) >= self.grace_millis)
    }

    fn clear_probe(&self, study: StudyId, trial: TrialId) -> Result<()> {
        self.probes
            .lock()
            .map_err(|_| Error::Storage("stale-failover probe lock poisoned".into()))?
            .remove(&(study, trial));
        Ok(())
    }
}

/// Fails over every running trial of `study` whose lease remains unchanged.
///
/// A full sync enumerates candidates. The atomic lifecycle capability supplies
/// a complete lease observation and commits a durable finalization intent.
/// Raw CRUD is deliberately not emulated here: it cannot atomically couple the
/// stale-owner check, terminal transition, and retry intent.
///
/// Reuse `policy` across calls and supply a monotonic, process-local
/// `now_millis`. The first unchanged observation starts the grace interval; a
/// later call may fail the trial only after that interval. Heartbeat wall-clock
/// values are diagnostic data and are never compared across nodes.
///
/// Two callers may inspect the same stale trial, but `fail_stale` compares the
/// observed state, owner, epoch, heartbeat timestamp, and heartbeat sequence
/// atomically. Exactly one can win; a renewal or terminal commit wins intact.
///
/// # Errors
///
/// [`Error::NotFound`] if the study does not exist; [`Error::Storage`] on a
/// backend fault.
#[allow(
    clippy::too_many_lines,
    reason = "preflight, durable recovery, and conditional commit stay together to make the zero-partial-write ordering auditable"
)]
pub fn fail_over_stale(
    storage: &dyn Storage,
    study: StudyId,
    now_millis: u64,
    policy: &FailoverPolicy,
) -> Result<Vec<FailedOver>> {
    let lifecycle = storage.trial_lifecycle().ok_or_else(|| {
        Error::Unsupported("stale failover requires TrialLifecycleStorage".into())
    })?;
    let grace = policy.grace_millis();
    // Enumerate through the trait, not through journal internals. Coalesce the
    // full sync because a conforming backend may expose historical mutations.
    let (deltas, _) = storage.sync(study, Cursor::BEGIN)?;
    let snapshots: Vec<FrozenTrial> = latest_snapshots(deltas)
        .into_iter()
        .filter(|trial| trial.state == TrialState::Running)
        .collect();

    // Preflight every current running candidate before replaying an outbox or
    // committing any stale failure. A mixed legacy/lifecycle study is an
    // all-or-nothing refusal, independent of trial ordering.
    let mut candidates = Vec::with_capacity(snapshots.len());
    for snapshot in snapshots {
        let trial = storage.get_trial(snapshot.id)?;
        if trial.state != TrialState::Running {
            continue;
        }
        let observation = lifecycle.observe(trial.id).map_err(|error| match error {
            Error::Unsupported(_) => Error::Unsupported(
                "stale failover refuses a raw trial without lifecycle ownership metadata".into(),
            ),
            other => other,
        })?;
        if observation.state() != TrialState::Running {
            continue;
        }
        if observation.owner().is_none() {
            return Err(Error::Unsupported(
                "stale failover refuses a raw trial without lifecycle ownership metadata".into(),
            ));
        }
        candidates.push((trial, observation));
    }
    let candidate_ids = candidates
        .iter()
        .map(|(trial, _)| trial.id)
        .collect::<BTreeSet<_>>();
    policy.retain_candidates(study, &candidate_ids)?;

    // Recover a replacement whose earlier sweep committed stale failure and
    // intent but lost the backend response before/while creating the child.
    // This comes after preflight so a raw running trial cannot turn recovery
    // into an otherwise surprising partial write.
    for record in lifecycle.list_outbox()? {
        if storage.get_trial(record.key.trial_id())?.study != study {
            continue;
        }
        for effect in &record.intent.effects {
            if matches!(&effect.effect, super::OutboxEffect::CreateReplacement(_)) {
                lifecycle.create_replacement(effect.key(record.key))?;
            }
        }
    }

    let mut failed = Vec::new();
    for (trial, observation) in candidates {
        if !policy.proves_stale(study, observation, now_millis)? {
            continue;
        }
        let last = observation
            .heartbeat_millis()
            .unwrap_or(trial.created_at_millis);
        let message = format!(
            "failed over by {}: lease unchanged for {grace} ms (last reported heartbeat {last} ms)",
            policy.worker()
        );
        let replacement_spec = policy.requeue().then(|| {
            ReplacementSpec::new(
                TrialTemplate::fixed(trial.params.clone()),
                trial.retries.saturating_add(1),
                Some(trial.id),
            )
        });
        let mut intent = FinalizationIntent::new();
        if let Some(spec) = replacement_spec.clone() {
            intent = intent.with_effect(OutboxEffectIntent::replacement(0, spec));
        }
        // Both outcomes are recorded. Losing the adjudication is the *normal*
        // case under concurrency — the trial was alive after all, or another
        // sweep won it — and a series that only counts the wins cannot show an
        // operator that failover is thrashing.
        if !lifecycle.fail_stale(
            FailStaleRequest::new(observation, now_millis, grace, message).with_intent(intent),
        )? {
            record(
                Metric::FailoverOutcome,
                Outcome::Lost,
                observation.epoch(),
                OperationId::NONE,
            );
            policy.clear_probe(study, trial.id)?;
            continue;
        }
        record(
            Metric::FailoverOutcome,
            Outcome::Ok,
            observation.epoch(),
            OperationId::NONE,
        );
        policy.clear_probe(study, trial.id)?;
        let previous_owner = observation.owner().ok_or_else(|| {
            Error::Storage(format!(
                "stale trial {} has no owner in its observation",
                trial.id
            ))
        })?;
        let key = OutboxKey::new(trial.id, previous_owner, observation.epoch());
        let replacement = match replacement_spec {
            Some(_) => match lifecycle.create_replacement(OutboxEffectKey::new(key, 0))? {
                ReplacementOutcome::Created(reservation)
                | ReplacementOutcome::AlreadyCreated(reservation) => Some(reservation.trial_id()),
                ReplacementOutcome::Exhausted => None,
            },
            None => None,
        };
        tracing::warn!(
            target: "atune_core::storage",
            study_id = study.get(),
            trial_id = trial.id.get(),
            previous_worker_id = previous_owner.get(),
            replacement_trial_id = ?replacement.map(TrialId::get),
            requeued = replacement.is_some(),
            event = "stale_trial_failed_over",
            "stale trial failed over"
        );
        failed.push(FailedOver {
            trial: trial.id,
            previous_owner: Some(previous_owner),
            replacement,
        });
    }
    Ok(failed)
}

/// Coalesces a full sync defensively, keeping the newest snapshot per trial.
///
/// First-party backends already return at most one outstanding snapshot per
/// trial. The public `Storage` contract also permits a backend to expose each
/// historical mutation, so policy code must not mistake an older `Running`
/// snapshot for the trial's current state.
fn latest_snapshots(deltas: Vec<TrialDelta>) -> Vec<FrozenTrial> {
    let mut latest = BTreeMap::<TrialId, (u64, FrozenTrial)>::new();
    for delta in deltas {
        let replace = latest
            .get(&delta.trial.id)
            .is_none_or(|(sequence, _)| delta.seq > *sequence);
        if replace {
            latest.insert(delta.trial.id, (delta.seq, delta.trial));
        }
    }
    latest.into_values().map(|(_, snapshot)| snapshot).collect()
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests may panic"
)]
mod tests {
    use super::{FailoverPolicy, fail_over_stale, latest_snapshots};
    use crate::id::WorkerId;
    use crate::space::{Assignment, ParamValue};
    use crate::storage::{
        ClaimRequest, ClaimTarget, FailStaleRequest, FinalizationIntent, MemStorage,
        OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPhase, RenewRequest, ReplacementSpec,
        ReservationOutcome, ReserveAndCreateRequest, Storage, TrialOwnerToken,
    };
    use crate::study::StudyConfig;
    use crate::trial::{TrialDelta, TrialState, TrialTemplate};

    fn running(
        storage: &MemStorage,
        study: crate::id::StudyId,
        template: Option<TrialTemplate>,
        worker: WorkerId,
        heartbeat: u64,
    ) -> crate::id::TrialId {
        let lifecycle = storage.trial_lifecycle().unwrap();
        let mut request = ReserveAndCreateRequest::new(study, None);
        if let Some(template) = template {
            request = request.with_template(template);
        }
        let ReservationOutcome::Created(reservation) =
            lifecycle.reserve_and_create_if_budget(request).unwrap()
        else {
            panic!("unbounded lifecycle reservation exhausted")
        };
        lifecycle
            .claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                worker,
                heartbeat,
            ))
            .unwrap();
        reservation.trial_id()
    }

    #[test]
    fn historical_sync_deltas_keep_only_the_latest_trial_snapshot() {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("history")).unwrap();
        let trial = storage.create_trial(study, None).unwrap();
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        let stale = storage.get_trial(trial.id).unwrap();
        storage.heartbeat(trial.id, 1_900).unwrap();
        let fresh = storage.get_trial(trial.id).unwrap();

        let snapshots =
            latest_snapshots(vec![TrialDelta::new(1, stale), TrialDelta::new(2, fresh)]);
        assert_eq!(snapshots.len(), 1);
        assert_eq!(snapshots[0].heartbeat_millis, Some(1_900));
    }

    #[test]
    fn failover_requires_one_unchanged_observation_for_the_full_grace() {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("failover")).unwrap();
        let trial = running(&storage, study, None, WorkerId::new(4), 1_000);

        let policy = FailoverPolicy::new(1_000, WorkerId::new(7));
        let backend: &dyn Storage = &storage;
        assert!(
            fail_over_stale(backend, study, 1_000, &policy)
                .unwrap()
                .is_empty()
        );
        assert!(
            fail_over_stale(backend, study, 1_999, &policy)
                .unwrap()
                .is_empty()
        );

        let failed = fail_over_stale(backend, study, 2_000, &policy).unwrap();
        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0].trial, trial);
        assert_eq!(failed[0].previous_owner, Some(WorkerId::new(4)));
        assert_eq!(failed[0].replacement, None);
        let frozen = storage.get_trial(trial).unwrap();
        assert_eq!(frozen.state, TrialState::Failed);
        assert!(
            frozen
                .error
                .as_deref()
                .is_some_and(|message| message.contains("worker#7"))
        );
    }

    #[test]
    fn raw_running_trials_are_refused_without_partial_failover_writes() {
        let storage = MemStorage::new();
        let study = storage
            .create_study(StudyConfig::new("legacy-raw"))
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        assert!(
            storage
                .try_transition(trial, TrialState::Waiting, TrialState::Running)
                .unwrap()
        );

        let error = fail_over_stale(
            &storage,
            study,
            10_000,
            &FailoverPolicy::new(1, WorkerId::new(7)).with_requeue(true),
        )
        .unwrap_err();
        assert!(matches!(error, crate::error::Error::Unsupported(_)));
        let frozen = storage.get_trial(trial).unwrap();
        assert_eq!(frozen.state, TrialState::Running);
        assert_eq!(frozen.error, None);
        assert_eq!(
            storage
                .sync(study, crate::storage::Cursor::BEGIN)
                .unwrap()
                .0
                .len(),
            1,
            "fail-closed refusal creates no replacement or partial error write"
        );
    }

    #[test]
    fn a_later_raw_candidate_cannot_leave_an_earlier_managed_trial_failed() {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("mixed")).unwrap();
        let managed = running(&storage, study, None, WorkerId::new(4), 0);
        let policy = FailoverPolicy::new(1, WorkerId::new(7)).with_requeue(true);
        assert!(
            fail_over_stale(&storage, study, 0, &policy)
                .unwrap()
                .is_empty(),
            "first sweep only records the managed lease proof"
        );

        let pending = running(&storage, study, None, WorkerId::new(5), 0);
        let pending_observation = storage.trial_lifecycle().unwrap().observe(pending).unwrap();
        assert!(
            storage
                .trial_lifecycle()
                .unwrap()
                .fail_stale(
                    FailStaleRequest::new(pending_observation, 0, 1, "pending replacement")
                        .with_intent(FinalizationIntent::new().with_effect(
                            OutboxEffectIntent::replacement(
                                0,
                                ReplacementSpec::new(TrialTemplate::default(), 1, Some(pending)),
                            ),
                        )),
                )
                .unwrap()
        );

        let raw = storage.create_trial(study, None).unwrap().id;
        assert!(
            storage
                .try_transition(raw, TrialState::Waiting, TrialState::Running)
                .unwrap()
        );
        let error = fail_over_stale(&storage, study, 1, &policy).unwrap_err();
        assert!(matches!(error, crate::error::Error::Unsupported(_)));
        assert_eq!(
            storage.get_trial(managed).unwrap().state,
            TrialState::Running
        );
        assert_eq!(
            storage.get_trial(pending).unwrap().state,
            TrialState::Failed
        );
        assert_eq!(storage.get_trial(raw).unwrap().state, TrialState::Running);
        let outboxes = storage.trial_lifecycle().unwrap().list_outbox().unwrap();
        assert_eq!(outboxes.len(), 1);
        assert!(outboxes[0].completed_effects.is_empty());
        assert_eq!(
            storage
                .sync(study, crate::storage::Cursor::BEGIN)
                .unwrap()
                .0
                .len(),
            3,
            "preflight refusal creates neither terminal nor replacement deltas"
        );
    }

    #[test]
    fn sweeper_proof_is_independent_of_owner_wall_clock_skew() {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("skew")).unwrap();
        let healthy_worker = WorkerId::new(4);
        let healthy = running(&storage, study, None, healthy_worker, 0);
        let abandoned = running(&storage, study, None, WorkerId::new(5), u64::MAX - 1);
        let lifecycle = storage.trial_lifecycle().unwrap();
        let healthy_observation = lifecycle.observe(healthy).unwrap();
        let healthy_token =
            TrialOwnerToken::from_parts(healthy, healthy_worker, healthy_observation.epoch());
        let policy = FailoverPolicy::new(10, WorkerId::new(7));

        assert!(
            fail_over_stale(&storage, study, 1_000, &policy)
                .unwrap()
                .is_empty()
        );
        lifecycle
            .renew(RenewRequest::new(healthy_token, 1))
            .unwrap();
        let failed = fail_over_stale(&storage, study, 1_010, &policy).unwrap();

        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0].trial, abandoned);
        assert_eq!(
            storage.get_trial(healthy).unwrap().state,
            TrialState::Running
        );
        assert_eq!(
            storage.get_trial(abandoned).unwrap().state,
            TrialState::Failed
        );
    }

    #[test]
    fn requeue_preserves_parameters_and_is_idempotent() {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("failover")).unwrap();
        let mut params = Assignment::new();
        params.insert("lr", ParamValue::F64(0.25));
        let trial = running(
            &storage,
            study,
            Some(TrialTemplate::fixed(params)),
            WorkerId::new(2),
            0,
        );
        let observation = storage.trial_lifecycle().unwrap().observe(trial).unwrap();

        let policy = FailoverPolicy::new(1_000, WorkerId::new(3)).with_requeue(true);
        assert!(
            fail_over_stale(&storage, study, 0, &policy)
                .unwrap()
                .is_empty()
        );
        let failed = fail_over_stale(&storage, study, 1_000, &policy).unwrap();
        assert_eq!(failed.len(), 1);
        let replacement = failed[0].replacement.expect("a replacement trial");
        assert_eq!(
            storage.get_trial(replacement).unwrap().params.get("lr"),
            Some(&ParamValue::F64(0.25))
        );
        assert_eq!(
            storage.get_trial(replacement).unwrap().state,
            TrialState::Waiting
        );
        let key = OutboxKey::new(
            trial,
            observation.owner().expect("running trial owner"),
            observation.epoch(),
        );
        let outbox = storage
            .trial_lifecycle()
            .unwrap()
            .get_outbox(key)
            .unwrap()
            .expect("stale failure outbox");
        assert_eq!(outbox.phase, OutboxPhase::Initial);
        assert_eq!(outbox.intent.effects.len(), 1);
        assert!(
            outbox
                .completed_effects
                .contains(&OutboxEffectKey::new(key, 0))
        );
        assert!(
            fail_over_stale(&storage, study, 2_000, &policy)
                .unwrap()
                .is_empty()
        );
    }
}
