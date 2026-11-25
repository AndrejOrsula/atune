//! Backend-independent stale-worker fail-over.

use super::{
    Cursor, FailStaleRequest, FinalizationIntent, LeaseObservation, OutboxCursor, OutboxEffect,
    OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPage, OutboxPageItem, OutboxPageRequest,
    OutboxRecord, ReplacementOutcome, ReplacementSpec, Storage, TrialLifecycleStorage,
};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, WorkerId};
use crate::telemetry::{self, Metric, OperationId, Outcome};
use crate::trial::{FrozenTrial, TrialDelta, TrialState, TrialTemplate};
use core::borrow::Borrow;
#[cfg(test)]
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// The result of failing over one stale trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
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
/// A zero grace permits fail-over on the next sweep after that first
/// observation; it deliberately accepts the risk that a live worker's renewal
/// is delayed. The system runtime attempts renewal every second, but this is
/// not a timing guarantee: choose a grace longer than that cadence with margin
/// for scheduling and backend I/O. A shorter grace can expire live work.
/// The worker is used in the explanatory error, and `requeue` controls whether
/// the failed configuration is created again as a waiting trial.
///
/// A sweeper that holds exclusive ownership of the study by some external
/// means — a lock file, a job scheduler's single-instance guarantee — can opt
/// out of the second observation with
/// [`with_exclusive_owner`](FailoverPolicy::with_exclusive_owner): no other
/// live worker can hold a lease then, so every running trial it observes is
/// stale and is reclaimed on the first sweep.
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
    exclusive_owner: bool,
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
            exclusive_owner: false,
            probes: Mutex::new(BTreeMap::new()),
        }
    }

    /// Declares that the sweeper exclusively owns the study, so one complete
    /// lease observation proves a running trial stale and the grace interval
    /// is not waited out.
    ///
    /// Only set this while holding an exclusive lock that every worker of the
    /// study also takes: the policy trusts the claim and fails over a healthy
    /// owner's trial if it is false. The commit still compares the observed
    /// lease atomically, so a renewal or terminal write between observation
    /// and commit wins intact. The default (`false`) keeps the two-observation
    /// rule.
    #[must_use]
    pub const fn with_exclusive_owner(mut self, exclusive: bool) -> Self {
        self.exclusive_owner = exclusive;
        self
    }

    /// Returns whether the sweeper declared exclusive ownership.
    #[must_use]
    pub const fn exclusive_owner(&self) -> bool {
        self.exclusive_owner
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
        if self.exclusive_owner {
            return Ok(true);
        }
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
/// later call may fail the trial only after that interval, unless the policy
/// declares [exclusive ownership](FailoverPolicy::with_exclusive_owner). Heartbeat wall-clock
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
pub fn fail_over_stale(
    storage: &dyn Storage,
    study: StudyId,
    now_millis: u64,
    policy: &FailoverPolicy,
) -> Result<Vec<FailedOver>> {
    let lifecycle = storage.trial_lifecycle().ok_or_else(|| {
        Error::Unsupported("stale failover requires TrialLifecycleStorage".into())
    })?;
    // Enumerate through the trait, not through journal internals. Coalesce the
    // full sync because a conforming backend may expose historical mutations.
    let deltas = storage.sync(study, Cursor::BEGIN)?.deltas;
    let terminal_sequences = latest_terminal_sequences(&deltas);
    let candidates = preflight_failover_candidates(storage, lifecycle, latest_snapshots(deltas))?;
    // Recover a replacement whose earlier sweep committed stale failure and
    // intent but lost the backend response before/while creating the child.
    // This comes after preflight so a raw running trial cannot turn recovery
    // into an otherwise surprising partial write. Page traversal itself is
    // read-only; defer every effect until the complete history has been
    // validated so a malformed later page cannot leave an earlier replacement
    // created.
    let effects = collect_recovery_effects(storage, lifecycle, study, &terminal_sequences)?;
    policy.retain_candidates(
        study,
        &candidates.iter().map(|(trial, _)| trial.id).collect(),
    )?;
    replay_recovery_effects(storage, lifecycle, study, effects)?;
    fail_stale_candidates(lifecycle, policy, study, now_millis, candidates)
}

fn preflight_failover_candidates(
    storage: &dyn Storage,
    lifecycle: &dyn TrialLifecycleStorage,
    snapshots: Vec<FrozenTrial>,
) -> Result<Vec<(FrozenTrial, LeaseObservation)>> {
    // Preflight every current running candidate before replaying an outbox or
    // committing any stale failure. A mixed legacy/lifecycle study is an
    // all-or-nothing refusal, independent of trial ordering.
    let mut candidates = Vec::with_capacity(snapshots.len());
    for snapshot in snapshots
        .into_iter()
        .filter(|trial| trial.state == TrialState::Running)
    {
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
    Ok(candidates)
}

fn replay_recovery_effects(
    storage: &dyn Storage,
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    effects: BTreeSet<OutboxEffectKey>,
) -> Result<()> {
    // Re-read every selected key immediately before replay. The page payload
    // is only a traversal snapshot; phase/effect updates may have happened
    // while later pages were being read. The lifecycle operation is itself
    // idempotent, so completed effects from a Done record remain safe to
    // revisit and are not silently dropped.
    let mut replay = Vec::with_capacity(effects.len());
    for effect in effects {
        let key = effect.outbox();
        let record = lifecycle.get_outbox(key)?.ok_or_else(|| {
            Error::Conflict(format!(
                "outbox {}:{} disappeared before recovery",
                key.trial_id(),
                key.epoch()
            ))
        })?;
        if !validate_recovery_record(storage, study, key, &record)?.contains(&effect) {
            return Err(Error::Conflict(format!(
                "outbox effect {}:{} disappeared or changed before recovery",
                key.trial_id(),
                effect.effect_id()
            )));
        }
        replay.push(effect);
    }
    // Only after every selected key has been reread and validated may recovery
    // execute the idempotent effects. A late missing or changed key therefore
    // cannot leave an earlier key replayed.
    for effect in replay {
        lifecycle.create_replacement(effect)?;
    }
    Ok(())
}

fn fail_stale_candidates(
    lifecycle: &dyn TrialLifecycleStorage,
    policy: &FailoverPolicy,
    study: StudyId,
    now_millis: u64,
    candidates: Vec<(FrozenTrial, LeaseObservation)>,
) -> Result<Vec<FailedOver>> {
    let mut failed = Vec::new();
    for (trial, observation) in candidates {
        if policy.proves_stale(study, observation, now_millis)?
            && let Some(result) =
                fail_stale_candidate(lifecycle, policy, study, now_millis, &trial, &observation)?
        {
            failed.push(result);
        }
    }
    Ok(failed)
}

fn fail_stale_candidate(
    lifecycle: &dyn TrialLifecycleStorage,
    policy: &FailoverPolicy,
    study: StudyId,
    now_millis: u64,
    trial: &FrozenTrial,
    observation: &LeaseObservation,
) -> Result<Option<FailedOver>> {
    let grace = policy.grace_millis();
    let last = observation
        .heartbeat_millis()
        .unwrap_or(trial.created_at_millis);
    let message = format!(
        "failed over by {}: lease unchanged for {grace} ms (last reported heartbeat {last} ms)",
        policy.worker()
    );
    let requeue = policy.requeue();
    let previous_owner = observation.owner().ok_or_else(|| {
        Error::Storage(format!(
            "stale trial {} has no owner in its observation",
            trial.id
        ))
    })?;
    let intent = failover_intent(trial, requeue);
    let request =
        FailStaleRequest::new(*observation, now_millis, grace, message).with_intent(intent);
    // Both outcomes are recorded. Losing the adjudication is the *normal*
    // case under concurrency — the trial was alive after all, or another
    // sweep won it — and a series that only counts the wins cannot show an
    // operator that failover is thrashing.
    if !lifecycle.fail_stale(request)? {
        // Losing adjudication is normal under concurrency; retain its outcome
        // and clear the probe before trying the next candidate.
        telemetry::record(
            Metric::FailoverOutcome,
            Outcome::Lost,
            observation.epoch(),
            OperationId::NONE,
        );
        policy.clear_probe(study, trial.id)?;
        return Ok(None);
    }
    telemetry::record(
        Metric::FailoverOutcome,
        Outcome::Ok,
        observation.epoch(),
        OperationId::NONE,
    );
    // The trial is failed from here on, so it is logged before this sweep
    // can stop: an error below or on a later trial loses only the
    // caller's report, never the record of a committed fail-over.
    // The durable outbox creates a replacement the error left uncreated
    // on the next sweep.
    let finished = finish_fail_over(
        lifecycle,
        policy,
        study,
        trial,
        previous_owner,
        *observation,
        requeue,
    );
    // The trial is failed from here on, so log it before this sweep can stop:
    // an error below or on a later trial loses only the caller's report, never
    // the record of a committed fail-over. The durable outbox creates a
    // replacement the error left uncreated on the next sweep.
    log_failover_finish(study, trial.id, previous_owner, &finished);
    Ok(Some(FailedOver {
        trial: trial.id,
        previous_owner: Some(previous_owner),
        replacement: finished?,
    }))
}

fn failover_intent(trial: &FrozenTrial, requeue: bool) -> FinalizationIntent {
    if !requeue {
        return FinalizationIntent::new();
    }
    FinalizationIntent::new().with_effect(OutboxEffectIntent::new_with_replacement(
        0,
        ReplacementSpec::new(
            TrialTemplate::new_with_fixed_params(trial.params.clone()),
            trial.retries.saturating_add(1),
            Some(trial.id),
        ),
    ))
}

fn log_failover_finish(
    study: StudyId,
    trial: TrialId,
    previous_owner: WorkerId,
    finished: &Result<Option<TrialId>>,
) {
    match finished {
        Ok(replacement) => tracing::warn!(
            target: "atune_core::storage", study_id = study.get(), trial_id = trial.get(),
            previous_worker_id = previous_owner.get(), replacement_trial_id = ?replacement.map(TrialId::get),
            requeued = replacement.is_some(), event = "stale_trial_failed_over", "stale trial failed over"
        ),
        // Whether a replacement exists is unknown here: a backend may
        // have created it before reporting the error.
        Err(error) => tracing::warn!(
            target: "atune_core::storage", study_id = study.get(), trial_id = trial.get(),
            previous_worker_id = previous_owner.get(), error = %error,
            event = "stale_trial_failed_over", "stale trial failed over; the sweep stopped after its commit"
        ),
    }
}

#[cfg(test)]
std::thread_local! { static FAIL_REPLACEMENT_OF: Cell<Option<TrialId>> = const { Cell::new(None) }; }

/// The steps after `trial`'s stale failure committed: forget its probe and
/// create its replacement when `requeue` is on.
fn finish_fail_over(
    lifecycle: &dyn TrialLifecycleStorage,
    policy: &FailoverPolicy,
    study: StudyId,
    trial: &FrozenTrial,
    previous_owner: WorkerId,
    observation: LeaseObservation,
    requeue: bool,
) -> Result<Option<TrialId>> {
    policy.clear_probe(study, trial.id)?;
    if !requeue {
        return Ok(None);
    }
    #[cfg(test)]
    if FAIL_REPLACEMENT_OF.with(Cell::get) == Some(trial.id) {
        return Err(Error::Storage(
            "injected: create_replacement faulted".into(),
        ));
    }
    let key = OutboxKey::new(trial.id, previous_owner, observation.epoch());
    // Whether a replacement exists is unknown here: a backend may have
    // created it before reporting the error.
    let replacement = match lifecycle.create_replacement(OutboxEffectKey::new(key, 0))? {
        ReplacementOutcome::Created(reservation)
        | ReplacementOutcome::AlreadyCreated(reservation) => Some(reservation.trial_id()),
        ReplacementOutcome::Exhausted => None,
    };
    Ok(replacement)
}

/// Reads all study outbox pages into a compact set of replacement effect keys.
///
/// Recovery must not use the legacy whole-history listing: that would defeat
/// the bounded backend seam and could make a large history unserviceable. The
/// records themselves are inspected while each page is live, but only stable
/// effect identities survive the read so replay still happens after the full
/// preflight. Done records and already-completed effects are retained in the
/// keyset; the lifecycle operation is idempotent and this preserves the legacy
/// recovery behavior for a response lost after effect completion.
fn collect_recovery_effects(
    storage: &dyn Storage,
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    terminal_sequences: &BTreeMap<TrialId, u64>,
) -> Result<BTreeSet<OutboxEffectKey>> {
    let mut request = OutboxPageRequest::new_with_defaults(study);
    let mut expected_horizon = None;
    let mut previous = None;
    let mut seen_keys = BTreeSet::new();
    let mut effects = BTreeSet::new();

    loop {
        let page = lifecycle.list_outbox_page(request.clone())?;
        check_page_header(&page, &request, &mut expected_horizon)?;
        let page_last = collect_page_items(
            storage,
            study,
            &page,
            terminal_sequences,
            &mut previous,
            &mut seen_keys,
            &mut effects,
        )?;
        match next_outbox_request(&page, page_last, &request, study)? {
            Some(next) => request = OutboxPageRequest::new_with_defaults(study).with_after(next),
            None => break,
        }
    }
    Ok(effects)
}

fn check_page_header(
    page: &OutboxPage,
    request: &OutboxPageRequest,
    expected_horizon: &mut Option<u64>,
) -> Result<()> {
    if let Some(horizon) = *expected_horizon {
        if page.horizon != horizon {
            return Err(Error::Conflict(
                "outbox page horizon changed during failover traversal".into(),
            ));
        }
    } else {
        *expected_horizon = Some(page.horizon);
    }
    if page.items.is_empty() && request.after().is_some() {
        return Err(Error::Conflict(
            "outbox page continuation returned an empty page".into(),
        ));
    }
    Ok(())
}

fn collect_page_items(
    storage: &dyn Storage,
    study: StudyId,
    page: &OutboxPage,
    terminal_sequences: &BTreeMap<TrialId, u64>,
    previous: &mut Option<(u64, OutboxKey)>,
    seen_keys: &mut BTreeSet<OutboxKey>,
    effects: &mut BTreeSet<OutboxEffectKey>,
) -> Result<Option<OutboxCursor>> {
    let mut last = None;
    for item in &page.items {
        validate_page_item(
            study,
            page.horizon,
            item,
            terminal_sequences,
            *previous,
            seen_keys,
        )?;
        *previous = Some((item.cursor.position(), item.cursor.key()));
        last = Some(item.cursor);
        // Validate and scope the complete record before any replay. The
        // backend page is study-scoped, but retaining the old list API's
        // foreign-study filtering keeps a compatible custom backend from
        // leaking another study into this failover.
        effects.extend(validate_recovery_record(
            storage,
            study,
            item.record.key,
            &item.record,
        )?);
    }
    Ok(last)
}

fn validate_page_item(
    study: StudyId,
    horizon: u64,
    item: &OutboxPageItem,
    terminal_sequences: &BTreeMap<TrialId, u64>,
    previous: Option<(u64, OutboxKey)>,
    seen_keys: &mut BTreeSet<OutboxKey>,
) -> Result<()> {
    let cursor = item.cursor;
    if cursor.study() != study {
        return Err(Error::Conflict(
            "outbox page returned a cursor for another study".into(),
        ));
    }
    if cursor.horizon() != horizon {
        return Err(Error::Conflict(
            "outbox page item cursor has an incompatible horizon".into(),
        ));
    }
    if cursor.key() != item.record.key {
        return Err(Error::Conflict(
            "outbox page item cursor does not match its record key".into(),
        ));
    }
    if cursor.position() > horizon {
        return Err(Error::Conflict(
            "outbox page item cursor is beyond its history horizon".into(),
        ));
    }
    if terminal_sequences
        .get(&cursor.key().trial_id())
        .is_some_and(|sequence| cursor.position() != *sequence)
    {
        return Err(Error::Conflict(
            "outbox page item cursor has an incompatible terminal sequence".into(),
        ));
    }
    if !seen_keys.insert(item.record.key) {
        return Err(Error::Conflict(
            "outbox page traversal returned a duplicate record".into(),
        ));
    }
    if previous.is_some_and(|previous| (cursor.position(), cursor.key()) <= previous) {
        return Err(Error::Conflict(
            "outbox page traversal did not advance in terminal order".into(),
        ));
    }
    Ok(())
}

fn next_outbox_request(
    page: &OutboxPage,
    last: Option<OutboxCursor>,
    request: &OutboxPageRequest,
    study: StudyId,
) -> Result<Option<OutboxCursor>> {
    match (page.more, page.next, last) {
        (false, None, _) => Ok(None),
        (false, Some(_), _) => Err(Error::Conflict(
            "outbox page supplied a continuation after the final page".into(),
        )),
        (true, None, _) => Err(Error::Conflict(
            "outbox page marked more data without a continuation".into(),
        )),
        (true, Some(_), None) => Err(Error::Conflict(
            "outbox page marked more data without an item".into(),
        )),
        (true, Some(next), Some(last)) => {
            validate_next_cursor(page, last, next, request, study)?;
            Ok(Some(next))
        }
    }
}

fn validate_next_cursor(
    page: &OutboxPage,
    last: OutboxCursor,
    next: OutboxCursor,
    request: &OutboxPageRequest,
    study: StudyId,
) -> Result<()> {
    if next != last || next.study() != study || next.horizon() != page.horizon {
        return Err(Error::Conflict(
            "outbox page continuation does not follow its final item".into(),
        ));
    }
    if next.position() > page.horizon {
        return Err(Error::Conflict(
            "outbox page continuation is beyond its history horizon".into(),
        ));
    }
    if request
        .after()
        .is_some_and(|after| (next.position(), next.key()) <= (after.position(), after.key()))
    {
        return Err(Error::Conflict(
            "outbox page continuation did not advance".into(),
        ));
    }
    Ok(())
}

/// Validates one page/re-read payload and returns its replacement effects when
/// its source trial belongs to the requested study.
fn validate_recovery_record(
    storage: &dyn Storage,
    study: StudyId,
    key: OutboxKey,
    record: &OutboxRecord,
) -> Result<BTreeSet<OutboxEffectKey>> {
    // Validate and scope the complete record before any replay. The backend
    // page is study-scoped, but retaining the old list API's foreign-study
    // filtering keeps a compatible custom backend from leaking another study
    // into this failover.
    if record.key != key {
        return Err(Error::Conflict(
            "outbox recovery record key does not match its requested key".into(),
        ));
    }
    let trial = storage.get_trial(key.trial_id())?;
    // Preserve the legacy failover scope filter even if a compatible page
    // adapter accidentally includes another study's record. Its payload is
    // not part of this traversal and must not affect this study's recovery.
    if trial.study != study {
        return Ok(BTreeSet::new());
    }
    if !trial.state.is_finished() {
        return Err(Error::Conflict(format!(
            "outbox {}:{} belongs to nonterminal trial {}",
            key.trial_id(),
            key.epoch(),
            key.trial_id()
        )));
    }
    collect_record_effects(key, record)
}

fn collect_record_effects(
    key: OutboxKey,
    record: &OutboxRecord,
) -> Result<BTreeSet<OutboxEffectKey>> {
    let mut effect_ids = BTreeSet::new();
    let mut effects = BTreeSet::new();
    for effect in &record.intent.effects {
        if !effect_ids.insert(effect.id) {
            return Err(Error::Conflict(
                "outbox recovery record contains a duplicate effect id".into(),
            ));
        }
        if matches!(&effect.effect, OutboxEffect::CreateReplacement(_)) {
            effects.insert(effect.key(key));
        }
    }
    validate_completed_effects(key, record, &effect_ids)?;
    Ok(effects)
}

fn validate_completed_effects(
    key: OutboxKey,
    record: &OutboxRecord,
    effect_ids: &BTreeSet<u32>,
) -> Result<()> {
    for completed in &record.completed_effects {
        if completed.outbox() != key || !effect_ids.contains(&completed.effect_id()) {
            return Err(Error::Conflict(
                "outbox recovery record contains an unknown completed effect".into(),
            ));
        }
    }
    Ok(())
}

/// Coalesces a full sync defensively, keeping the newest snapshot per trial.
///
/// First-party backends already return at most one outstanding snapshot per
/// trial. The public `Storage` contract also permits a backend to expose each
/// historical mutation, so policy code must not mistake an older `Running`
/// snapshot for the trial's current state.
fn latest_snapshots(deltas: Vec<TrialDelta>) -> Vec<FrozenTrial> {
    newest_per_trial(deltas)
        .into_values()
        .map(|delta| delta.trial)
        .collect()
}

/// Keeps terminal sequence anchors from the same complete sync that selected
/// failover candidates. A page cursor for an already-observed terminal trial
/// must point at that trial's immutable terminal sequence, not merely at a
/// numerically advancing position invented by a page adapter.
fn latest_terminal_sequences(deltas: &[TrialDelta]) -> BTreeMap<TrialId, u64> {
    newest_per_trial(deltas)
        .into_iter()
        .filter_map(|(trial, delta)| {
            delta
                .trial
                .state
                .is_finished()
                .then_some((trial, delta.seq))
        })
        .collect()
}

/// The delta with the highest sequence number for each trial.
fn newest_per_trial<D: Borrow<TrialDelta>>(
    deltas: impl IntoIterator<Item = D>,
) -> BTreeMap<TrialId, D> {
    let mut latest = BTreeMap::<TrialId, D>::new();
    for delta in deltas {
        let (trial, seq) = (delta.borrow().trial.id, delta.borrow().seq);
        if latest
            .get(&trial)
            .is_none_or(|kept| seq > kept.borrow().seq)
        {
            latest.insert(trial, delta);
        }
    }
    latest
}

#[cfg(test)]
mod tests {
    use super::{FailedOver, FailoverPolicy};
    use crate::error;
    use crate::id::{StudyId, TrialId, WorkerId};
    use crate::space::{Assignment, ParamValue};
    use crate::storage::{
        ClaimRequest, ClaimTarget, Cursor, FailStaleRequest, FinalizationIntent, MemStorage,
        OutboxEffect, OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPage, OutboxPageItem,
        OutboxPageRequest, OutboxPhase, RenewRequest, ReplacementSpec, ReservationOutcome,
        ReserveAndCreateRequest, Storage, TrialOwnerToken,
    };
    use crate::study::StudyConfig;
    use crate::telemetry::tests;
    use crate::trial::{TrialDelta, TrialState, TrialTemplate};

    use std::collections::{BTreeMap, BTreeSet};
    use std::fmt::Debug;
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Record};
    use tracing::{Subscriber, span, subscriber};

    fn running(
        storage: &MemStorage,
        study: StudyId,
        template: Option<TrialTemplate>,
        worker: WorkerId,
        heartbeat: u64,
    ) -> TrialId {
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
            super::latest_snapshots(vec![TrialDelta::new(1, stale), TrialDelta::new(2, fresh)]);
        let [snapshot] = snapshots.as_slice() else {
            panic!(
                "expected `snapshots` to have length 1, got {}",
                snapshots.len()
            );
        };
        assert_eq!(snapshot.heartbeat_millis, Some(1_900));
    }

    #[test]
    fn preflight_skips_a_candidate_that_finished_after_sync() {
        let storage = MemStorage::new();
        let study = storage
            .create_study(StudyConfig::new("preflight-race"))
            .unwrap();
        let trial = running(&storage, study, None, WorkerId::new(4), 0);
        let snapshot = storage.get_trial(trial).unwrap();
        let lifecycle = storage.trial_lifecycle().unwrap();
        let observation = lifecycle.observe(trial).unwrap();
        assert!(
            lifecycle
                .fail_stale(FailStaleRequest::new(
                    observation,
                    1,
                    0,
                    "finished during preflight"
                ))
                .unwrap()
        );

        let candidates = super::preflight_failover_candidates(&storage, lifecycle, vec![snapshot])
            .expect("a trial already finished during preflight is skipped");

        assert_eq!(
            candidates.len(),
            0,
            "finished trial is skipped in preflight"
        );
        assert_eq!(storage.get_trial(trial).unwrap().state, TrialState::Failed);
    }

    #[test]
    fn outbox_continuation_requires_an_item_and_a_matching_cursor() {
        let study = StudyId::new(1);
        let request = OutboxPageRequest::new_with_defaults(study);
        let key = OutboxKey::new(TrialId::new(2), WorkerId::new(3), 4);
        let cursor = super::OutboxCursor::new(study, 9, 7, key);

        assert!(
            super::next_outbox_request(
                &OutboxPage::new(Vec::new(), None, 9, false),
                None,
                &request,
                study,
            )
            .unwrap()
            .is_none()
        );
        assert!(matches!(
            super::next_outbox_request(
                &OutboxPage::new(Vec::new(), Some(cursor), 9, false),
                None,
                &request,
                study,
            ),
            Err(error::Error::Conflict(_))
        ));
        assert!(matches!(
            super::next_outbox_request(
                &OutboxPage::new(Vec::new(), None, 9, true),
                None,
                &request,
                study,
            ),
            Err(error::Error::Conflict(_))
        ));
        assert!(matches!(
            super::next_outbox_request(
                &OutboxPage::new(Vec::new(), Some(cursor), 9, true),
                None,
                &request,
                study,
            ),
            Err(error::Error::Conflict(_))
        ));
        assert_eq!(
            super::next_outbox_request(
                &OutboxPage::new(Vec::new(), Some(cursor), 9, true),
                Some(cursor),
                &request,
                study,
            )
            .unwrap(),
            Some(cursor)
        );
    }

    /// A continuation fails closed when the next page's cursor repeats the
    /// request's own resume point, or when the cursor lies beyond the page's
    /// horizon: either would replay or skip outbox items.
    #[test]
    fn outbox_continuation_rejects_a_repeated_or_out_of_horizon_cursor() {
        let study = StudyId::new(1);
        let key = OutboxKey::new(TrialId::new(2), WorkerId::new(3), 4);
        let cursor = super::OutboxCursor::new(study, 9, 7, key);
        let prior = super::OutboxCursor::new(study, 9, 7, key);
        let request = OutboxPageRequest::new_with_defaults(study).with_after(prior);
        assert!(matches!(
            super::next_outbox_request(
                &OutboxPage::new(Vec::new(), Some(cursor), 9, true),
                Some(cursor),
                &request,
                study,
            ),
            Err(error::Error::Conflict(_))
        ));

        let beyond_horizon = super::OutboxCursor::new(study, 9, 10, key);
        assert!(matches!(
            super::next_outbox_request(
                &OutboxPage::new(Vec::new(), Some(beyond_horizon), 9, true),
                Some(beyond_horizon),
                &OutboxPageRequest::new_with_defaults(study),
                study,
            ),
            Err(error::Error::Conflict(_))
        ));
    }

    #[test]
    fn failover_retry_attempt_saturates_at_the_limit() {
        let storage = MemStorage::new();
        let study = storage
            .create_study(StudyConfig::new("retry-overflow"))
            .unwrap();
        let created = storage.create_trial(study, None).unwrap();
        let mut trial = storage.get_trial(created.id).unwrap();
        trial.retries = u32::MAX;

        let intent = super::failover_intent(&trial, true);
        let [effect] = intent.effects.as_slice() else {
            panic!(
                "expected one replacement effect, got {}",
                intent.effects.len()
            );
        };
        let OutboxEffect::CreateReplacement(replacement) = &effect.effect else {
            panic!("expected a replacement effect");
        };
        assert_eq!(replacement.attempt, u32::MAX);
        assert_eq!(replacement.retry_of, Some(trial.id));

        let ordinary = storage.create_trial(study, None).unwrap();
        let mut ordinary = storage.get_trial(ordinary.id).unwrap();
        ordinary.retries = 4;
        let intent = super::failover_intent(&ordinary, true);
        let [effect] = intent.effects.as_slice() else {
            panic!(
                "expected one replacement effect, got {}",
                intent.effects.len()
            );
        };
        let OutboxEffect::CreateReplacement(replacement) = &effect.effect else {
            panic!("expected a replacement effect");
        };
        assert_eq!(replacement.attempt, 5);
        assert_eq!(replacement.retry_of, Some(ordinary.id));
    }

    #[test]
    fn outbox_continuation_rejects_each_mismatched_cursor_component() {
        let study = StudyId::new(1);
        let request = OutboxPageRequest::new_with_defaults(study);
        let key = OutboxKey::new(TrialId::new(2), WorkerId::new(3), 4);

        let wrong_study = super::OutboxCursor::new(StudyId::new(5), 9, 7, key);
        assert!(matches!(
            super::next_outbox_request(
                &OutboxPage::new(Vec::new(), Some(wrong_study), 9, true),
                Some(wrong_study),
                &request,
                study,
            ),
            Err(error::Error::Conflict(_))
        ));

        let wrong_horizon = super::OutboxCursor::new(study, 8, 7, key);
        assert!(matches!(
            super::next_outbox_request(
                &OutboxPage::new(Vec::new(), Some(wrong_horizon), 9, true),
                Some(wrong_horizon),
                &request,
                study,
            ),
            Err(error::Error::Conflict(_))
        ));

        let previous = super::OutboxCursor::new(study, 9, 7, key);
        let next = super::OutboxCursor::new(study, 9, 8, key);
        assert!(matches!(
            super::next_outbox_request(
                &OutboxPage::new(Vec::new(), Some(next), 9, true),
                Some(previous),
                &request,
                study,
            ),
            Err(error::Error::Conflict(_))
        ));
    }

    #[test]
    fn outbox_page_rejects_a_cursor_that_does_not_advance() {
        let storage = MemStorage::new();
        let study = storage
            .create_study(StudyConfig::new("cursor-progress"))
            .unwrap();
        let trial = running(&storage, study, None, WorkerId::new(4), 0);
        let lifecycle = storage.trial_lifecycle().unwrap();
        let observation = lifecycle.observe(trial).unwrap();
        assert!(
            lifecycle
                .fail_stale(FailStaleRequest::new(
                    observation,
                    1,
                    0,
                    "test terminal record"
                ))
                .unwrap()
        );
        let key = OutboxKey::new(trial, WorkerId::new(4), observation.epoch());
        let record = lifecycle.get_outbox(key).unwrap().unwrap();
        let cursor = super::OutboxCursor::new(study, 9, 7, key);
        let item = OutboxPageItem::new(cursor, record);
        let mut seen = BTreeSet::new();

        assert!(matches!(
            super::validate_page_item(
                study,
                9,
                &item,
                &BTreeMap::new(),
                Some((cursor.position(), cursor.key())),
                &mut seen,
            ),
            Err(error::Error::Conflict(_))
        ));
    }

    #[test]
    fn recovery_validates_every_effect_before_creating_any_replacement() {
        let storage = MemStorage::new();
        let study = storage
            .create_study(StudyConfig::new("replay-preflight"))
            .unwrap();
        let source = running(&storage, study, None, WorkerId::new(4), 0);
        let lifecycle = storage.trial_lifecycle().unwrap();
        let observation = lifecycle.observe(source).unwrap();
        assert!(
            lifecycle
                .fail_stale(
                    FailStaleRequest::new(observation, 1, 0, "replacement pending").with_intent(
                        FinalizationIntent::new().with_effect(
                            OutboxEffectIntent::new_with_replacement(
                                0,
                                ReplacementSpec::new(TrialTemplate::default(), 1, Some(source)),
                            ),
                        ),
                    ),
                )
                .unwrap()
        );
        let valid_key = OutboxKey::new(
            source,
            observation.owner().expect("running source owner"),
            observation.epoch(),
        );
        let missing_key = OutboxKey::new(TrialId::new(u64::MAX), WorkerId::new(9), 1);
        let effects = [
            OutboxEffectKey::new(valid_key, 0),
            OutboxEffectKey::new(missing_key, 0),
        ]
        .into_iter()
        .collect();

        let error = super::replay_recovery_effects(&storage, lifecycle, study, effects)
            .expect_err("the missing later outbox must stop recovery");

        assert!(matches!(error, error::Error::Conflict(_)));
        let history = storage.sync(study, Cursor::BEGIN).unwrap().deltas;
        assert_eq!(
            history.len(),
            1,
            "no replacement is created before full validation"
        );
        assert_eq!(storage.get_trial(source).unwrap().state, TrialState::Failed);
    }

    #[test]
    fn failover_requires_one_unchanged_observation_for_the_full_grace() {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("failover")).unwrap();
        let trial = running(&storage, study, None, WorkerId::new(4), 1_000);

        let policy = FailoverPolicy::new(1_000, WorkerId::new(7));
        let backend: &dyn Storage = &storage;
        assert_eq!(
            super::fail_over_stale(backend, study, 1_000, &policy).unwrap(),
            [] as [FailedOver; 0]
        );
        assert_eq!(
            super::fail_over_stale(backend, study, 1_999, &policy).unwrap(),
            [] as [FailedOver; 0]
        );

        let failed = super::fail_over_stale(backend, study, 2_000, &policy).unwrap();
        let [failure] = failed.as_slice() else {
            panic!("expected `failed` to have length 1, got {}", failed.len());
        };
        assert_eq!(failure.trial, trial);
        assert_eq!(failure.previous_owner, Some(WorkerId::new(4)));
        assert_eq!(failure.replacement, None);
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
    fn an_exclusive_owner_reclaims_on_the_first_observation() {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("exclusive")).unwrap();
        let first = running(&storage, study, None, WorkerId::new(4), 1_000);
        let backend: &dyn Storage = &storage;

        // The conservative default needs two observations even at zero grace.
        let shared = FailoverPolicy::new(0, WorkerId::new(7));
        assert!(!shared.exclusive_owner());
        assert_eq!(
            super::fail_over_stale(backend, study, 5, &shared)
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            super::fail_over_stale(backend, study, 5, &shared)
                .unwrap()
                .len(),
            1
        );

        let second = running(&storage, study, None, WorkerId::new(5), 1_000);
        let exclusive = FailoverPolicy::new(60_000, WorkerId::new(7)).with_exclusive_owner(true);
        assert!(exclusive.exclusive_owner());
        let failed = super::fail_over_stale(backend, study, 5, &exclusive).unwrap();
        let [failure] = failed.as_slice() else {
            panic!("expected `failed` to have length 1, got {}", failed.len());
        };
        assert_eq!(failure.trial, second);
        assert_eq!(failure.previous_owner, Some(WorkerId::new(5)));
        for trial in [first, second] {
            assert_eq!(storage.get_trial(trial).unwrap().state, TrialState::Failed);
        }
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

        let error = super::fail_over_stale(
            &storage,
            study,
            10_000,
            &FailoverPolicy::new(1, WorkerId::new(7)).with_requeue(true),
        )
        .unwrap_err();
        assert!(matches!(error, error::Error::Unsupported(_)));
        let frozen = storage.get_trial(trial).unwrap();
        assert_eq!(frozen.state, TrialState::Running);
        assert_eq!(frozen.error, None);
        assert_eq!(
            storage.sync(study, Cursor::BEGIN).unwrap().deltas.len(),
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
            super::fail_over_stale(&storage, study, 0, &policy)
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
                            OutboxEffectIntent::new_with_replacement(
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
        let error = super::fail_over_stale(&storage, study, 1, &policy).unwrap_err();
        assert!(matches!(error, error::Error::Unsupported(_)));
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
        let [outbox] = outboxes.as_slice() else {
            panic!(
                "expected `outboxes` to have length 1, got {}",
                outboxes.len()
            );
        };
        assert_eq!(outbox.completed_effects, [] as [OutboxEffectKey; 0]);
        assert_eq!(
            storage.sync(study, Cursor::BEGIN).unwrap().deltas.len(),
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
            TrialOwnerToken::new(healthy, healthy_worker, healthy_observation.epoch());
        let policy = FailoverPolicy::new(10, WorkerId::new(7));

        assert_eq!(
            super::fail_over_stale(&storage, study, 1_000, &policy).unwrap(),
            [] as [FailedOver; 0]
        );
        lifecycle
            .renew(RenewRequest::new(healthy_token, 1))
            .unwrap();
        let failed = super::fail_over_stale(&storage, study, 1_010, &policy).unwrap();

        let [failure] = failed.as_slice() else {
            panic!("expected `failed` to have length 1, got {}", failed.len());
        };
        assert_eq!(failure.trial, abandoned);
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
            Some(TrialTemplate::new_with_fixed_params(params)),
            WorkerId::new(2),
            0,
        );
        let observation = storage.trial_lifecycle().unwrap().observe(trial).unwrap();

        let policy = FailoverPolicy::new(1_000, WorkerId::new(3)).with_requeue(true);
        assert_eq!(
            super::fail_over_stale(&storage, study, 0, &policy).unwrap(),
            [] as [FailedOver; 0]
        );
        let failed = super::fail_over_stale(&storage, study, 1_000, &policy).unwrap();
        let [failure] = failed.as_slice() else {
            panic!("expected `failed` to have length 1, got {}", failed.len());
        };
        let replacement = failure.replacement.expect("a replacement trial");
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
        assert_eq!(
            super::fail_over_stale(&storage, study, 2_000, &policy).unwrap(),
            [] as [FailedOver; 0]
        );
    }

    /// a fault after a stale failure committed (here, creating its
    /// replacement) still logs that trial's fail-over before the sweep
    /// returns the error, and the next sweep's outbox recovery creates the
    /// replacement the fault left uncreated.
    #[test]
    fn a_fault_after_a_committed_failure_still_logs_it() {
        use std::sync::{Arc, Mutex};

        /// Disarms the injected fault even if the sweep panics.
        struct Disarm;
        impl Drop for Disarm {
            fn drop(&mut self) {
                super::FAIL_REPLACEMENT_OF.with(|fail| fail.set(None));
            }
        }

        #[derive(Default)]
        struct FailedOverEvents(Arc<Mutex<Vec<u64>>>);

        #[derive(Default)]
        struct Row {
            event: bool,
            trial: Option<u64>,
        }

        impl Visit for Row {
            fn record_debug(&mut self, _: &Field, _: &dyn Debug) {}

            fn record_str(&mut self, field: &Field, value: &str) {
                if field.name() == "event" && value == "stale_trial_failed_over" {
                    self.event = true;
                }
            }

            fn record_u64(&mut self, field: &Field, value: u64) {
                if field.name() == "trial_id" {
                    self.trial = Some(value);
                }
            }
        }

        impl Subscriber for FailedOverEvents {
            fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                metadata.target() == "atune_core::storage"
            }

            fn new_span(&self, _: &Attributes<'_>) -> span::Id {
                span::Id::from_u64(1)
            }

            fn record(&self, _: &span::Id, _: &Record<'_>) {}

            fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}

            fn event(&self, event: &tracing::Event<'_>) {
                let mut row = Row::default();
                event.record(&mut row);
                if let (true, Some(trial)) = (row.event, row.trial) {
                    self.0
                        .lock()
                        .expect("failover event capture mutex poisoned")
                        .push(trial);
                }
            }

            fn enter(&self, _: &span::Id) {}

            fn exit(&self, _: &span::Id) {}
        }

        tests::open_global_gates();
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("failover")).unwrap();
        let first = running(&storage, study, None, WorkerId::new(2), 0);
        let second = running(&storage, study, None, WorkerId::new(2), 0);
        let policy = FailoverPolicy::new(1_000, WorkerId::new(3)).with_requeue(true);
        assert_eq!(
            super::fail_over_stale(&storage, study, 0, &policy).unwrap(),
            [] as [FailedOver; 0]
        );

        let events = FailedOverEvents::default();
        let logged = Arc::clone(&events.0);
        let disarm = Disarm;
        super::FAIL_REPLACEMENT_OF.with(|fail| fail.set(Some(second)));
        let swept = subscriber::with_default(events, || {
            super::fail_over_stale(&storage, study, 1_000, &policy)
        });
        drop(disarm);
        let _ = swept.expect_err("the injected fault must reach the caller");
        assert_eq!(*logged.lock().unwrap(), [first.get(), second.get()]);
        for trial in [first, second] {
            assert_eq!(storage.get_trial(trial).unwrap().state, TrialState::Failed);
        }

        super::fail_over_stale(&storage, study, 2_000, &policy).unwrap();
        let history = storage.sync(study, Cursor::BEGIN).unwrap().deltas;
        let replacements = super::latest_snapshots(history)
            .into_iter()
            .filter(|trial| trial.state == TrialState::Waiting)
            .count();
        assert_eq!(replacements, 2, "both failed trials have a replacement");
    }
}
