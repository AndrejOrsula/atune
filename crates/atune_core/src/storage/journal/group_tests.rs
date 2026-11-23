//! Group commit of finalization outbox phases on the journal.
//!
//! A drainer that finds a backlog of `Initial` outboxes advances their phases
//! in groups: every record still passes Initial, Sampler, Scheduler, Resume
//! and Effects in that order, but one durable publication carries a group
//! instead of one publication per phase.
//!
//! The tests that drain through a [`Study`] count the publications that
//! carried the drain's records ([`take_carried`]): the finalization renewer
//! writes from its own thread meanwhile, and either thread may
//! lead the publication that carries the other's records.

use super::tests::temp_dir;
use super::{JournalOptions, JournalStorage, group_commit, journal_storage, log};
use crate::error::{Error, Result};
use crate::id::{StudyId, WorkerId};
use crate::sampler::Sampler;
use crate::scheduler::{Command, Decision, Scheduler};
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::storage::lifecycle::{
    ClaimRequest, ClaimTarget, ReservationOutcome, ReserveAndCreateRequest, TerminalOutcome,
    TerminalRequest,
};
use crate::storage::{
    FinalizationAcquireRequest, FinalizationIntent, FinalizationToken, OutboxAdvanceRequest,
    OutboxEffectIntent, OutboxKey, OutboxPhase, ReplacementSpec, Scope, StateBlob, Storage,
    TrialLifecycleStorage,
};
use crate::study::{Study, StudyConfig, StudyView};
use crate::telemetry::{OperationId, tests};
use crate::test_support::TempDir;
use crate::trial::{FrozenTrial, TrialMeta, TrialTemplate};
use std::cell::Cell;
use std::iter;
use std::sync::{Arc, Mutex};

/// Queued finalizations in the backlog tests.
const BACKLOG: usize = 8;

/// A trial number and the length of the view a callback saw it with.
type Seen = Vec<(u64, usize)>;

/// Records `trial` and `study`'s length in `seen`.
fn see(seen: &Mutex<Seen>, study: &StudyView, trial: &FrozenTrial) {
    seen.lock()
        .expect("witness mutex")
        .push((trial.number.get(), study.len()));
}

/// `seen` as a state blob of `kind`.
fn seen_state(seen: &Mutex<Seen>, kind: &str) -> Result<Option<StateBlob>> {
    let seen = seen.lock().expect("witness mutex").clone();
    Ok(Some(StateBlob::encode(kind, 1, &seen)?))
}

std::thread_local! {
    /// The state kind whose next restore on this thread fails.
    static REFUSED_RESTORE: Cell<Option<&'static str>> =
        const { Cell::new(None) };
}

/// Fails, once, when this thread refused the next restore of `kind`.
fn refusal(kind: &str) -> Result<()> {
    if REFUSED_RESTORE.get() == Some(kind) {
        REFUSED_RESTORE.set(None);
        return Err(Error::Storage("restore refused once".into()));
    }
    Ok(())
}

/// Replaces `seen` with the list `blob` holds, unless this thread refused
/// the next restore of `blob`'s kind.
fn restore_seen(seen: &Mutex<Seen>, blob: &StateBlob) -> Result<()> {
    let restored = refusal(&blob.kind).and_then(|()| blob.decode())?;
    *seen.lock().expect("witness mutex") = restored;
    Ok(())
}

/// The witnesses watch finalization only: no test samples or reports.
fn unwatched<T>() -> Result<T> {
    Err(Error::Storage("a witness only watches finalization".into()))
}

/// A stateful sampler whose state is what its `after_trial` saw, in call
/// order. Restoring a blob replaces the list, so a lost or replayed
/// callback, or a restore from a stale baseline, shows in the durable state.
#[derive(Debug, Default)]
struct Witness {
    seen: Mutex<Seen>,
}

impl Sampler for Witness {
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        Ok(SpaceSchema::new())
    }

    fn sample_relative(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _space: &SpaceSchema,
    ) -> Result<Assignment> {
        unwatched()
    }

    fn sample_independent(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _name: &str,
        _dist: &Distribution,
    ) -> Result<ParamValue> {
        unwatched()
    }

    fn after_trial(&self, study: &StudyView, trial: &FrozenTrial) -> Result<()> {
        see(&self.seen, study, trial);
        Ok(())
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        seen_state(&self.seen, "test.witness")
    }

    fn restore_state(&self, blob: &StateBlob) -> Result<()> {
        restore_seen(&self.seen, blob)
    }

    fn reseed(&self, _seed: u64) {}
}

/// The scheduler counterpart of [`Witness`]: its state is what its
/// `on_trial_end` saw. It refuses trial `refuse` once, before seeing it.
#[derive(Debug)]
struct EndWitness {
    seen: Mutex<Seen>,
    refuse: Mutex<Option<u64>>,
}

impl Scheduler for EndWitness {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        unwatched()
    }

    fn on_trial_end(&self, study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        let mut refuse = self.refuse.lock().expect("refusal mutex");
        if *refuse == Some(trial.number.get()) {
            *refuse = None;
            return Err(Error::Scheduler("refused once".into()));
        }
        see(&self.seen, study, trial);
        Ok(Vec::new())
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        seen_state(&self.seen, "test.end-witness")
    }

    fn restore_state(&self, blob: &StateBlob) -> Result<()> {
        restore_seen(&self.seen, blob)
    }
}

/// Terminates `count` new trials of `study` without finalizing them, as
/// another worker's state-free terminal does, so each leaves an `Initial`
/// outbox behind. The trial at `replaced`'s index, if any, asks for a
/// replacement trial, under `replaced`'s created-trial limit, as its
/// finalization effect.
fn unfinalized(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    count: usize,
    replaced: Option<(usize, Option<u64>)>,
) -> Vec<OutboxKey> {
    (0..count)
        .map(|index| {
            let ReservationOutcome::Created(reservation) = lifecycle
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
                .expect("reserve")
            else {
                panic!("an unbounded study reserves");
            };
            let token = lifecycle
                .claim(ClaimRequest::new(
                    ClaimTarget::Reservation(reservation),
                    WorkerId::new(7),
                    1,
                ))
                .expect("claim");
            let value = u32::try_from(index).expect("a small backlog");
            let outcome = TerminalOutcome::Complete(vec![f64::from(value)]);
            let mut intent = FinalizationIntent::new();
            if let Some((_, limit)) = replaced.filter(|(at, _)| *at == index) {
                let spec =
                    ReplacementSpec::new(TrialTemplate::default(), 1, None).with_max_trials(limit);
                intent = intent.with_effect(OutboxEffectIntent::new_with_replacement(0, spec));
            }
            lifecycle
                .terminal_with_intent(TerminalRequest::new(token, outcome), intent)
                .expect("state-free terminal")
        })
        .collect()
}

/// A journal study driven by a [`Witness`] sampler and an [`EndWitness`]
/// scheduler that refuses trial `refuse` once, with `count` unfinalized
/// trials; the one `replaced` names asks for a replacement.
fn backlog(
    tag: &str,
    count: usize,
    replaced: Option<(usize, Option<u64>)>,
    refuse: Option<u64>,
) -> (Study, Arc<JournalStorage>, Vec<OutboxKey>, TempDir) {
    let dir = temp_dir(tag);
    let storage = Arc::new(JournalStorage::try_new(dir.join("study.jsonl")).expect("journal"));
    let scheduler = EndWitness {
        seen: Mutex::new(Vec::new()),
        refuse: Mutex::new(refuse),
    };
    let study = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .sampler(Arc::new(Witness::default()))
        .scheduler(Arc::new(scheduler))
        .create(StudyConfig::new(tag))
        .expect("create the study");
    let keys = unfinalized(&*storage, study.id(), count, replaced);
    (study, storage, keys, dir)
}

/// A bare journal with `count` unfinalized trials of one study and that
/// study's held finalization claim.
fn claimed(
    dir: &TempDir,
    options: JournalOptions,
    count: usize,
) -> (JournalStorage, Vec<OutboxKey>, FinalizationToken) {
    let storage =
        JournalStorage::try_new_with_options(dir.join("study.jsonl"), options).expect("journal");
    let study = storage
        .create_study(StudyConfig::new("group"))
        .expect("create the study");
    let keys = unfinalized(&storage, study, count, None);
    let owner = storage
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .expect("acquire the claim");
    (storage, keys, owner)
}

/// Every phase advance of one fresh outbox, `Initial` through `Effects`;
/// the `Initial` advance carries `state` as the sampler's.
fn every_phase(key: OutboxKey, state: impl Into<serde_json::Value>) -> Vec<OutboxAdvanceRequest> {
    let initial = OutboxAdvanceRequest::new(key, OutboxPhase::Initial)
        .with_sampler_state(StateBlob::new("test.group", 1, state.into()));
    let rest = [
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
        OutboxPhase::Effects,
    ]
    .map(|phase| OutboxAdvanceRequest::new(key, phase));
    iter::once(initial).chain(rest).collect()
}

/// The phases [`every_phase`] advances to, for each of `records` records.
fn every_result(records: usize) -> Vec<OutboxPhase> {
    [
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
        OutboxPhase::Effects,
        OutboxPhase::Done,
    ]
    .repeat(records)
}

/// The journal at `dir`, replayed read-only from its files.
fn replayed(dir: &TempDir) -> JournalStorage {
    JournalStorage::try_new_read_only(dir.join("study.jsonl")).expect("reopen read-only")
}

/// The phase of every outbox in `keys`.
fn phases(storage: &JournalStorage, keys: &[OutboxKey]) -> Vec<OutboxPhase> {
    keys.iter()
        .map(|key| {
            storage
                .get_outbox(*key)
                .expect("outbox read")
                .expect("outbox")
                .phase
        })
        .collect()
}

/// What the durable state of the seam at `scope` says its callback saw.
fn witnessed(storage: &JournalStorage, scope: &Scope) -> Seen {
    storage
        .get_state(scope)
        .expect("state read")
        .expect("seam state")
        .decode()
        .expect("witness state")
}

/// The outcome and value of every outbox-lag measurement `drain` records,
/// in order.
fn lags(drain: impl FnOnce()) -> Vec<(String, String)> {
    tests::capture_metrics(drain)
        .iter()
        .filter(|event| event.values.first().map(String::as_str) == Some("outbox_lag"))
        .map(|event| (event.values[1].clone(), event.values[2].clone()))
        .collect()
}

/// `count` outbox-lag measurements of `outcome` with `value`.
fn lag_rows(outcome: &str, value: u64, count: usize) -> Vec<(String, String)> {
    vec![(outcome.to_owned(), value.to_string()); count]
}

/// Each of `numbers` seen with a view of `len` trials.
fn seen_with(numbers: impl IntoIterator<Item = u64>, len: usize) -> Seen {
    numbers.into_iter().map(|number| (number, len)).collect()
}

/// Draining a backlog of `Initial` outboxes publishes once per group, not once
/// per phase of every record: today's drainer made five fsync'd publications
/// per record. Every record still ends `Done`, and both callbacks saw
/// each trial once, in terminal-sequence order, with one view per group.
#[test]
fn draining_a_backlog_publishes_once_per_group_not_per_phase() {
    let (study, storage, keys, _dir) = backlog("group-backlog", BACKLOG, None, None);
    assert_eq!(phases(&storage, &keys), vec![OutboxPhase::Initial; BACKLOG]);

    group_commit::take_carried();
    let lagged = lags(|| study.recover_finalizations().expect("drain the backlog"));
    let published = group_commit::take_carried();

    assert_eq!(phases(&storage, &keys), vec![OutboxPhase::Done; BACKLOG]);
    // Each record's five phases count as its lag, as one drain per phase
    // counted them.
    assert_eq!(lagged, lag_rows("ok", 5, BACKLOG));
    let seen = seen_with(0..8, BACKLOG);
    assert_eq!(witnessed(&storage, &Scope::Sampler(study.id())), seen);
    assert_eq!(witnessed(&storage, &Scope::Scheduler(study.id())), seen);
    // Claim acquisition, one group, claim release.
    assert_eq!(
        published, 3,
        "publications while draining {BACKLOG} records"
    );
}

/// A group holds at most 64 records; the 65th starts the next one.
#[test]
fn a_backlog_past_one_group_publishes_one_more_group() {
    let (study, storage, keys, _dir) = backlog("group-full", 65, None, None);
    group_commit::take_carried();
    study.recover_finalizations().expect("drain the backlog");
    assert_eq!(
        group_commit::take_carried(),
        4,
        "acquisition, two groups, release"
    );
    assert_eq!(phases(&storage, &keys), vec![OutboxPhase::Done; 65]);
    let seen = witnessed(&storage, &Scope::Sampler(study.id()));
    assert_eq!(
        seen.iter().map(|(number, _)| *number).collect::<Vec<_>>(),
        (0..65).collect::<Vec<u64>>()
    );
}

/// A record with an effect to replay ends its group: the group commits, the
/// effect applies, and the next record's callbacks see a fresh view that
/// holds the replacement the effect created.
#[test]
fn a_record_with_effects_ends_its_group_before_the_next_callbacks() {
    let (study, storage, keys, _dir) = backlog("group-effects", 3, Some((1, None)), None);
    group_commit::take_carried();
    let lagged = lags(|| study.recover_finalizations().expect("drain the backlog"));
    assert_eq!(lagged, lag_rows("ok", 5, 3));
    // Acquisition; records 0 and 1; the replacement; record 1's Effects
    // advance; record 2; release.
    assert_eq!(group_commit::take_carried(), 6);
    assert_eq!(phases(&storage, &keys), vec![OutboxPhase::Done; 3]);
    let seen = [seen_with(0..2, 3), seen_with([2], 4)].concat();
    assert_eq!(witnessed(&storage, &Scope::Sampler(study.id())), seen);
    assert_eq!(witnessed(&storage, &Scope::Scheduler(study.id())), seen);
}

/// A record whose replacement its limit refuses stays at `Effects` after
/// its group commits: the drain reports it contended, counting its four
/// committed phases and this visit, and moves on.
#[test]
fn a_record_whose_effect_stays_pending_reports_contention() {
    let (study, storage, keys, _dir) = backlog("group-exhausted", 2, Some((0, Some(0))), None);
    let lagged = lags(|| study.recover_finalizations().expect("drain the backlog"));
    assert_eq!(
        phases(&storage, &keys),
        vec![OutboxPhase::Effects, OutboxPhase::Done]
    );
    assert_eq!(
        lagged,
        [lag_rows("contended", 5, 1), lag_rows("ok", 5, 1)].concat()
    );
}

/// A callback that fails inside a group commits the members before it and
/// its own callbacks that returned, and drives nothing after it: the next
/// recovery resumes the failed record at its next phase and runs every
/// callback exactly once overall.
#[test]
fn a_callback_failing_in_a_group_commits_what_ran_before_it() {
    let (study, storage, keys, _dir) = backlog("group-refused", 3, None, Some(1));
    let refused = study.recover_finalizations();
    assert!(matches!(refused, Err(Error::Scheduler(_))), "{refused:?}");
    let expected = vec![
        OutboxPhase::Done,
        OutboxPhase::Sampler,
        OutboxPhase::Initial,
    ];
    assert_eq!(phases(&storage, &keys), expected);
    assert_eq!(
        witnessed(&storage, &Scope::Sampler(study.id())),
        seen_with(0..2, 3)
    );
    assert_eq!(
        witnessed(&storage, &Scope::Scheduler(study.id())),
        seen_with([0], 3)
    );

    study.recover_finalizations().expect("resume the drain");
    assert_eq!(phases(&storage, &keys), vec![OutboxPhase::Done; 3]);
    let seen = seen_with(0..3, 3);
    assert_eq!(witnessed(&storage, &Scope::Sampler(study.id())), seen);
    assert_eq!(witnessed(&storage, &Scope::Scheduler(study.id())), seen);
}

/// A record a previous drainer left past its callbacks, at `Scheduler` or
/// `Resume`, finishes its bookkeeping phases one by one and runs no
/// callback again.
#[test]
fn a_record_past_its_callbacks_finishes_without_running_them() {
    let (study, storage, keys, _dir) = backlog("group-bookkeeping", 2, None, None);
    let owner = storage
        .acquire_finalization(FinalizationAcquireRequest::new(study.id()))
        .expect("acquire the claim");
    let left = [
        &every_phase(keys[0], serde_json::Value::Array(Vec::new()))[..2],
        &every_phase(keys[1], serde_json::Value::Array(Vec::new()))[..3],
    ]
    .concat();
    storage
        .advance_outboxes_owned(owner, left, OperationId::NONE)
        .expect("leave both records past their callbacks");
    storage.release_finalization(owner).expect("release");
    let expected = vec![OutboxPhase::Scheduler, OutboxPhase::Resume];
    assert_eq!(phases(&storage, &keys), expected);

    group_commit::take_carried();
    let lagged = lags(|| study.recover_finalizations().expect("drain"));
    assert_eq!(phases(&storage, &keys), vec![OutboxPhase::Done; 2]);
    assert_eq!(
        lagged,
        [lag_rows("ok", 3, 1), lag_rows("ok", 2, 1)].concat()
    );
    // Acquisition; three and two phase advances; release.
    assert_eq!(group_commit::take_carried(), 7);
    assert_eq!(
        storage
            .get_state(&Scope::Scheduler(study.id()))
            .expect("state read"),
        None,
        "no trial-end callback ran"
    );
}

/// A seam that fails to restore its baseline inside a group fails the drain
/// after committing what ran before, without poisoning the handle: the
/// baseline is the durable state, so the next recovery restores it again and
/// finishes every record, each callback having run once.
#[test]
fn a_seam_failing_to_restore_its_baseline_leaves_the_handle_usable() {
    // The sampler's first restore with a baseline comes before record 0's
    // trial-end callback, the scheduler's before record 1's callbacks.
    let refusals = [
        ("test.witness", OutboxPhase::Sampler),
        ("test.end-witness", OutboxPhase::Done),
    ];
    for (kind, first) in refusals {
        let (study, storage, keys, _dir) = backlog("group-restore", 2, None, None);
        REFUSED_RESTORE.set(Some(kind));
        let refused = study.recover_finalizations();
        assert!(
            matches!(refused, Err(Error::Storage(_))),
            "{kind}: {refused:?}"
        );
        assert_eq!(REFUSED_RESTORE.get(), None, "{kind}: the refusal was used");
        let expected = vec![first, OutboxPhase::Initial];
        assert_eq!(phases(&storage, &keys), expected, "{kind}");

        study.recover_finalizations().expect("resume the drain");
        assert_eq!(phases(&storage, &keys), vec![OutboxPhase::Done; 2]);
        let seen = seen_with(0..2, 2);
        assert_eq!(witnessed(&storage, &Scope::Sampler(study.id())), seen);
        assert_eq!(witnessed(&storage, &Scope::Scheduler(study.id())), seen);
    }
}

/// One call advances two records through all their phases under one
/// publication, and the journal holds the same records, phases and state as
/// the same requests made one call each.
#[test]
fn a_group_publishes_once_what_single_calls_publish_one_by_one() {
    let (grouped_dir, single_dir) = (temp_dir("group-once"), temp_dir("group-single"));
    let (grouped, keys, owner) = claimed(&grouped_dir, JournalOptions::new(), 2);
    let (single, single_keys, single_owner) = claimed(&single_dir, JournalOptions::new(), 2);
    let requests = || [every_phase(keys[0], 1), every_phase(keys[1], 2)].concat();
    let ops = grouped.ops().expect("ops");

    log::take_publications();
    let advanced = grouped
        .advance_outboxes_owned(owner, requests(), OperationId::NONE)
        .expect("advance the group");
    assert_eq!(log::take_publications(), 1);
    assert_eq!(advanced, every_result(2));
    assert_eq!(
        grouped.ops().expect("ops"),
        ops + 10,
        "one record per phase"
    );

    assert_eq!(keys, single_keys);
    for request in requests() {
        single
            .advance_outbox_owned(single_owner, request, OperationId::NONE)
            .expect("advance one phase");
    }
    let (grouped, single) = (replayed(&grouped_dir), replayed(&single_dir));
    assert_eq!(
        grouped.list_outbox().expect("outboxes"),
        single.list_outbox().expect("outboxes")
    );
    assert_eq!(phases(&grouped, &keys), vec![OutboxPhase::Done; 2]);
    let study = keys[0].trial_id();
    let study = grouped.get_trial(study).expect("trial").study;
    assert_eq!(
        grouped.get_state(&Scope::Sampler(study)).expect("state"),
        single.get_state(&Scope::Sampler(study)).expect("state"),
    );
}

/// Replaying advanced phases is a no-op and publishes nothing.
#[test]
fn replayed_phases_publish_nothing() {
    let dir = temp_dir("group-replay");
    let (storage, keys, owner) = claimed(&dir, JournalOptions::new(), 1);
    storage
        .advance_outboxes_owned(owner, every_phase(keys[0], 1), OperationId::NONE)
        .expect("advance");
    let ops = storage.ops().expect("ops");

    log::take_publications();
    let replay = storage
        .advance_outboxes_owned(owner, every_phase(keys[0], 1), OperationId::NONE)
        .expect("replay");
    assert_eq!(replay, vec![OutboxPhase::Done; 5]);
    assert_eq!(log::take_publications(), 0);
    assert_eq!(storage.ops().expect("ops"), ops);
}

/// A request that fails stops the group: the advances before it publish,
/// it and those after it do not, and the handle stays usable.
#[test]
fn a_failing_request_publishes_the_advances_before_it() {
    let dir = temp_dir("group-conflict");
    let (storage, keys, owner) = claimed(&dir, JournalOptions::new(), 2);
    let requests = vec![
        OutboxAdvanceRequest::new(keys[0], OutboxPhase::Initial),
        OutboxAdvanceRequest::new(keys[0], OutboxPhase::Sampler),
        // Skips the second record's Initial phase.
        OutboxAdvanceRequest::new(keys[1], OutboxPhase::Sampler),
        OutboxAdvanceRequest::new(keys[0], OutboxPhase::Scheduler),
    ];

    log::take_publications();
    let failed = storage.advance_outboxes_owned(owner, requests, OperationId::NONE);
    assert!(matches!(failed, Err(Error::Conflict(_))), "{failed:?}");
    assert_eq!(log::take_publications(), 1);
    let expected = vec![OutboxPhase::Scheduler, OutboxPhase::Initial];
    assert_eq!(phases(&storage, &keys), expected);
    assert_eq!(phases(&replayed(&dir), &keys), expected);
    assert_eq!(
        storage
            .advance_outboxes_owned(owner, every_phase(keys[1], 1), OperationId::NONE)
            .expect("the next group"),
        every_result(1)
    );
}

/// Records that [`superseded`] writes, which compaction folds into one.
const SUPERSEDED: usize = 20;

/// Bytes past the journal a byte cap leaves room for: a few phase advances,
/// not every one of three records.
const HEADROOM: usize = 1_000;

/// Overwrites one state of `storage` [`SUPERSEDED`] times, as lease renewals
/// do, so the journal holds records a compaction drops.
fn superseded(storage: &JournalStorage, keys: &[OutboxKey]) {
    let study = storage.get_trial(keys[0].trial_id()).expect("trial").study;
    for round in 0..SUPERSEDED {
        let blob = StateBlob::new("test.superseded", 1, serde_json::json!(vec![round; 100]));
        storage
            .put_state(Scope::Named(study, "superseded".into()), blob)
            .expect("overwrite a state");
    }
}

/// Advances every phase of `count` fresh outboxes in one call on a journal
/// reopened with the options `limits` makes of its record count and logical
/// bytes; with `garbage`, the journal holds [`superseded`] records first.
/// Returns the call's outcome, how many publications it made, the outbox
/// keys and the journal's directory.
fn grouped_under(
    (tag, count, garbage): (&str, usize, bool),
    limits: impl FnOnce(usize, usize) -> JournalOptions,
) -> (Result<Vec<OutboxPhase>>, usize, Vec<OutboxKey>, TempDir) {
    let dir = temp_dir(tag);
    let (storage, keys, owner) = claimed(&dir, JournalOptions::new(), count);
    if garbage {
        superseded(&storage, &keys);
    }
    let ops = usize::try_from(storage.ops().expect("ops")).expect("ops fit");
    drop(storage);
    let path = dir.join("study.jsonl");
    let logical = usize::try_from(super::test_support::logical_len(&path)).expect("bytes fit");
    let storage = JournalStorage::try_new_with_options(&path, limits(ops, logical))
        .expect("reopen with a cap");
    let requests: Vec<OutboxAdvanceRequest> = keys
        .iter()
        .zip(1..)
        .flat_map(|(key, state)| every_phase(*key, state))
        .collect();
    log::take_publications();
    let outcome = storage.advance_outboxes_owned(owner, requests, OperationId::NONE);
    (outcome, log::take_publications(), keys, dir)
}

/// The bytes of the first record [`grouped_under`] advances, measured on a
/// journal like the one it builds.
fn first_record_bytes() -> usize {
    let dir = temp_dir("group-measure");
    let (storage, keys, owner) = claimed(&dir, JournalOptions::new(), 3);
    superseded(&storage, &keys);
    let path = dir.join("study.jsonl");
    let before = super::test_support::logical_len(&path);
    let first = every_phase(keys[0], 1).swap_remove(0);
    storage
        .advance_outboxes_owned(owner, vec![first], OperationId::NONE)
        .expect("advance one phase");
    let after = super::test_support::logical_len(&path);
    usize::try_from(after - before).expect("bytes fit")
}

/// A record the byte cap refuses behind a group publishes the group, then
/// compacts the journal and publishes behind the base under a lock of
/// its own, and the rest of the sequence groups after it: the same end as one
/// call per phase. With room for a single record the group that ends is one
/// record, which still publishes under its own lock, never under the
/// compaction's.
#[test]
fn a_group_past_the_byte_cap_compacts_and_goes_on() {
    for (tag, room) in [
        ("group-bytes", HEADROOM),
        ("group-one", first_record_bytes()),
    ] {
        let (outcome, published, keys, dir) = grouped_under((tag, 3, true), |_, bytes| {
            JournalOptions::new().max_journal_bytes(bytes + room)
        });
        assert_eq!(outcome.expect("advance past the byte cap"), every_result(3));
        // The records that fit; the compaction, its base carrying the record
        // that did not; then the rest.
        assert_eq!(published, 3, "{tag}");
        assert_eq!(phases(&replayed(&dir), &keys), vec![OutboxPhase::Done; 3]);
    }
}

/// Without compaction, the record the byte cap refuses ends the sequence
/// behind the records already published.
#[test]
fn without_compaction_the_byte_cap_ends_the_group() {
    let (outcome, published, keys, dir) =
        grouped_under(("group-bytes-refused", 3, true), |_, bytes| {
            JournalOptions::new()
                .compaction(false)
                .max_journal_bytes(bytes + HEADROOM)
        });
    assert!(
        matches!(outcome, Err(Error::ResourceLimit { .. })),
        "{outcome:?}"
    );
    assert_eq!(published, 1);
    let reached = phases(&replayed(&dir), &keys);
    assert_eq!(reached[1..], [OutboxPhase::Initial; 2]);
    assert_ne!(reached[0], OutboxPhase::Initial);
}

/// Without compaction, the record cap ends the sequence the same way.
#[test]
fn the_record_cap_ends_the_group() {
    let (outcome, published, keys, dir) = grouped_under(("group-records", 1, false), |ops, _| {
        JournalOptions::new().max_records(ops + 3).compaction(false)
    });
    assert!(
        matches!(outcome, Err(Error::ResourceLimit { .. })),
        "{outcome:?}"
    );
    assert_eq!(published, 1);
    assert_eq!(phases(&replayed(&dir), &keys), vec![OutboxPhase::Resume]);
}

/// With compaction on, the record cap compacts instead: the base restarts the
/// record count, so the sequence completes. The base also had to
/// fit the record cap in entries, so a small cap refused it.
#[test]
fn the_record_cap_compacts_and_the_group_completes() {
    let (outcome, _, keys, dir) = grouped_under(("group-records-compact", 1, false), |ops, _| {
        JournalOptions::new().max_records(ops + 3)
    });
    assert!(outcome.is_ok(), "{outcome:?}");
    assert_eq!(phases(&replayed(&dir), &keys), vec![OutboxPhase::Done]);
}

/// A group whose publication fails leaves the journal as it was, and the
/// handle, whose memory had applied the group, re-reads before its next call.
#[test]
fn a_failed_group_publication_leaves_journal_and_handle_unchanged() {
    let dir = temp_dir("group-sync");
    let (storage, keys, owner) = claimed(&dir, JournalOptions::new(), 1);
    super::extent::fail_next_data_sync();
    let failed = storage.advance_outboxes_owned(owner, every_phase(keys[0], 1), OperationId::NONE);
    assert!(failed.is_err(), "{failed:?}");
    assert_eq!(phases(&storage, &keys), vec![OutboxPhase::Initial]);
    assert_eq!(phases(&replayed(&dir), &keys), vec![OutboxPhase::Initial]);
}

/// A grouped record that memory cannot apply publishes nothing of its group,
/// and the handle re-reads before its next call.
#[test]
fn a_record_memory_cannot_apply_publishes_nothing_of_its_group() {
    let dir = temp_dir("group-apply");
    let (storage, keys, owner) = claimed(&dir, JournalOptions::new(), 1);
    journal_storage::fail_apply_after(1);
    log::take_publications();
    let failed = storage.advance_outboxes_owned(owner, every_phase(keys[0], 1), OperationId::NONE);
    assert!(matches!(failed, Err(Error::Storage(_))), "{failed:?}");
    assert_eq!(log::take_publications(), 0);
    assert_eq!(phases(&storage, &keys), vec![OutboxPhase::Initial]);
    assert_eq!(phases(&replayed(&dir), &keys), vec![OutboxPhase::Initial]);
}
