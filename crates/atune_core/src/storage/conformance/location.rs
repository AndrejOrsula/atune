//! Opt-in checks for a backend whose handles share a **location**: a file, a
//! database or a server that outlives any one handle.
//!
//! The factory these checks take returns an *opener* for a fresh, empty
//! location, and every call of that opener opens one more independent handle
//! on it — what a restarted process or a second worker would open. That is the
//! one thing the plain `Fn() -> Box<dyn Storage>` factory cannot express, and
//! it is what the storage guide promises on top of the trait: a study survives
//! the process that created it, a later handle resumes it where the last one
//! stopped, and several workers coordinate through storage alone.
//!
//! The checks still use only the [`Storage`] trait. They cannot kill a process
//! mid-write, so crash recovery stays with each backend's own tests; what they
//! pin is that an acknowledged write is visible to a handle that never saw it
//! happen, and that a refused one is visible nowhere.

use super::support;
use crate::attrs::UserAttrs;
use crate::id::{StudyId, TrialId};
use crate::storage::{Cursor, Scope, StateBlob, Storage, StudyCreateOutcome, SyncPage};
use crate::study::StudyLocator;
use crate::study_data::StudyConfig;
use crate::trial::{FrozenTrial, Intermediate, TrialState};

/// Everything one handle can observe of a study — configuration, user
/// attributes, the named trials, the full sync feed and the named state
/// scopes — as text, for comparison with what another handle observes.
///
/// Compared through `Debug` text, because a faithfully stored `NaN` report is
/// unequal to itself under `PartialEq`.
fn observe(
    check: &str,
    storage: &dyn Storage,
    study: StudyId,
    trials: &[TrialId],
    scopes: &[Scope],
) -> String {
    let config = support::expect_ok(
        check,
        "a handle on the location must read the study's configuration",
        storage.study_config(study),
    );
    let user_attrs: UserAttrs = support::expect_ok(
        check,
        "a handle on the location must read the study's user attributes",
        storage.study_user_attrs(study),
    );
    let trials: Vec<FrozenTrial> = trials
        .iter()
        .map(|trial| {
            support::expect_ok(
                check,
                "a handle on the location must read every committed trial",
                storage.get_trial(*trial),
            )
        })
        .collect();
    let SyncPage { deltas, .. } = support::expect_ok(
        check,
        "a handle on the location must sync the study from the beginning",
        storage.sync(study, Cursor::BEGIN),
    );
    let mut synced: Vec<FrozenTrial> = deltas.into_iter().map(|delta| delta.trial).collect();
    synced.sort_by_key(|trial| trial.id);
    let states: Vec<(&Scope, Option<StateBlob>)> = scopes
        .iter()
        .map(|scope| {
            let blob = support::expect_ok(
                check,
                "a handle on the location must read every state scope",
                storage.get_state(scope),
            );
            (scope, blob)
        })
        .collect();
    format!(
        "config: {config:#?}\nuser attrs: {user_attrs:#?}\ntrials: {trials:#?}\n\
         synced: {synced:#?}\nstates: {states:#?}"
    )
}

fn expect_same(check: &str, invariant: &str, expected: &str, observed: &str) {
    support::expect_true(
        check,
        invariant,
        expected == observed,
        &format!("expected\n{expected}\nobserved\n{observed}"),
    );
}

fn trial_count(trials: &[TrialId]) -> u64 {
    u64::try_from(trials.len()).expect("a check creates a handful of trials")
}

/// Commits one of everything a study holds and returns what was written to.
fn write_a_varied_study(check: &str, storage: &dyn Storage) -> (StudyId, Vec<TrialId>, Vec<Scope>) {
    let study = support::multi_objective(check, storage, "durable");
    support::expect_ok(
        check,
        "set_study_user_attr must succeed",
        storage.set_study_user_attr(study, "dataset", serde_json::json!({"sha": "abc"})),
    );

    let complete = support::trial_in(check, storage, study, TrialState::Running);
    support::expect_ok(
        check,
        "write_params must accept a valid batch",
        storage.write_params(
            complete,
            &[
                support::float_param("x", 0.0, 1.0, 0.25),
                support::cat_param("opt", &["adam", "sgd"], 1),
            ],
        ),
    );
    support::expect_ok(
        check,
        "report must succeed",
        storage.report(complete, 1, &[0.5, 1.5]),
    );
    support::expect_ok(
        check,
        "a non-finite report must be stored",
        storage.report(complete, 2, &[f64::NAN, f64::INFINITY]),
    );
    support::expect_ok(
        check,
        "heartbeat must succeed",
        storage.heartbeat(complete, 1_234),
    );
    support::expect_ok(
        check,
        "set_values must accept one value per direction",
        storage.set_values(complete, &[0.125, -0.0]),
    );
    support::advance(
        check,
        storage,
        complete,
        TrialState::Running,
        TrialState::Complete,
    );

    let failed = support::new_trial(check, storage, study);
    support::expect_ok(
        check,
        "set_error must succeed",
        storage.set_error(failed, "boom: out of memory"),
    );
    support::advance(
        check,
        storage,
        failed,
        TrialState::Waiting,
        TrialState::Failed,
    );

    let paused = support::trial_in(check, storage, study, TrialState::Paused);
    support::expect_ok(
        check,
        "set_trial_user_attr must succeed on an unfinished trial",
        storage.set_trial_user_attr(paused, "fold", serde_json::json!(3)),
    );
    let waiting = support::new_trial(check, storage, study);

    let scopes = vec![
        Scope::Sampler(study),
        Scope::Scheduler(study),
        Scope::Trial(complete),
        Scope::Named(study, "slot".into()),
    ];
    for (version, scope) in (1_u32..).zip(&scopes) {
        support::expect_ok(
            check,
            "put_state must succeed",
            storage.put_state(
                scope.clone(),
                StateBlob::new("durable", version, serde_json::json!({"v": version})),
            ),
        );
    }
    (study, vec![complete, failed, paused, waiting], scopes)
}

/// Everything a successful call committed is observed, unchanged, by a handle
/// opened after the writing handle was dropped, and the study resumes from it.
///
/// Pins the guide's promise that a study survives the process that created it
/// and that a later handle continues it — the numbering carries on, the seed
/// and space come back, persisted state is restored — together with
/// [`Storage::get_trial`]'s "reflects every write that has been accepted",
/// [`Storage::create_study`]'s verbatim configuration, [`StateBlob`]'s
/// the process restart, and the study-wide compatibility check of
/// [`Storage::write_params`].
pub fn check_committed_state_survives_reopen(
    new_location: &dyn Fn() -> Box<dyn Fn() -> Box<dyn Storage>>,
) {
    const CHECK: &str = "check_committed_state_survives_reopen";
    let open = new_location();
    let (study, trials, scopes, before) = {
        let storage = open();
        let (study, trials, scopes) = write_a_varied_study(CHECK, storage.as_ref());
        let before = observe(CHECK, storage.as_ref(), study, &trials, &scopes);
        (study, trials, scopes, before)
    };

    let storage = open();
    let after = observe(CHECK, storage.as_ref(), study, &trials, &scopes);
    expect_same(
        CHECK,
        "a reopened handle observes every committed write: configuration, user attributes, \
         trials, the sync feed and state blobs",
        &before,
        &after,
    );

    let next = support::expect_ok(
        CHECK,
        "create_trial on a reopened handle must succeed",
        storage.create_trial(study, None),
    );
    support::expect_true(
        CHECK,
        "trial numbering carries on where the closed handle left off",
        next.number.get() == trial_count(&trials),
        &format!(
            "got number {} after {} committed trials",
            next.number.get(),
            trials.len()
        ),
    );
    support::expect_true(
        CHECK,
        "a trial created after a reopen gets an id distinct from every committed one",
        !trials.contains(&next.id),
        &format!("{:?} reused one of {trials:?}", next.id),
    );
    support::advance(
        CHECK,
        storage.as_ref(),
        next.id,
        TrialState::Waiting,
        TrialState::Running,
    );
    support::expect_incompatible(
        CHECK,
        "study-wide compatibility checks still apply after reopening",
        storage.write_params(next.id, &[support::cat_param("x", &["a", "b"], 0)]),
    );
}

/// Issues one of every write the trait documents as refused or lost.
fn refuse_writes(check: &str, storage: &dyn Storage, study: StudyId, trials: [TrialId; 3]) {
    let [finished, running, waiting] = trials;
    support::expect_incompatible(
        check,
        "a batch with one incompatible entry is refused as a whole",
        storage.write_params(
            running,
            &[
                support::float_param("y", 0.0, 1.0, 0.5),
                support::cat_param("x", &["a", "b"], 0),
            ],
        ),
    );
    support::expect_err(
        check,
        "set_values with the wrong number of values is refused",
        storage.set_values(running, &[1.0, 2.0]),
    );
    support::expect_conflict(
        check,
        "an illegal transition from the current state is refused",
        storage.try_transition(waiting, TrialState::Waiting, TrialState::Complete),
    );
    let lost = support::expect_ok(
        check,
        "a transition from a stale state is a lost race, not an error",
        storage.try_transition(running, TrialState::Waiting, TrialState::Failed),
    );
    support::expect_true(
        check,
        "a transition from a stale state returns Ok(false)",
        !lost,
        "Ok(true)",
    );
    support::expect_err(
        check,
        "the atune: user-attribute namespace is reserved",
        storage.set_study_user_attr(study, "atune:seed", serde_json::json!(1)),
    );
    support::expect_conflict(
        check,
        "write_params against a finished trial",
        storage.write_params(finished, &[support::float_param("x", 0.0, 1.0, 0.75)]),
    );
    support::expect_conflict(
        check,
        "report against a finished trial",
        storage.report(finished, 9, &[0.5]),
    );
    support::expect_conflict(
        check,
        "set_values against a finished trial",
        storage.set_values(finished, &[0.75]),
    );
    support::expect_conflict(
        check,
        "set_error against a finished trial",
        storage.set_error(finished, "after the fact"),
    );
    support::expect_conflict(
        check,
        "heartbeat against a finished trial",
        storage.heartbeat(finished, 99),
    );
    support::expect_conflict(
        check,
        "set_trial_user_attr against a finished trial",
        storage.set_trial_user_attr(finished, "late", serde_json::json!(true)),
    );
}

/// A refused or lost write leaves nothing that a reopened handle can observe.
///
/// Pins [`Storage::write_params`]'s all-or-nothing batch ("after a failure the
/// trial's `params` and `distributions` are exactly what they were"),
/// [`Storage::try_transition`]'s "a rejected or lost call leaves the trial
/// untouched", and the immutability of finished trials, on the durable copy
/// rather than on the handle that saw the refusal.
pub fn check_refused_writes_leave_nothing_after_reopen(
    new_location: &dyn Fn() -> Box<dyn Fn() -> Box<dyn Storage>>,
) {
    const CHECK: &str = "check_refused_writes_leave_nothing_after_reopen";
    let open = new_location();
    let (study, trials, before) = {
        let storage = open();
        let storage = storage.as_ref();
        let study = support::single_objective(CHECK, storage, "refusals");
        let finished = support::trial_in(CHECK, storage, study, TrialState::Running);
        support::expect_ok(
            CHECK,
            "write_params must accept a valid batch",
            storage.write_params(finished, &[support::float_param("x", 0.0, 1.0, 0.5)]),
        );
        support::expect_ok(
            CHECK,
            "set_values must accept one value",
            storage.set_values(finished, &[0.5]),
        );
        support::advance(
            CHECK,
            storage,
            finished,
            TrialState::Running,
            TrialState::Complete,
        );
        let running = support::trial_in(CHECK, storage, study, TrialState::Running);
        let waiting = support::new_trial(CHECK, storage, study);
        let trials = [finished, running, waiting];
        let before = observe(CHECK, storage, study, &trials, &[]);
        refuse_writes(CHECK, storage, study, trials);
        (study, trials, before)
    };

    let storage = open();
    let after = observe(CHECK, storage.as_ref(), study, &trials, &[]);
    expect_same(
        CHECK,
        "a reopened handle observes the study exactly as it was before the refused and lost \
         writes",
        &before,
        &after,
    );
    support::expect_ok(
        CHECK,
        "a parameter name that appeared only in a refused batch was never recorded, so it may \
         still take any distribution",
        storage.write_params(trials[1], &[support::cat_param("y", &["a", "b"], 1)]),
    );
}

/// Two live handles on one location see each other's commits.
///
/// Pins the guide's coordinator-free model — workers coordinate through
/// storage alone, so what one handle commits is what another reads — through
/// the documented reads: [`Storage::study_config`] (what lets a second process
/// reproduce the first one's sampling), [`Storage::sync`] (everything that
/// happened after a cursor), [`Storage::get_trial`] and
/// [`Storage::get_state`]; plus the study-wide trial numbering of
/// [`Storage::create_trial`], the study-wide compatibility check of
/// [`Storage::write_params`], the lost-race `Ok(false)` of
/// [`Storage::try_transition`] and the immutability of finished trials, each
/// across the two handles.
pub fn check_two_handles_see_each_others_commits(
    new_location: &dyn Fn() -> Box<dyn Fn() -> Box<dyn Storage>>,
) {
    const CHECK: &str = "check_two_handles_see_each_others_commits";
    let open = new_location();
    let (one, two) = (open(), open());
    let (one, two) = (one.as_ref(), two.as_ref());

    let study = support::single_objective(CHECK, one, "shared");
    let config = support::expect_ok(CHECK, "study_config must succeed", one.study_config(study));
    let seen = support::expect_ok(
        CHECK,
        "a second handle must read a study the first one created",
        two.study_config(study),
    );
    support::expect_true(
        CHECK,
        "both handles read the same study configuration",
        seen == config,
        &format!("{config:?} vs {seen:?}"),
    );

    let first = support::new_trial(CHECK, two, study);
    let second = support::expect_ok(
        CHECK,
        "create_trial must succeed",
        one.create_trial(study, None),
    );
    support::expect_true(
        CHECK,
        "trial numbers are contiguous across handles",
        second.number.get() == 1 && second.id != first,
        &format!("second trial got {second:?} after {first:?}"),
    );

    support::advance(CHECK, one, first, TrialState::Waiting, TrialState::Running);
    support::expect_ok(
        CHECK,
        "write_params must accept a valid batch",
        one.write_params(first, &[support::float_param("x", 0.0, 1.0, 0.5)]),
    );
    let page = support::expect_ok(CHECK, "sync must succeed", two.sync(study, Cursor::BEGIN));
    let fed = page.deltas.iter().find(|delta| delta.trial.id == first);
    support::expect_true(
        CHECK,
        "a second handle's sync feeds the first handle's transition and parameters",
        fed.is_some_and(|delta| {
            delta.trial.state == TrialState::Running && delta.trial.params.get("x").is_some()
        }),
        &format!("{:?}", page.deltas),
    );
    support::expect_incompatible(
        CHECK,
        "compatibility checks apply across handles in one study",
        two.write_params(second.id, &[support::cat_param("x", &["a", "b"], 0)]),
    );

    let lost = support::expect_ok(
        CHECK,
        "a transition from a state another handle already left is a lost race",
        two.try_transition(first, TrialState::Waiting, TrialState::Running),
    );
    support::expect_true(
        CHECK,
        "a transition another handle already won returns Ok(false)",
        !lost,
        "Ok(true)",
    );

    support::expect_ok(CHECK, "report must succeed", one.report(first, 1, &[0.25]));
    let later = support::expect_ok(CHECK, "sync must succeed", two.sync(study, page.cursor)).deltas;
    support::expect_true(
        CHECK,
        "an incremental sync on the second handle returns the first handle's later report",
        later.len() == 1
            && later[0].trial.id == first
            && later[0].trial.intermediates == [Intermediate::from((1, vec![0.25]))],
        &format!("{later:?}"),
    );

    let blob = StateBlob::new("shared", 1, serde_json::json!({"rungs": [1, 3]}));
    support::expect_ok(
        CHECK,
        "put_state must succeed",
        one.put_state(Scope::Sampler(study), blob.clone()),
    );
    let read = support::expect_ok(
        CHECK,
        "get_state must succeed",
        two.get_state(&Scope::Sampler(study)),
    );
    support::expect_true(
        CHECK,
        "a second handle reads the state blob the first one wrote",
        read.as_ref() == Some(&blob),
        &format!("{read:?}"),
    );

    support::expect_ok(
        CHECK,
        "set_values must succeed",
        one.set_values(first, &[0.25]),
    );
    support::advance(CHECK, one, first, TrialState::Running, TrialState::Complete);
    support::expect_conflict(
        CHECK,
        "a trial another handle finished is immutable",
        two.report(first, 2, &[0.5]),
    );
}

/// Handles opened separately on one location never share or skip a trial
/// number, even when they create trials at the same instant.
///
/// Pins [`Storage::create_trial`]'s contiguous, race-safe, per-study numbering
/// for workers that each hold their own handle — the guide's "two workers
/// asking for a trial at the same instant get two different numbers with no gap
/// and no duplicate".
pub fn check_handles_number_trials_race_free(
    new_location: &dyn Fn() -> Box<dyn Fn() -> Box<dyn Storage>>,
) {
    const CHECK: &str = "check_handles_number_trials_race_free";
    const HANDLES: usize = 4;
    const PER_HANDLE: usize = 8;
    let open = new_location();
    let storage = open();
    let study = support::single_objective(CHECK, storage.as_ref(), "handle-race");

    let created = support::on_every_handle(open.as_ref(), HANDLES, |handle| {
        (0..PER_HANDLE)
            .map(|_| {
                support::expect_ok(
                    CHECK,
                    "create_trial on its own handle must succeed",
                    handle.create_trial(study, None),
                )
            })
            .collect::<Vec<_>>()
    });
    let mut numbers: Vec<u64> = created.iter().flatten().map(|r| r.number.get()).collect();
    let mut ids: Vec<TrialId> = created.iter().flatten().map(|r| r.id).collect();
    numbers.sort_unstable();
    ids.sort_unstable();
    ids.dedup();
    let total = HANDLES * PER_HANDLE;
    let expected: Vec<u64> = (0..u64::try_from(total).expect("small")).collect();
    support::expect_true(
        CHECK,
        "handles creating trials at once observe every number exactly once, with distinct ids",
        numbers == expected && ids.len() == total,
        &format!("numbers {numbers:?}, {} distinct ids", ids.len()),
    );
}

/// Exactly one of several handles wins one transition.
///
/// Pins [`Storage::try_transition`]'s "under concurrency exactly one caller
/// wins; the losers get `Ok(false)`" for callers that each hold their own
/// handle on the location.
pub fn check_exactly_one_handle_wins_a_transition(
    new_location: &dyn Fn() -> Box<dyn Fn() -> Box<dyn Storage>>,
) {
    const CHECK: &str = "check_exactly_one_handle_wins_a_transition";
    const HANDLES: usize = 4;
    let open = new_location();
    let storage = open();
    let study = support::single_objective(CHECK, storage.as_ref(), "handle-transition");
    let trial = support::new_trial(CHECK, storage.as_ref(), study);

    let outcomes = support::on_every_handle(open.as_ref(), HANDLES, |handle| {
        support::expect_ok(
            CHECK,
            "a contended transition is Ok(true) or Ok(false), never an error",
            handle.try_transition(trial, TrialState::Waiting, TrialState::Running),
        )
    });
    let winners = outcomes.iter().filter(|won| **won).count();
    let state = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial)).state;
    support::expect_true(
        CHECK,
        "exactly one handle wins, and the trial ends in the winner's target state",
        winners == 1 && state == TrialState::Running,
        &format!("{winners} winners, trial is {state:?}"),
    );
}

/// Of several handles racing to create the first study, exactly one wins.
///
/// Pins [`StudyCatalog::create_if_empty`](crate::storage::StudyCatalog::create_if_empty)'s
/// "the empty check and insertion are one operation" and the guide's
/// "creating a study in a non-empty storage is an error, atomically, so two
/// racing creators cannot both win", for creators that each hold their own
/// handle. A backend without the optional catalog capability skips it, as
/// [`check_study_catalog_create_if_empty_is_atomic`](super::check_study_catalog_create_if_empty_is_atomic)
/// does.
pub fn check_study_catalog_create_if_empty_is_atomic_across_handles(
    new_location: &dyn Fn() -> Box<dyn Fn() -> Box<dyn Storage>>,
) {
    const CHECK: &str = "check_study_catalog_create_if_empty_is_atomic_across_handles";
    const HANDLES: usize = 4;
    let open = new_location();
    if open().study_catalog().is_none() {
        return;
    }
    let outcomes = support::on_every_handle(open.as_ref(), HANDLES, |handle| {
        support::expect_ok(
            CHECK,
            "create_if_empty on its own handle returns an outcome, not an error",
            StudyLocator::new(handle).create_if_empty(StudyConfig::new("race")),
        )
    });
    let created = outcomes
        .iter()
        .filter(|outcome| matches!(outcome, StudyCreateOutcome::Created(_)))
        .count();
    let listed = support::expect_ok(
        CHECK,
        "a fresh handle must list the catalog",
        StudyLocator::new(open().as_ref()).list_studies(),
    );
    support::expect_true(
        CHECK,
        "exactly one handle creates the study, the others observe Occupied, and one study exists",
        created == 1 && listed.len() == 1,
        &format!("outcomes {outcomes:?}, listed {listed:?}"),
    );
}
