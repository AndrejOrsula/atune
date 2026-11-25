//! Leader/follower group commit across concurrent calls of one journal
//! handle.
//!
//! Each test holds the handle's in-process mutex while its writers queue, one
//! at a time and in writer order, so the first writer to reach the append
//! lock finds every other one queued behind it. Releasing the mutex lets the
//! writers run; a test then reads each writer's answer and the durable
//! publications the writers made between them.

use super::lock::FileLock;
use super::record::Op;
use super::state::JournalState;
use super::{JournalOptions, JournalStorage, journal_storage, log, tests};
use crate::clock::{Clock, SystemClock};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, WorkerId};
use crate::storage::{Scope, StateBlob, Storage};
use crate::study::StudyConfig;
use crate::test_support::TempDir;
use crate::trial::TrialState;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

/// Writers in the tests that queue a fixed number.
const WRITERS: usize = 8;

/// How long a test waits for its writers to make progress before it fails
/// rather than hangs. On a shared disk under load the writers can be slow
/// in total, so only a stall this long counts as a hang.
const PATIENCE: Duration = Duration::from_mins(1);

/// One writer's call on the shared handle.
type Write<T> = Box<dyn FnOnce(&JournalStorage) -> Result<T> + Send>;

/// Boxes a writer's call.
fn write<T>(call: impl FnOnce(&JournalStorage) -> Result<T> + Send + 'static) -> Write<T> {
    Box::new(call)
}

/// Opens the journal in `dir` with `options` and creates one study in it.
fn opened(dir: &TempDir, options: JournalOptions) -> (Arc<JournalStorage>, StudyId) {
    let storage = JournalStorage::try_new_with_options(dir.join("study.jsonl"), options)
        .expect("open the journal");
    let study = storage
        .create_study(StudyConfig::new("leader"))
        .expect("create the study");
    (Arc::new(storage), study)
}

/// A second handle on the journal in `dir`, which replays what the first
/// published.
fn reopened(dir: &TempDir) -> JournalStorage {
    JournalStorage::try_new(dir.join("study.jsonl")).expect("reopen the journal")
}

/// The user attribute key writer `writer` sets.
fn key(writer: usize) -> String {
    format!("w{writer}")
}

/// The study user attribute keys `storage` holds.
fn keys(storage: &JournalStorage, study: StudyId) -> Vec<String> {
    storage
        .study_user_attrs(study)
        .expect("study attributes")
        .into_keys()
        .collect()
}

/// Waits until `writers` writers are queued on `storage`.
fn wait_for_queued(storage: &JournalStorage, writers: usize) {
    let deadline = Instant::now() + PATIENCE;
    while storage.queued_writers() < writers {
        assert!(
            Instant::now() < deadline,
            "{} of {writers} writers queued after {PATIENCE:?}",
            storage.queued_writers()
        );
        thread::yield_now();
    }
}

/// Runs each of `writes` on its own thread, queued in order behind the
/// handle's mutex, then lets them run. Returns each writer's answer, `None`
/// for a writer that panicked, and the publications they made in total.
fn queued_in_order<T: Send + 'static>(
    storage: &Arc<JournalStorage>,
    writes: Vec<Write<T>>,
) -> (Vec<Option<Result<T>>>, usize) {
    let count = writes.len();
    let held = storage.inner.lock().expect("hold the handle's mutex");
    let (sender, answers) = mpsc::channel();
    for (writer, call) in writes.into_iter().enumerate() {
        let shared = Arc::clone(storage);
        let sender = sender.clone();
        thread::spawn(move || {
            log::take_publications();
            let answer = call(&shared);
            let _ = sender.send((writer, answer, log::take_publications()));
        });
        wait_for_queued(storage, writer + 1);
    }
    drop(sender);
    drop(held);
    collect(&answers, count, &|| 0)
}

/// Receives every writer's answer until the last writer has finished,
/// failing once neither an answer arrives nor `progress` grows for
/// [`PATIENCE`].
fn collect<T>(
    answers: &mpsc::Receiver<(usize, Result<T>, usize)>,
    count: usize,
    progress: &dyn Fn() -> usize,
) -> (Vec<Option<Result<T>>>, usize) {
    let mut collected: Vec<Option<Result<T>>> = (0..count).map(|_| None).collect();
    let mut published = 0;
    let mut seen = progress();
    let mut stalled_since = Instant::now();
    loop {
        match answers.recv_timeout(Duration::from_millis(100)) {
            Ok((writer, answer, publications)) => {
                collected[writer] = Some(answer);
                published += publications;
                stalled_since = Instant::now();
            }
            Err(RecvTimeoutError::Disconnected) => return (collected, published),
            Err(RecvTimeoutError::Timeout) => {
                let now = progress();
                if now != seen {
                    seen = now;
                    stalled_since = Instant::now();
                }
                assert!(
                    stalled_since.elapsed() < PATIENCE,
                    "no writer made progress for {PATIENCE:?}"
                );
            }
        }
    }
}

/// Writers queued behind one another publish once between them, and each
/// gets the answer it would get alone: of two writers racing for one trial,
/// the one queued first wins. Each winner previously published on its own.
#[test]
fn concurrent_writers_of_one_handle_share_one_publication() {
    let dir = tests::temp_dir("leader-share");
    let (storage, study) = opened(&dir, JournalOptions::new());
    let trials: Vec<TrialId> = (0..WRITERS)
        .map(|_| storage.create_trial(study, None).expect("trial").id)
        .collect();
    let writes: Vec<Write<bool>> = (0..2 * WRITERS)
        .map(|writer| {
            let trial = trials[writer % WRITERS];
            write(move |storage| {
                storage.try_transition(trial, TrialState::Waiting, TrialState::Running)
            })
        })
        .collect();

    let (answers, published) = queued_in_order(&storage, writes);

    let won: Vec<bool> = answers
        .into_iter()
        .map(|answer| answer.expect("answered").expect("transition"))
        .collect();
    assert_eq!(won, [[true; WRITERS], [false; WRITERS]].concat());
    assert_eq!(published, 1, "publications of {WRITERS} queued winners");
    let replayed = reopened(&dir);
    for trial in trials {
        assert_eq!(
            replayed.get_trial(trial).expect("trial").state,
            TrialState::Running
        );
    }
}

/// A record memory cannot apply fails the writers planned into its group,
/// whose records it publishes none of, and the handle re-reads before the
/// writers queued behind them, which the next leader publishes.
#[test]
fn an_apply_failure_fails_the_writers_planned_into_its_group() {
    for failing in [2, WRITERS - 1] {
        let dir = tests::temp_dir("leader-apply");
        let (storage, study) = opened(&dir, JournalOptions::new());
        let writes: Vec<Write<()>> = (0..WRITERS)
            .map(|writer| {
                write(move |storage: &JournalStorage| {
                    // The first writer leads, and only the leader applies.
                    if writer == 0 {
                        journal_storage::fail_apply_after(u32::try_from(failing).expect("small"));
                    }
                    storage.set_study_user_attr(study, &key(writer), serde_json::json!(writer))
                })
            })
            .collect();

        let (answers, published) = queued_in_order(&storage, writes);

        for (writer, answer) in answers.into_iter().enumerate() {
            let answer = answer.expect("answered");
            if writer <= failing {
                assert!(matches!(answer, Err(Error::Storage(_))), "{answer:?}");
            } else {
                answer.expect("a writer queued behind the failure");
            }
        }
        let survivors: Vec<String> = (failing + 1..WRITERS).map(key).collect();
        assert_eq!(published, usize::from(!survivors.is_empty()));
        assert_eq!(keys(&reopened(&dir), study), survivors);
        assert_eq!(keys(&storage, study), survivors, "memory re-read");
    }
}

/// A group whose publication fails fails every writer planned into it, even
/// one whose own answer planned no record: that answer was planned against
/// the records that did not publish.
#[test]
fn a_failed_publication_fails_every_writer_in_its_group() {
    let dir = tests::temp_dir("leader-sync");
    let (storage, study) = opened(&dir, JournalOptions::new());
    let trial = storage.create_trial(study, None).expect("trial").id;
    let mut writes: Vec<Write<bool>> = vec![write(move |storage| {
        // The leader publishes the group, so its injected fault fails it.
        super::extent::fail_next_data_sync();
        storage.try_transition(trial, TrialState::Waiting, TrialState::Running)
    })];
    writes.extend((1..WRITERS).map(|_| {
        write(move |storage: &JournalStorage| {
            storage.try_transition(trial, TrialState::Waiting, TrialState::Running)
        })
    }));

    let (answers, published) = queued_in_order(&storage, writes);

    for answer in answers {
        let answer = answer.expect("answered");
        assert!(matches!(answer, Err(Error::Storage(_))), "{answer:?}");
    }
    assert_eq!(published, 0);
    assert_eq!(
        reopened(&dir).get_trial(trial).expect("trial").state,
        TrialState::Waiting
    );
    assert_eq!(
        storage.get_trial(trial).expect("trial").state,
        TrialState::Waiting,
        "memory re-read"
    );
    assert!(
        storage
            .try_transition(trial, TrialState::Waiting, TrialState::Running)
            .expect("the next call")
    );
}

/// Overwrites one state of `study` twenty times, so the journal holds
/// records a compaction drops.
fn superseded(storage: &JournalStorage, study: StudyId) {
    for round in 0..20 {
        let blob = StateBlob::new("test.superseded", 1, serde_json::json!(vec![round; 100]));
        storage
            .put_state(Scope::Named(study, "superseded".into()), blob)
            .expect("overwrite a state");
    }
}

/// A writer whose record the byte cap defers behind a group is planned
/// under the next leader, which compacts first; the writers behind it
/// group again. Three publications, not one per writer.
#[test]
fn a_writer_deferred_by_the_byte_cap_is_planned_under_the_next_leader() {
    let dir = tests::temp_dir("leader-cap");
    let (storage, study) = opened(&dir, JournalOptions::new());
    superseded(&storage, study);
    let path = dir.join("study.jsonl");
    let before = super::test_support::logical_len(&path);
    // A probe record as long as each writer's.
    storage
        .set_study_user_attr(study, "zz", serde_json::json!(9))
        .expect("probe");
    let record = super::test_support::logical_len(&path) - before;
    let cap = super::test_support::logical_len(&path) + 3 * record + record / 2;
    drop(storage);
    let storage = Arc::new(
        JournalStorage::try_new_with_options(
            &path,
            JournalOptions::new().max_journal_bytes(usize::try_from(cap).expect("cap fits")),
        )
        .expect("reopen under the cap"),
    );
    let writes: Vec<Write<()>> = (0..WRITERS)
        .map(|writer| {
            write(move |storage: &JournalStorage| {
                storage.set_study_user_attr(study, &key(writer), serde_json::json!(writer))
            })
        })
        .collect();

    let (answers, published) = queued_in_order(&storage, writes);

    for answer in answers {
        answer.expect("answered").expect("set an attribute");
    }
    // Three that fit; the compaction carrying the fourth; the last four.
    assert_eq!(published, 3);
    let mut expected: Vec<String> = (0..WRITERS).map(key).collect();
    expected.push("zz".into());
    assert_eq!(keys(&reopened(&dir), study), expected);
}

/// A leader that panics while planning drops the jobs it took, so their
/// writers fail instead of waiting forever, and the handle, whose mutex the
/// panic poisoned, refuses the next call instead of hanging it.
#[test]
fn a_leader_that_panics_fails_its_followers_instead_of_hanging_them() {
    let dir = tests::temp_dir("leader-panic");
    let (storage, study) = opened(&dir, JournalOptions::new());
    let mut writes: Vec<Write<()>> = vec![write(|storage| {
        storage.mutate(|_: &JournalState, _: u64| -> Result<(Option<Op>, ())> {
            panic!("injected planning panic")
        })
    })];
    writes.extend((1..WRITERS).map(|writer| {
        write(move |storage: &JournalStorage| {
            storage.set_study_user_attr(study, &key(writer), serde_json::json!(writer))
        })
    }));

    let (answers, published) = queued_in_order(&storage, writes);

    assert!(answers[0].is_none(), "the leader panicked");
    for answer in &answers[1..] {
        assert!(
            matches!(answer, Some(Err(Error::Storage(detail))) if detail.contains("panicked")),
            "{answer:?}"
        );
    }
    assert_eq!(published, 0);
    let next = storage.set_study_user_attr(study, "after", serde_json::json!(0));
    assert!(
        matches!(&next, Err(Error::Storage(detail)) if detail.contains("poisoned")),
        "{next:?}"
    );
    assert_eq!(keys(&reopened(&dir), study).len(), 0);
}

/// A round that cannot take the append lock fails every queued writer with
/// the lock's error at once, instead of leaving each to wait out its own
/// timeout behind the others, and the next call after the lock frees
/// succeeds.
#[test]
fn a_round_that_cannot_lock_fails_every_queued_writer() {
    let dir = tests::temp_dir("leader-lock");
    let options = JournalOptions::new()
        .lock_timeout_millis(200)
        .lock_grace_millis(600_000);
    let (storage, study) = opened(&dir, options);
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let held = FileLock::acquire(
        storage.lock_path(),
        WorkerId::new(99),
        &clock,
        600_000,
        1_000,
    )
    .expect("hold the append lock elsewhere");
    let writes: Vec<Write<()>> = (0..WRITERS)
        .map(|writer| {
            write(move |storage: &JournalStorage| {
                storage.set_study_user_attr(study, &key(writer), serde_json::json!(writer))
            })
        })
        .collect();

    let (answers, published) = queued_in_order(&storage, writes);

    for answer in answers {
        let answer = answer.expect("answered");
        assert!(
            matches!(&answer, Err(Error::Storage(detail)) if detail.contains("timed out")),
            "{answer:?}"
        );
    }
    assert_eq!(published, 0);
    drop(held);
    storage
        .set_study_user_attr(study, "after", serde_json::json!(0))
        .expect("the next call once the lock is free");
    assert_eq!(keys(&reopened(&dir), study), ["after"]);
}

/// Writers that arrive while others lead, without any queued behind a held
/// mutex, all finish with their own answers and every record lands: no
/// wakeup is lost and no writer waits forever.
#[test]
fn writers_arriving_while_others_lead_all_finish() {
    const THREADS: usize = 16;
    const EACH: usize = 20;
    let dir = tests::temp_dir("leader-arrivals");
    let (storage, study) = opened(&dir, JournalOptions::new());
    let (sender, answers) = mpsc::channel();
    let done = Arc::new(AtomicUsize::new(0));
    for thread in 0..THREADS {
        let storage = Arc::clone(&storage);
        let sender = sender.clone();
        let done = Arc::clone(&done);
        thread::spawn(move || {
            log::take_publications();
            let answer = (0..EACH).try_for_each(|each| {
                let key = format!("t{thread:02}-{each:02}");
                storage.set_study_user_attr(study, &key, serde_json::json!(each))?;
                let attrs = storage.study_user_attrs(study)?;
                if attrs.get(&key) == Some(&serde_json::json!(each)) {
                    done.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                } else {
                    Err(Error::Storage(format!("{key} is missing after its write")))
                }
            });
            let _ = sender.send((thread, answer, log::take_publications()));
        });
    }
    drop(sender);

    let (answers, published) = collect(&answers, THREADS, &|| done.load(Ordering::Relaxed));

    for answer in answers {
        answer.expect("finished").expect("every write and read");
    }
    assert!(published <= THREADS * EACH, "{published} publications");
    assert_eq!(keys(&reopened(&dir), study).len(), THREADS * EACH);
    assert_eq!(storage.queued_writers(), 0);
}
