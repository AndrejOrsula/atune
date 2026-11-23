//! Behavioural tests for the journal backend.
//!
//! The conformance suite proves the backend upholds the shared [`Storage`]
//! contract; it runs as `#[test]`s below via the exported macro, exactly the
//! way an out-of-tree backend would run it. These tests cover the properties
//! the trait cannot express — durability, resume-by-replay, `kill -9`
//! recovery, snapshots, cross-handle visibility and fail-over — which the
//! module docs put on the journal itself.
// Design provenance:
// the storage seam — `docs/concepts/storage.md`.

#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

use super::lock::FileLock;
use super::log::Log;
use super::record::{Op, OpRecord};
use super::{Durability, FailedOver, JournalOptions, JournalStorage};
use crate::attrs::UserAttrs;
use crate::clock::{Clock, ManualClock};
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::space::{Assignment, Distribution, ParamValue};
use crate::storage;
use crate::storage::lifecycle::{
    ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest, RenewRequest,
    ReservationOutcome, ReserveAndCreateRequest, TerminalOutcome, TerminalRequest,
    TrialReservation,
};
use crate::storage::{
    Cursor, DEFAULT_OUTBOX_PAGE_MAX_BYTES, FinalizationIntent, FinalizedStateRequest, ImportBatch,
    ImportOutcome, ImportStudy, ImportTrial, ImportTrialOutcome, OutboxAdvanceRequest,
    OutboxEffect, OutboxEffectCompletion, OutboxEffectIntent, OutboxEffectKey, OutboxPageRequest,
    OutboxPhase, ParamWrite, ReplacementSpec, Scope, StateBlob, Storage, StudyCatalog,
    StudyCreateOutcome, StudyLoadOutcome, StudySummary,
};
use crate::study::runtime::LeaseGuard;
use crate::study::{Direction, StudyConfig};
use crate::telemetry::{ActiveTrialLeaseGauge, METRICS_TARGET, OperationId};
use crate::trial::{Intermediate, TrialState, TrialTemplate};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Default)]
struct CapturedMetric {
    metric: String,
    outcome: String,
    value: Option<u64>,
}

impl Visit for CapturedMetric {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        if field.name() == "value" {
            self.value = format!("{value:?}").parse().ok();
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        match field.name() {
            "metric" => self.metric = value.to_owned(),
            "outcome" => self.outcome = value.to_owned(),
            _ => {}
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        if field.name() == "value" {
            self.value = Some(value);
        }
    }
}

#[derive(Debug)]
struct MetricCapture {
    events: Arc<Mutex<Vec<CapturedMetric>>>,
}

impl Subscriber for MetricCapture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == METRICS_TARGET
    }

    fn new_span(&self, _span: &Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }

    fn record(&self, _span: &span::Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut captured = CapturedMetric::default();
        event.record(&mut captured);
        self.events
            .lock()
            .expect("journal metric capture mutex poisoned")
            .push(captured);
    }

    fn enter(&self, _span: &span::Id) {}

    fn exit(&self, _span: &span::Id) {}
}

fn capture_metrics(f: impl FnOnce()) -> Vec<CapturedMetric> {
    tests::open_global_gates();
    let events = Arc::new(Mutex::new(Vec::new()));
    subscriber::with_default(
        MetricCapture {
            events: Arc::clone(&events),
        },
        f,
    );
    Arc::try_unwrap(events)
        .expect("metric capture has no outstanding subscribers")
        .into_inner()
        .expect("journal metric capture mutex poisoned")
}

// =========================================================================
// a self-cleaning temp directory
// =========================================================================

use crate::clock::SystemClock;
use crate::error;
use crate::pareto::constraint;
use crate::storage::{FinalizationAcquireRequest, ReplacementOutcome, SyncPage, TrialOwnerToken};
use crate::study::runtime;
use crate::telemetry::tests;
pub(super) use crate::test_support::TempDir;
use crate::trial::TrialDelta;
use std::cell::RefCell;
#[cfg(unix)]
use std::ffi::OsString;
use std::fmt::Debug;
use std::fs::OpenOptions;
#[cfg(unix)]
use std::fs::Permissions;
#[cfg(unix)]
use std::os::unix;
use std::process::Command;
use std::rc::Rc;
use std::sync::atomic::AtomicU64;
use std::sync::{OnceLock, atomic};
use std::time::{Duration, SystemTime};
use std::{env, fs, io, process, thread};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Record};
use tracing::{Subscriber, span, subscriber};

/// Creates a fresh temp directory whose name carries `journal-<tag>`.
pub(super) fn temp_dir(tag: &str) -> TempDir {
    TempDir::new(&format!("journal-{tag}"))
}

/// The prefix every directory the conformance factories build carries.
///
/// Disjoint from every [`TempDir`] name (`atune-<test target>-…`), deliberately:
/// the sweep below must never be able to reach a directory belonging to this
/// binary's other tests or to `journal_concurrency`, `journal_recovery`,
/// `journal_nfs` or `journal_goldens`, which run as separate binaries *at the
/// same time* under `cargo test --workspace` and clean up after themselves
/// properly.
const CONFORMANCE_PREFIX: &str = "atune-journal-conformance";

/// The **one** directory a whole run of this binary builds conformance journals
/// in.
///
/// The conformance macro's factory signature is `Fn() -> Box<dyn Storage>`, with
/// nowhere to park a [`TempDir`] guard, so its journals cannot be cleaned by
/// `Drop`. This used to `Box::leak` a *fresh* `TempDir` per call, which is
/// unbounded in the run *and* in history: by the time a reviewer counted, this
/// suite had left **10 904 directories** under `/tmp`. One root per process
/// bounds a run at one directory; sweeping stale siblings when that root is
/// created bounds the history at one, which is the part that actually mattered.
fn conformance_root() -> &'static Path {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| {
        sweep_stale_conformance_dirs();
        let path = env::temp_dir().join(format!("{CONFORMANCE_PREFIX}-{}", process::id()));
        fs::create_dir_all(&path).expect("create the conformance root");
        path
    })
}

/// Removes the roots earlier runs of *this* suite left behind.
///
/// Two guards keep it off anything else: the name must carry
/// [`CONFORMANCE_PREFIX`], and the directory must be older than `STALE`, which
/// no live run ever is — this binary finishes in seconds. Every failure is
/// ignored, because a tidy-up must never be able to fail a test.
fn sweep_stale_conformance_dirs() {
    /// Older than this and no run can still be using it.
    const STALE: Duration = Duration::from_mins(10);

    let Ok(entries) = fs::read_dir(env::temp_dir()) else {
        return;
    };
    let now = SystemTime::now();
    let readable_entries = entries.flatten();
    for entry in readable_entries {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.starts_with(CONFORMANCE_PREFIX) || !entry.file_type().is_ok_and(|k| k.is_dir()) {
            continue;
        }
        let stale = entry
            .metadata()
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(|when| now.duration_since(when).ok())
            .is_some_and(|age| age > STALE);
        if stale {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

/// A journal in a fresh temp directory, plus the directory that owns its life.
fn journal(tag: &str) -> (JournalStorage, TempDir) {
    let dir = temp_dir(tag);
    let storage = JournalStorage::try_new(dir.join("study.jsonl")).expect("open a fresh journal");
    (storage, dir)
}

/// A journal whose clock and worker the test controls.
fn journal_with(
    tag: &str,
    options: impl FnOnce(JournalOptions) -> JournalOptions,
) -> (JournalStorage, TempDir) {
    let dir = temp_dir(tag);
    let storage = JournalStorage::try_new_with_options(
        dir.join("study.jsonl"),
        options(JournalOptions::new()),
    )
    .expect("open a fresh journal");
    (storage, dir)
}

/// Captures every entry below `root`, including side-file contents.
fn directory_snapshot(root: &Path) -> Vec<(PathBuf, Option<Vec<u8>>)> {
    fn visit(root: &Path, directory: &Path, entries: &mut Vec<(PathBuf, Option<Vec<u8>>)>) {
        for entry in fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let relative = path.strip_prefix(root).unwrap().to_path_buf();
            let file_type = entry.file_type().unwrap();
            if file_type.is_dir() {
                entries.push((relative, None));
                visit(root, &path, entries);
            } else {
                entries.push((relative, Some(fs::read(path).unwrap())));
            }
        }
    }

    let mut entries = Vec::new();
    visit(root, root, &mut entries);
    entries.sort_by(|left, right| left.0.cmp(&right.0));
    entries
}

// =========================================================================
// the inherited conformance suite — the acceptance test
// =========================================================================

mod conformance {
    //! The shared storage conformance suite, unchanged, against a fresh journal in
    //! a temp directory. This is the acceptance test for the whole backend: the
    //! journal is a [`Storage`], so it must pass every check
    //! [`MemStorage`](crate::storage::MemStorage) passes.

    use crate::storage::{JournalStorage, Storage};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A fresh **journal file** per check, all of them inside the one directory
    /// [`conformance_root`](super::conformance_root) hands out.
    ///
    /// The macro's factory signature is `Fn() -> Box<dyn Storage>`, with nowhere
    /// to park a `TempDir` guard, so nothing here can be cleaned by `Drop` —
    /// which is why the directory is shared rather than one per call.
    fn fresh() -> Box<dyn Storage> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = super::conformance_root().join(format!("study-{n}.jsonl"));
        Box::new(JournalStorage::try_new(path).expect("open a fresh journal")) as Box<dyn Storage>
    }

    crate::storage_conformance_tests!(fresh);
    crate::lifecycle_conformance_tests!(fresh);
    crate::lifecycle_state_conformance_tests!(fresh);
    crate::outbox_conformance_tests!(fresh);
}

mod location_conformance {
    //! The opt-in location suite: each check gets a fresh journal path, and
    //! every call of its opener opens one more writable handle on that file —
    //! a reopen after the last handle was dropped, or a second live handle.

    use crate::storage::{JournalStorage, Storage};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn fresh_location() -> Box<dyn Fn() -> Box<dyn Storage>> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = super::conformance_root().join(format!("location-{n}.jsonl"));
        Box::new(move || {
            Box::new(JournalStorage::try_new(&path).expect("open a journal handle"))
                as Box<dyn Storage>
        })
    }

    crate::storage_location_conformance_tests!(fresh_location);
    crate::lifecycle_location_conformance_tests!(fresh_location);
}

#[test]
fn the_aggregate_conformance_runner_is_green() {
    let root = conformance_root();
    let counter = AtomicU64::new(0);
    let factory = || {
        let n = counter.fetch_add(1, atomic::Ordering::Relaxed);
        Box::new(JournalStorage::try_new(root.join(format!("agg-{n}.jsonl"))).unwrap())
            as Box<dyn Storage>
    };
    storage::conformance::run_all(&factory);
}

/// The conformance factories must leave **one** directory per run, not one per
/// call.
///
/// The `Box::leak` they used to do was unbounded twice over — per call within a
/// run, and per run forever — and it went unnoticed until a reviewer counted
/// 10 904 directories under `/tmp`. Counting only this process's own root keeps
/// the assertion immune to whatever a concurrently-running binary is doing.
#[test]
fn the_conformance_factories_leave_at_most_one_directory_behind() {
    // Touch both factories, several times each, exactly as a full run does.
    let root = conformance_root();
    for n in 0..8 {
        let path = root.join(format!("leak-check-{n}.jsonl"));
        drop(JournalStorage::try_new(path).expect("open a fresh journal"));
    }

    let mine = format!("{CONFORMANCE_PREFIX}-{}", process::id());
    let count = fs::read_dir(env::temp_dir())
        .expect("read the temp directory")
        .flatten()
        .filter(|entry| {
            entry.file_name().to_str().is_some_and(|name| name == mine)
                && entry.file_type().is_ok_and(|kind| kind.is_dir())
        })
        .count();

    assert_eq!(
        count, 1,
        "one conformance root per process, not one per call"
    );
}

#[test]
fn study_catalog_is_opted_in_and_replays_identity_queries() {
    let dir = temp_dir("catalog");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new(&path).unwrap();
    let catalog = storage
        .study_catalog()
        .expect("journal must opt into StudyCatalog");

    assert_eq!(
        catalog
            .create_if_empty(StudyConfig::new("catalog").with_seed(7))
            .unwrap(),
        StudyCreateOutcome::Created(StudyId::new(0))
    );
    storage.create_study(StudyConfig::new("duplicate")).unwrap();
    storage.create_study(StudyConfig::new("duplicate")).unwrap();

    assert_eq!(
        catalog.list_studies().unwrap(),
        vec![
            StudySummary::new(StudyId::new(0), "catalog"),
            StudySummary::new(StudyId::new(1), "duplicate"),
            StudySummary::new(StudyId::new(2), "duplicate"),
        ]
    );
    assert_eq!(
        catalog.find_by_name("duplicate").unwrap(),
        StudyLoadOutcome::Conflict
    );

    drop(storage);
    let resumed = JournalStorage::try_new(&path).unwrap();
    assert_eq!(
        resumed.study_catalog().unwrap().list_studies().unwrap(),
        vec![
            StudySummary::new(StudyId::new(0), "catalog"),
            StudySummary::new(StudyId::new(1), "duplicate"),
            StudySummary::new(StudyId::new(2), "duplicate"),
        ]
    );
}

// =========================================================================
// resume is replay
// =========================================================================

#[test]
fn a_dropped_journal_reopens_to_the_same_state() {
    let dir = temp_dir("resume");
    let path = dir.join("study.jsonl");

    let (study, trial) = {
        let storage = JournalStorage::try_new(&path).unwrap();
        let study = storage
            .create_study(StudyConfig::new("resume").with_seed(11))
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap();
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        storage
            .write_params(
                trial.id,
                &[ParamWrite {
                    name: "lr".into(),
                    distribution: Distribution::try_new_with_float(0.0, 1.0).unwrap(),
                    value: ParamValue::F64(0.5),
                }],
            )
            .unwrap();
        storage.report(trial.id, 1, &[0.9]).unwrap();
        storage.set_values(trial.id, &[0.42]).unwrap();
        storage
            .try_transition(trial.id, TrialState::Running, TrialState::Complete)
            .unwrap();
        (study, trial.id)
    };

    // A second handle — stand-in for a second process — replays the file.
    let resumed = JournalStorage::try_new(&path).unwrap();
    assert_eq!(resumed.study_config(study).unwrap().seed(), 11);
    let frozen = resumed.get_trial(trial).unwrap();
    assert_eq!(frozen.state, TrialState::Complete);
    assert_eq!(frozen.params.get("lr"), Some(&ParamValue::F64(0.5)));
    assert_eq!(frozen.values, Some(vec![0.42]));
    assert_eq!(frozen.objective_value(), Some(&[0.42][..]));

    // Numbering continues where the file left off.
    let next = resumed.create_trial(study, None).unwrap();
    assert_eq!(next.number.get(), 1);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one recovery test covers replay, snapshots, arity fencing, and stale tokens"
)]
fn lifecycle_metadata_replays_through_snapshot_and_stale_tokens_are_fenced() {
    let dir = temp_dir("lifecycle-replay");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(10_000));
    let options = || {
        JournalOptions::new()
            .worker(WorkerId::new(7))
            .clock(Arc::clone(&clock) as Arc<dyn Clock>)
            .snapshot_every(Some(1))
    };

    let (study, trial, first, before_reopen) = {
        let storage = JournalStorage::try_new_with_options(&path, options()).unwrap();
        let study = storage
            .create_study(StudyConfig::new("lifecycle-replay"))
            .unwrap();
        let reservation = match storage
            .trial_lifecycle()
            .unwrap()
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
            .unwrap()
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => panic!("reservation should fit"),
        };
        let trial = reservation.trial_id();
        let scope = Scope::Trial(trial);
        let first = storage
            .trial_lifecycle()
            .unwrap()
            .claim(
                ClaimRequest::new(
                    ClaimTarget::Reservation(reservation),
                    WorkerId::new(11),
                    101,
                )
                .with_state(
                    scope,
                    StateBlob::new("claim", 1, serde_json::json!({"step": 1})),
                ),
            )
            .unwrap();
        let renewed = storage
            .trial_lifecycle()
            .unwrap()
            .renew(RenewRequest::new(first, 202))
            .unwrap();
        assert_eq!(renewed.heartbeat_seq(), 2);
        let constraint_scope = constraint::constraint_scope(study, trial);
        storage
            .trial_lifecycle()
            .unwrap()
            .fenced_mutate(FencedMutationRequest::new(
                first,
                FencedMutation::PutConstraints {
                    scope: constraint_scope,
                    blob: StateBlob::new(
                        "atune.constraints",
                        1,
                        serde_json::json!({"values": [0.1, -0.2]}),
                    ),
                    arity: 2,
                },
            ))
            .unwrap();
        storage.snapshot().unwrap();
        let before_reopen = storage.ops().unwrap();
        assert!(
            String::from_utf8(storage.inner.lock().unwrap().log.virtual_stream().unwrap())
                .unwrap()
                .lines()
                .any(|line| line.contains("lifecycle-claim"))
        );
        assert!(
            String::from_utf8(storage.inner.lock().unwrap().log.virtual_stream().unwrap())
                .unwrap()
                .lines()
                .any(|line| line.contains("put-constraints"))
        );
        (study, trial, first, before_reopen)
    };

    let resumed = JournalStorage::try_new_with_options(&path, options()).unwrap();
    assert_eq!(resumed.ops().unwrap(), before_reopen);
    let observed = resumed.trial_lifecycle().unwrap().observe(trial).unwrap();
    assert_eq!(observed.owner(), Some(WorkerId::new(11)));
    assert_eq!(observed.epoch(), first.epoch());
    assert_eq!(observed.heartbeat_millis(), Some(202));
    assert_eq!(observed.heartbeat_seq(), 2);
    assert_eq!(
        resumed
            .get_state(&Scope::Trial(trial))
            .unwrap()
            .unwrap()
            .data,
        serde_json::json!({"step": 1})
    );
    let constraint_scope = constraint::constraint_scope(study, trial);
    assert_eq!(
        resumed.get_state(&constraint_scope).unwrap().unwrap().data,
        serde_json::json!({"values": [0.1, -0.2]})
    );
    assert!(matches!(
        resumed
            .trial_lifecycle()
            .unwrap()
            .fenced_mutate(FencedMutationRequest::new(
                first,
                FencedMutation::PutConstraints {
                    scope: constraint_scope.clone(),
                    blob: StateBlob::new(
                        "atune.constraints",
                        1,
                        serde_json::json!({"values": [0.3, 0.4, 0.5]}),
                    ),
                    arity: 3,
                },
            )),
        Err(error::Error::Conflict(_))
    ));
    assert!(matches!(
        resumed
            .trial_lifecycle()
            .unwrap()
            .fenced_mutate(FencedMutationRequest::new(
                first,
                FencedMutation::PutState {
                    scope: constraint_scope.clone(),
                    blob: StateBlob::new("bypass", 1, serde_json::json!({"values": [9.0, 9.0]}),),
                },
            )),
        Err(error::Error::Conflict(_))
    ));

    resumed
        .trial_lifecycle()
        .unwrap()
        .fenced_mutate(FencedMutationRequest::new(first, FencedMutation::Pause))
        .unwrap();
    let second = resumed
        .trial_lifecycle()
        .unwrap()
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(trial),
            WorkerId::new(12),
            303,
        ))
        .unwrap();
    assert!(second.epoch() > first.epoch());
    let before_stale = resumed.ops().unwrap();
    assert!(matches!(
        resumed
            .trial_lifecycle()
            .unwrap()
            .renew(RenewRequest::new(first, 404)),
        Err(error::Error::LeaseLost)
    ));
    assert!(matches!(
        resumed
            .trial_lifecycle()
            .unwrap()
            .fenced_mutate(FencedMutationRequest::new(
                first,
                FencedMutation::Report {
                    step: 1,
                    values: vec![0.5],
                },
            )),
        Err(error::Error::LeaseLost)
    ));
    assert!(matches!(
        resumed
            .trial_lifecycle()
            .unwrap()
            .terminal(TerminalRequest::new(
                first,
                TerminalOutcome::Complete(vec![0.5]),
            )),
        Err(error::Error::LeaseLost)
    ));
    assert_eq!(resumed.ops().unwrap(), before_stale);
    assert_eq!(resumed.get_trial(trial).unwrap().state, TrialState::Running);
    assert_eq!(
        resumed
            .trial_lifecycle()
            .unwrap()
            .observe(trial)
            .unwrap()
            .owner(),
        Some(WorkerId::new(12))
    );

    // Keep the study live through a second reopen: the current metadata, not
    // the stale token, is what the snapshot/log pair must reconstruct.
    resumed.snapshot().unwrap();
    drop(resumed);
    let reopened = JournalStorage::try_new_with_options(&path, options()).unwrap();
    let final_observation = reopened.trial_lifecycle().unwrap().observe(trial).unwrap();
    assert_eq!(final_observation.owner(), Some(WorkerId::new(12)));
    assert_eq!(final_observation.epoch(), second.epoch());
    assert_eq!(final_observation.heartbeat_seq(), 3);
    assert_eq!(
        reopened.get_state(&constraint_scope).unwrap().unwrap().data,
        serde_json::json!({"values": [0.1, -0.2]})
    );
    assert_eq!(
        reopened.study_config(study).unwrap().name(),
        "lifecycle-replay"
    );
}

/// a records cap that the shadow reaches after a trial is claimed also
/// refuses that trial's terminal cleanup. The import must still fail with the
/// cap's typed `ResourceLimit`, as a cap reached before the claim does, not an
/// untyped cleanup failure, and leave the journal untouched.
#[test]
fn atomic_import_under_a_tight_records_cap_refuses_with_the_typed_limit() {
    let batch = ImportBatch {
        studies: vec![ImportStudy {
            config: StudyConfig::new("imported"),
            user_attrs: UserAttrs::new(),
        }],
        trials: vec![ImportTrial {
            study: 0,
            params: Vec::new(),
            intermediates: vec![
                Intermediate {
                    step: 0,
                    values: vec![0.5],
                },
                Intermediate {
                    step: 1,
                    values: vec![0.25],
                },
            ],
            user_attrs: UserAttrs::from([(String::from("k"), serde_json::json!(1))]),
            constraints: None,
            outcome: ImportOutcome::Complete(vec![1.0]),
        }],
    };
    let mut refused = Vec::new();
    for cap in 1..64 {
        let dir = temp_dir("atomic-import-records-cap");
        let path = dir.join("study.jsonl");
        let options = JournalOptions::new().snapshot_every(None).max_records(cap);
        let storage = JournalStorage::try_new_with_options(&path, options).unwrap();
        let before = fs::read(&path).unwrap();
        match storage.atomic_import().unwrap().import_batch(&batch) {
            Ok(_) => {
                assert!(cap > 1, "a one-record cap cannot hold a study and a trial");
                assert_eq!(storage.list_studies().unwrap().len(), 1);
                break;
            }
            Err(error) => {
                assert!(
                    matches!(
                        &error,
                        error::Error::ResourceLimit { resource, limit }
                            if resource == "journal records" && *limit == cap
                    ),
                    "cap {cap}: {error}"
                );
                assert_eq!(fs::read(&path).unwrap(), before, "cap {cap}");
                assert!(storage.list_studies().unwrap().is_empty(), "cap {cap}");
                refused.push(cap);
            }
        }
    }
    assert!(
        refused.len() >= 3,
        "the sweep reached past the claim: {refused:?}"
    );
    assert!(refused.len() < 63, "some cap admits the batch: {refused:?}");
}

#[test]
fn atomic_import_publishes_once_and_rolls_back_shadow_failures() {
    let dir = temp_dir("atomic-import");
    let path = dir.join("study.jsonl");
    let options = JournalOptions::new()
        .snapshot_every(None)
        .max_record_bytes(512);
    let storage = JournalStorage::try_new_with_options(&path, options.clone()).unwrap();
    let existing = storage.create_study(StudyConfig::new("existing")).unwrap();
    let existing_trial = storage.create_trial(existing, None).unwrap();
    let before = fs::read(&path).unwrap();

    let too_large = ImportBatch {
        studies: vec![ImportStudy {
            config: StudyConfig::new("rejected"),
            user_attrs: UserAttrs::from([(
                String::from("large"),
                serde_json::json!("x".repeat(1_024)),
            )]),
        }],
        trials: Vec::new(),
    };
    let error = storage
        .atomic_import()
        .unwrap()
        .import_batch(&too_large)
        .unwrap_err();
    assert!(matches!(error, error::Error::ResourceLimit { .. }));
    assert_eq!(fs::read(&path).unwrap(), before);
    assert_eq!(storage.list_studies().unwrap().len(), 1);
    assert_eq!(storage.study_config(existing).unwrap().name(), "existing");
    assert!(
        !fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .any(|entry| entry.file_name().to_string_lossy().contains(".import-"))
    );

    let batch = ImportBatch {
        studies: vec![ImportStudy {
            config: StudyConfig::new("imported"),
            user_attrs: UserAttrs::from([(String::from("source"), serde_json::json!(true))]),
        }],
        trials: vec![ImportTrial {
            study: 0,
            params: Vec::new(),
            intermediates: Vec::new(),
            user_attrs: UserAttrs::new(),
            constraints: None,
            outcome: ImportOutcome::Complete(vec![1.0]),
        }],
    };
    let result = storage
        .atomic_import()
        .unwrap()
        .import_batch(&batch)
        .unwrap();
    assert_eq!(result.study_ids, vec![StudyId::new(1)]);
    assert_eq!(result.outcomes, vec![ImportTrialOutcome::Committed]);
    assert_eq!(
        storage.get_trial(existing_trial.id).unwrap().study,
        existing
    );
    assert_eq!(
        storage.get_trial(TrialId::new(1)).unwrap().state,
        TrialState::Complete
    );

    drop(storage);
    let reopened = JournalStorage::try_new_with_options(&path, options).unwrap();
    assert_eq!(reopened.list_studies().unwrap().len(), 2);
    assert_eq!(
        reopened.get_trial(TrialId::new(1)).unwrap().values,
        Some(vec![1.0])
    );
    assert_eq!(
        reopened.study_user_attrs(StudyId::new(1)).unwrap()["source"],
        true
    );
}

/// Leaves what a process killed mid-import leaves: the private shadow
/// directory with its journal copy, extents, snapshot and released lock.
fn plant_killed_import_shadow(directory: &Path, journal: &[u8]) {
    fs::create_dir(directory).unwrap();
    let shadow = directory.join("journal.jsonl");
    fs::write(&shadow, journal).unwrap();
    let extents = super::sibling(&shadow, ".d");
    fs::create_dir(&extents).unwrap();
    fs::write(extents.join("extent"), b"copied records").unwrap();
    fs::write(super::sibling(&shadow, ".snapshot"), b"{}").unwrap();
    fs::create_dir(super::sibling(&shadow, ".lock")).unwrap();
}

/// the open after a killed import removes the shadow it left.
#[test]
fn opening_removes_the_shadow_a_killed_import_left() {
    let dir = temp_dir("killed-import-shadow");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new(&path).unwrap();
    let study = storage.create_study(StudyConfig::new("kept")).unwrap();
    drop(storage);
    let shadow = super::sibling(&path, ".import-7");
    plant_killed_import_shadow(&shadow, &fs::read(&path).unwrap());

    let reopened = JournalStorage::try_new(&path).unwrap();

    assert_eq!(
        fs::symlink_metadata(&shadow).unwrap_err().kind(),
        io::ErrorKind::NotFound,
        "the abandoned import shadow survived the open"
    );
    assert_eq!(reopened.study_config(study).unwrap().name(), "kept");
}

/// the sweep touches only this journal's shadow directories, and keeps
/// an unfamiliar entry inside one.
#[cfg(unix)]
#[test]
fn opening_keeps_what_no_import_of_this_journal_left() {
    let dir = temp_dir("import-shadow-lookalikes");
    let path = dir.join("study.jsonl");
    drop(JournalStorage::try_new(&path).unwrap());
    let journal = fs::read(&path).unwrap();
    let lookalikes = [".import-", ".import-x", ".import-9a"].map(|suffix| {
        let directory = super::sibling(&path, suffix);
        plant_killed_import_shadow(&directory, &journal);
        directory
    });
    let other = dir.join("other.jsonl.import-3");
    plant_killed_import_shadow(&other, &journal);
    let file = super::sibling(&path, ".import-6");
    fs::write(&file, b"not a directory").unwrap();
    let target = dir.join("linked");
    plant_killed_import_shadow(&target, &journal);
    let link = super::sibling(&path, ".import-5");
    unix::fs::symlink(&target, &link).unwrap();
    let familiar = super::sibling(&path, ".import-8");
    plant_killed_import_shadow(&familiar, &journal);
    let foreign = familiar.join("notes");
    fs::write(&foreign, b"preserve me").unwrap();

    drop(JournalStorage::try_new(&path).unwrap());

    let shadow_directories = lookalikes.iter().chain([&other, &target]);
    for directory in shadow_directories {
        assert!(
            directory.join("journal.jsonl").exists(),
            "{} is not this journal's shadow",
            directory.display()
        );
    }
    assert!(file.is_file(), "a file is never a shadow");
    assert!(
        fs::symlink_metadata(&link).unwrap().is_symlink(),
        "a symlink is never followed or removed"
    );
    assert!(!familiar.join("journal.jsonl").exists());
    assert!(foreign.exists(), "unfamiliar entries must be preserved");
}

/// imports and the sweep both use the journal a symlink names, the one
/// whose lease guards them, never the alias's directory.
#[cfg(unix)]
#[test]
fn an_alias_import_shadows_and_sweeps_beside_the_resolved_journal() {
    let dir = temp_dir("alias-import-shadow");
    let path = dir.join("study.jsonl");
    drop(JournalStorage::try_new(&path).unwrap());
    let aliases = temp_dir("alias-import-shadow-link");
    let alias = aliases.join("alias.jsonl");
    unix::fs::symlink(&path, &alias).unwrap();
    let shadow = super::sibling(&path, ".import-2");
    plant_killed_import_shadow(&shadow, &fs::read(&path).unwrap());

    let storage = JournalStorage::try_new(&alias).unwrap();
    assert_eq!(
        fs::symlink_metadata(&shadow).unwrap_err().kind(),
        io::ErrorKind::NotFound,
        "the shadow beside the resolved journal survived the open"
    );
    let batch = ImportBatch {
        studies: vec![ImportStudy {
            config: StudyConfig::new("imported"),
            user_attrs: UserAttrs::new(),
        }],
        trials: Vec::new(),
    };
    storage
        .atomic_import()
        .unwrap()
        .import_batch(&batch)
        .unwrap();

    assert_eq!(fs::read_dir(aliases.path()).unwrap().count(), 1);
    assert_eq!(storage.list_studies().unwrap().len(), 1);
}

/// An import shadow that cannot be created is a storage error naming the
/// journal, not a retry loop.
#[cfg(unix)]
#[test]
fn an_unwritable_directory_refuses_an_import_shadow() {
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("import-shadow-unwritable");
    let sealed = dir.join("sealed");
    fs::create_dir(&sealed).unwrap();
    fs::set_permissions(&sealed, Permissions::from_mode(0o500)).unwrap();

    let outcome = super::create_import_shadow(&sealed.join("study.jsonl"));
    fs::set_permissions(&sealed, Permissions::from_mode(0o700)).unwrap();

    let Err(error) = outcome else {
        // Privileged users write through the mode; nothing to observe.
        return;
    };
    assert!(
        error.to_string().contains("creating import shadow"),
        "{error}"
    );
}

/// a shadow beside a held lease belongs to a live import, so an open
/// that cannot take the lease removes nothing.
#[test]
fn an_open_waiting_on_the_lease_keeps_an_import_shadow() {
    let dir = temp_dir("live-import-shadow");
    let path = dir.join("study.jsonl");
    drop(JournalStorage::try_new(&path).unwrap());
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let held = FileLock::acquire(
        &super::sibling(&path, ".lock"),
        WorkerId::new(1),
        &clock,
        super::DEFAULT_LOCK_GRACE_MILLIS,
        super::DEFAULT_LOCK_TIMEOUT_MILLIS,
    )
    .unwrap();
    let shadow = super::sibling(&path, ".import-4");
    plant_killed_import_shadow(&shadow, &fs::read(&path).unwrap());

    let error =
        JournalStorage::try_new_with_options(&path, JournalOptions::new().lock_timeout_millis(50))
            .unwrap_err();

    assert!(error.to_string().contains("timed out"), "{error}");
    assert!(shadow.join("journal.jsonl").exists());
    drop(held);
}

/// handles sharing a worker id (the default) snapshot one position at
/// once, and none loses its staging file to another.
#[test]
fn handles_sharing_a_worker_snapshot_at_once_without_clobbering() {
    use std::sync::Barrier;
    const HANDLES: usize = 8;
    const ROUNDS: usize = 16;

    let dir = temp_dir("snapshot-same-worker");
    let path = dir.join("study.jsonl");
    let options = JournalOptions::new().snapshot_every(None);
    let handles: Vec<_> = (0..HANDLES)
        .map(|_| JournalStorage::try_new_with_options(&path, options.clone()).unwrap())
        .collect();
    handles[0].create_study(StudyConfig::new("shared")).unwrap();
    let barrier = Barrier::new(HANDLES);

    let failures: Vec<String> = thread::scope(|scope| {
        let workers: Vec<_> = handles
            .iter()
            .map(|handle| {
                let barrier = &barrier;
                scope.spawn(move || {
                    (0..ROUNDS)
                        .filter_map(|_| {
                            barrier.wait();
                            handle.snapshot().err().map(|error| error.to_string())
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect()
    });

    assert!(
        failures.is_empty(),
        "{} of {} snapshots failed, first: {:?}",
        failures.len(),
        HANDLES * ROUNDS,
        failures.first()
    );
    let staging_left = fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .any(|entry| entry.file_name().to_string_lossy().contains(".tmp."));
    assert!(!staging_left, "a staging file outlived its snapshot");
}

#[cfg(unix)]
#[test]
fn import_shadow_is_private_before_journal_copy() {
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("import-shadow-permissions");
    let source = dir.join("study.jsonl");
    fs::write(&source, b"secret journal").unwrap();
    fs::set_permissions(&source, Permissions::from_mode(0o600)).unwrap();

    let (shadow_dir, shadow, file) = super::create_import_shadow(&source).unwrap();
    fs::write(&shadow, b"secret journal").unwrap();
    let mode = fs::metadata(&shadow_dir).unwrap().permissions().mode() & 0o777;
    let clock = Arc::new(ManualClock::new(1_000));
    let lock_path = super::sibling(&shadow, ".lock");
    let lock = FileLock::acquire(
        &lock_path,
        WorkerId::new(1),
        &(Arc::clone(&clock) as Arc<dyn Clock>),
        0,
        1_000,
    )
    .unwrap();
    assert_eq!(
        lock.append_ticket_path().parent(),
        Some(shadow_dir.as_path()),
        "successor append ticket must stay inside the private shadow directory"
    );
    drop(lock);
    let foreign = shadow_dir.join(".unfamiliar-sidecar");
    fs::write(&foreign, b"preserve me").unwrap();
    drop(file);
    super::cleanup_import_shadow(&shadow_dir, &shadow);
    assert_eq!(
        mode, 0o700,
        "shadow directory must not expose copied journal data"
    );
    assert!(foreign.exists(), "unfamiliar sidecars must be preserved");
    fs::remove_file(foreign).unwrap();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one end-to-end finalization scenario pins replay and fencing"
)]
fn finalization_claim_replays_and_fences_canonical_writes() {
    let dir = temp_dir("finalization-claim");
    let options = JournalOptions::new().snapshot_every(Some(1));
    let storage =
        JournalStorage::try_new_with_options(dir.join("study.jsonl"), options.clone()).unwrap();
    let study = storage
        .create_study(StudyConfig::new("finalization-claim"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("reservation should fit"),
    };
    let trial_token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(4),
            1,
        ))
        .unwrap();

    let owner = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .unwrap();
    assert!(lifecycle.observe_finalization(study).unwrap().held());
    let reopened_held =
        JournalStorage::try_new_with_options(dir.join("study.jsonl"), options).unwrap();
    assert!(
        reopened_held
            .trial_lifecycle()
            .unwrap()
            .observe_finalization(study)
            .unwrap()
            .held()
    );
    assert!(matches!(
        reopened_held.put_state(
            Scope::Sampler(study),
            StateBlob::new("sampler", 1, serde_json::json!({}))
        ),
        Err(error::Error::LeaseLost)
    ));
    drop(reopened_held);
    assert!(matches!(
        storage.put_state(
            Scope::Sampler(study),
            StateBlob::new("sampler", 1, serde_json::json!({}))
        ),
        Err(error::Error::LeaseLost)
    ));

    let intent = FinalizationIntent::new()
        .with_sampler_state(StateBlob::new("sampler", 1, serde_json::json!({"n": 1})))
        .with_scheduler_state(StateBlob::new("scheduler", 1, serde_json::json!({"n": 1})));
    let key = lifecycle
        .terminal_with_intent_owned(
            owner,
            TerminalRequest::new(trial_token, TerminalOutcome::Complete(vec![1.0])),
            intent,
        )
        .unwrap();
    assert!(matches!(
        lifecycle.advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Initial)),
        Err(error::Error::LeaseLost)
    ));
    assert_eq!(
        lifecycle
            .advance_outbox_owned(
                owner,
                OutboxAdvanceRequest::new(key, OutboxPhase::Initial),
                OperationId::NONE,
            )
            .unwrap(),
        OutboxPhase::Sampler
    );
    for phase in [
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
        OutboxPhase::Effects,
    ] {
        lifecycle
            .advance_outbox_owned(
                owner,
                OutboxAdvanceRequest::new(key, phase),
                OperationId::NONE,
            )
            .unwrap();
    }
    assert_eq!(
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Done))
            .unwrap(),
        OutboxPhase::Done
    );
    lifecycle.release_finalization(owner).unwrap();

    drop(storage);
    let reopened = JournalStorage::try_new(dir.join("study.jsonl")).unwrap();
    assert!(
        !reopened
            .trial_lifecycle()
            .unwrap()
            .observe_finalization(study)
            .unwrap()
            .held()
    );
    assert_eq!(
        reopened
            .get_state(&Scope::Sampler(study))
            .unwrap()
            .unwrap()
            .data,
        serde_json::json!({"n": 1})
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one end-to-end replay scenario pins every ordered outbox phase"
)]
fn outbox_replay_preserves_phases_effects_and_finalized_state() {
    let dir = temp_dir("outbox-replay");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(20_000));
    let options = || {
        JournalOptions::new()
            .worker(WorkerId::new(7))
            .clock(Arc::clone(&clock) as Arc<dyn Clock>)
            .snapshot_every(Some(1))
    };

    let (study, trial, key, replacement) = {
        let storage = JournalStorage::try_new_with_options(&path, options()).unwrap();
        let study = storage
            .create_study(StudyConfig::new("outbox-replay"))
            .unwrap();
        let lifecycle = storage.trial_lifecycle().unwrap();
        let reservation = match lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(2)))
            .unwrap()
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => panic!("reservation should fit"),
        };
        let trial = reservation.trial_id();
        let token = lifecycle
            .claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                WorkerId::new(3),
                1,
            ))
            .unwrap();
        let replacement_intent = OutboxEffectIntent::new_with_replacement(
            9,
            ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
        );
        let initial_sampler = StateBlob::new("sampler", 1, serde_json::json!({"generation": 1}));
        let initial_scheduler = StateBlob::new("scheduler", 1, serde_json::json!({"rung": 2}));
        let key = lifecycle
            .terminal_with_intent(
                TerminalRequest::new(token, TerminalOutcome::Failed("boom".into())),
                FinalizationIntent::new()
                    .with_sampler_state(initial_sampler)
                    .with_scheduler_state(initial_scheduler)
                    .with_effect(replacement_intent),
            )
            .unwrap();

        let replacement = lifecycle
            .create_replacement(OutboxEffectKey::new(key, 9))
            .unwrap();
        let replacement = match replacement {
            ReplacementOutcome::Created(reservation) => reservation.trial_id(),
            other => panic!("unexpected replacement outcome: {other:?}"),
        };
        assert_eq!(
            lifecycle.get_outbox(key).unwrap().unwrap().phase,
            OutboxPhase::Initial
        );

        let sampler = StateBlob::new("sampler", 1, serde_json::json!({"generation": 2}));
        assert_eq!(
            lifecycle
                .advance_outbox(
                    OutboxAdvanceRequest::new(key, OutboxPhase::Initial)
                        .with_sampler_state(sampler.clone()),
                )
                .unwrap(),
            OutboxPhase::Sampler
        );
        lifecycle
            .put_finalized_state(FinalizedStateRequest::new(
                trial,
                Scope::Trial(trial),
                StateBlob::new("final", 1, serde_json::json!({"durable": true})),
            ))
            .unwrap();
        storage.snapshot().unwrap();
        let record = lifecycle.get_outbox(key).unwrap().unwrap();
        assert_eq!(record.phase, OutboxPhase::Sampler);
        assert!(
            record
                .completed_effects
                .contains(&OutboxEffectKey::new(key, 9))
        );
        assert_eq!(record.intent.sampler_state, Some(sampler));
        assert!(matches!(
            record.intent.effects[0].effect,
            OutboxEffect::CreateReplacement(_)
        ));
        (study, trial, key, replacement)
    };

    let resumed = JournalStorage::try_new_with_options(&path, options()).unwrap();
    let lifecycle = resumed.trial_lifecycle().unwrap();
    let record = lifecycle.get_outbox(key).unwrap().unwrap();
    assert_eq!(record.phase, OutboxPhase::Sampler);
    assert!(
        record
            .completed_effects
            .contains(&OutboxEffectKey::new(key, 9))
    );
    assert_eq!(
        resumed.get_state(&Scope::Sampler(study)).unwrap(),
        Some(StateBlob::new(
            "sampler",
            1,
            serde_json::json!({"generation": 2})
        ))
    );
    assert_eq!(
        resumed.get_state(&Scope::Trial(trial)).unwrap(),
        Some(StateBlob::new(
            "final",
            1,
            serde_json::json!({"durable": true})
        ))
    );
    assert_eq!(
        resumed.get_trial(replacement).unwrap().state,
        TrialState::Waiting
    );
    lifecycle
        .complete_outbox_effect(OutboxEffectCompletion::new(OutboxEffectKey::new(key, 9)))
        .unwrap();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one end-to-end paging scenario pins horizon and reopen behavior"
)]
fn bounded_outbox_pages_keep_terminal_order_horizon_and_reopen_cursor() {
    let dir = temp_dir("outbox-page");
    let path = dir.join("study.jsonl");
    let options = JournalOptions::new().snapshot_every(Some(1));
    let storage = JournalStorage::try_new_with_options(&path, options.clone()).unwrap();
    let study = storage
        .create_study(StudyConfig::new("outbox-page"))
        .unwrap();
    let other_study = storage
        .create_study(StudyConfig::new("outbox-page-other"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservations = (0..3)
        .map(|_| {
            match lifecycle
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
                .unwrap()
            {
                ReservationOutcome::Created(reservation) => reservation,
                ReservationOutcome::Exhausted => panic!("unbounded reservation exhausted"),
            }
        })
        .collect::<Vec<_>>();
    let tokens = reservations
        .into_iter()
        .enumerate()
        .map(|(worker, reservation)| {
            lifecycle
                .claim(ClaimRequest::new(
                    ClaimTarget::Reservation(reservation),
                    WorkerId::new(worker as u64),
                    worker as u64,
                ))
                .unwrap()
        })
        .collect::<Vec<_>>();
    let expected = tokens
        .iter()
        .rev()
        .map(|token| {
            lifecycle
                .terminal_with_intent(
                    TerminalRequest::new(
                        *token,
                        TerminalOutcome::Complete(vec![f64::from(
                            u32::try_from(token.trial_id().get())
                                .expect("test trial id fits in u32"),
                        )]),
                    ),
                    FinalizationIntent::default(),
                )
                .unwrap()
        })
        .collect::<Vec<_>>();

    let first = lifecycle
        .list_outbox_page(OutboxPageRequest::new(
            study,
            1,
            DEFAULT_OUTBOX_PAGE_MAX_BYTES,
        ))
        .unwrap();
    assert_eq!(
        first
            .items
            .iter()
            .map(|item| item.record.key)
            .collect::<Vec<_>>(),
        vec![expected[0]]
    );
    assert!(first.more);
    assert_eq!(first.next, Some(first.items[0].cursor));
    assert_eq!(first.items[0].cursor.horizon(), first.horizon);

    // A terminal record created after the first read belongs to a later
    // traversal, even though the continuation is read from the live handle.
    let late_reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation exhausted"),
    };
    let late_token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(late_reservation),
            WorkerId::new(99),
            99,
        ))
        .unwrap();
    let late_key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(late_token, TerminalOutcome::Complete(vec![99.0])),
            FinalizationIntent::default(),
        )
        .unwrap();

    let cursor = first.next.unwrap();
    let resumed = JournalStorage::try_new_with_options(&path, options).unwrap();
    let continuation = resumed
        .trial_lifecycle()
        .unwrap()
        .list_outbox_page(
            OutboxPageRequest::new(study, 8, DEFAULT_OUTBOX_PAGE_MAX_BYTES).with_after(cursor),
        )
        .unwrap();
    assert_eq!(
        continuation
            .items
            .iter()
            .map(|item| item.record.key)
            .collect::<Vec<_>>(),
        expected[1..].to_vec()
    );
    assert!(!continuation.more);
    assert!(
        !continuation
            .items
            .iter()
            .any(|item| item.record.key == late_key)
    );
    assert!(matches!(
        resumed.trial_lifecycle().unwrap().list_outbox_page(
            OutboxPageRequest::new(other_study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES,)
                .with_after(cursor)
        ),
        Err(error::Error::Conflict(_))
    ));
}

#[test]
fn bounded_outbox_page_counts_encoded_bytes_before_clone() {
    let (storage, _dir) = journal_with("outbox-page-bytes", |options| options.snapshot_every(None));
    let study = storage
        .create_study(StudyConfig::new("outbox-page-bytes"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation exhausted"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            1,
        ))
        .unwrap();
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed("bounded".into())),
            FinalizationIntent::default(),
        )
        .unwrap();
    let record = lifecycle.get_outbox(key).unwrap().unwrap();
    let encoded = serde_json::to_vec(&record).unwrap().len();
    assert!(encoded > 0);
    assert!(matches!(
        lifecycle.list_outbox_page(OutboxPageRequest::new(study, 1, encoded - 1)),
        Err(error::Error::ResourceLimit { resource, limit })
            if resource == "outbox record bytes" && limit == encoded - 1
    ));
    let page = lifecycle
        .list_outbox_page(OutboxPageRequest::new(study, 1, encoded))
        .unwrap();
    let [item] = page.items.as_slice() else {
        panic!(
            "expected `page.items` to have length 1, got {}",
            page.items.len()
        );
    };
    assert_eq!(item.record.key, key);
    assert!(!page.more);
}

#[test]
fn pause_with_state_replays_both_seams_and_releases_the_owner() {
    let dir = temp_dir("pause-state-replay");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(30_000));
    let options = JournalOptions::new().clock(Arc::clone(&clock) as Arc<dyn Clock>);
    let (study, trial, token) = {
        let storage = JournalStorage::try_new_with_options(&path, options.clone()).unwrap();
        let study = storage
            .create_study(StudyConfig::new("pause-state"))
            .unwrap();
        let lifecycle = storage.trial_lifecycle().unwrap();
        let reservation = match lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
            .unwrap()
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => panic!("reservation should fit"),
        };
        let trial = reservation.trial_id();
        let token = lifecycle
            .claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                WorkerId::new(4),
                10,
            ))
            .unwrap();
        lifecycle
            .fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::PauseWithState {
                    sampler_state: Some(StateBlob::new(
                        "sampler",
                        2,
                        serde_json::json!({"generation": 4}),
                    )),
                    scheduler_state: Some(StateBlob::new(
                        "scheduler",
                        2,
                        serde_json::json!({"rung": 6}),
                    )),
                },
            ))
            .unwrap();
        storage.snapshot().unwrap();
        (study, trial, token)
    };

    let resumed = JournalStorage::try_new_with_options(&path, options).unwrap();
    let lifecycle = resumed.trial_lifecycle().unwrap();
    assert_eq!(resumed.get_trial(trial).unwrap().state, TrialState::Paused);
    assert_eq!(
        resumed.get_state(&Scope::Sampler(study)).unwrap(),
        Some(StateBlob::new(
            "sampler",
            2,
            serde_json::json!({"generation": 4}),
        ))
    );
    assert_eq!(
        resumed.get_state(&Scope::Scheduler(study)).unwrap(),
        Some(StateBlob::new(
            "scheduler",
            2,
            serde_json::json!({"rung": 6}),
        ))
    );
    assert!(matches!(
        lifecycle.renew(RenewRequest::new(token, 11)),
        Err(error::Error::LeaseLost)
    ));
}

#[test]
fn non_finite_values_survive_the_file() {
    let dir = temp_dir("nonfinite");
    let path = dir.join("study.jsonl");
    let trial = {
        let storage = JournalStorage::try_new(&path).unwrap();
        let study = storage.create_study(StudyConfig::new("nan")).unwrap();
        let trial = storage.create_trial(study, None).unwrap();
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        storage
            .report(trial.id, 0, &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY])
            .unwrap();
        storage.set_values(trial.id, &[f64::NAN]).unwrap();
        trial.id
    };
    let resumed = JournalStorage::try_new(&path).unwrap();
    let frozen = resumed.get_trial(trial).unwrap();
    let reported = &frozen.intermediates[0].values;
    assert!(reported[0].is_nan());
    assert_eq!(reported[1], f64::INFINITY);
    assert_eq!(reported[2], f64::NEG_INFINITY);
    assert!(frozen.values.as_ref().unwrap()[0].is_nan());
}

#[test]
fn read_only_rejects_storage_and_snapshot_mutations_without_touching_files() {
    let dir = temp_dir("read-only-mutations");
    let path = dir.join("study.jsonl");
    let study = {
        let storage = JournalStorage::try_new(&path).unwrap();
        let study = storage
            .create_study(StudyConfig::new("read-only-mutations"))
            .unwrap();
        storage.create_trial(study, None).unwrap();
        storage.snapshot().unwrap();
        study
    };

    let before = directory_snapshot(dir.path());
    let read_only = JournalStorage::try_new_read_only(&path).unwrap();
    assert_eq!(
        read_only.study_config(study).unwrap().name(),
        "read-only-mutations"
    );

    let error = read_only
        .create_trial(study, None)
        .expect_err("read-only create_trial must fail");
    assert!(matches!(
        error,
        error::Error::Storage(message) if message.contains("read-only")
    ));
    assert_eq!(directory_snapshot(dir.path()), before);

    let error = read_only
        .trial_lifecycle()
        .unwrap()
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(3)))
        .expect_err("read-only lifecycle mutation must fail");
    assert!(matches!(
        error,
        error::Error::Storage(message) if message.contains("read-only")
    ));
    assert_eq!(directory_snapshot(dir.path()), before);

    let error = read_only
        .fail_over_stale(study, 0)
        .expect_err("read-only fail_over_stale must fail");
    assert!(matches!(
        error,
        error::Error::Storage(message) if message.contains("read-only")
    ));
    assert_eq!(directory_snapshot(dir.path()), before);

    let error = read_only
        .snapshot()
        .expect_err("read-only snapshot must fail");
    assert!(matches!(
        error,
        error::Error::Storage(message) if message.contains("read-only")
    ));
    assert_eq!(directory_snapshot(dir.path()), before);
}

// =========================================================================
// crash recovery
// =========================================================================

/// Appends `garbage` bytes to a file, simulating a worker `kill -9`ed
/// mid-write (an incomplete final line with no trailing newline).
fn corrupt_tail(path: &Path, garbage: &[u8]) {
    use std::io::Write as _;
    let data_path = super::test_support::tip_path(path);
    let mut file = OpenOptions::new().append(true).open(data_path).unwrap();
    file.write_all(garbage).unwrap();
    file.flush().unwrap();
}

#[test]
fn a_torn_final_record_is_discarded_and_repaired() {
    let dir = temp_dir("torn");
    let path = dir.join("study.jsonl");
    let (study, first) = {
        let storage = JournalStorage::try_new(&path).unwrap();
        let study = storage.create_study(StudyConfig::new("torn")).unwrap();
        let first = storage.create_trial(study, None).unwrap().id;
        (study, first)
    };

    let data_path = super::test_support::tip_path(&path);
    let before = fs::read(&data_path).unwrap();
    // A worker died halfway through serializing the next record.
    corrupt_tail(&path, br#"{"record":"op","seq":9,"worker":0,"at_mil"#);
    assert!(fs::metadata(&data_path).unwrap().len() > before.len() as u64);

    // Opening does not choke on the stump; it replays the good prefix.
    let resumed = JournalStorage::try_new(&path).unwrap();
    assert_eq!(resumed.get_trial(first).unwrap().state, TrialState::Waiting);

    // The next append repairs the file: it truncates the stump, so the good
    // records plus the new one are all that remains.
    let second = resumed.create_trial(study, None).unwrap();
    assert_eq!(second.number.get(), 1);
    drop(resumed);
    // The orphan tail stays untouched. The resumed writer uses its own file.
    assert_eq!(&fs::read(&data_path).unwrap()[..before.len()], before);
    assert_ne!(super::test_support::tip_path(&path), data_path);

    // And it all replays cleanly one more time.
    let again = JournalStorage::try_new(&path).unwrap();
    assert_eq!(again.get_trial(second.id).unwrap().number.get(), 1);
}

#[test]
fn a_torn_record_before_a_snapshot_boundary_still_recovers() {
    // A partial write can land after the header but before any snapshot; the
    // recovery path must not depend on a snapshot existing.
    let dir = temp_dir("torn-nosnap");
    let path = dir.join("study.jsonl");
    let study = {
        let storage = JournalStorage::try_new(&path).unwrap();
        storage.create_study(StudyConfig::new("x")).unwrap()
    };
    corrupt_tail(&path, b"{not even json");
    let resumed = JournalStorage::try_new(&path).unwrap();
    // The study is intact and writable.
    assert_eq!(resumed.study_config(study).unwrap().name(), "x");
    assert_eq!(resumed.create_trial(study, None).unwrap().number.get(), 0);
}

// =========================================================================
// snapshots
// =========================================================================

/// Rewrites one metadata field in a snapshot without changing its state or
/// journal identity.
fn rewrite_snapshot(path: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
    let mut snapshot: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    edit(&mut snapshot);
    fs::write(path, serde_json::to_vec(&snapshot).unwrap()).unwrap();
}

#[test]
fn a_snapshot_is_written_and_used_to_resume() {
    let dir = temp_dir("snap");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");

    let (study, trials) = {
        // Snapshot every few ops so the side-file appears well before the end.
        let storage = JournalStorage::try_new_with_options(
            &path,
            JournalOptions::new().snapshot_every(Some(4)),
        )
        .unwrap();
        let study = storage.create_study(StudyConfig::new("snap")).unwrap();
        let mut ids = Vec::new();
        for _ in 0..10 {
            let trial = storage.create_trial(study, None).unwrap();
            storage
                .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
                .unwrap();
            storage.set_values(trial.id, &[1.0]).unwrap();
            storage
                .try_transition(trial.id, TrialState::Running, TrialState::Complete)
                .unwrap();
            ids.push(trial.id);
        }
        (study, ids)
    };
    assert!(
        snapshot_path.exists(),
        "a snapshot should have been written"
    );

    // Resume: the prefix is sequence-validated, the snapshot seeds the state,
    // and only the tail is applied. The result is identical to a full replay.
    let resumed = JournalStorage::try_new(&path).unwrap();
    for id in &trials {
        assert_eq!(resumed.get_trial(*id).unwrap().state, TrialState::Complete);
    }
    assert_eq!(
        resumed.create_trial(study, None).unwrap().number.get(),
        trials.len() as u64
    );
}

#[test]
fn a_corrupt_snapshot_falls_back_to_a_full_replay() {
    let dir = temp_dir("snap-corrupt");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");

    let (study, trial) = {
        let storage = JournalStorage::try_new_with_options(
            &path,
            JournalOptions::new().snapshot_every(Some(1)),
        )
        .unwrap();
        let study = storage.create_study(StudyConfig::new("s")).unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        (study, trial)
    };
    assert!(snapshot_path.exists());
    // Clobber the optimization; the log is untouched.
    fs::write(&snapshot_path, b"this is not a snapshot").unwrap();

    let resumed = JournalStorage::try_new(&path).unwrap();
    assert_eq!(resumed.get_trial(trial).unwrap().state, TrialState::Waiting);
    assert_eq!(resumed.study_config(study).unwrap().name(), "s");
}

/// A snapshot that cannot be written costs a full state encode under the
/// journal's lock. Once a study outgrows the snapshot budget every attempt
/// fails, so retrying on the next mutation turned each mutation into that
/// encode: the soak fell from 20 to about 1 trial per second.
#[test]
fn a_failed_snapshot_waits_a_full_interval_before_retrying() {
    const EVERY: u64 = 4;
    let dir = temp_dir("snap-retry");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");
    // A non-empty directory at the published name fails the final rename.
    fs::create_dir(&snapshot_path).unwrap();
    fs::write(snapshot_path.join("blocker"), b"x").unwrap();
    let storage = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new().snapshot_every(Some(EVERY)),
    )
    .unwrap();
    let study = storage.create_study(StudyConfig::new("retry")).unwrap();
    while storage.ops().unwrap() < EVERY {
        storage.create_trial(study, None).unwrap();
    }
    let failed_at = storage.ops().unwrap();
    fs::remove_dir_all(&snapshot_path).unwrap();

    loop {
        storage.create_trial(study, None).unwrap();
        if storage.ops().unwrap() >= failed_at + EVERY {
            break;
        }
        assert!(
            !snapshot_path.exists(),
            "retried at op {}, inside the interval after the failure at op {failed_at}",
            storage.ops().unwrap()
        );
    }
    assert!(
        snapshot_path.is_file(),
        "a full interval after the failure, the snapshot is written again"
    );
}

/// Another handle's compaction restarts the op count under this handle. The
/// snapshot interval restarts with it rather than waiting for the count to
/// climb back past the last snapshot taken before the compaction.
#[test]
fn a_compaction_by_another_handle_restarts_the_snapshot_interval() {
    const EVERY: u64 = 4;
    let dir = temp_dir("snap-compaction-reset");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");
    let snapshotting = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new().snapshot_every(Some(EVERY)),
    )
    .unwrap();
    let study = snapshotting
        .create_study(StudyConfig::new("reset"))
        .unwrap();
    while snapshotting.ops().unwrap() < 4 * EVERY {
        snapshotting.create_trial(study, None).unwrap();
    }
    assert!(
        snapshot_path.is_file(),
        "snapshots taken before the compaction"
    );

    let compactor =
        JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
            .unwrap();
    compactor.compact().unwrap();
    drop(compactor);
    fs::remove_file(&snapshot_path).unwrap();

    loop {
        snapshotting.create_trial(study, None).unwrap();
        let ops = snapshotting.ops().unwrap();
        if snapshot_path.is_file() {
            assert!(
                ops <= 2 * EVERY,
                "first snapshot after the compaction at op {ops}"
            );
            break;
        }
        assert!(
            ops < 2 * EVERY,
            "no snapshot by op {ops}, a full interval after the compaction"
        );
    }
}

/// the operation-record cap bounds operations, not the entries of the
/// replayed state. A study whose state outgrew `max_records` entries could no
/// longer snapshot or compact, so a long-running default journal ended at its
/// byte cap.
#[test]
fn a_state_with_more_entries_than_records_still_snapshots_compacts_and_reopens() {
    const RECORDS: usize = 64;
    const TRIALS: usize = 40;
    let dir = temp_dir("state-entries");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");
    let options = || {
        JournalOptions::new()
            .max_records(RECORDS)
            .snapshot_every(Some(1))
    };
    let storage = JournalStorage::try_new_with_options(&path, options()).unwrap();
    let study = storage.create_study(StudyConfig::new("entries")).unwrap();
    for _ in 0..TRIALS {
        storage.create_trial(study, None).unwrap();
    }
    let ops = storage.ops().unwrap();
    assert!(ops < RECORDS as u64);
    let snapshot: serde_json::Value =
        serde_json::from_slice(&fs::read(&snapshot_path).unwrap()).unwrap();
    assert_eq!(
        snapshot["ops"].as_u64(),
        Some(ops),
        "the latest op is snapshotted"
    );
    let mut entries = 0;
    count_entries(&snapshot["state"], &mut entries);
    assert!(entries > RECORDS, "the state holds {entries} entries");

    storage.compact().unwrap();
    drop(storage);
    let reopened = JournalStorage::try_new_with_options(&path, options()).unwrap();
    let SyncPage { deltas, .. } = reopened.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(deltas.len(), TRIALS);
}

fn count_entries(value: &serde_json::Value, total: &mut usize) {
    match value {
        serde_json::Value::Array(items) => {
            *total += items.len();
            for item in items {
                count_entries(item, total);
            }
        }
        serde_json::Value::Object(map) => {
            *total += map.len();
            for item in map.values() {
                count_entries(item, total);
            }
        }
        _ => {}
    }
}

#[test]
fn a_snapshot_with_falsified_ops_cannot_reuse_a_sequence_number() {
    let dir = temp_dir("snap-stale-ops");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");

    let (study, snapshot_ops, snapshot_offset) = {
        let storage = JournalStorage::try_new_with_options(
            &path,
            JournalOptions::new().snapshot_every(Some(1)),
        )
        .unwrap();
        let study = storage.create_study(StudyConfig::new("stale-ops")).unwrap();
        storage.create_trial(study, None).unwrap();
        let snapshot: serde_json::Value =
            serde_json::from_slice(&fs::read(&snapshot_path).unwrap()).unwrap();
        (
            study,
            snapshot["ops"].as_u64().unwrap(),
            snapshot["byte_offset"].as_u64().unwrap(),
        )
    };

    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["ops"] = serde_json::json!(snapshot_ops - 1);
    });
    let tampered: serde_json::Value =
        serde_json::from_slice(&fs::read(&snapshot_path).unwrap()).unwrap();
    assert_eq!(tampered["byte_offset"].as_u64(), Some(snapshot_offset));

    // The stale metadata must be rejected before this append can reuse the
    // sequence number that is already present at the snapshot boundary.
    let resumed = JournalStorage::try_new(&path).unwrap();
    let next = resumed.create_trial(study, None).unwrap();
    assert_eq!(next.number.get(), 1);
    drop(resumed);

    // Force an authoritative full replay: a duplicate sequence would make
    // this open fail, which is the corruption the regression prevents.
    fs::remove_file(&snapshot_path).unwrap();
    let replayed = JournalStorage::try_new(&path).unwrap();
    assert_eq!(replayed.ops().unwrap(), snapshot_ops + 1);
    assert_eq!(replayed.get_trial(next.id).unwrap().number.get(), 1);
}

#[test]
fn a_snapshot_offset_moved_to_another_valid_boundary_is_rejected() {
    let dir = temp_dir("snap-stale-offset");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");

    let (study, trial, snapshot_ops, snapshot_offset) = {
        let storage =
            JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
                .unwrap();
        let study = storage
            .create_study(StudyConfig::new("stale-offset"))
            .unwrap();
        storage.snapshot().unwrap();
        let snapshot: serde_json::Value =
            serde_json::from_slice(&fs::read(&snapshot_path).unwrap()).unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        (
            study,
            trial,
            snapshot["ops"].as_u64().unwrap(),
            snapshot["byte_offset"].as_u64().unwrap(),
        )
    };
    let moved_offset = super::test_support::logical_len(&path);
    assert!(moved_offset > snapshot_offset);

    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["byte_offset"] = serde_json::json!(moved_offset);
    });

    // The moved offset is itself a valid line boundary, but it no longer
    // describes the number of authoritative op records in the prefix.
    let resumed = JournalStorage::try_new(&path).unwrap();
    assert_eq!(resumed.ops().unwrap(), snapshot_ops + 1);
    assert_eq!(resumed.get_trial(trial).unwrap().state, TrialState::Waiting);
    assert_eq!(resumed.study_config(study).unwrap().name(), "stale-offset");
}

#[test]
fn blank_lines_at_a_snapshot_boundary_do_not_change_the_op_count() {
    let dir = temp_dir("snap-blank-boundary");
    let path = dir.join("study.jsonl");

    let (study, trial) = {
        let storage =
            JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
                .unwrap();
        let study = storage
            .create_study(StudyConfig::new("blank-boundary"))
            .unwrap();
        corrupt_tail(&path, b"\n");
        storage.snapshot().unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        (study, trial)
    };

    let resumed = JournalStorage::try_new(&path).unwrap();
    assert_eq!(resumed.ops().unwrap(), 2);
    assert_eq!(resumed.get_trial(trial).unwrap().state, TrialState::Waiting);
    assert_eq!(
        resumed.study_config(study).unwrap().name(),
        "blank-boundary"
    );
}

#[test]
fn a_snapshot_from_a_different_journal_is_ignored() {
    let dir = temp_dir("snap-alien");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");

    // Build a snapshot for one journal…
    let alien = temp_dir("snap-alien-other");
    let other_path = alien.join("study.jsonl");
    {
        let storage = JournalStorage::try_new_with_options(
            &other_path,
            JournalOptions::new().snapshot_every(Some(1)),
        )
        .unwrap();
        storage.create_study(StudyConfig::new("other")).unwrap();
    }
    // …and drop it next to a different one.
    fs::copy(alien.join("study.jsonl.snapshot"), &snapshot_path).unwrap();

    let storage = JournalStorage::try_new(&path).unwrap();
    // The alien snapshot's study must not leak in.
    let _ = storage
        .study_config(StudyId::new(0))
        .expect_err("the alien snapshot's study must not appear");
}

// =========================================================================
// durability
// =========================================================================

#[test]
fn os_durability_still_replays_after_a_clean_drop() {
    // `Durability::Os` still syncs each complete staged image so a clean drop
    // (no machine crash) leaves every record readable; it only leaves the
    // containing-directory metadata to filesystem policy.
    let dir = temp_dir("os-durability");
    let path = dir.join("study.jsonl");
    let trial = {
        let storage = JournalStorage::try_new_with_options(
            &path,
            JournalOptions::new().durability(Durability::Os),
        )
        .unwrap();
        let study = storage.create_study(StudyConfig::new("os")).unwrap();
        storage.create_trial(study, None).unwrap().id
    };
    let resumed = JournalStorage::try_new(&path).unwrap();
    assert_eq!(resumed.get_trial(trial).unwrap().state, TrialState::Waiting);
}

// =========================================================================
// cross-handle visibility and durable cursors
// =========================================================================

#[test]
fn a_reader_learns_what_another_handle_wrote() {
    // Two handles on the same file stand in for two processes. The reader
    // sees the writer's trials by catching up on the tail, and its cursor is a
    // durable sequence number, not a per-handle memory offset.
    let dir = temp_dir("visibility");
    let path = dir.join("study.jsonl");

    let writer = JournalStorage::try_new(&path).unwrap();
    let reader = JournalStorage::try_new(&path).unwrap();

    let study = writer.create_study(StudyConfig::new("shared")).unwrap();

    // The reader was opened before the study existed; it still finds it.
    let SyncPage { deltas, cursor, .. } = reader.sync(study, Cursor::BEGIN).unwrap();
    assert!(deltas.is_empty(), "no trials yet");

    let trial = writer.create_trial(study, None).unwrap();
    writer
        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();

    let SyncPage {
        deltas,
        cursor: cursor2,
        ..
    } = reader.sync(study, cursor).unwrap();
    let [delta] = deltas.as_slice() else {
        panic!("expected `deltas` to have length 1, got {}", deltas.len());
    };
    assert_eq!(delta.trial.id, trial.id);
    assert_eq!(delta.trial.state, TrialState::Running);
    assert!(cursor2 > cursor);

    // A fresh handle opened now derives the very same cursor from the file:
    // the cursor means a position in the log, identical across processes.
    let latecomer = JournalStorage::try_new(&path).unwrap();
    let SyncPage {
        deltas: all,
        cursor: cursor3,
        ..
    } = latecomer.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(all.len(), 1);
    assert_eq!(cursor3, cursor2);
}

#[test]
fn the_worker_id_is_stamped_onto_created_trials() {
    let (storage, _dir) = journal_with("worker-stamp", |o| o.worker(WorkerId::new(5)));
    let study = storage.create_study(StudyConfig::new("w")).unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    assert_eq!(
        storage.get_trial(trial.id).unwrap().worker,
        Some(WorkerId::new(5)),
        "the journal finally gives FrozenTrial::worker a writer"
    );
}

// =========================================================================
// heartbeat + stale fail-over
// =========================================================================

/// Reserves one trial from `request` against an unbounded budget and claims it
/// for worker 1 with its first heartbeat at `heartbeat_millis`.
fn reserve_and_claim(
    storage: &JournalStorage,
    request: ReserveAndCreateRequest,
    heartbeat_millis: u64,
) -> TrialReservation {
    let lifecycle = storage
        .trial_lifecycle()
        .expect("the journal supports the trial lifecycle");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(request)
        .expect("reserve a trial")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded budget exhausted"),
    };
    lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            heartbeat_millis,
        ))
        .expect("claim the reserved trial");
    reservation
}

/// A journal whose manual clock starts at `start_millis`, with a 1 s heartbeat
/// interval and one study.
fn clocked_failover_journal(tag: &str, start_millis: u64) -> (JournalStorage, TempDir, StudyId) {
    let clock = Arc::new(ManualClock::new(start_millis));
    let (storage, dir) = journal_with(tag, |o| {
        o.clock(clock as Arc<dyn Clock>)
            .heartbeat_interval_millis(1_000)
    });
    let study = storage
        .create_study(StudyConfig::new("f"))
        .expect("create the study");
    (storage, dir, study)
}

/// Sweeps at `first_sighting`, which only starts the local grace and fails
/// nothing over, then at `after_grace`, which must fail exactly one trial over.
fn the_one_failed_over(
    storage: &JournalStorage,
    study: StudyId,
    first_sighting: u64,
    after_grace: u64,
) -> FailedOver {
    assert_eq!(
        storage
            .fail_over_stale(study, first_sighting)
            .expect("sweep at the first sighting"),
        [] as [FailedOver; 0],
        "the first sighting only starts the local grace"
    );
    let failed = storage
        .fail_over_stale(study, after_grace)
        .expect("sweep after the grace");
    let [failure] = failed.as_slice() else {
        panic!("expected one trial failed over, got {}", failed.len());
    };
    *failure
}

#[test]
fn a_stale_trial_is_failed_over() {
    let (storage, _dir, study) = clocked_failover_journal("failover", 1_000);

    // A lifecycle owner atomically claims a trial and then goes quiet.
    let reservation = reserve_and_claim(&storage, ReserveAndCreateRequest::new(study, None), 1_000);

    // The first sighting starts the local unchanged-observation grace; past
    // it, any worker may fail the trial over.
    let failure = the_one_failed_over(&storage, study, 2_000, 5_000);
    assert_eq!(failure.trial, reservation.trial_id());
    assert_eq!(failure.previous_owner, Some(WorkerId::new(1)));
    assert_eq!(failure.replacement, None);
    let frozen = storage.get_trial(reservation.trial_id()).unwrap();
    assert_eq!(frozen.state, TrialState::Failed);
    assert!(frozen.error.as_deref().unwrap().contains("failed over"));

    // Idempotent: a failed trial is finished, so a second sweep finds nothing.
    assert_eq!(
        storage.fail_over_stale(study, 9_000).unwrap(),
        [] as [FailedOver; 0]
    );
}

#[test]
fn fail_over_can_re_enqueue_the_configuration() {
    let (storage, _dir) = journal_with("failover-requeue", |o| {
        o.heartbeat_interval_millis(1_000).requeue_on_failover(true)
    });
    let study = storage.create_study(StudyConfig::new("f")).unwrap();

    let mut fixed = Assignment::new();
    fixed.insert("lr", ParamValue::F64(0.25));
    reserve_and_claim(
        &storage,
        ReserveAndCreateRequest::new(study, None)
            .with_template(TrialTemplate::new_with_fixed_params(fixed)),
        0,
    );

    let FailedOver { replacement, .. } = the_one_failed_over(&storage, study, 8_000, 10_000);
    let replacement = replacement.expect("a re-enqueued trial");
    // The replacement carries the failed configuration forward.
    assert_eq!(
        storage.get_trial(replacement).unwrap().params.get("lr"),
        Some(&ParamValue::F64(0.25))
    );
}

#[test]
fn an_unchanged_claimed_lease_is_failed_after_the_local_grace() {
    let (storage, _dir, study) = clocked_failover_journal("failover-nobeat", 0);
    // Claim writes the required initial heartbeat atomically; the sweeper then
    // proves that the complete lease stays unchanged for one local grace.
    let reservation = reserve_and_claim(&storage, ReserveAndCreateRequest::new(study, None), 0);
    let failure = the_one_failed_over(&storage, study, 8_000, 10_000);
    assert_eq!(failure.trial, reservation.trial_id());
}

// =========================================================================
// robustness
// =========================================================================

#[test]
fn a_newer_format_version_is_refused() {
    let dir = temp_dir("newer-format");
    let path = dir.join("study.jsonl");
    fs::write(
        &path,
        b"{\"record\":\"header\",\"format\":999,\"atune\":\"99.0.0\",\"created_at_millis\":0,\"created_by\":0}\n",
    )
    .unwrap();
    let err = JournalStorage::try_new(&path).unwrap_err();
    assert!(err.to_string().contains("newer atune"), "{err}");
}

#[test]
fn a_first_line_that_is_not_a_header_is_refused() {
    let dir = temp_dir("no-header");
    let path = dir.join("study.jsonl");
    fs::write(
        &path,
        b"{\"record\":\"op\",\"seq\":1,\"worker\":0,\"at_millis\":0,\"op\":{\"kind\":\"heartbeat\",\"trial\":0,\"at_millis\":0}}\n",
    )
    .unwrap();
    let err = JournalStorage::try_new(&path).unwrap_err();
    assert!(err.to_string().contains("not a header"), "{err}");
}

#[test]
fn a_sequence_gap_is_refused() {
    let dir = temp_dir("gap");
    let path = dir.join("study.jsonl");
    {
        let storage = JournalStorage::try_new(&path).unwrap();
        storage.create_study(StudyConfig::new("g")).unwrap();
    }
    // Keep the legacy gap regression: v6 has a separate committed-extent test.
    super::test_support::write_legacy(&path);
    let mut file = OpenOptions::new().append(true).open(&path).unwrap();
    io::Write::write_all(&mut file,
        b"{\"record\":\"op\",\"seq\":99,\"worker\":0,\"at_millis\":0,\"op\":{\"kind\":\"heartbeat\",\"trial\":0,\"at_millis\":0}}\n",
    ).unwrap();
    let err = JournalStorage::try_new(&path).unwrap_err();
    assert!(err.to_string().contains("gap or a repeat"), "{err}");
}

#[test]
fn legacy_catch_up_keeps_the_records_it_applied_before_a_failing_one() {
    let dir = temp_dir("legacy-partial-batch");
    let path = dir.join("study.jsonl");
    let study = {
        let storage = JournalStorage::try_new(&path).unwrap();
        let study = storage.create_study(StudyConfig::new("partial")).unwrap();
        for _ in 0..3 {
            storage.create_trial(study, None).unwrap();
        }
        study
    };
    // The legacy reader is the one under test; v6 replay already advances
    // its cursor per record.
    let full = super::test_support::legacy_bytes(&path);
    let lines: Vec<&[u8]> = full.split_inclusive(|byte| *byte == b'\n').collect();
    let [base @ .., valid, late] = lines.as_slice() else {
        panic!("the fixture ends with two create-trial records");
    };
    for line in [valid, late] {
        assert!(String::from_utf8_lossy(line).contains("\"kind\":\"create-trial\""));
    }
    let base = base.concat();
    fs::write(&path, &base).unwrap();
    let reader = JournalStorage::try_new_read_only(&path).unwrap();
    let base_ops = reader.ops().unwrap();

    // One batch: a valid record, then the zero-filled page an NFS client can
    // expose before another writer's bytes arrive.
    let mut zeroed = vec![0_u8; late.len() - 1];
    zeroed.push(b'\n');
    fs::write(&path, [base.as_slice(), valid, &zeroed].concat()).unwrap();
    let corrupt_at = format!("bad record at byte {}", base.len() + valid.len());
    let err = reader.ops().unwrap_err();
    assert!(err.to_string().contains(&corrupt_at), "{err}");

    // The record already folded into state is behind the cursor: a retry
    // stops at the same corrupt bytes rather than re-applying it.
    let err = reader.ops().unwrap_err();
    assert!(err.to_string().contains(&corrupt_at), "{err}");
    {
        let inner = reader.inner.lock().unwrap();
        assert_eq!(inner.log.ops(), base_ops + 1);
        assert_eq!(
            inner.log.applied(),
            u64::try_from(base.len() + valid.len()).unwrap()
        );
    }

    // Once the real bytes arrive, the reader continues without duplicating
    // or rejecting the already-applied trial.
    fs::write(&path, [base.as_slice(), valid, late].concat()).unwrap();
    assert_eq!(reader.ops().unwrap(), base_ops + 2);
    let SyncPage { deltas: trials, .. } = reader.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(trials.len(), 3);
}

#[test]
fn state_blobs_survive_the_file() {
    let dir = temp_dir("state");
    let path = dir.join("study.jsonl");
    let study = {
        let storage = JournalStorage::try_new(&path).unwrap();
        let study = storage.create_study(StudyConfig::new("s")).unwrap();
        storage
            .put_state(
                Scope::Sampler(study),
                StateBlob::new("tpe", 2, serde_json::json!({"gamma": 0.25})),
            )
            .unwrap();
        study
    };
    let resumed = JournalStorage::try_new(&path).unwrap();
    let blob = resumed.get_state(&Scope::Sampler(study)).unwrap().unwrap();
    assert!(blob.is("tpe", 2));
    assert_eq!(blob.data, serde_json::json!({"gamma": 0.25}));
}

#[test]
fn multi_objective_values_round_trip() {
    let dir = temp_dir("multi");
    let path = dir.join("study.jsonl");
    let trial = {
        let storage = JournalStorage::try_new(&path).unwrap();
        let study = storage
            .create_study(
                StudyConfig::new("m")
                    .with_directions([Direction::Minimize, Direction::Maximize])
                    .unwrap(),
            )
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap();
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        storage.set_values(trial.id, &[1.5, 2.5]).unwrap();
        trial.id
    };
    let resumed = JournalStorage::try_new(&path).unwrap();
    assert_eq!(
        resumed.get_trial(trial).unwrap().values,
        Some(vec![1.5, 2.5])
    );
}

#[test]
fn the_paths_are_siblings_of_the_log() {
    let (storage, dir) = journal("paths");
    assert_eq!(storage.path(), dir.join("study.jsonl"));
    assert_eq!(storage.lock_path(), dir.join("study.jsonl.lock"));
    assert_eq!(storage.snapshot_path(), dir.join("study.jsonl.snapshot"));
}

/// A stale writer must lose the source of its atomic publish before a
/// successor can take over. This is the A/B interleaving that a second lease
/// check alone cannot protect: A validates and stages, B takes over, then A
/// attempts the publish.
#[test]
fn deterministic_ab_takeover_fences_a_staged_append() {
    let dir = temp_dir("fenced-append");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let old_clock: Arc<dyn Clock> = Arc::<ManualClock>::clone(&clock);

    let study = {
        let storage = JournalStorage::try_new_with_options(
            &path,
            JournalOptions::new()
                .worker(WorkerId::new(1))
                .clock(Arc::clone(&old_clock))
                .lock_grace_millis(10)
                .snapshot_every(None),
        )
        .unwrap();
        storage
            .create_study(StudyConfig::new("fenced-append"))
            .unwrap()
    };

    let lock_path = dir.join("study.jsonl.lock");
    let mut old = FileLock::acquire(&lock_path, WorkerId::new(1), &old_clock, 10, 50).unwrap();
    let mut log = Log::try_new(
        &path,
        WorkerId::new(1),
        clock.now_millis(),
        &old,
        Durability::Record,
    )
    .unwrap();
    let mut old_state = super::state::JournalState::default();
    log.catch_up(&mut old_state).unwrap();
    let record = OpRecord {
        seq: 2,
        worker: WorkerId::new(1),
        at_millis: clock.now_millis(),
        op: Op::CreateTrial {
            study,
            trial: TrialId::new(0),
            number: TrialNumber::new(0),
            template: None,
        },
    };

    let reader = JournalStorage::try_new_read_only(&path).unwrap();
    // A: validation and staging succeed while the old generation is current.
    log.stage_append(&record, Durability::Record, &old).unwrap();
    old.assert_current().unwrap();
    let before = fs::read(&path).unwrap();

    // Pause A's renewal, then let B prove the old epoch unchanged over the
    // local grace. The successor removes A's nonce-specific ticket.
    old.stop_renewer_for_test();
    clock.set(61_001);
    // A generous deadline: the takeover returns once the grace is proven.
    let successor =
        FileLock::acquire(&lock_path, WorkerId::new(2), &old_clock, 10, 30_000).unwrap();
    let successor_record = OpRecord {
        worker: WorkerId::new(2),
        at_millis: clock.now_millis(),
        op: record.op.clone(),
        ..record.clone()
    };
    let mut successor_log = Log::try_new(
        &path,
        WorkerId::new(2),
        clock.now_millis(),
        &successor,
        Durability::Record,
    )
    .unwrap();
    let mut successor_state = super::state::JournalState::default();
    successor_log.catch_up(&mut successor_state).unwrap();
    successor_log
        .append(&successor_record, Durability::Record, &successor)
        .unwrap();
    let after_successor = fs::read(&path).unwrap();

    assert!(matches!(
        log.publish_append(&old),
        Err(error::Error::LeaseLost)
    ));
    assert_ne!(after_successor, before);
    assert_eq!(fs::read(&path).unwrap(), after_successor);

    assert_eq!(reader.ops().unwrap(), 2);
    assert_eq!(
        reader.get_trial(TrialId::new(0)).unwrap().worker,
        Some(WorkerId::new(2))
    );
    drop(old);
    drop(successor);
    let resumed = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new()
            .worker(WorkerId::new(2))
            .clock(Arc::clone(&old_clock))
            .snapshot_every(None),
    )
    .unwrap();
    assert_eq!(resumed.ops().unwrap(), 2);
    assert_eq!(
        resumed.get_trial(TrialId::new(0)).unwrap().worker,
        Some(WorkerId::new(2))
    );
    assert_eq!(
        resumed.create_trial(study, None).unwrap().number,
        TrialNumber::new(1)
    );
}

// =========================================================================
// concurrent writers (two threads, one file)
// =========================================================================

#[test]
fn two_threads_sharing_a_handle_never_gap_or_repeat_a_number() {
    use std::sync::Barrier;
    use std::thread;

    const THREADS: usize = 4;
    const PER: usize = 25;

    let dir = temp_dir("threads");
    let storage = Arc::new(JournalStorage::try_new(dir.join("study.jsonl")).unwrap());
    let study = storage.create_study(StudyConfig::new("t")).unwrap();

    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::new();
    for _ in 0..THREADS {
        let storage = Arc::clone(&storage);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            let mut mine = Vec::new();
            for _ in 0..PER {
                mine.push(storage.create_trial(study, None).unwrap().number.get());
            }
            mine
        }));
    }
    let mut seen: Vec<u64> = handles
        .into_iter()
        .flat_map(|h| h.join().unwrap())
        .collect();
    seen.sort_unstable();
    assert_eq!(seen, (0..(THREADS * PER) as u64).collect::<Vec<_>>());

    // The file itself replays to exactly that many trials.
    drop(storage);
    let resumed = JournalStorage::try_new(dir.join("study.jsonl")).unwrap();
    assert_eq!(
        resumed.create_trial(study, None).unwrap().number.get(),
        (THREADS * PER) as u64
    );
}

/// Two separate handles racing to fail one trial over: exactly one wins.
#[test]
fn two_handles_race_a_fail_over_and_one_wins() {
    use std::sync::Barrier;
    use std::thread;

    let dir = temp_dir("failover-race");
    let path = dir.join("study.jsonl");
    let a = Arc::new(
        JournalStorage::try_new_with_options(
            &path,
            JournalOptions::new()
                .worker(WorkerId::new(1))
                .heartbeat_interval_millis(1),
        )
        .unwrap(),
    );
    let b = Arc::new(
        JournalStorage::try_new_with_options(
            &path,
            JournalOptions::new()
                .worker(WorkerId::new(2))
                .heartbeat_interval_millis(1),
        )
        .unwrap(),
    );

    let study = a.create_study(StudyConfig::new("r")).unwrap();
    let lifecycle = a.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded budget exhausted"),
    };
    lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            0,
        ))
        .unwrap();

    assert_eq!(a.fail_over_stale(study, 0).unwrap(), [] as [FailedOver; 0]);
    assert_eq!(b.fail_over_stale(study, 0).unwrap(), [] as [FailedOver; 0]);

    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for storage in [Arc::clone(&a), Arc::clone(&b)] {
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            storage.fail_over_stale(study, 1_000_000).unwrap().len()
        }));
    }
    let total: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
    assert_eq!(total, 1, "exactly one handle may claim the fail-over");
    assert_eq!(
        a.get_trial(reservation.trial_id()).unwrap().state,
        TrialState::Failed
    );
}

#[test]
fn a_lock_that_cannot_be_taken_times_out_cleanly() {
    // Hold the lock by hand, then a mutation that cannot get it must fail with
    // a clear message rather than hang or panic.
    let dir = temp_dir("lock-timeout");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new()
            .lock_timeout_millis(20)
            .lock_grace_millis(60_000),
    )
    .unwrap();
    let study = storage.create_study(StudyConfig::new("l")).unwrap();

    // Plant a fresh, foreign legacy lock. Its timestamp is diagnostic only;
    // legacy locks are never auto-reclaimed.
    let lock_path = dir.join("study.jsonl.lock");
    plant_lock(&lock_path, 999, u64::MAX / 2);

    let err = storage.create_trial(study, None).unwrap_err();
    assert!(err.to_string().contains("timed out"), "{err}");
    // Remove it and the backend recovers.
    fs::remove_file(&lock_path).unwrap();
    assert_eq!(storage.create_trial(study, None).unwrap().number.get(), 0);
}

#[test]
fn staged_bytes_and_canonical_size_match_each_fixed_image() {
    let dir = temp_dir("telemetry-shape");
    let path = dir.join("study.jsonl");
    let events = capture_metrics(|| {
        let storage =
            JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
                .unwrap();
        let study = storage.create_study(StudyConfig::new("telemetry")).unwrap();
        storage.create_trial(study, None).unwrap();
    });

    let staged: Vec<u64> = events
        .iter()
        .filter(|event| event.metric == "journal_bytes_staged")
        .map(|event| event.value.expect("staged bytes are numeric"))
        .collect();
    let canonical: Vec<u64> = events
        .iter()
        .filter(|event| event.metric == "journal_canonical_size")
        .map(|event| event.value.expect("canonical size is numeric"))
        .collect();
    assert_eq!(
        staged.len(),
        3,
        "header and two fixed mutations stage once each"
    );
    assert_eq!(canonical.len(), staged.len());
    assert_eq!(staged[0], canonical[0], "empty publication has no extent");
    assert!(
        staged[1..]
            .iter()
            .zip(&canonical[1..])
            .all(|(staged, head)| staged > head)
    );
    assert!(
        canonical
            .iter()
            .all(|size| *size <= 2 * super::extent::METADATA_BYTES as u64)
    );
    assert_eq!(
        canonical.last().copied(),
        Some(fs::metadata(&path).unwrap().len())
    );
}

#[test]
fn canonical_size_failure_after_publish_is_a_failed_metric() {
    let dir = temp_dir("canonical-size-failure");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(4_000));
    let clock_dyn: Arc<dyn Clock> = Arc::<ManualClock>::clone(&clock);
    let storage = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new()
            .worker(WorkerId::new(1))
            .clock(Arc::clone(&clock_dyn))
            .snapshot_every(None),
    )
    .unwrap();
    let study = storage
        .create_study(StudyConfig::new("canonical-size-failure"))
        .unwrap();
    let lock =
        FileLock::acquire(storage.lock_path(), WorkerId::new(1), &clock_dyn, 10, 50).unwrap();
    let mut log = Log::try_new(
        &path,
        WorkerId::new(1),
        clock.now_millis(),
        &lock,
        Durability::Record,
    )
    .unwrap();
    let mut state = super::state::JournalState::default();
    log.catch_up(&mut state).unwrap();
    let record = OpRecord {
        seq: log.ops() + 1,
        worker: WorkerId::new(1),
        at_millis: clock.now_millis(),
        op: Op::CreateTrial {
            study,
            trial: TrialId::new(0),
            number: TrialNumber::new(0),
            template: None,
        },
    };
    log.stage_append(&record, Durability::Record, &lock)
        .unwrap();
    let before = fs::read(&path).unwrap();

    let events = capture_metrics(|| {
        let error = log.publish_append_with_size(&lock, |_| {
            Err(error::Error::Storage(
                "injected canonical-size lookup failure".into(),
            ))
        });
        error.expect("a post-publish observer failure is not a write failure");
    });

    let after = fs::read(&path).unwrap();
    assert_ne!(after, before, "publication happened before size lookup");
    let canonical: Vec<&CapturedMetric> = events
        .iter()
        .filter(|event| event.metric == "journal_canonical_size")
        .collect();
    let [metric] = canonical.as_slice() else {
        panic!(
            "expected `canonical` to have length 1, got {}",
            canonical.len()
        );
    };
    assert_eq!(metric.outcome, "failed");
    assert_eq!(metric.value, Some(0));
}

#[test]
fn resent_head_rename_reply_does_not_fail_a_committed_append() {
    let dir = temp_dir("resent-head-rename-reply");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(4_000));
    let clock_dyn: Arc<dyn Clock> = Arc::<ManualClock>::clone(&clock);
    let storage = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new()
            .worker(WorkerId::new(1))
            .clock(Arc::clone(&clock_dyn))
            .snapshot_every(None),
    )
    .unwrap();
    let study = storage
        .create_study(StudyConfig::new("resent-head-rename-reply"))
        .unwrap();
    let lock =
        FileLock::acquire(storage.lock_path(), WorkerId::new(1), &clock_dyn, 10, 50).unwrap();
    let mut log = Log::try_new(
        &path,
        WorkerId::new(1),
        clock.now_millis(),
        &lock,
        Durability::Record,
    )
    .unwrap();
    let mut state = super::state::JournalState::default();
    log.catch_up(&mut state).unwrap();
    let record = OpRecord {
        seq: log.ops() + 1,
        worker: WorkerId::new(1),
        at_millis: clock.now_millis(),
        op: Op::CreateTrial {
            study,
            trial: TrialId::new(0),
            number: TrialNumber::new(0),
            template: None,
        },
    };

    super::log::report_next_head_rename_missing();
    log.append(&record, Durability::Record, &lock)
        .expect("a resent ENOENT follows the committed rename");

    assert_eq!(log.ops(), 2, "the committed record is adopted exactly once");
    let mut reopened = Log::try_new(
        &path,
        WorkerId::new(1),
        clock.now_millis(),
        &lock,
        Durability::Record,
    )
    .unwrap();
    let mut reopened_state = super::state::JournalState::default();
    reopened.catch_up(&mut reopened_state).unwrap();
    assert_eq!(reopened.ops(), 2, "the canonical journal has one mutation");
}

/// One writer's log, caught up and holding its lock, plus the record it is
/// about to append.
struct StagedAppend {
    _dir: TempDir,
    path: PathBuf,
    lock_path: PathBuf,
    clock: Arc<ManualClock>,
    lock: FileLock,
    log: Log,
    record: OpRecord,
}

fn staged_append(tag: &str) -> StagedAppend {
    let dir = temp_dir(tag);
    let path = dir.join("study.jsonl");
    let lock_path = dir.join("study.jsonl.lock");
    let clock = Arc::new(ManualClock::new(1_000));
    let clock_dyn: Arc<dyn Clock> = Arc::<ManualClock>::clone(&clock);
    let study = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new()
            .worker(WorkerId::new(1))
            .clock(Arc::clone(&clock_dyn))
            .lock_grace_millis(10)
            .snapshot_every(None),
    )
    .unwrap()
    .create_study(StudyConfig::new(tag))
    .unwrap();
    let lock = FileLock::acquire(&lock_path, WorkerId::new(1), &clock_dyn, 10, 50).unwrap();
    let mut log = Log::try_new(
        &path,
        WorkerId::new(1),
        clock.now_millis(),
        &lock,
        Durability::Record,
    )
    .unwrap();
    log.catch_up(&mut super::state::JournalState::default())
        .unwrap();
    let record = OpRecord {
        seq: log.ops() + 1,
        worker: WorkerId::new(1),
        at_millis: clock.now_millis(),
        op: Op::CreateTrial {
            study,
            trial: TrialId::new(0),
            number: TrialNumber::new(0),
            template: None,
        },
    };
    StagedAppend {
        _dir: dir,
        path,
        lock_path,
        clock,
        lock,
        log,
        record,
    }
}

/// a missing ticket after a takeover is a proven lease loss, not an
/// uncertain outcome. The successor unlinked the ticket before the old
/// owner's rename, so nothing of the old owner's committed and a retry is
/// safe.
#[test]
fn takeover_before_head_rename_is_lease_lost() {
    let StagedAppend {
        _dir,
        path,
        lock_path,
        clock,
        mut lock,
        mut log,
        record,
    } = staged_append("takeover-before-head-rename");
    let successor_slot = Rc::new(RefCell::new(None));
    let slot = Rc::clone(&successor_slot);
    let (hook_path, hook_clock, hook_record) = (path.clone(), Arc::clone(&clock), record.clone());
    // The renewer stops first; the successor proves the stale epoch only
    // once the hook advances the clock, after the old owner's lease check.
    lock.stop_renewer_for_test();
    super::log::before_next_head_rename(move || {
        hook_clock.set(61_001);
        let clock_dyn: Arc<dyn Clock> = Arc::<ManualClock>::clone(&hook_clock);
        let successor =
            FileLock::acquire(&lock_path, WorkerId::new(2), &clock_dyn, 10, 30_000).unwrap();
        let mut successor_log = Log::try_new(
            &hook_path,
            WorkerId::new(2),
            hook_clock.now_millis(),
            &successor,
            Durability::Record,
        )
        .unwrap();
        successor_log
            .catch_up(&mut super::state::JournalState::default())
            .unwrap();
        let successor_record = OpRecord {
            worker: WorkerId::new(2),
            at_millis: hook_clock.now_millis(),
            ..hook_record
        };
        successor_log
            .append(&successor_record, Durability::Record, &successor)
            .unwrap();
        *slot.borrow_mut() = Some(successor);
    });

    let result = log.append(&record, Durability::Record, &lock);

    assert!(
        matches!(result, Err(error::Error::LeaseLost)),
        "a takeover before the rename is a lease loss: {result:?}"
    );
    assert!(successor_slot.borrow().is_some(), "the takeover ran");
    let reader = JournalStorage::try_new_read_only(&path).unwrap();
    assert_eq!(reader.ops().unwrap(), 2, "only the successor's record");
    assert_eq!(
        reader.get_trial(TrialId::new(0)).unwrap().worker,
        Some(WorkerId::new(2))
    );
}

/// a ticket that vanishes while this writer still holds a current
/// lease leaves the outcome unverifiable, so the append is uncertain.
#[test]
fn vanished_ticket_under_a_current_lease_is_outcome_uncertain() {
    let StagedAppend {
        _dir,
        path,
        lock,
        mut log,
        record,
        ..
    } = staged_append("vanished-ticket-current-lease");
    let ticket = lock.append_ticket_path().to_path_buf();
    super::log::before_next_head_rename(move || fs::remove_file(&ticket).unwrap());

    let result = log.append(&record, Durability::Record, &lock);

    assert!(
        matches!(result, Err(error::Error::OutcomeUncertain(_))),
        "an unverifiable rename under a current lease is uncertain: {result:?}"
    );
    lock.assert_current().unwrap();
    let reader = JournalStorage::try_new_read_only(&path).unwrap();
    assert_eq!(reader.ops().unwrap(), 1, "the journal gained no record");
}

#[test]
fn fresh_log_header_honors_the_selected_durability() {
    fn open_empty(durability: Durability, suffix: &str) -> usize {
        let dir = temp_dir(suffix);
        let path = dir.join("study.jsonl");
        let clock = Arc::new(ManualClock::new(4_250));
        let clock_dyn: Arc<dyn Clock> = Arc::<ManualClock>::clone(&clock);
        let lock = FileLock::acquire(
            &dir.join("study.jsonl.lock"),
            WorkerId::new(1),
            &clock_dyn,
            10,
            50,
        )
        .unwrap();
        let _ = super::durable_dir::take_test_sync_count();
        let _log = Log::try_new(
            &path,
            WorkerId::new(1),
            clock.now_millis(),
            &lock,
            durability,
        )
        .unwrap();
        super::durable_dir::take_test_sync_count()
    }

    assert_eq!(
        open_empty(Durability::Os, "header-os-durability"),
        0,
        "Os must not request a containing-directory sync for the fresh header"
    );
    assert_eq!(
        open_empty(Durability::Record, "header-record-durability"),
        1,
        "Record must request one containing-directory sync for the fresh header"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the refresh contract test covers both recoverable and committed-unknown paths"
)]
fn refresh_failure_reconciles_or_reports_a_committed_unknown_publication() {
    let dir = temp_dir("refresh-after-publish");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(4_500));
    let clock_dyn: Arc<dyn Clock> = Arc::<ManualClock>::clone(&clock);
    let storage = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new()
            .worker(WorkerId::new(1))
            .clock(Arc::clone(&clock_dyn))
            .snapshot_every(None),
    )
    .unwrap();
    let study = storage
        .create_study(StudyConfig::new("refresh-after-publish"))
        .unwrap();
    let lock =
        FileLock::acquire(storage.lock_path(), WorkerId::new(1), &clock_dyn, 10, 50).unwrap();
    let mut log = Log::try_new(
        &path,
        WorkerId::new(1),
        clock.now_millis(),
        &lock,
        Durability::Record,
    )
    .unwrap();
    let mut state = super::state::JournalState::default();
    log.catch_up(&mut state).unwrap();

    let record = OpRecord {
        seq: log.ops() + 1,
        worker: WorkerId::new(1),
        at_millis: clock.now_millis(),
        op: Op::CreateTrial {
            study,
            trial: TrialId::new(0),
            number: TrialNumber::new(0),
            template: None,
        },
    };
    log.stage_append(&record, Durability::Record, &lock)
        .unwrap();
    let before = fs::read(&path).unwrap();

    let events = capture_metrics(|| {
        let result = log.publish_append_with_refresh_and_size(
            &lock,
            |_| {
                Err(error::Error::Storage(
                    "injected first refresh failure".into(),
                ))
            },
            Log::reconcile,
            |_| Ok(fs::metadata(&path).unwrap().len()),
        );
        result.expect("a successful reconciliation keeps a committed publication successful");
    });
    assert_ne!(fs::read(&path).unwrap(), before);
    let canonical: Vec<&CapturedMetric> = events
        .iter()
        .filter(|event| event.metric == "journal_canonical_size")
        .collect();
    let [metric] = canonical.as_slice() else {
        panic!(
            "expected `canonical` to have length 1, got {}",
            canonical.len()
        );
    };
    assert_eq!(metric.outcome, "ok");
    assert_eq!(metric.value, Some(fs::metadata(&path).unwrap().len()));

    // A FileLock owns one generation-bound append ticket. The first publish
    // consumed it, so the next append must acquire a fresh lease/ticket just
    // like the production mutation path does.
    drop(lock);
    let lock =
        FileLock::acquire(storage.lock_path(), WorkerId::new(1), &clock_dyn, 10, 50).unwrap();

    // Reconcile the first committed record so the next staged prefix is
    // complete, then inject an unrecoverable local refresh. The publication
    // must be reported as committed-but-unknown, not as an ordinary retryable
    // write failure, and the size observer must not claim a size it did not
    // obtain.
    log.catch_up(&mut state).unwrap();
    let second = OpRecord {
        seq: log.ops() + 1,
        worker: WorkerId::new(1),
        at_millis: clock.now_millis(),
        op: Op::CreateTrial {
            study,
            trial: TrialId::new(1),
            number: TrialNumber::new(1),
            template: None,
        },
    };
    log.stage_append(&second, Durability::Record, &lock)
        .unwrap();
    let before_unknown = fs::read(&path).unwrap();
    let events = capture_metrics(|| {
        let error = log.publish_append_with_refresh_and_size(
            &lock,
            |_| Err(error::Error::Storage("injected refresh failure".into())),
            |_| {
                Err(error::Error::Storage(
                    "injected reconciliation failure".into(),
                ))
            },
            |_| panic!("size observer must not run for an unknown view"),
        );
        let error = error.expect_err("unreconciled post-commit refresh must be explicit");
        let message = error.to_string();
        assert!(message.contains("publication committed"), "{message}");
        assert!(message.contains("reopen before retrying"), "{message}");
    });
    assert_ne!(fs::read(&path).unwrap(), before_unknown);
    let canonical: Vec<&CapturedMetric> = events
        .iter()
        .filter(|event| event.metric == "journal_canonical_size")
        .collect();
    let [metric] = canonical.as_slice() else {
        panic!(
            "expected `canonical` to have length 1, got {}",
            canonical.len()
        );
    };
    assert_eq!(metric.outcome, "failed");
    assert_eq!(metric.value, Some(0));

    // The documented recovery is to reopen/replay before retrying. It sees
    // exactly the two committed records, so retrying is not needed and cannot
    // duplicate the second publication.
    let mut reopened = Log::try_new(
        &path,
        WorkerId::new(1),
        clock.now_millis(),
        &lock,
        Durability::Record,
    )
    .unwrap();
    let mut reopened_state = super::state::JournalState::default();
    reopened.catch_up(&mut reopened_state).unwrap();
    assert_eq!(
        reopened.ops(),
        3,
        "one study record plus the two committed trial records; no retry duplicate"
    );
}

#[test]
fn journal_lease_guard_renews_with_the_real_worker() {
    let dir = temp_dir("journal-lease-worker");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(5_000));
    let clock_dyn: Arc<dyn Clock> = Arc::<ManualClock>::clone(&clock);
    let storage = Arc::new(
        JournalStorage::try_new_with_options(
            &path,
            JournalOptions::new()
                .worker(WorkerId::new(1))
                .clock(Arc::clone(&clock_dyn))
                .snapshot_every(None),
        )
        .unwrap(),
    );
    let study = storage
        .create_study(StudyConfig::new("journal-lease-worker"))
        .unwrap();
    let reservation = match storage
        .trial_lifecycle()
        .unwrap()
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("reservation should fit"),
    };
    let token = storage
        .trial_lifecycle()
        .unwrap()
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            clock.now_millis(),
        ))
        .unwrap();
    let before = storage
        .trial_lifecycle()
        .unwrap()
        .observe(token.trial_id())
        .unwrap();
    let storage_dyn: Arc<dyn Storage> = Arc::<JournalStorage>::clone(&storage);
    let gauge = Box::leak(Box::new(ActiveTrialLeaseGauge::new()));
    let mut guard = LeaseGuard::start_with_gauge(
        &storage_dyn,
        &runtime::lease_renewals(&storage_dyn, &clock_dyn),
        token,
        OperationId::NONE,
        gauge,
    )
    .unwrap();

    let deadline = Instant::now() + Duration::from_secs(30);
    while storage
        .trial_lifecycle()
        .unwrap()
        .observe(token.trial_id())
        .unwrap()
        .heartbeat_seq()
        <= before.heartbeat_seq()
    {
        assert!(
            Instant::now() < deadline,
            "diagnostic timeout: Journal lease worker did not renew"
        );
        thread::yield_now();
    }
    guard.stop();

    let after = storage
        .trial_lifecycle()
        .unwrap()
        .observe(token.trial_id())
        .unwrap();
    assert!(after.heartbeat_seq() > before.heartbeat_seq());
    assert_eq!(
        gauge.current(),
        0,
        "stopping the real worker releases the gauge"
    );
}

/// Opens a journal at `path` and claims `trials` live trials in one study.
fn journal_with_live_trials(path: &Path, trials: u64) -> (JournalStorage, Vec<TrialOwnerToken>) {
    let storage =
        JournalStorage::try_new_with_options(path, JournalOptions::new().snapshot_every(None))
            .unwrap();
    let study = storage.create_study(StudyConfig::new("batched")).unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let tokens: Vec<TrialOwnerToken> = (1..=trials)
        .map(|worker| {
            let ReservationOutcome::Created(reservation) = lifecycle
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
                .unwrap()
            else {
                panic!("an unbounded study reserves");
            };
            lifecycle
                .claim(ClaimRequest::new(
                    ClaimTarget::Reservation(reservation),
                    WorkerId::new(worker),
                    10,
                ))
                .unwrap()
        })
        .collect();
    (storage, tokens)
}

/// How many durable publications and append-lock acquisitions `f` made.
fn publications(f: impl FnOnce()) -> (usize, usize) {
    let events = capture_metrics(f);
    let count = |metric: &str| {
        events
            .iter()
            .filter(|event| event.metric == metric && event.outcome == "ok")
            .count()
    };
    (count("journal_bytes_staged"), count("journal_lock_wait"))
}

/// a batch renewing every live trial of a handle is one append
/// under one lock acquisition and one durable publication, whatever its size,
/// and a stale token in it is refused for its own request only.
#[test]
fn a_batched_renewal_is_one_locked_durable_write() {
    let dir = temp_dir("batched-renewal");
    let path = dir.join("study.jsonl");
    let (storage, tokens) = journal_with_live_trials(&path, 8);
    let lifecycle = storage.trial_lifecycle().unwrap();
    let stale = TrialOwnerToken::new(
        tokens[3].trial_id(),
        tokens[3].worker(),
        tokens[3].epoch() + 1,
    );
    let mut requests: Vec<RenewRequest> = tokens
        .iter()
        .map(|token| RenewRequest::new(*token, 20))
        .collect();
    requests[3] = RenewRequest::new(stale, 20);
    let ops = storage.ops().unwrap();

    let mut results = Vec::new();
    let (published, locked) = publications(|| {
        results = lifecycle.renew_batch(&requests).unwrap();
    });

    assert_eq!((published, locked), (1, 1), "one lock, one durable write");
    assert_eq!(storage.ops().unwrap(), ops + 7, "one record per renewal");
    for (index, result) in results.iter().enumerate() {
        if index == 3 {
            assert!(matches!(result, Err(error::Error::LeaseLost)), "{result:?}");
        } else {
            assert_eq!(result.as_ref().unwrap().heartbeat_seq(), 2);
        }
    }
    drop(storage);
    let reopened = JournalStorage::try_new_read_only(&path).unwrap();
    let reader = reopened.trial_lifecycle().unwrap();
    for (index, token) in tokens.iter().enumerate() {
        let expected = if index == 3 { 1 } else { 2 };
        assert_eq!(
            reader.observe(token.trial_id()).unwrap().heartbeat_seq(),
            expected,
            "a reader replays the batch record by record"
        );
    }
}

/// A batch whose every request is refused writes nothing, and a batch naming
/// one trial twice plans the repeat against the first request's renewal, in
/// the same write.
#[test]
fn a_refused_batch_writes_nothing_and_a_repeat_writes_again() {
    let dir = temp_dir("batched-repeat");
    let path = dir.join("study.jsonl");
    let (storage, tokens) = journal_with_live_trials(&path, 2);
    let lifecycle = storage.trial_lifecycle().unwrap();
    let stale = TrialOwnerToken::new(
        tokens[0].trial_id(),
        tokens[0].worker(),
        tokens[0].epoch() + 1,
    );
    let ops = storage.ops().unwrap();

    let mut refused = Vec::new();
    let (published, _) = publications(|| {
        refused = lifecycle
            .renew_batch(&[RenewRequest::new(stale, 20)])
            .unwrap();
    });
    assert_eq!(published, 0, "a refused batch writes nothing");
    assert!(matches!(refused[..], [Err(error::Error::LeaseLost)]));
    assert_eq!(storage.ops().unwrap(), ops);

    let mut results = Vec::new();
    let (published, locked) = publications(|| {
        results = lifecycle
            .renew_batch(&[
                RenewRequest::new(tokens[0], 21),
                RenewRequest::new(tokens[1], 21),
                RenewRequest::new(tokens[0], 22),
            ])
            .unwrap();
    });
    assert_eq!(
        (published, locked),
        (1, 1),
        "the repeat joins the same write"
    );
    let seqs: Vec<u64> = results
        .iter()
        .map(|result| result.as_ref().unwrap().heartbeat_seq())
        .collect();
    assert_eq!(seqs, [2, 2, 3]);
    assert_eq!(storage.ops().unwrap(), ops + 3);
}

/// For a batch, if renewal memory cannot apply, the whole call fails
/// before anything of its group is published, and the handle re-reads the
/// journal, so no renewal of the group is half-applied.
#[test]
fn a_batch_that_fails_to_apply_writes_nothing_and_rereads() {
    let dir = temp_dir("batched-unapplied");
    let path = dir.join("study.jsonl");
    let (storage, tokens) = journal_with_live_trials(&path, 2);
    let lifecycle = storage.trial_lifecycle().unwrap();
    let requests = [
        RenewRequest::new(tokens[0], 20),
        RenewRequest::new(tokens[1], 20),
    ];

    let ops = storage.ops().unwrap();

    super::journal_storage::fail_apply_after(1);
    match lifecycle.renew_batch(&requests) {
        Err(error::Error::Storage(detail)) => {
            assert!(detail.contains("injected apply failure"), "{detail}");
        }
        other => panic!("an unapplied batch fails the call: {other:?}"),
    }
    assert_eq!(
        storage.ops().unwrap(),
        ops,
        "nothing of the group was published"
    );
    for token in &tokens {
        assert_eq!(
            lifecycle.observe(token.trial_id()).unwrap().heartbeat_seq(),
            1,
            "the handle re-read the journal, not its half-applied memory"
        );
    }
}

#[test]
fn lock_wait_metric_records_success_and_timeout() {
    let dir = temp_dir("lock-telemetry");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new()
            .lock_timeout_millis(20)
            .lock_grace_millis(60_000)
            .snapshot_every(None),
    )
    .unwrap();
    let study = storage
        .create_study(StudyConfig::new("lock-telemetry"))
        .unwrap();

    let success = capture_metrics(|| {
        storage.create_trial(study, None).unwrap();
    });
    let success: Vec<&CapturedMetric> = success
        .iter()
        .filter(|event| event.metric == "journal_lock_wait")
        .collect();
    let [metric] = success.as_slice() else {
        panic!("expected `success` to have length 1, got {}", success.len());
    };
    assert_eq!(metric.outcome, "ok");
    assert!(metric.value.is_some());

    let lock_path = dir.join("study.jsonl.lock");
    plant_lock(&lock_path, 999, u64::MAX / 2);
    let failure = capture_metrics(|| {
        let _ = storage
            .create_trial(study, None)
            .expect_err("contended storage cannot create a trial");
    });
    let failure: Vec<&CapturedMetric> = failure
        .iter()
        .filter(|event| event.metric == "journal_lock_wait")
        .collect();
    let [metric] = failure.as_slice() else {
        panic!("expected `failure` to have length 1, got {}", failure.len());
    };
    assert_eq!(
        metric.outcome, "failed",
        "terminal timeout is failed even though acquisition was contended"
    );
    assert!(metric.value.is_some());
    fs::remove_file(lock_path).unwrap();
}

/// Child-process entry point for the structural journal metric proof below.
///
/// The normal unit-test run invokes this with no environment and it is a
/// no-op. A parent test sets the paths, keeps the append lease held, and then
/// runs this one test in a fresh process. The child first performs a zero-time
/// acquisition, writes its completion marker only after that acquisition has
/// failed, then waits for the parent to release the lease before collecting
/// successful publication metrics.
#[test]
fn journal_metric_child() {
    let Ok(journal) = env::var("ATUNE_JOURNAL_METRIC_PATH") else {
        return;
    };
    let attempted = env::var("ATUNE_JOURNAL_METRIC_ATTEMPTED").unwrap();
    let release = env::var("ATUNE_JOURNAL_METRIC_RELEASE").unwrap();
    let output = env::var("ATUNE_JOURNAL_METRIC_OUTPUT").unwrap();

    tests::open_global_gates();
    let events = Arc::new(Mutex::new(Vec::new()));
    subscriber::with_default(
        MetricCapture {
            events: Arc::clone(&events),
        },
        || {
            let contended = JournalStorage::try_new_with_options(
                &journal,
                JournalOptions::new()
                    .worker(WorkerId::new(2))
                    .snapshot_every(None)
                    .lock_grace_millis(60_000)
                    .lock_timeout_millis(0),
            );
            let _ = contended.expect_err("parent must hold the append lease");
            fs::write(&attempted, b"attempted").unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while !Path::new(&release).exists() {
                assert!(
                    Instant::now() < deadline,
                    "diagnostic timeout: parent did not release the Journal lease"
                );
                thread::yield_now();
            }
            let storage = JournalStorage::try_new_with_options(
                &journal,
                JournalOptions::new()
                    .worker(WorkerId::new(2))
                    .snapshot_every(None)
                    .lock_grace_millis(60_000)
                    .lock_timeout_millis(60_000),
            )
            .unwrap();
            storage.create_trial(StudyId::new(0), None).unwrap();
        },
    );

    let lines = events
        .lock()
        .expect("journal event capture mutex poisoned")
        .iter()
        .fold(String::new(), |mut lines, event| {
            let _ = writeln!(
                lines,
                "{}|{}|{}",
                event.metric,
                event.outcome,
                event
                    .value
                    .map_or_else(|| "none".to_owned(), |value| value.to_string())
            );
            lines
        });
    fs::write(output, lines).unwrap();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the spawned-process proof records contention, publication, and exact event counts"
)]
fn spawned_journal_worker_emits_contention_and_publish_metrics() {
    let dir = temp_dir("spawned-metric-contention");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new()
            .worker(WorkerId::new(1))
            .snapshot_every(None),
    )
    .unwrap();
    let study = storage
        .create_study(StudyConfig::new("spawned-metric-contention"))
        .unwrap();
    assert_eq!(study, StudyId::new(0));
    let before = fs::metadata(&path).unwrap().len();

    let attempted = dir.join("child-attempted");
    let release = dir.join("child-release");
    let output = dir.join("child-metrics");
    // Hold the lease before starting the child. Its zero-time acquisition must
    // fail while this lease is held; the child creates `attempted` only after
    // that result, so releasing after the marker cannot race the contention
    // attempt. No wall-clock threshold is used.
    let clock = Arc::new(ManualClock::new(0));
    let clock_dyn: Arc<dyn Clock> = clock;
    let held = FileLock::acquire(
        storage.lock_path(),
        WorkerId::new(99),
        &clock_dyn,
        60_000,
        60_000,
    )
    .unwrap();
    let mut child = Command::new(env::current_exe().unwrap())
        .arg("journal_metric_child")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .env("ATUNE_JOURNAL_METRIC_PATH", &path)
        .env("ATUNE_JOURNAL_METRIC_ATTEMPTED", &attempted)
        .env("ATUNE_JOURNAL_METRIC_RELEASE", &release)
        .env("ATUNE_JOURNAL_METRIC_OUTPUT", &output)
        .spawn()
        .unwrap();

    let attempted_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if attempted.exists() {
            break;
        }
        if let Some(status) = child.try_wait().unwrap() {
            panic!("metric child exited before contention completion: {status}");
        }
        assert!(
            Instant::now() < attempted_deadline,
            "diagnostic timeout: Journal metric child did not report contention"
        );
        thread::yield_now();
    }
    drop(held);
    fs::write(&release, b"release").unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "diagnostic timeout: Journal metric child did not exit"
        );
        thread::yield_now();
    };
    assert!(status.success(), "metric child failed: {status}");
    let events: Vec<CapturedMetric> = fs::read_to_string(output)
        .unwrap()
        .lines()
        .map(|line| {
            let mut fields = line.split('|');
            CapturedMetric {
                metric: fields.next().unwrap().to_owned(),
                outcome: fields.next().unwrap().to_owned(),
                value: fields.next().unwrap().parse().ok(),
            }
        })
        .collect();

    let locks: Vec<&CapturedMetric> = events
        .iter()
        .filter(|event| event.metric == "journal_lock_wait")
        .collect();
    let staged: Vec<&CapturedMetric> = events
        .iter()
        .filter(|event| event.metric == "journal_bytes_staged")
        .collect();
    let canonical: Vec<&CapturedMetric> = events
        .iter()
        .filter(|event| event.metric == "journal_canonical_size")
        .collect();

    // The zero-time acquisition failed while the parent lease was held. The
    // later open and mutation each succeed. Exact event counts plus the
    // completion/release markers establish contention without timing
    // thresholds.
    assert_eq!(
        locks.len(),
        3,
        "child contention, open, and mutation acquire"
    );
    assert_eq!(
        locks[0].outcome, "failed",
        "the child timed out while contended; it did not acquire the lock"
    );
    assert!(locks[1..].iter().all(|event| event.outcome == "ok"));
    assert_eq!(
        staged.len(),
        1,
        "one child mutation stages one complete image"
    );
    let [canonical_metric] = canonical.as_slice() else {
        panic!(
            "one child mutation publishes one image (expected length 1, got {})",
            canonical.len()
        );
    };
    let staged_value = staged[0].value.expect("the staged image has a size");
    let canonical_value = canonical_metric
        .value
        .expect("the canonical image has a size");
    assert!(
        staged_value > before,
        "staged image grows beyond the pre-child canonical image"
    );
    assert!(
        canonical_value <= 2 * super::extent::METADATA_BYTES as u64,
        "canonical-size event proves the head remains bounded"
    );
    assert_eq!(
        canonical_metric.value,
        Some(fs::metadata(&path).unwrap().len()),
        "canonical-size event matches the published file"
    );
}

#[test]
fn default_lock_wait_can_reach_local_reclaim_grace() {
    const {
        assert!(
            super::DEFAULT_LOCK_TIMEOUT_MILLIS > super::DEFAULT_LOCK_GRACE_MILLIS,
            "the default lock wait must exceed the local lease observation grace"
        );
    }
}

/// Plants a legacy lock owned by `worker`, stamped at `at_millis`, however
/// this platform represents a lock.
#[cfg(unix)]
fn plant_lock(path: &Path, worker: u64, at_millis: u64) {
    unix::fs::symlink(
        format!("atune-journal-lock worker={worker} at={at_millis}"),
        path,
    )
    .unwrap();
}

/// Plants a legacy lock owned by `worker`, stamped at `at_millis`.
#[cfg(not(unix))]
fn plant_lock(path: &Path, worker: u64, at_millis: u64) {
    fs::write(
        path,
        format!("atune-journal-lock worker={worker} at={at_millis}"),
    )
    .unwrap();
}

#[test]
fn v6_append_writes_one_extent_and_bounded_head_at_small_and_large_history() {
    let dir = temp_dir("v6-constant-append");
    let path = dir.join("study.jsonl");
    let storage =
        JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
            .unwrap();
    let study = storage.create_study(StudyConfig::new("constant")).unwrap();
    let mut measured = Vec::new();
    for history in 0..4097 {
        if history == 0 || history == 4096 {
            let data_path = super::test_support::tip_path(&path);
            let before = fs::read(&data_path).unwrap();
            let events = capture_metrics(|| {
                storage
                    .set_study_user_attr(study, "fixed", serde_json::json!(7))
                    .unwrap();
            });
            let after = fs::read(&data_path).unwrap();
            assert_eq!(
                &after[..before.len()],
                before,
                "committed bytes must never be rewritten"
            );
            let extent_bytes = after.len() - before.len();
            let head_bytes = fs::metadata(&path).unwrap().len();
            assert!(head_bytes <= 2 * super::extent::METADATA_BYTES as u64);
            let staged = events
                .iter()
                .find(|event| event.metric == "journal_bytes_staged")
                .unwrap()
                .value
                .unwrap();
            assert_eq!(staged, extent_bytes as u64 + head_bytes);
            measured.push(staged);
        } else {
            storage
                .set_study_user_attr(study, "fixed", serde_json::json!(7))
                .unwrap();
        }
    }
    assert!(
        measured[1].abs_diff(measured[0]) < 128,
        "only bounded integer widths may grow: {measured:?}"
    );
}

#[test]
fn v6_failed_partial_extent_rotates_without_rewriting_any_byte() {
    let dir = temp_dir("v6-partial-rotate");
    let path = dir.join("study.jsonl");
    let storage =
        JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
            .unwrap();
    let study = storage.create_study(StudyConfig::new("rotate")).unwrap();
    let data_path = super::test_support::tip_path(&path);
    let before = fs::read(&data_path).unwrap();
    let head = fs::read(&path).unwrap();
    super::extent::fail_next_payload_write();
    let _ = storage
        .create_trial(study, None)
        .expect_err("failed append does not create a trial");
    let sealed = fs::read(&data_path).unwrap();
    assert!(sealed.len() > before.len(), "failure leaves a torn extent");
    assert_eq!(&sealed[..before.len()], before);
    assert_eq!(fs::read(&path).unwrap(), head);
    let reader = JournalStorage::try_new_read_only(&path).unwrap();
    assert_eq!(
        reader.ops().unwrap(),
        1,
        "unpublished torn extent is invisible"
    );
    let trial = storage.create_trial(study, None).unwrap();
    assert_ne!(super::test_support::tip_path(&path), data_path);
    assert_eq!(
        fs::read(&data_path).unwrap(),
        sealed,
        "sealed file is never repaired"
    );
    assert_eq!(reader.get_trial(trial.id).unwrap().number.get(), 0);
}

#[test]
fn v6_failed_extent_sync_keeps_head_and_rotates_without_replay() {
    let dir = temp_dir("v6-sync-failure-rotate");
    let path = dir.join("study.jsonl");
    let storage =
        JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
            .unwrap();
    let study = storage
        .create_study(StudyConfig::new("sync-failure"))
        .unwrap();
    let data_path = super::test_support::tip_path(&path);
    let before = fs::read(&data_path).unwrap();
    let head = fs::read(&path).unwrap();

    super::extent::fail_next_data_sync();
    let _ = storage
        .create_trial(study, None)
        .expect_err("failed sync does not create a trial");

    let dangling = fs::read(&data_path).unwrap();
    assert!(
        dangling.len() > before.len(),
        "complete extent remains dangling"
    );
    assert_eq!(&dangling[..before.len()], before);
    assert_eq!(fs::read(&path).unwrap(), head);
    let reader = JournalStorage::try_new_read_only(&path).unwrap();
    assert_eq!(reader.ops().unwrap(), 1, "failed append stays unpublished");
    assert_eq!(reader.list_studies().unwrap().len(), 1);

    let trial = storage.create_trial(study, None).unwrap();
    let retry_path = super::test_support::tip_path(&path);
    assert_ne!(
        retry_path, data_path,
        "retry rotates away from dangling extent"
    );
    assert_eq!(
        fs::read(&data_path).unwrap(),
        dangling,
        "dangling file survives"
    );
    assert_eq!(storage.ops().unwrap(), 2, "retry publishes one operation");
    assert_eq!(reader.get_trial(trial.id).unwrap().number.get(), 0);
    assert_eq!(
        reader.ops().unwrap(),
        2,
        "reader observes only the successful retry"
    );
}

#[test]
fn v6_missing_short_and_corrupt_committed_extents_are_hard_errors() {
    for fault in ["missing", "short", "checksum"] {
        let dir = temp_dir(fault);
        let path = dir.join("study.jsonl");
        let storage = JournalStorage::try_new(&path).unwrap();
        let study = storage.create_study(StudyConfig::new("corrupt")).unwrap();
        let reader = JournalStorage::try_new_read_only(&path).unwrap();
        storage.create_trial(study, None).unwrap();
        let data_path = super::test_support::tip_path(&path);
        let mut bytes = fs::read(&data_path).unwrap();
        match fault {
            "missing" => fs::remove_file(&data_path).unwrap(),
            "short" => fs::write(&data_path, &bytes[..bytes.len() - 1]).unwrap(),
            _ => {
                let last = bytes.len() - 2;
                bytes[last] ^= 1;
                fs::write(&data_path, bytes).unwrap();
            }
        }
        assert!(matches!(reader.ops(), Err(error::Error::Storage(_))));
        assert!(matches!(
            JournalStorage::try_new_read_only(&path),
            Err(error::Error::Storage(_))
        ));
        assert!(matches!(
            JournalStorage::try_new(&path),
            Err(error::Error::Storage(_))
        ));
    }
}

#[test]
fn v1_through_v5_read_only_stay_legacy_and_writable_migrate_once() {
    for version in 1..=5 {
        let dir = temp_dir("legacy-migrate");
        let path = dir.join("study.jsonl");
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/goldens/journal_full_study_v{version}.jsonl"));
        fs::copy(fixture, &path).unwrap();
        let before = fs::read(&path).unwrap();
        let reader = JournalStorage::try_new_read_only(&path).unwrap();
        let ops = reader.ops().unwrap();
        drop(reader);
        assert_eq!(fs::read(&path).unwrap(), before);
        assert!(!super::test_support::data_dir(&path).exists());
        let writer = JournalStorage::try_new(&path).unwrap();
        assert_eq!(writer.ops().unwrap(), ops);
        assert!(
            fs::read_to_string(&path)
                .unwrap()
                .starts_with("{\"record\":\"header\",\"format\":7")
        );
        let migrated = super::test_support::virtual_bytes(&path);
        let expected = String::from_utf8(before).unwrap().replacen(
            &format!("\"format\":{version}"),
            "\"format\":7",
            1,
        );
        assert_eq!(migrated, expected.as_bytes());
        drop(writer);
        let head = fs::read(&path).unwrap();
        let files = fs::read_dir(super::test_support::data_dir(&path))
            .unwrap()
            .count();
        drop(JournalStorage::try_new(&path).unwrap());
        assert_eq!(fs::read(&path).unwrap(), head);
        assert_eq!(
            fs::read_dir(super::test_support::data_dir(&path))
                .unwrap()
                .count(),
            files
        );
    }
}

#[test]
fn v6_reader_revalidates_newer_header_on_every_refresh() {
    let dir = temp_dir("v6-refresh-version");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new(&path).unwrap();
    let reader = JournalStorage::try_new_read_only(&path).unwrap();
    let newer = fs::read_to_string(&path)
        .unwrap()
        .replacen("\"format\":7", "\"format\":99", 1);
    fs::write(&path, newer).unwrap();
    assert!(matches!(
        reader.ops(),
        Err(error::Error::Incompatible { .. })
    ));
    assert!(matches!(
        storage.ops(),
        Err(error::Error::Incompatible { .. })
    ));
    assert!(matches!(
        JournalStorage::try_new(&path),
        Err(error::Error::Incompatible { .. })
    ));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one interleaving test stages, takes over, publishes, and checks the tip"
)]
fn v6_takeover_after_rename_before_refresh_keeps_the_applied_tip_exact() {
    let dir = temp_dir("v6-post-rename-takeover");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let clock_dyn: Arc<dyn Clock> = Arc::<ManualClock>::clone(&clock);
    drop(
        JournalStorage::try_new_with_options(
            &path,
            JournalOptions::new()
                .clock(Arc::clone(&clock_dyn))
                .snapshot_every(None),
        )
        .unwrap(),
    );
    let lock_path = dir.join("study.jsonl.lock");
    let mut old = FileLock::acquire(&lock_path, WorkerId::new(1), &clock_dyn, 10, 50).unwrap();
    let mut log = Log::try_new(
        &path,
        WorkerId::new(1),
        clock.now_millis(),
        &old,
        Durability::Record,
    )
    .unwrap();
    let first = OpRecord {
        seq: 1,
        worker: WorkerId::new(1),
        at_millis: 1_000,
        op: Op::CreateStudy {
            study: StudyId::new(0),
            config: StudyConfig::new("post-rename"),
        },
    };
    log.stage_append(&first, Durability::Record, &old).unwrap();
    let committed: super::extent::Head =
        serde_json::from_value(super::test_support::head(old.append_ticket_path())).unwrap();
    let old_data_path =
        super::test_support::data_dir(&path).join(&committed.tip.as_ref().unwrap().file);
    let old_data = fs::read(&old_data_path).unwrap();
    old.stop_renewer_for_test();
    log.publish_append_with_refresh_and_size(
        &old,
        |log| {
            clock.set(61_001);
            let successor =
                FileLock::acquire(&lock_path, WorkerId::new(2), &clock_dyn, 10, 30_000)?;
            let mut newer = Log::try_new(
                &path,
                WorkerId::new(2),
                clock.now_millis(),
                &successor,
                Durability::Record,
            )?;
            newer.catch_up(&mut super::state::JournalState::default())?;
            let second = OpRecord {
                seq: 2,
                worker: WorkerId::new(2),
                at_millis: 61_001,
                op: Op::CreateTrial {
                    study: StudyId::new(0),
                    trial: TrialId::new(0),
                    number: TrialNumber::new(0),
                    template: None,
                },
            };
            newer.append(&second, Durability::Record, &successor)?;
            log.reconcile()
        },
        Log::reconcile,
        |_| Ok(fs::metadata(&path).unwrap().len()),
    )
    .unwrap();
    // Match the production append's post-publication bookkeeping, then apply
    // only our own operation. Catch-up must still discover the successor's op.
    log.adopt_committed(committed);
    let mut state = super::state::JournalState::default();
    state
        .apply(&first.op, first.at_millis, first.worker)
        .unwrap();
    assert_eq!(log.catch_up(&mut state).unwrap(), 1);
    assert_eq!(log.ops(), 2);
    assert_eq!(
        state.get_trial(TrialId::new(0)).unwrap().worker,
        Some(WorkerId::new(2))
    );
    let next_lock = FileLock::acquire(&lock_path, WorkerId::new(1), &clock_dyn, 10, 50).unwrap();
    let third = OpRecord {
        seq: 3,
        worker: WorkerId::new(1),
        at_millis: 61_001,
        op: Op::CreateTrial {
            study: StudyId::new(0),
            trial: TrialId::new(1),
            number: TrialNumber::new(1),
            template: None,
        },
    };
    log.append(&third, Durability::Record, &next_lock).unwrap();
    assert_ne!(super::test_support::tip_path(&path), old_data_path);
    assert_eq!(
        fs::read(old_data_path).unwrap(),
        old_data,
        "takeover seals the predecessor's data file"
    );
}

#[test]
fn v6_empty_head_reopens_at_its_exact_logical_byte_cap() {
    let dir = temp_dir("v6-logical-cap");
    let path = dir.join("study.jsonl");
    let options = JournalOptions::new().clock(Arc::new(ManualClock::new(0)));
    drop(JournalStorage::try_new_with_options(&path, options.clone()).unwrap());
    let logical = usize::try_from(super::test_support::logical_len(&path)).unwrap();
    assert!(fs::metadata(&path).unwrap().len() > logical as u64);
    let exact = options.clone().max_journal_bytes(logical);
    drop(JournalStorage::try_new_read_only_with_options(&path, exact.clone()).unwrap());
    drop(JournalStorage::try_new_with_options(&path, exact).unwrap());
    assert!(matches!(
        JournalStorage::try_new_read_only_with_options(
            &path,
            options.clone().max_journal_bytes(logical - 1)
        ),
        Err(error::Error::ResourceLimit { .. })
    ));
    let fresh = dir.join("too-small.jsonl");
    assert!(matches!(
        JournalStorage::try_new_with_options(&fresh, options.max_journal_bytes(logical - 1)),
        Err(error::Error::ResourceLimit { .. })
    ));
    assert_eq!(
        fs::metadata(fresh).unwrap().len(),
        0,
        "refused initial head was never published"
    );
}

#[cfg(unix)]
#[test]
fn v6_preserves_non_utf8_journal_paths() {
    use std::os::unix::ffi::OsStringExt;
    let dir = temp_dir("v6-non-utf8");
    let path = dir
        .path()
        .join(OsString::from_vec(b"study-\xff.atj".to_vec()));
    let storage = JournalStorage::try_new(&path).unwrap();
    let study = storage
        .create_study(StudyConfig::new("opaque-path"))
        .unwrap();
    drop(storage);
    let reader = JournalStorage::try_new_read_only(path).unwrap();
    assert_eq!(reader.study_config(study).unwrap().name(), "opaque-path");
}

#[test]
fn v6_snapshot_resume_applies_only_the_virtual_tail_across_many_extents() {
    let dir = temp_dir("v6-snapshot-tail");
    let path = dir.join("study.jsonl");
    let storage =
        JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
            .unwrap();
    let study = storage
        .create_study(StudyConfig::new("snapshot-tail"))
        .unwrap();
    for _ in 0..3 {
        storage.create_trial(study, None).unwrap();
    }
    let (repr, ops, offset, hash) = {
        let mut inner = storage.inner.lock().unwrap();
        let hash = inner.log.stream_hash().unwrap();
        (
            inner.state.to_repr(),
            inner.log.ops(),
            inner.log.applied(),
            hash,
        )
    };
    let prefix = super::test_support::virtual_bytes(&path);
    assert_eq!(
        hash,
        super::extent::fnv1a(super::extent::FNV_BASIS, &prefix),
        "the incremental stream hash must equal the hash of the whole prefix"
    );
    let latest = storage.create_trial(study, None).unwrap();
    let limits = super::admission::JournalLimits::default();
    let mut log = Log::try_new_read_only_with_limits(&path, limits).unwrap();
    assert!(!log.resume_at(ops, offset, hash ^ 1).unwrap());
    assert!(log.resume_at(ops, offset, hash).unwrap());
    let mut state = super::state::JournalState::from_repr_with_limits(repr, limits).unwrap();
    assert_eq!(
        log.catch_up(&mut state).unwrap(),
        1,
        "a valid snapshot must not fall back to full replay"
    );
    assert_eq!(state.get_trial(latest.id).unwrap().number.get(), 3);
    assert_eq!(log.ops(), ops + 1);
    assert_eq!(log.catch_up(&mut state).unwrap(), 0);
}

#[test]
fn v6_snapshot_resume_accepts_a_position_inside_an_import_extent() {
    use crate::storage::AtomicImportStorage;
    let dir = temp_dir("v6-snapshot-import");
    let path = dir.join("study.jsonl");
    let storage =
        JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
            .unwrap();
    let batch = ImportBatch {
        studies: (0..3)
            .map(|number| ImportStudy {
                config: StudyConfig::new(format!("import-{number}")),
                user_attrs: UserAttrs::new(),
            })
            .collect(),
        trials: Vec::new(),
    };
    storage.import_batch(&batch).unwrap();
    let stream = super::test_support::virtual_bytes(&path);
    let limits = super::admission::JournalLimits::default();
    let mut state = super::state::JournalState::default();
    let mut offset = 0;
    let first_three = stream.split_inclusive(|byte| *byte == b'\n').take(3);
    for (index, line) in first_three.enumerate() {
        if index > 0 {
            let super::record::Line::Op(record) =
                super::record::decode_limited(line, offset, limits).unwrap()
            else {
                panic!("import operation");
            };
            state
                .apply(&record.op, record.at_millis, record.worker)
                .unwrap();
        }
        offset += line.len() as u64;
    }
    let hash = super::extent::fnv1a(
        super::extent::FNV_BASIS,
        &stream[..usize::try_from(offset).unwrap()],
    );
    let mut log = Log::try_new_read_only_with_limits(&path, limits).unwrap();
    assert!(log.resume_at(2, offset, hash).unwrap());
    assert_eq!(log.catch_up(&mut state).unwrap(), 1);
    assert_eq!(state.list_studies().len(), 3);
}

#[test]
fn v6_snapshot_resume_keeps_committed_legacy_blank_line_offsets() {
    let dir = temp_dir("v6-snapshot-blank");
    let path = dir.join("study.jsonl");
    let storage =
        JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
            .unwrap();
    storage
        .create_study(StudyConfig::new("blank-offset"))
        .unwrap();
    drop(storage);
    let mut legacy = super::test_support::legacy_bytes(&path);
    legacy.extend(b"\n  \n");
    fs::write(&path, legacy).unwrap();
    let migrated =
        JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
            .unwrap();
    let (repr, ops, offset, hash) = {
        let mut inner = migrated.inner.lock().unwrap();
        let hash = inner.log.stream_hash().unwrap();
        (
            inner.state.to_repr(),
            inner.log.ops(),
            inner.log.applied(),
            hash,
        )
    };
    let limits = super::admission::JournalLimits::default();
    let mut log = Log::try_new_read_only_with_limits(&path, limits).unwrap();
    assert!(log.resume_at(ops, offset, hash).unwrap());
    let mut state = super::state::JournalState::from_repr_with_limits(repr, limits).unwrap();
    assert_eq!(log.catch_up(&mut state).unwrap(), 0);
    assert_eq!(log.applied(), offset);
}

#[test]
fn v6_import_preserves_a_valid_header_with_noncanonical_json_spacing() {
    // A v6 source keeps its header until it compacts, though the import
    // shadow migrates to this build's format.
    for format in [6, 7] {
        import_preserves_a_noncanonical_header(format);
    }
}

fn import_preserves_a_noncanonical_header(format: u32) {
    use crate::storage::AtomicImportStorage;
    let dir = temp_dir("v6-import-header-spacing");
    let path = dir.join("study.jsonl");
    let options = JournalOptions::new().snapshot_every(None);
    let storage = JournalStorage::try_new_with_options(&path, options.clone()).unwrap();
    storage.create_study(StudyConfig::new("existing")).unwrap();
    drop(storage);
    let stream = String::from_utf8(super::test_support::virtual_bytes(&path)).unwrap();
    assert!(stream.contains("\"format\":7"));
    let stream = stream.replacen("\"format\":7", &format!("\"format\": {format}"), 1);
    super::test_support::write_v6(&path, stream.as_bytes());
    let storage = JournalStorage::try_new_with_options(&path, options).unwrap();
    let header = storage.inner.lock().unwrap().log.header_line().to_owned();
    storage
        .import_batch(&ImportBatch {
            studies: vec![ImportStudy {
                config: StudyConfig::new("imported"),
                user_attrs: UserAttrs::new(),
            }],
            trials: Vec::new(),
        })
        .unwrap();
    assert_eq!(storage.list_studies().unwrap().len(), 2);
    assert_eq!(storage.inner.lock().unwrap().log.header_line(), header);
    assert!(super::test_support::virtual_bytes(&path).starts_with(stream.as_bytes()));
}

#[cfg(unix)]
#[test]
fn v6_symlink_source_uses_the_resolved_head_data_and_lease() {
    let dir = temp_dir("v6-symlink-source");
    let path = dir.join("study.jsonl");
    let alias = dir.join("alias.jsonl");
    let original = JournalStorage::try_new(&path).unwrap();
    let study = original.create_study(StudyConfig::new("alias")).unwrap();
    unix::fs::symlink(&path, &alias).unwrap();
    let reader = JournalStorage::try_new_read_only(&alias).unwrap();
    assert_eq!(reader.path(), alias);
    assert_eq!(reader.study_config(study).unwrap().name(), "alias");
    let writer = JournalStorage::try_new(&alias).unwrap();
    assert_eq!(writer.path(), alias);
    assert_eq!(writer.lock_path(), original.lock_path());
    let trial = writer.create_trial(study, None).unwrap();
    assert_eq!(original.get_trial(trial.id).unwrap().number.get(), 0);
    assert_eq!(reader.get_trial(trial.id).unwrap().number.get(), 0);
    assert!(fs::symlink_metadata(&alias).unwrap().is_symlink());
    assert!(!super::test_support::data_dir(&alias).exists());
}

#[test]
fn journal_sync_visits_only_changed_trials() {
    let mut state = super::state::JournalState::default();
    let study = StudyId::new(0);
    state
        .apply(
            &Op::CreateStudy {
                study,
                config: StudyConfig::new("incremental-sync"),
            },
            0,
            WorkerId::new(0),
        )
        .unwrap();
    for id in 0..10_000 {
        state
            .apply(
                &Op::CreateTrial {
                    study,
                    trial: TrialId::new(id),
                    number: TrialNumber::new(id),
                    template: None,
                },
                0,
                WorkerId::new(0),
            )
            .unwrap();
    }
    let SyncPage { cursor, .. } = state.sync(study, Cursor::BEGIN).unwrap();
    state
        .apply(
            &Op::Heartbeat {
                trial: TrialId::new(7),
                at_millis: 7,
            },
            7,
            WorkerId::new(0),
        )
        .unwrap();
    super::state::take_sync_visits();
    let SyncPage { deltas, .. } = state.sync(study, cursor).unwrap();
    let [delta] = deltas.as_slice() else {
        panic!("expected `deltas` to have length 1, got {}", deltas.len());
    };
    assert_eq!(delta.trial.id, TrialId::new(7));
    assert_eq!(
        super::state::take_sync_visits(),
        1,
        "incremental sync must not walk unchanged history"
    );
    for at_millis in [8, 9] {
        state
            .apply(
                &Op::Heartbeat {
                    trial: TrialId::new(7),
                    at_millis,
                },
                at_millis,
                WorkerId::new(0),
            )
            .unwrap();
    }
    let restored = super::state::JournalState::from_repr_with_limits(
        state.to_repr(),
        super::admission::JournalLimits::default(),
    )
    .unwrap();
    super::state::take_sync_visits();
    let SyncPage {
        deltas,
        cursor: next,
        ..
    } = restored.sync(study, cursor).unwrap();
    assert_eq!(
        deltas.len(),
        1,
        "multiple updates coalesce after a snapshot"
    );
    assert_eq!(deltas[0].trial.heartbeat_millis, Some(9));
    assert_eq!(super::state::take_sync_visits(), 1);
    let future = Cursor::new(u64::MAX);
    let SyncPage {
        deltas,
        cursor: next_future,
        ..
    } = restored.sync(study, future).unwrap();
    assert_eq!(deltas.len(), 0);
    assert_eq!(next_future, future);
    assert!(next.get() > cursor.get());
    assert_eq!(super::state::take_sync_visits(), 0);
}

/// A replayed state holding one study with `trials` freshly created trials,
/// trial `i` at sequence `i + 1`.
fn journal_state_with_trials(trials: u64) -> (super::state::JournalState, StudyId) {
    let mut state = super::state::JournalState::default();
    let study = StudyId::new(0);
    state
        .apply(
            &Op::CreateStudy {
                study,
                config: StudyConfig::new("paged-sync"),
            },
            0,
            WorkerId::new(0),
        )
        .unwrap();
    for id in 0..trials {
        state
            .apply(
                &Op::CreateTrial {
                    study,
                    trial: TrialId::new(id),
                    number: TrialNumber::new(id),
                    template: None,
                },
                0,
                WorkerId::new(0),
            )
            .unwrap();
    }
    (state, study)
}

/// Pages from `from` in `page_size` steps until a page reports no `more`,
/// checking the invariants every page shares, and returns every page.
fn walk_sync_pages(
    from: Cursor,
    page_size: usize,
    sync_limited: impl Fn(Cursor, usize) -> SyncPage,
) -> Vec<SyncPage> {
    let mut cursor = from;
    let mut pages = Vec::new();
    loop {
        let page = sync_limited(cursor, page_size);
        assert!(page.cursor >= cursor, "the page cursor is monotone");
        assert!(
            page.deltas.iter().all(|delta| delta.seq > cursor.get()),
            "a page is strictly after its cursor: {page:?}"
        );
        assert!(
            !page.more || !page.deltas.is_empty(),
            "a truncated page hands out work"
        );
        assert!(pages.len() < 1_000, "paging terminates");
        cursor = page.cursor;
        let more = page.more;
        pages.push(page);
        if !more {
            return pages;
        }
    }
}

/// The deltas of `pages`, folded in order.
fn folded(pages: &[SyncPage]) -> Vec<TrialDelta> {
    pages
        .iter()
        .flat_map(|page| page.deltas.iter().cloned())
        .collect()
}

#[test]
fn journal_sync_limited_pages_fold_to_one_full_sync() {
    const TRIALS: usize = 6;
    let dir = temp_dir("sync-limited-fold");
    let storage = JournalStorage::try_new(dir.join("study.jsonl")).unwrap();
    let study = storage.create_study(StudyConfig::new("paged")).unwrap();
    let other = storage.create_study(StudyConfig::new("other")).unwrap();
    let trials: Vec<_> = (0..TRIALS)
        .map(|_| storage.create_trial(study, None).unwrap().id)
        .collect();
    storage.create_trial(other, None).unwrap();
    // Touch trials out of number order, one of them twice, so the feed's
    // sequence order differs from creation order and coalescing is exercised.
    let heartbeat_times_and_indices = (100..).zip([3_usize, 0, 5, 3, 1]);
    for (at_millis, index) in heartbeat_times_and_indices {
        storage.heartbeat(trials[index], at_millis).unwrap();
    }
    let SyncPage {
        deltas: full,
        cursor: head,
        ..
    } = storage.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(full.len(), TRIALS);

    let unbounded = storage.sync_limited(study, Cursor::BEGIN, 0).unwrap();
    assert!(!unbounded.more, "max_trials == 0 never claims more");
    assert_eq!(unbounded.cursor, head);
    assert_eq!(unbounded.deltas, full, "max_trials == 0 is exactly sync");

    let page_of = |cursor, size| storage.sync_limited(study, cursor, size).unwrap();
    for page_size in [1, 2, 4, TRIALS, TRIALS + 1] {
        let pages = walk_sync_pages(Cursor::BEGIN, page_size, page_of);
        assert_eq!(folded(&pages), full, "page_size={page_size}");
        assert_eq!(pages.last().unwrap().cursor, head, "page_size={page_size}");
        assert!(
            pages.iter().all(|page| page.deltas.len() <= page_size),
            "page_size={page_size}: {pages:?}"
        );
        assert_eq!(
            pages.len(),
            TRIALS.div_ceil(page_size),
            "page_size={page_size}: an exactly full last page is not followed by an empty one"
        );
    }

    // Paging after a nonzero cursor is the filtered tail of the full feed.
    let mid = Cursor::new(full[1].seq);
    let tail: Vec<_> = full[2..].to_vec();
    for page_size in [1, 3, tail.len()] {
        let pages = walk_sync_pages(mid, page_size, page_of);
        assert_eq!(folded(&pages), tail, "page_size={page_size}");
        assert_eq!(pages.last().unwrap().cursor, head);
        assert_eq!(pages.len(), tail.len().div_ceil(page_size));
    }

    // At the head and from the future: empty, complete, never backwards.
    let at_head = storage.sync_limited(study, head, 1).unwrap();
    assert!(at_head.deltas.is_empty() && !at_head.more && at_head.cursor == head);
    let future = Cursor::new(u64::MAX);
    let ahead = storage.sync_limited(study, future, 1).unwrap();
    assert!(ahead.deltas.is_empty() && !ahead.more && ahead.cursor == future);
    assert!(matches!(
        storage.sync_limited(StudyId::new(99), Cursor::BEGIN, 1),
        Err(error::Error::NotFound(_))
    ));
}

#[test]
fn journal_sync_limited_marks_more_only_when_truncated() {
    const TRIALS: usize = 4;
    let dir = temp_dir("sync-limited-boundary");
    let storage = JournalStorage::try_new(dir.join("study.jsonl")).unwrap();
    let study = storage.create_study(StudyConfig::new("boundary")).unwrap();
    for _ in 0..TRIALS {
        storage.create_trial(study, None).unwrap();
    }
    let SyncPage {
        deltas: full,
        cursor: head,
        ..
    } = storage.sync(study, Cursor::BEGIN).unwrap();

    // Exactly full: the page is the whole remainder, so it is not truncated
    // and lands on the head like a full sync.
    let exact = storage.sync_limited(study, Cursor::BEGIN, TRIALS).unwrap();
    assert!(!exact.more);
    assert_eq!(exact.cursor, head);
    assert_eq!(exact.deltas, full);

    // One short: truncated, and the cursor covers the last delta and no more.
    let short = storage
        .sync_limited(study, Cursor::BEGIN, TRIALS - 1)
        .unwrap();
    assert!(short.more);
    assert_eq!(short.deltas, full[..TRIALS - 1]);
    assert_eq!(short.cursor, Cursor::new(full[TRIALS - 2].seq));
    assert!(short.cursor < head);

    // The exactly full last page after a nonzero cursor.
    let last = storage.sync_limited(study, short.cursor, 1).unwrap();
    assert!(!last.more);
    assert_eq!(last.cursor, head);
    assert_eq!(last.deltas, full[TRIALS - 1..]);

    // The handle pages too, rather than reading the whole feed and trimming.
    super::state::take_sync_visits();
    let first = storage.sync_limited(study, Cursor::BEGIN, 1).unwrap();
    assert_eq!(first.deltas, full[..1]);
    assert_eq!(
        super::state::take_sync_visits(),
        2,
        "one delta and one look-ahead entry"
    );
}

#[test]
fn journal_sync_limited_visits_one_page_and_one_look_ahead() {
    let (state, study) = journal_state_with_trials(10_000);
    let SyncPage {
        deltas: full,
        cursor: head,
        ..
    } = state.sync(study, Cursor::BEGIN).unwrap();
    super::state::take_sync_visits();

    let first = state.sync_limited(study, Cursor::BEGIN, 10).unwrap();
    assert_eq!(first.deltas, full[..10]);
    assert!(first.more);
    assert_eq!(
        super::state::take_sync_visits(),
        11,
        "a page reads itself and one look-ahead entry, never the remaining history"
    );

    let second = state.sync_limited(study, first.cursor, 10).unwrap();
    assert_eq!(second.deltas, full[10..20]);
    assert_eq!(super::state::take_sync_visits(), 11);

    // An exactly full last page finds no look-ahead entry to read.
    let tail = Cursor::new(full[full.len() - 11].seq);
    let last = state.sync_limited(study, tail, 10).unwrap();
    assert_eq!(last.deltas, full[full.len() - 10..]);
    assert!(!last.more);
    assert_eq!(last.cursor, head);
    assert_eq!(super::state::take_sync_visits(), 10);

    // Unbounded is the full walk, exactly as `sync`.
    let all = state.sync_limited(study, Cursor::BEGIN, 0).unwrap();
    assert_eq!(all.deltas.len(), full.len());
    assert_eq!(super::state::take_sync_visits(), full.len());
}

#[test]
fn journal_sync_limited_never_splits_a_legacy_sequence_tie() {
    // Older snapshots can leave two trials at one sequence. A cursor cannot
    // point inside such a tie, so a page that split it would lose the rest.
    let (state, study) = journal_state_with_trials(4);
    let mut repr = serde_json::to_value(state.to_repr()).unwrap();
    repr["trials"][2]["seq"] = repr["trials"][1]["seq"].clone();
    let tied = super::state::JournalState::from_repr_with_limits(
        serde_json::from_value(repr).unwrap(),
        super::admission::JournalLimits::default(),
    )
    .unwrap();
    let SyncPage {
        deltas: full,
        cursor: head,
        ..
    } = tied.sync(study, Cursor::BEGIN).unwrap();
    let [first, tied_before, tied_after, _last] = full.as_slice() else {
        panic!("expected `full` to have length 4, got {}", full.len());
    };
    assert_eq!(tied_before.seq, tied_after.seq, "the fixture carries a tie");

    let page_of = |cursor, size| tied.sync_limited(study, cursor, size).unwrap();
    for page_size in 1..=5 {
        let pages = walk_sync_pages(Cursor::BEGIN, page_size, page_of);
        assert_eq!(folded(&pages), full, "page_size={page_size}");
        assert_eq!(pages.last().unwrap().cursor, head);
    }

    // A page that would end inside the tie stops before it instead...
    let before = tied.sync_limited(study, Cursor::BEGIN, 2).unwrap();
    assert_eq!(before.deltas, full[..1]);
    assert!(before.more);
    assert_eq!(before.cursor, Cursor::new(first.seq));
    // ...unless the tie alone fills the page, which then carries all of it.
    let whole = tied.sync_limited(study, Cursor::new(first.seq), 1).unwrap();
    assert_eq!(whole.deltas, full[1..3]);
    assert!(whole.more);
    assert_eq!(whole.cursor, Cursor::new(tied_after.seq));
}

/// A snapshot holding the same state scope twice, with different blobs.
fn snapshot_with_a_duplicate_scope(tag: &str) -> (PathBuf, TempDir, Scope) {
    let dir = temp_dir(tag);
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");
    let scope = {
        let storage =
            JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
                .unwrap();
        let study = storage.create_study(StudyConfig::new("scopes")).unwrap();
        let scope = Scope::Study(study);
        storage
            .put_state(
                scope.clone(),
                StateBlob::new("first", 1, serde_json::json!({"v": 1})),
            )
            .unwrap();
        storage
            .put_state(
                Scope::Named(study, "other".into()),
                StateBlob::new("second", 1, serde_json::json!({"v": 2})),
            )
            .unwrap();
        storage.snapshot().unwrap();
        scope
    };
    rewrite_snapshot(&snapshot_path, |snapshot| {
        let states = snapshot["state"]["states"].as_array_mut().unwrap();
        let [first, second] = states.as_slice() else {
            panic!("expected `states` to have length 2, got {}", states.len());
        };
        // The first entry's scope again, carrying the second entry's blob: a
        // map built from this list would keep whichever came last.
        let forged = serde_json::json!([first[0].clone(), second[1].clone()]);
        states.push(forged);
    });
    (path, dir, scope)
}

#[test]
fn a_snapshot_repeating_a_state_scope_is_refused_as_corrupt() {
    let (path, _dir, scope) = snapshot_with_a_duplicate_scope("snap-duplicate-scope");
    let name = format!("{scope:?}");
    for opened in [
        JournalStorage::try_new(&path).map(drop),
        JournalStorage::try_new_read_only(&path).map(drop),
    ] {
        match opened {
            Err(error::Error::Storage(message)) => {
                assert!(
                    message.contains("repeats state scope") && message.contains(&name),
                    "{message}"
                );
            }
            other => panic!("a duplicate scope must be refused, got {other:?}"),
        }
    }
}

#[test]
fn a_snapshot_with_unique_scopes_still_round_trips() {
    let dir = temp_dir("snap-unique-scopes");
    let path = dir.join("study.jsonl");
    let storage =
        JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
            .unwrap();
    let study = storage.create_study(StudyConfig::new("scopes")).unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    let blobs = [
        (
            Scope::Study(study),
            StateBlob::new("study", 1, serde_json::json!({"v": 1})),
        ),
        (
            Scope::Sampler(study),
            StateBlob::new("sampler", 1, serde_json::json!({"v": 2})),
        ),
        (
            Scope::Named(study, "a".into()),
            StateBlob::new("a", 1, serde_json::json!({"v": 3})),
        ),
        (
            Scope::Trial(trial),
            StateBlob::new("trial", 1, serde_json::json!({"v": 4})),
        ),
    ];
    for (scope, blob) in &blobs {
        storage.put_state(scope.clone(), blob.clone()).unwrap();
    }
    storage.snapshot().unwrap();
    let repr = storage.inner.lock().unwrap().state.to_repr();
    drop(storage);

    let restored = super::state::JournalState::from_repr_with_limits(
        repr.clone(),
        super::admission::JournalLimits::default(),
    )
    .unwrap();
    assert_eq!(
        serde_json::to_value(restored.to_repr()).unwrap(),
        serde_json::to_value(&repr).unwrap(),
        "a valid snapshot restores to the image it was taken from"
    );
    let resumed = JournalStorage::try_new(&path).unwrap();
    for (scope, blob) in blobs {
        assert_eq!(resumed.get_state(&scope).unwrap(), Some(blob));
    }
}

/// a symlink planted at a snapshot's staging name is replaced, never
/// written through, so publishing a snapshot cannot truncate its target.
#[cfg(unix)]
#[test]
fn a_planted_staging_symlink_is_never_written_through() {
    use super::admission::JournalLimits;
    use super::snapshot;
    use super::snapshot::{SNAPSHOT_VERSION, Snapshot};
    use super::state::JournalState;

    let dir = temp_dir("snapshot-staging-symlink");
    let path = dir.join("study.jsonl.snapshot");
    let victim = dir.join("victim");
    fs::write(&victim, b"keep").unwrap();
    let snapshot = Snapshot {
        format: SNAPSHOT_VERSION,
        journal_header: "header".to_owned(),
        ops: 7,
        byte_offset: 0,
        chain_hash: 0,
        written_at_millis: 0,
        written_by: WorkerId::new(3),
        state: JournalState::default().to_repr(),
    };
    let staging = super::sibling(&path, ".tmp.3.7.11");
    unix::fs::symlink(&victim, &staging).unwrap();
    snapshot::stage_next_snapshot_under(11);

    snapshot::store_with_limits(&path, &snapshot, JournalLimits::default()).unwrap();

    assert_eq!(
        fs::read(&victim).unwrap(),
        b"keep",
        "the target is untouched"
    );
    assert!(
        fs::symlink_metadata(&path).unwrap().file_type().is_file(),
        "the published snapshot is a regular file, not the planted link"
    );
    assert!(
        fs::symlink_metadata(&staging).is_err(),
        "the staging name is gone after the rename"
    );
}

#[test]
fn v6_catch_up_resumes_at_the_record_that_failed_to_apply() {
    let dir = temp_dir("v6-partial-extent");
    let path = dir.join("study.jsonl");
    let study = {
        let storage =
            JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
                .unwrap();
        let study = storage.create_study(StudyConfig::new("partial")).unwrap();
        storage.create_trial(study, None).unwrap();
        study
    };
    let limits = super::admission::JournalLimits::default();
    let mut log = Log::try_new_read_only_with_limits(&path, limits).unwrap();
    let mut state = super::state::JournalState::default();
    log.catch_up(&mut state).unwrap();
    let base = log.ops();

    // One committed extent of two records: a heartbeat for the trial that
    // exists, then one for a trial nothing has created, which decodes but
    // fails to apply.
    let heartbeat = |seq: u64, trial: u64| {
        format!(
            "{{\"record\":\"op\",\"seq\":{seq},\"worker\":0,\"at_millis\":0,\"op\":{{\"kind\":\"heartbeat\",\"trial\":{trial},\"at_millis\":1}}}}\n"
        )
    };
    let payload = heartbeat(base + 1, 0) + &heartbeat(base + 2, 1);
    super::test_support::append_committed_records(&path, payload.as_bytes(), 2);
    let err = log.catch_up(&mut state).unwrap_err().to_string();
    assert!(err.contains("unknown trial#1"), "{err}");
    assert_eq!(log.ops(), base + 1);

    // The retry reports the same cause and resumes at the failing record,
    // rather than calling the chain corrupt.
    let again = log.catch_up(&mut state).unwrap_err().to_string();
    assert_eq!(again, err);
    assert_eq!(log.ops(), base + 1);

    // Once the cause is gone the retry applies the rest, exactly once.
    state
        .apply(
            &Op::CreateTrial {
                study,
                trial: TrialId::new(1),
                number: TrialNumber::new(1),
                template: None,
            },
            0,
            WorkerId::new(0),
        )
        .unwrap();
    assert_eq!(log.catch_up(&mut state).unwrap(), 1);
    assert_eq!(log.ops(), base + 2);
    assert_eq!(log.catch_up(&mut state).unwrap(), 0);
}

#[test]
fn a_read_only_legacy_observer_follows_the_migration_to_v6() {
    for version in 1..=5 {
        let dir = temp_dir("legacy-observer-migration");
        let path = dir.join("study.jsonl");
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/goldens/journal_full_study_v{version}.jsonl"));
        fs::copy(fixture, &path).unwrap();
        let observer = JournalStorage::try_new_read_only(&path).unwrap();
        let before = observer.ops().unwrap();

        // A writer migrates the journal under the observer, then appends.
        let writer = JournalStorage::try_new(&path).unwrap();
        let study = writer
            .create_study(StudyConfig::new("after-migration"))
            .unwrap();
        assert_eq!(writer.ops().unwrap(), before + 1);

        assert_eq!(observer.ops().unwrap(), before + 1, "v{version}");
        assert_eq!(
            observer.study_config(study).unwrap().name(),
            "after-migration"
        );
        writer.create_trial(study, None).unwrap();
        assert_eq!(observer.ops().unwrap(), before + 2, "v{version}");
    }
}

/// Paging through a study's outboxes one record at a time visits a bounded
/// number of records per page, not every outbox the journal holds, so a full
/// traversal is linear rather than quadratic. Another study's outboxes
/// and a still-running trial sit between the records and stay out of the
/// pages.
#[test]
fn a_full_outbox_traversal_visits_each_record_a_bounded_number_of_times() {
    const RECORDS: usize = 32;
    let (storage, _dir) =
        journal_with("outbox-page-visits", |options| options.snapshot_every(None));
    let study = storage
        .create_study(StudyConfig::new("outbox-page-visits"))
        .unwrap();
    let other = storage
        .create_study(StudyConfig::new("outbox-page-visits-other"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let (expected, _running) = seed_outbox_traversal(lifecycle, study, other, RECORDS);

    super::state::take_outbox_visits();
    let mut seen = Vec::new();
    let mut after = None;
    loop {
        let mut request = OutboxPageRequest::new(study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES);
        if let Some(cursor) = after {
            request = request.with_after(cursor);
        }
        let page = lifecycle.list_outbox_page(request).unwrap();
        seen.extend(page.items.iter().map(|item| item.record.key));
        if !page.more {
            break;
        }
        after = page.next;
    }
    let visits = super::state::take_outbox_visits();

    assert_eq!(seen, expected);
    assert!(
        visits <= 4 * RECORDS,
        "{visits} outbox visits to page {RECORDS} records"
    );
}

fn seed_outbox_traversal(
    lifecycle: &dyn storage::TrialLifecycleStorage,
    study: StudyId,
    other: StudyId,
    records: usize,
) -> (Vec<storage::OutboxKey>, TrialReservation) {
    let running = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation exhausted"),
    };
    let mut expected = Vec::new();
    for worker in 0..records as u64 {
        expected.push(finish_outbox_for_visits(lifecycle, study, worker));
        finish_outbox_for_visits(lifecycle, other, 1000 + worker);
        if worker == 3 {
            lifecycle
                .claim(ClaimRequest::new(
                    ClaimTarget::Reservation(running),
                    WorkerId::new(500),
                    500,
                ))
                .unwrap();
        }
    }
    (expected, running)
}

fn finish_outbox_for_visits(
    lifecycle: &dyn storage::TrialLifecycleStorage,
    study: StudyId,
    worker: u64,
) -> storage::OutboxKey {
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation exhausted"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(worker),
            worker,
        ))
        .unwrap();
    lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed("visits".into())),
            FinalizationIntent::default(),
        )
        .unwrap()
}

// ---------------------------------------------------------------- compaction
// the edges `tests/journal_admission.rs` cannot reach from outside.

#[test]
fn a_catch_up_whose_extents_a_compaction_collected_follows_it() {
    let dir = temp_dir("compaction-race");
    let path = dir.join("study.jsonl");
    let options = JournalOptions::new().snapshot_every(None);
    let writer = Rc::new(JournalStorage::try_new_with_options(&path, options.clone()).unwrap());
    let study = writer.create_study(StudyConfig::new("race")).unwrap();
    let reader = JournalStorage::try_new_read_only_with_options(&path, options).unwrap();
    writer.create_trial(study, None).unwrap();
    let collected = super::test_support::tip_path(&path);

    // The reader has read the old head when the writer compacts and deletes
    // the data file that head names, before the reader walks it.
    let compactor = Rc::clone(&writer);
    super::log::after_next_refresh(move || compactor.compact().unwrap());
    let SyncPage { deltas, .. } = reader.sync(study, Cursor::BEGIN).unwrap();
    assert!(!collected.exists(), "the walk raced a collected data file");
    assert_eq!(deltas.len(), 1);
    assert_eq!(
        reader.ops().unwrap(),
        1,
        "the reader followed onto the base"
    );
}

#[test]
fn a_legacy_reader_follows_a_migration_and_compaction() {
    let dir = temp_dir("compaction-legacy-reader");
    let path = dir.join("study.jsonl");
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/journal_full_study_v5.jsonl");
    fs::copy(fixture, &path).unwrap();
    let reader = JournalStorage::try_new_read_only(&path).unwrap();
    let study = StudyId::new(0);
    let SyncPage { deltas: before, .. } = reader.sync(study, Cursor::BEGIN).unwrap();

    let writer = JournalStorage::try_new(&path).unwrap();
    writer.compact().unwrap();
    writer
        .set_study_user_attr(study, "after", serde_json::json!(true))
        .unwrap();
    drop(writer);

    let SyncPage { deltas: after, .. } = reader.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(after.len(), before.len());
    assert_eq!(reader.ops().unwrap(), 2, "base and one record");
    assert_eq!(
        reader.study_user_attrs(study).unwrap().get("after"),
        Some(&serde_json::json!(true))
    );
}

/// compaction deletes the data files its new head superseded only once
/// the directory entry of that head is synced. Otherwise a power loss that
/// keeps the deletions but not the rename leaves the old head naming files
/// that are gone, which no open can recover.
#[test]
fn compaction_keeps_superseded_data_files_until_its_head_is_synced() {
    let data_files = |path: &Path| {
        let mut names: Vec<_> = fs::read_dir(super::sibling(path, ".d"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        names.sort();
        names
    };
    for durability in [Durability::Os, Durability::Record] {
        let dir = temp_dir(&format!("compaction-dir-sync-{durability:?}"));
        let path = dir.join("study.jsonl");
        let options = || {
            JournalOptions::new()
                .durability(durability)
                .snapshot_every(None)
        };
        let storage = JournalStorage::try_new_with_options(&path, options()).unwrap();
        let study = storage.create_study(StudyConfig::new("sync")).unwrap();
        storage
            .set_study_user_attr(study, "kept", serde_json::json!(true))
            .unwrap();
        let before = data_files(&path);
        assert!(!before.is_empty());

        super::log::fail_next_compaction_dir_sync();
        storage
            .compact()
            .expect("the rename committed the compaction");
        let after = data_files(&path);
        assert!(
            before.iter().all(|name| after.contains(name)),
            "{durability:?}: superseded data files were deleted although the head \
             rename was not synced: {before:?} -> {after:?}"
        );
        assert_eq!(
            after.len(),
            before.len() + 1,
            "{durability:?}: plus the base"
        );
        drop(storage);

        // The kept files are unreachable; the journal reads as compacted, and
        // the next compaction lists and removes them.
        let reopened = JournalStorage::try_new_with_options(&path, options()).unwrap();
        assert_eq!(reopened.ops().unwrap(), 1, "{durability:?}: just the base");
        assert_eq!(
            reopened.study_user_attrs(study).unwrap()["kept"],
            serde_json::json!(true)
        );
        reopened.compact().unwrap();
        let collected = data_files(&path);
        assert_eq!(collected.len(), 1, "{durability:?}: {collected:?}");
        assert!(before.iter().all(|name| !collected.contains(name)));
    }
}

#[test]
fn a_base_record_anywhere_but_a_compacted_journals_first_record_is_corruption() {
    let dir = temp_dir("compaction-base-placement");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new(&path).unwrap();
    let study = storage.create_study(StudyConfig::new("base")).unwrap();
    storage.compact().unwrap();
    storage.create_trial(study, None).unwrap();
    drop(storage);
    let stream = String::from_utf8(super::test_support::virtual_bytes(&path)).unwrap();
    let lines: Vec<&str> = stream.lines().collect();
    let [_, base, _] = lines.as_slice() else {
        panic!(
            "header, base and trial (expected length 3, got {})",
            lines.len()
        );
    };
    assert!(base.contains("\"kind\":\"base\""));
    let refused = |stream: String| {
        let path = dir.join(&format!("forged-{}.jsonl", stream.len()));
        super::test_support::write_v6(&path, stream.as_bytes());
        match JournalStorage::try_new_read_only(&path) {
            Err(error::Error::Storage(detail)) => detail,
            other => panic!("a misplaced base must be corruption: {other:?}"),
        }
    };

    let mut header: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    header.as_object_mut().unwrap().remove("compaction");
    let uncompacted = refused(format!("{header}\n{}\n{}\n", lines[1], lines[2]));
    assert!(uncompacted.contains("base record"), "{uncompacted}");

    let second = lines[1].replacen("\"seq\":1", "\"seq\":2", 1);
    let repeated = refused(format!("{}\n{}\n{second}\n", lines[0], lines[1]));
    assert!(repeated.contains("base record"), "{repeated}");
}

#[test]
fn an_import_into_a_compacted_journal_extends_its_base() {
    use crate::storage::AtomicImportStorage;
    let dir = temp_dir("compaction-import");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new(&path).unwrap();
    storage.create_study(StudyConfig::new("existing")).unwrap();
    storage.compact().unwrap();
    storage
        .import_batch(&ImportBatch {
            studies: vec![ImportStudy {
                config: StudyConfig::new("imported"),
                user_attrs: UserAttrs::new(),
            }],
            trials: Vec::new(),
        })
        .unwrap();
    assert_eq!(storage.list_studies().unwrap().len(), 2);
    assert_eq!(storage.ops().unwrap(), 2, "the import follows the base");
    drop(storage);
    let reopened = JournalStorage::try_new_read_only(&path).unwrap();
    assert_eq!(reopened.list_studies().unwrap().len(), 2);
}

/// A record that was published but could not be applied to the
/// handle's memory is an uncertain outcome, and the handle's next call
/// re-reads the journal, so it agrees with the file and with a fresh handle.
///
/// Since a record is applied when it is planned into its group, before
/// the group publishes, so a record memory cannot apply there publishes
/// nothing (`a_record_that_fails_to_apply_in_its_group_is_not_published`).
/// Only a record published alone, one that does not fit under the byte cap
/// behind an empty group, applies after its publication: here record 22,
/// after the study and twenty state overwrites, takes that path and is
/// published behind the compacted journal's base.
#[test]
fn a_published_record_that_fails_to_apply_is_uncertain_and_reread() {
    let dir = temp_dir("unapplied-record");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new(&path).unwrap();
    let study = storage.create_study(StudyConfig::new("unapplied")).unwrap();
    for round in 0..20 {
        let blob = StateBlob::new("test.superseded", 1, serde_json::json!(vec![round; 100]));
        storage
            .put_state(Scope::Named(study, "superseded".into()), blob)
            .unwrap();
    }
    drop(storage);
    let cap = super::test_support::logical_len(&path) + 10;
    let storage = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new().max_journal_bytes(usize::try_from(cap).unwrap()),
    )
    .unwrap();

    super::journal_storage::fail_next_apply();
    match storage.set_study_user_attr(study, "written", serde_json::json!(1)) {
        Err(error::Error::OutcomeUncertain(detail)) => {
            assert!(detail.contains("record 22 was written"), "{detail}");
        }
        other => panic!("an unapplied record is an uncertain outcome: {other:?}"),
    }

    assert_eq!(
        storage.study_user_attrs(study).unwrap().get("written"),
        Some(&serde_json::json!(1)),
        "the handle re-read the record it wrote"
    );
    let fresh = JournalStorage::try_new_read_only(&path).unwrap();
    assert_eq!(
        fresh.study_user_attrs(study).unwrap().get("written"),
        Some(&serde_json::json!(1))
    );
    storage
        .set_study_user_attr(study, "after", serde_json::json!(2))
        .unwrap();
    // The compaction's base, the record behind it, and this one.
    assert_eq!(
        storage.ops().unwrap(),
        3,
        "the re-read handle appends after it"
    );
    drop(storage);
    let reopened = JournalStorage::try_new_read_only(&path).unwrap();
    let attrs = reopened.study_user_attrs(study).unwrap();
    assert_eq!(attrs.get("written"), Some(&serde_json::json!(1)));
    assert_eq!(attrs.get("after"), Some(&serde_json::json!(2)));
}

/// A single record memory cannot apply, planned into its group, fails:
/// The call returns the apply error. The handle re-reads the journal before its
/// next call.
#[test]
fn a_record_that_fails_to_apply_in_its_group_is_not_published() {
    let dir = temp_dir("unapplied-grouped");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new(&path).unwrap();
    let study = storage.create_study(StudyConfig::new("unapplied")).unwrap();

    super::journal_storage::fail_next_apply();
    let failed = storage.set_study_user_attr(study, "planned", serde_json::json!(1));
    assert!(
        matches!(&failed, Err(error::Error::Storage(detail)) if detail.contains("injected apply failure")),
        "{failed:?}"
    );
    // Memory had applied the record; only a re-read forgets it.
    assert!(storage.study_user_attrs(study).unwrap().is_empty());
    assert_eq!(storage.ops().unwrap(), 1);
    storage
        .set_study_user_attr(study, "after", serde_json::json!(2))
        .unwrap();
    let reopened = JournalStorage::try_new_read_only(&path).unwrap();
    let attrs = reopened.study_user_attrs(study).unwrap();
    assert_eq!(attrs.keys().collect::<Vec<_>>(), ["after"]);
}

/// a snapshot taken on a fork of the same journal matches this
/// journal's header, op count and offset but not its bytes, so opening
/// ignores it and replays instead of seeding the fork's state.
#[test]
fn a_snapshot_from_a_forked_copy_is_ignored() {
    let dir = temp_dir("forked-snapshot");
    let path = dir.join("study.jsonl");
    let fork = dir.join("fork.jsonl");
    let clock = Arc::new(ManualClock::new(10_000));
    let options = || {
        JournalOptions::new()
            .worker(WorkerId::new(7))
            .clock(Arc::clone(&clock) as Arc<dyn Clock>)
            .snapshot_every(None)
    };
    let study = JournalStorage::try_new_with_options(&path, options())
        .unwrap()
        .create_study(StudyConfig::new("fork"))
        .unwrap();
    // Fork: the journal and its data files, as a backup or a copy would.
    fs::copy(&path, &fork).unwrap();
    let fork_data = super::sibling(&fork, ".d");
    fs::create_dir(&fork_data).unwrap();
    for entry in fs::read_dir(super::sibling(&path, ".d")).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), fork_data.join(entry.file_name())).unwrap();
    }
    // Same-length records, so both branches end at the same op and offset.
    for (journal, branch) in [(&path, "left"), (&fork, "rite")] {
        let storage = JournalStorage::try_new_with_options(journal, options()).unwrap();
        storage
            .set_study_user_attr(study, "branch", serde_json::json!(branch))
            .unwrap();
        storage.snapshot().unwrap();
    }
    fs::copy(
        super::sibling(&fork, ".snapshot"),
        super::sibling(&path, ".snapshot"),
    )
    .unwrap();

    let reopened = JournalStorage::try_new_with_options(&path, options()).unwrap();
    assert_eq!(
        reopened.study_user_attrs(study).unwrap()["branch"],
        "left",
        "the fork's snapshot must not seed this journal"
    );
}

/// The decoded-state entry cap counts collection entries exactly: a study
/// holding one bare trial is three entries (the study, the trial, and the
/// study's trial list member), admitted at a cap of three and refused at two.
#[test]
fn the_state_entry_cap_admits_exactly_its_count() {
    let dir = temp_dir("state-entry-count");
    let storage = JournalStorage::try_new(dir.join("study.jsonl")).unwrap();
    let study = storage
        .create_study(StudyConfig::new("entry-count"))
        .unwrap();
    storage.create_trial(study, None).unwrap();
    let repr = storage.inner.lock().unwrap().state.to_repr();
    let at = |record_entries| {
        super::state::JournalState::from_repr_with_limits(
            repr.clone(),
            super::admission::JournalLimits {
                record_entries,
                ..super::admission::JournalLimits::default()
            },
        )
    };
    at(3).unwrap();
    assert!(matches!(at(2), Err(error::Error::ResourceLimit { .. })));
}

/// the record cap bounds operation lines, not identifiers. After
/// compaction restarts the record count, a state whose study and trial
/// counters exceed the cap still snapshots, compacts and reopens.
#[test]
fn counters_past_the_record_cap_survive_compaction_and_reload() {
    const RECORDS: usize = 16;
    const TRIALS: u64 = 40;
    let dir = temp_dir("counters-past-records");
    let path = dir.join("study.atj");
    let options = || JournalOptions::new().max_records(RECORDS);
    let storage = JournalStorage::try_new_with_options(&path, options()).unwrap();
    let study = storage.create_study(StudyConfig::new("counters")).unwrap();
    for _ in 0..TRIALS {
        storage.create_trial(study, None).unwrap();
    }
    storage.snapshot().unwrap();
    drop(storage);
    let reopened = JournalStorage::try_new_with_options(&path, options()).unwrap();
    let last = TrialId::new(TRIALS - 1);
    assert_eq!(reopened.get_trial(last).unwrap().id, last);
    fs::remove_file(super::sibling(&path, ".snapshot")).unwrap();
    let replayed = JournalStorage::try_new_with_options(&path, options()).unwrap();
    assert_eq!(replayed.get_trial(last).unwrap().id, last);
}

/// a forged identifier counter past the per-document entry cap is
/// refused with a typed limit, whichever counter carries it.
#[test]
fn a_counter_past_the_entry_cap_is_refused() {
    let dir = temp_dir("counter-entry-cap");
    let storage = JournalStorage::try_new(dir.join("study.jsonl")).unwrap();
    let study = storage
        .create_study(StudyConfig::new("counter-cap"))
        .unwrap();
    storage.create_trial(study, None).unwrap();
    let repr = storage.inner.lock().unwrap().state.to_repr();
    let limits = super::admission::JournalLimits {
        record_entries: 64,
        ..super::admission::JournalLimits::default()
    };
    let document = serde_json::to_value(&repr).unwrap();
    for pointer in ["/next_study", "/next_trial", "/studies/0/next_number"] {
        let mut forged = document.clone();
        *forged.pointer_mut(pointer).unwrap() = serde_json::json!(65);
        let forged = serde_json::from_value(forged).unwrap();
        let refused = super::state::JournalState::from_repr_with_limits(forged, limits);
        assert!(
            matches!(
                &refused,
                Err(error::Error::ResourceLimit { resource, limit: 64 })
                    if resource == super::admission::RECORD_ENTRIES_RESOURCE
            ),
            "{pointer}"
        );
    }
}
