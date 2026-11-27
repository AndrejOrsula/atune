//! value-bearing pruning and overlapping journal formats.

use super::{JournalOptions, JournalStorage, test_support, tests};
use crate::clock::ManualClock;
use crate::error;
use crate::id::{TrialId, WorkerId};
use crate::storage::{
    ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest, FinalizationIntent,
    OutboxKey, ReservationOutcome, ReserveAndCreateRequest, Storage, TerminalOutcome,
    TerminalRequest,
};
use crate::study::{Direction, StudyConfig};
use crate::trial::{Intermediate, TrialState};
use std::path::Path;
use std::sync::Arc;
use std::{env, fs};

fn write_pruned(storage: &JournalStorage, values: Option<Vec<f64>>, report: bool) -> OutboxKey {
    let study = storage
        .create_study(
            StudyConfig::new("pruned-values")
                .with_directions(vec![Direction::Minimize, Direction::Maximize])
                .unwrap(),
        )
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let ReservationOutcome::Created(reservation) = lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    else {
        panic!("reservation")
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(3),
            1,
        ))
        .unwrap();
    if report {
        lifecycle
            .fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::Report {
                    step: 2,
                    values: vec![0.55, 4.0],
                },
            ))
            .unwrap();
    }
    lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Pruned(values)),
            FinalizationIntent::new(),
        )
        .unwrap()
}

fn assert_pruned(storage: &JournalStorage, key: OutboxKey, report: bool) {
    let trial = storage.get_trial(key.trial_id()).unwrap();
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(trial.values, Some(vec![0.7, 3.0]));
    assert_eq!(
        trial.intermediates,
        if report {
            vec![Intermediate {
                step: 2,
                values: vec![0.55, 4.0],
            }]
        } else {
            vec![]
        }
    );
    assert_eq!(
        storage
            .trial_lifecycle()
            .unwrap()
            .get_outbox(key)
            .unwrap()
            .unwrap()
            .terminal,
        TerminalOutcome::Pruned(Some(vec![0.7, 3.0]))
    );
}

#[test]
fn pruned_values_survive_live_replay_and_handle_sync() {
    for report in [false, true] {
        let dir = tests::temp_dir("pruned-values");
        let path = dir.join("study.atj");
        let storage =
            JournalStorage::try_new_with_options(&path, JournalOptions::new().snapshot_every(None))
                .unwrap();
        let observer = JournalStorage::try_new_read_only(&path).unwrap();
        let key = write_pruned(&storage, Some(vec![0.7, 3.0]), report);
        assert_pruned(&storage, key, report);
        assert_pruned(&observer, key, report);
        drop(storage);
        let reopened = JournalStorage::try_new(&path).unwrap();
        assert_pruned(&reopened, key, report);
        let header: serde_json::Value =
            serde_json::from_str(fs::read_to_string(&path).unwrap().lines().next().unwrap())
                .unwrap();
        assert_eq!(header["format"], 8);
        assert!(matches!(
            super::record::check_format_version(
                header["format"].as_u64().unwrap().try_into().unwrap(),
                7,
                "<journal>",
                "v7 reader"
            ),
            Err(error::Error::Incompatible { .. })
        ));
    }
}

/// Compares `actual` with a checked-in byte fixture. Repository text files end
/// in one newline (the end-of-file hook enforces it); a snapshot is written
/// without one, so the fixture includes that newline beyond the snapshot bytes.
fn golden(path: &Path, name: &str, actual: &[u8]) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/goldens")
        .join(name);
    let mut expected = actual.to_vec();
    if expected.last() != Some(&b'\n') {
        expected.push(b'\n');
    }
    if env::var_os("ATUNE_BLESS_JOURNAL_GOLDEN").is_some() {
        fs::write(&fixture, &expected).unwrap();
    }
    assert_eq!(
        fs::read(fixture).unwrap(),
        expected,
        "{}: {name}",
        path.display()
    );
}

#[test]
fn valueless_pruning_keeps_v7_stream_snapshot_and_compaction_bytes() {
    let dir = tests::temp_dir("v7-pruning-golden");
    let path = dir.join("study.atj");
    let fixture = include_str!("../../../tests/goldens/journal_pruned_v7.jsonl");
    let header = fixture.split_inclusive('\n').next().unwrap();
    let metadata: serde_json::Value = serde_json::from_str(header).unwrap();
    assert_eq!(metadata["format"], 7);
    assert_eq!(metadata["atune"], "0.1.0");
    // The snapshot and compacted journal include a hash of the original header.
    test_support::write_v6(&path, header.as_bytes());
    let options = JournalOptions::new()
        .clock(Arc::new(ManualClock::new(1000)))
        .snapshot_every(None);
    let storage = JournalStorage::try_new_with_options(&path, options).unwrap();
    write_pruned(&storage, None, true);
    golden(
        &path,
        "journal_pruned_v7.jsonl",
        &test_support::virtual_bytes(&path),
    );
    storage.snapshot().unwrap();
    golden(
        &path,
        "journal_pruned_v7.snapshot",
        &fs::read(super::sibling(&path, ".snapshot")).unwrap(),
    );
    storage.compact().unwrap();
    golden(
        &path,
        "journal_pruned_v7_base.jsonl",
        &test_support::virtual_bytes(&path),
    );
    assert_eq!(storage.get_trial(TrialId::new(0)).unwrap().values, None);
}

#[test]
fn a_new_journal_records_the_current_package_version() {
    let dir = tests::temp_dir("current-package-version");
    let path = dir.join("study.atj");
    let _storage = JournalStorage::try_new(&path).unwrap();
    let journal = fs::read_to_string(path).unwrap();
    let header: serde_json::Value = serde_json::from_str(journal.lines().next().unwrap()).unwrap();
    assert_eq!(header["atune"], env!("CARGO_PKG_VERSION"));
}

#[test]
fn pruned_values_survive_snapshot_reload_and_compaction() {
    for report in [false, true] {
        let dir = tests::temp_dir("pruned-snapshot");
        let path = dir.join("study.atj");
        let storage = JournalStorage::try_new(&path).unwrap();
        let key = write_pruned(&storage, Some(vec![0.7, 3.0]), report);
        storage.snapshot().unwrap();
        let snapshot_path = super::sibling(&path, ".snapshot");
        let snapshot: serde_json::Value =
            serde_json::from_slice(&fs::read(&snapshot_path).unwrap()).unwrap();
        let reopened = JournalStorage::try_new(&path).unwrap();
        assert_pruned(&reopened, key, report);
        assert_eq!(snapshot["format"], 8);
        assert!(matches!(
            super::record::check_format_version(
                snapshot["format"].as_u64().unwrap().try_into().unwrap(),
                5,
                "<journal snapshot>",
                "v7 snapshot reader"
            ),
            Err(error::Error::Incompatible { .. })
        ));
        // The cache loader must accept this document, rather than a full replay hiding a broken encoding.
        let header = fs::read_to_string(&path)
            .unwrap()
            .lines()
            .next()
            .unwrap()
            .to_owned()
            + "\n";
        assert!(
            super::snapshot::load_with_limits(
                &snapshot_path,
                &header,
                super::admission::JournalLimits::default()
            )
            .unwrap()
            .is_some()
        );
        storage.compact().unwrap();
        assert_pruned(&reopened, key, report);
        fs::remove_file(snapshot_path).unwrap();
        assert_pruned(
            &JournalStorage::try_new_read_only(&path).unwrap(),
            key,
            report,
        );
        let stream = String::from_utf8(test_support::virtual_bytes(&path)).unwrap();
        let header: serde_json::Value =
            serde_json::from_str(stream.lines().next().unwrap()).unwrap();
        assert_eq!(header["format"], 8);
    }
}

#[test]
fn future_snapshot_version_is_a_typed_refusal() {
    let dir = tests::temp_dir("future-snapshot");
    let path = dir.join("study.atj");
    let storage = JournalStorage::try_new(&path).unwrap();
    write_pruned(&storage, None, false);
    storage.snapshot().unwrap();
    let snapshot_path = super::sibling(&path, ".snapshot");
    let mut snapshot: serde_json::Value =
        serde_json::from_slice(&fs::read(&snapshot_path).unwrap()).unwrap();
    snapshot["format"] = serde_json::json!(9);
    fs::write(snapshot_path, serde_json::to_vec(&snapshot).unwrap()).unwrap();
    let error = JournalStorage::try_new_read_only(&path).unwrap_err();
    assert!(
        matches!(error, error::Error::Incompatible { .. }),
        "{error}"
    );
}

#[test]
fn raw_value_bearing_pruning_requires_v8() {
    let dir = tests::temp_dir("raw-pruning-version");
    let path = dir.join("study.atj");
    let storage = JournalStorage::try_new(&path).unwrap();
    let study = storage.create_study(StudyConfig::new("raw")).unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    assert!(
        storage
            .try_transition(trial, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    storage.set_values(trial, &[0.7]).unwrap();
    assert!(
        storage
            .try_transition(trial, TrialState::Running, TrialState::Pruned)
            .unwrap()
    );
    let header: serde_json::Value =
        serde_json::from_str(fs::read_to_string(&path).unwrap().lines().next().unwrap()).unwrap();
    assert_eq!(header["format"], 8);
    let reopened = JournalStorage::try_new_read_only(&path).unwrap();
    assert_eq!(reopened.get_trial(trial).unwrap().values, Some(vec![0.7]));
}

#[test]
fn v7_fixture_replays_snapshots_and_appends() {
    let dir = tests::temp_dir("v7-append");
    let path = dir.join("study.atj");
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens");
    test_support::write_v6(
        &path,
        &fs::read(fixtures.join("journal_pruned_v7.jsonl")).unwrap(),
    );
    fs::copy(
        fixtures.join("journal_pruned_v7.snapshot"),
        super::sibling(&path, ".snapshot"),
    )
    .unwrap();
    let storage = JournalStorage::try_new(&path).unwrap();
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(trial.values, None);
    assert_eq!(
        trial.intermediates,
        vec![Intermediate {
            step: 2,
            values: vec![0.55, 4.0],
        }]
    );
    let study = storage.create_study(StudyConfig::new("appended")).unwrap();
    drop(storage);
    let storage = JournalStorage::try_new_read_only(&path).unwrap();
    assert_eq!(storage.study_config(study).unwrap().name(), "appended");
    assert_eq!(storage.get_trial(trial.id).unwrap(), trial);
    let header: serde_json::Value =
        serde_json::from_str(fs::read_to_string(&path).unwrap().lines().next().unwrap()).unwrap();
    assert_eq!(header["format"], 7);
}

#[test]
fn first_pruned_values_can_publish_with_automatic_compaction() {
    let dir = tests::temp_dir("pruned-auto-compact");
    let path = dir.join("study.atj");
    let storage = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new().max_records(3).snapshot_every(None),
    )
    .unwrap();
    let observer = JournalStorage::try_new_read_only(&path).unwrap();
    let key = write_pruned(&storage, Some(vec![0.7, 3.0]), false);
    assert_pruned(&observer, key, false);
    assert_eq!(storage.ops().unwrap(), 2);
    let header: serde_json::Value =
        serde_json::from_str(fs::read_to_string(&path).unwrap().lines().next().unwrap()).unwrap();
    assert_eq!(header["format"], 8);
    assert_pruned(
        &JournalStorage::try_new_read_only(&path).unwrap(),
        key,
        false,
    );
}

#[test]
fn a_stale_v7_writer_appends_after_another_handle_raises_the_format() {
    let dir = tests::temp_dir("pruned-stale-writer");
    let path = dir.join("study.atj");
    let options = JournalOptions::new().snapshot_every(None);
    let raiser = JournalStorage::try_new_with_options(&path, options.clone()).unwrap();
    let stale = JournalStorage::try_new_with_options(&path, options).unwrap();
    // The stale handle reads the v7 head before the other handle raises it.
    let before = stale
        .create_study(StudyConfig::new("before-raise"))
        .unwrap();
    let key = write_pruned(&raiser, Some(vec![0.7, 3.0]), true);
    let after = stale.create_study(StudyConfig::new("after-raise")).unwrap();
    assert_pruned(&stale, key, true);
    for handle in [&raiser, &stale] {
        assert_eq!(handle.study_config(before).unwrap().name(), "before-raise");
        assert_eq!(handle.study_config(after).unwrap().name(), "after-raise");
    }
    drop((raiser, stale));
    let reopened = JournalStorage::try_new(&path).unwrap();
    assert_pruned(&reopened, key, true);
    assert_eq!(
        reopened.study_config(before).unwrap().name(),
        "before-raise"
    );
    assert_eq!(reopened.study_config(after).unwrap().name(), "after-raise");
}

fn header_format(path: &Path) -> serde_json::Value {
    let stream = String::from_utf8(test_support::virtual_bytes(path)).unwrap();
    serde_json::from_str::<serde_json::Value>(stream.lines().next().unwrap()).unwrap()["format"]
        .clone()
}

fn snapshot_format(path: &Path) -> serde_json::Value {
    serde_json::from_slice::<serde_json::Value>(
        &fs::read(super::sibling(path, ".snapshot")).unwrap(),
    )
    .unwrap()["format"]
        .clone()
}

#[test]
fn complete_values_alone_keep_v7_snapshots_and_bases() {
    let dir = tests::temp_dir("complete-stays-v7");
    let path = dir.join("study.atj");
    let storage = JournalStorage::try_new(&path).unwrap();
    let study = storage.create_study(StudyConfig::new("complete")).unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    assert!(
        storage
            .try_transition(trial, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    storage.set_values(trial, &[0.7]).unwrap();
    assert!(
        storage
            .try_transition(trial, TrialState::Running, TrialState::Complete)
            .unwrap()
    );
    write_pruned(&storage, None, true);
    storage.snapshot().unwrap();
    assert_eq!(snapshot_format(&path), 5);
    storage.compact().unwrap();
    assert_eq!(header_format(&path), 7);
}

#[test]
fn raw_pruned_values_without_an_outbox_raise_snapshots_and_bases() {
    let dir = tests::temp_dir("raw-pruning-snapshot");
    let path = dir.join("study.atj");
    let storage = JournalStorage::try_new(&path).unwrap();
    let study = storage.create_study(StudyConfig::new("raw")).unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    assert!(
        storage
            .try_transition(trial, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    storage.set_values(trial, &[0.7]).unwrap();
    assert!(
        storage
            .try_transition(trial, TrialState::Running, TrialState::Pruned)
            .unwrap()
    );
    storage.snapshot().unwrap();
    assert_eq!(snapshot_format(&path), 8);
    storage.compact().unwrap();
    assert_eq!(header_format(&path), 8);
    let reopened = JournalStorage::try_new_read_only(&path).unwrap();
    assert_eq!(reopened.get_trial(trial).unwrap().values, Some(vec![0.7]));
}

#[test]
fn a_newer_snapshot_of_this_journal_is_refused_and_a_foreign_one_ignored() {
    let dir = tests::temp_dir("newer-snapshot");
    let path = dir.join("study.atj");
    let storage = JournalStorage::try_new(&path).unwrap();
    write_pruned(&storage, Some(vec![0.7, 3.0]), false);
    storage.snapshot().unwrap();
    let snapshot_path = super::sibling(&path, ".snapshot");
    let mut snapshot: serde_json::Value =
        serde_json::from_slice(&fs::read(&snapshot_path).unwrap()).unwrap();
    snapshot["format"] = serde_json::json!(super::snapshot::SNAPSHOT_VERSION + 1);
    fs::write(&snapshot_path, serde_json::to_vec(&snapshot).unwrap()).unwrap();
    let header = fs::read_to_string(&path)
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .to_owned()
        + "\n";
    let load = |header: &str| {
        super::snapshot::load_with_limits(
            &snapshot_path,
            header,
            super::admission::JournalLimits::default(),
        )
    };
    assert!(matches!(
        load(&header),
        Err(error::Error::Incompatible { .. })
    ));
    assert!(load("{\"another\":\"journal\"}\n").unwrap().is_none());
}
