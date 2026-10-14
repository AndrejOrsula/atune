//! Finite Journal input and publication admission regressions.

#![allow(missing_docs)]
#![cfg(feature = "system")]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "these tests use disposable files and assert exact error paths"
)]

#[path = "support/journal.rs"]
mod journal_support;

use atune_core::error::Error;
use atune_core::storage::{JournalOptions, JournalStorage, Storage};
use atune_core::study::StudyConfig;
use serde_json::Value;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        loop {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "atune-journal-admission-{tag}-{}-{n}",
                std::process::id()
            ));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self { path },
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("create temporary directory: {error}"),
            }
        }
    }

    fn journal(&self) -> PathBuf {
        self.path.join("study.jsonl")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn options() -> JournalOptions {
    JournalOptions::new()
        .snapshot_every(None)
        .max_record_bytes(16 * 1024)
        .max_journal_bytes(4 * 1024 * 1024)
        .max_snapshot_bytes(4 * 1024 * 1024)
        .max_records(128)
}

fn resource_limit(error: &Error) -> bool {
    matches!(error, Error::ResourceLimit { .. })
}

fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path).expect("journal metadata").len()
}

#[test]
fn exact_record_limit_reopens_and_one_byte_over_is_typed() {
    let dir = TempDir::new("record-boundary");
    let path = dir.journal();
    let storage = JournalStorage::with_options(&path, options()).expect("open journal");
    storage
        .create_study(StudyConfig::new("record-boundary"))
        .expect("create study");
    drop(storage);

    let lines = String::from_utf8(journal_support::virtual_bytes(&path))
        .unwrap()
        .lines()
        .map(str::len)
        .collect::<Vec<_>>();
    let max_line = lines.into_iter().max().expect("header and record");
    let exact = options().max_record_bytes(max_line + 1);
    JournalStorage::open_read_only_with(&path, exact).expect("exact line limit reopens");

    let over = options().max_record_bytes(max_line);
    let error = JournalStorage::open_read_only_with(&path, over).unwrap_err();
    assert!(resource_limit(&error), "over-limit line must be typed");
}

#[test]
fn projected_record_and_image_limits_reject_before_publication() {
    let dir = TempDir::new("writer-boundary");
    let path = dir.journal();
    let small = options().max_record_bytes(512);
    let storage = JournalStorage::with_options(&path, small.clone()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("writer-boundary"))
        .expect("create study under record cap");
    let before_record = file_len(&path);
    let error = storage
        .set_study_user_attr(study, "large", Value::String("x".repeat(2_000)))
        .unwrap_err();
    assert!(resource_limit(&error), "oversized record must be typed");
    assert_eq!(
        file_len(&path),
        before_record,
        "rejected record published nothing"
    );
    drop(storage);

    let current = journal_support::logical_len(&path);
    let image_limited = JournalStorage::with_options(
        &path,
        small
            .max_record_bytes(16 * 1024)
            .max_journal_bytes(usize::try_from(current).expect("length fits")),
    )
    .expect("open at exact image boundary");
    let before_image = file_len(&path);
    let error = image_limited
        .create_trial(study, None)
        .expect_err("projected image above cap must fail");
    assert!(resource_limit(&error), "oversized image must be typed");
    assert_eq!(
        file_len(&path),
        before_image,
        "rejected image published nothing"
    );
}

#[test]
fn many_small_records_hit_the_count_cap_without_torn_state() {
    let dir = TempDir::new("count-boundary");
    let path = dir.journal();
    let limited = options().max_records(2);
    let storage = JournalStorage::with_options(&path, limited.clone()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("count-boundary"))
        .expect("first operation admitted");
    storage
        .create_trial(study, None)
        .expect("second operation admitted");
    let before = file_len(&path);
    let error = storage.create_trial(study, None).unwrap_err();
    assert!(resource_limit(&error), "third operation must hit count cap");
    assert_eq!(file_len(&path), before, "count refusal publishes nothing");
    drop(storage);
    JournalStorage::open_read_only_with(&path, limited).expect("exact count reopens");
}

#[test]
fn snapshot_rejection_preserves_cache_and_same_options_reopen() {
    let dir = TempDir::new("snapshot-count-boundary");
    let path = dir.journal();
    let limited = options().snapshot_every(None).max_records(2);
    let storage = JournalStorage::with_options(&path, limited.clone()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("snapshot-count-boundary"))
        .expect("first operation admitted");
    storage
        .create_trial(study, None)
        .expect("second operation admitted");

    let snapshot = path.with_file_name("study.jsonl.snapshot");
    let old_snapshot = b"old snapshot cache";
    std::fs::write(&snapshot, old_snapshot).expect("seed old snapshot");
    let error = storage
        .snapshot()
        .expect_err("snapshot collection above cap must be typed");
    assert!(resource_limit(&error), "snapshot refusal must be typed");
    assert_eq!(
        std::fs::read(&snapshot).expect("read unchanged snapshot"),
        old_snapshot,
        "rejected snapshot must not replace the previous cache"
    );
    drop(storage);

    let reopened = JournalStorage::open_read_only_with(&path, limited)
        .expect("same finite options must reopen the canonical journal");
    assert_eq!(
        reopened.study_config(study).unwrap().name(),
        "snapshot-count-boundary"
    );
}

#[test]
fn nested_json_attribute_is_bounded_before_publication() {
    let dir = TempDir::new("nested-collection-boundary");
    let path = dir.journal();
    let limited = options().max_record_entries(64);
    let storage = JournalStorage::with_options(&path, limited.clone()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("nested-collection-boundary"))
        .expect("first operation admitted");
    let before = file_len(&path);
    let nested = Value::Array((0_u64..128).map(Value::from).collect());
    let error = storage
        .set_study_user_attr(study, "nested", nested.clone())
        .expect_err("nested collection above cap must be typed");
    assert!(matches!(
        error,
        Error::ResourceLimit { ref resource, limit: 64 } if resource == "journal record entries"
    ));
    assert_eq!(file_len(&path), before, "nested refusal publishes nothing");

    drop(storage);
    let larger = limited.with_max_record_entries(256);
    let storage = JournalStorage::with_options(&path, larger.clone()).expect("open larger cap");
    storage
        .set_study_user_attr(study, "nested", nested.clone())
        .expect("larger finite cap admits nested value");
    drop(storage);
    let reopened = JournalStorage::open_read_only_with(&path, larger).expect("reopen larger cap");
    assert_eq!(reopened.study_user_attrs(study).unwrap()["nested"], nested);
}

#[test]
fn forged_nested_json_record_is_rejected_before_typed_decode() {
    let dir = TempDir::new("nested-read-boundary");
    let path = dir.journal();
    let larger = options().max_record_entries(256);
    let storage = JournalStorage::with_options(&path, larger).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("nested-read-boundary"))
        .expect("create study");
    storage
        .set_study_user_attr(
            study,
            "nested",
            Value::Array((0_u64..128).map(Value::from).collect()),
        )
        .expect("write nested record under larger cap");
    drop(storage);

    let error = JournalStorage::open_read_only_with(&path, options().max_record_entries(64))
        .expect_err("forged nested record must hit the entry cap");
    assert!(matches!(
        error,
        Error::ResourceLimit { ref resource, limit: 64 } if resource == "journal record entries"
    ));
}

#[test]
fn malformed_record_keeps_byte_offset_error_under_entry_cap() {
    let dir = TempDir::new("nested-malformed-boundary");
    let path = dir.journal();
    let limited = options().max_record_entries(64);
    let storage = JournalStorage::with_options(&path, limited.clone()).expect("open journal");
    storage
        .create_study(StudyConfig::new("nested-malformed-boundary"))
        .expect("create study");
    drop(storage);

    journal_support::write_legacy(&path);
    let mut file = OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("append malformed line");
    file.write_all(b"{\"record\":\n")
        .expect("write malformed line");
    drop(file);

    let error = JournalStorage::open_read_only_with(&path, limited).unwrap_err();
    assert!(matches!(
        error,
        Error::Storage(detail) if detail.contains("byte")
    ));
}

#[test]
fn hostile_length_prefix_is_bounded_before_json_decode() {
    let dir = TempDir::new("hostile-prefix");
    let path = dir.journal();
    let base = options().max_record_bytes(128);
    let storage = JournalStorage::with_options(&path, base.clone()).expect("open journal");
    drop(storage);
    journal_support::write_legacy(&path);
    let mut file = OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("append hostile line");
    file.write_all(&[b'{'; 129]).expect("write hostile line");
    drop(file);

    let error = JournalStorage::open_read_only_with(&path, base).unwrap_err();
    assert!(
        resource_limit(&error),
        "hostile line must hit the record cap"
    );
}

#[test]
fn oversized_snapshot_is_typed_instead_of_cache_fallback() {
    let dir = TempDir::new("snapshot-boundary");
    let path = dir.journal();
    let storage = JournalStorage::with_options(&path, options()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("snapshot-boundary"))
        .expect("create study");
    storage.create_trial(study, None).expect("create trial");
    storage.snapshot().expect("write snapshot");
    drop(storage);

    let snapshot = path.with_file_name("study.jsonl.snapshot");
    let original = std::fs::read(&snapshot).expect("read snapshot");
    let cap = original.len();
    let mut oversized = original;
    oversized.push(b' ');
    std::fs::write(&snapshot, oversized).expect("forge oversized snapshot");

    let error =
        JournalStorage::open_read_only_with(&path, options().max_snapshot_bytes(cap)).unwrap_err();
    assert!(
        resource_limit(&error),
        "oversized snapshot must not fall back"
    );
}

#[test]
fn forged_snapshot_operation_count_is_typed() {
    let dir = TempDir::new("forged-count");
    let path = dir.journal();
    let storage = JournalStorage::with_options(&path, options()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("forged-count"))
        .expect("create study");
    storage.create_trial(study, None).expect("create trial");
    storage.snapshot().expect("write snapshot");
    drop(storage);

    let snapshot = path.with_file_name("study.jsonl.snapshot");
    let mut value: Value =
        serde_json::from_slice(&std::fs::read(&snapshot).unwrap()).expect("parse snapshot");
    value["ops"] = Value::from(u64::MAX);
    std::fs::write(&snapshot, serde_json::to_vec(&value).unwrap()).expect("forge count");

    let error = JournalStorage::open_read_only_with(&path, options()).unwrap_err();
    assert!(
        resource_limit(&error),
        "forged operation count must be typed"
    );
}

#[test]
fn explicit_larger_finite_option_round_trips_valid_input() {
    let dir = TempDir::new("large-opt-in");
    let path = dir.journal();
    let small = options().max_record_bytes(512);
    let storage = JournalStorage::with_options(&path, small.clone()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("large-opt-in"))
        .expect("create study");
    let error = storage
        .set_study_user_attr(study, "large", Value::String("x".repeat(2_000)))
        .unwrap_err();
    assert!(resource_limit(&error));
    drop(storage);

    let larger = small.max_record_bytes(4 * 1024);
    let storage = JournalStorage::with_options(&path, larger.clone()).expect("open larger opt-in");
    storage
        .set_study_user_attr(study, "large", Value::String("x".repeat(2_000)))
        .expect("larger finite option admits valid input");
    drop(storage);
    let reopened = JournalStorage::open_read_only_with(&path, larger).expect("reopen opt-in");
    assert_eq!(
        reopened.study_user_attrs(study).unwrap()["large"],
        Value::String("x".repeat(2_000))
    );
}

#[test]
fn truncated_record_below_cap_keeps_committed_prefix_recovery() {
    let dir = TempDir::new("torn-prefix");
    let path = dir.journal();
    let storage = JournalStorage::with_options(&path, options()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("torn-prefix"))
        .expect("create study");
    drop(storage);
    let mut file = OpenOptions::new()
        .append(true)
        .open(journal_support::tip_path(&path))
        .expect("append torn suffix");
    file.write_all(b"{\"record\":\"op\"")
        .expect("write torn suffix");
    drop(file);
    let reopened = JournalStorage::open_read_only_with(&path, options()).expect("replay prefix");
    assert!(reopened.study_config(study).is_ok());
}
