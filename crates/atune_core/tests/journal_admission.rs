//! Finite Journal input and publication admission regressions.

#![cfg(feature = "system")]
#![expect(
    clippy::expect_used,
    reason = "these tests use disposable files and assert exact error paths"
)]

#[path = "support/journal.rs"]
mod journal_support;
mod support;

use atune_core::error::Error;
use atune_core::id::{StudyId, WorkerId};
use atune_core::storage::lifecycle::{
    ClaimRequest, ClaimTarget, RenewRequest, ReserveAndCreateRequest, TrialLifecycleStorage,
    TrialOwnerToken,
};
use atune_core::storage::{
    Cursor, JournalOptions, JournalStorage, ReservationOutcome, Storage, SyncPage,
};
use atune_core::study::StudyConfig;
use serde_json::Value;
use std::fs;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use support::TempDir;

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
    fs::metadata(path).expect("journal metadata").len()
}

#[test]
fn exact_record_limit_reopens_and_one_byte_over_is_typed() {
    let dir = TempDir::new("record-boundary");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new_with_options(&path, options()).expect("open journal");
    storage
        .create_study(StudyConfig::new("record-boundary"))
        .expect("create study");
    drop(storage);

    let max_line = String::from_utf8(journal_support::virtual_bytes(&path))
        .unwrap()
        .lines()
        .map(str::len)
        .max()
        .expect("header and record");
    let exact = options().max_record_bytes(max_line + 1);
    JournalStorage::try_new_read_only_with_options(&path, exact).expect("exact line limit reopens");

    let over = options().max_record_bytes(max_line);
    let error = JournalStorage::try_new_read_only_with_options(&path, over).unwrap_err();
    assert!(resource_limit(&error), "over-limit line must be typed");
}

#[test]
fn projected_record_and_image_limits_reject_before_publication() {
    let dir = TempDir::new("writer-boundary");
    let path = dir.join("study.jsonl");
    let small = options().max_record_bytes(512);
    let storage = JournalStorage::try_new_with_options(&path, small.clone()).expect("open journal");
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
    let image_limited = JournalStorage::try_new_with_options(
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
    let path = dir.join("study.jsonl");
    // With compaction on, the third operation would compact first.
    let limited = options().max_records(2).compaction(false);
    let storage =
        JournalStorage::try_new_with_options(&path, limited.clone()).expect("open journal");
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
    JournalStorage::try_new_read_only_with_options(&path, limited).expect("exact count reopens");
}

#[test]
fn snapshot_rejection_preserves_cache_and_same_options_reopen() {
    const ENTRIES: usize = 24;
    let dir = TempDir::new("snapshot-count-boundary");
    let path = dir.join("study.jsonl");
    // Every line fits the entry cap; the replayed state, one document, does not.
    let limited = options().snapshot_every(None).max_record_entries(ENTRIES);
    let storage =
        JournalStorage::try_new_with_options(&path, limited.clone()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("snapshot-count-boundary"))
        .expect("first operation admitted");
    storage
        .create_trial(study, None)
        .expect("second operation admitted");

    let snapshot = path.with_file_name("study.jsonl.snapshot");
    let old_snapshot = b"old snapshot cache";
    fs::write(&snapshot, old_snapshot).expect("seed old snapshot");
    let error = storage
        .snapshot()
        .expect_err("snapshot collection above cap must be typed");
    assert!(resource_limit(&error), "snapshot refusal must be typed");
    assert_eq!(
        fs::read(&snapshot).expect("read unchanged snapshot"),
        old_snapshot,
        "rejected snapshot must not replace the previous cache"
    );
    drop(storage);

    let reopened = JournalStorage::try_new_read_only_with_options(&path, limited)
        .expect("same finite options must reopen the canonical journal");
    assert_eq!(
        reopened.study_config(study).unwrap().name(),
        "snapshot-count-boundary"
    );
}

#[test]
fn nested_json_attribute_is_bounded_before_publication() {
    let dir = TempDir::new("nested-collection-boundary");
    let path = dir.join("study.jsonl");
    let limited = options().max_record_entries(64);
    let storage =
        JournalStorage::try_new_with_options(&path, limited.clone()).expect("open journal");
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
    let storage =
        JournalStorage::try_new_with_options(&path, larger.clone()).expect("open larger cap");
    storage
        .set_study_user_attr(study, "nested", nested.clone())
        .expect("larger finite cap admits nested value");
    drop(storage);
    let reopened =
        JournalStorage::try_new_read_only_with_options(&path, larger).expect("reopen larger cap");
    assert_eq!(reopened.study_user_attrs(study).unwrap()["nested"], nested);
}

#[test]
fn forged_nested_json_record_is_rejected_before_typed_decode() {
    let dir = TempDir::new("nested-read-boundary");
    let path = dir.join("study.jsonl");
    let larger = options().max_record_entries(256);
    let storage = JournalStorage::try_new_with_options(&path, larger).expect("open journal");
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

    let error =
        JournalStorage::try_new_read_only_with_options(&path, options().max_record_entries(64))
            .expect_err("forged nested record must hit the entry cap");
    assert!(matches!(
        error,
        Error::ResourceLimit { ref resource, limit: 64 } if resource == "journal record entries"
    ));
}

#[test]
fn malformed_record_keeps_byte_offset_error_under_entry_cap() {
    let dir = TempDir::new("nested-malformed-boundary");
    let path = dir.join("study.jsonl");
    let limited = options().max_record_entries(64);
    let storage =
        JournalStorage::try_new_with_options(&path, limited.clone()).expect("open journal");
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

    let error = JournalStorage::try_new_read_only_with_options(&path, limited).unwrap_err();
    assert!(matches!(
        error,
        Error::Storage(detail) if detail.contains("byte")
    ));
}

#[test]
fn hostile_length_prefix_is_bounded_before_json_decode() {
    let dir = TempDir::new("hostile-prefix");
    let path = dir.join("study.jsonl");
    let base = options().max_record_bytes(128);
    let storage = JournalStorage::try_new_with_options(&path, base.clone()).expect("open journal");
    drop(storage);
    journal_support::write_legacy(&path);
    let mut file = OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("append hostile line");
    file.write_all(&[b'{'; 129]).expect("write hostile line");
    drop(file);

    let error = JournalStorage::try_new_read_only_with_options(&path, base).unwrap_err();
    assert!(
        resource_limit(&error),
        "hostile line must hit the record cap"
    );
}

#[test]
fn oversized_snapshot_is_typed_instead_of_cache_fallback() {
    let dir = TempDir::new("snapshot-boundary");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new_with_options(&path, options()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("snapshot-boundary"))
        .expect("create study");
    storage.create_trial(study, None).expect("create trial");
    storage.snapshot().expect("write snapshot");
    drop(storage);

    let snapshot = path.with_file_name("study.jsonl.snapshot");
    let original = fs::read(&snapshot).expect("read snapshot");
    let cap = original.len();
    let mut oversized = original;
    oversized.push(b' ');
    fs::write(&snapshot, oversized).expect("forge oversized snapshot");

    let error =
        JournalStorage::try_new_read_only_with_options(&path, options().max_snapshot_bytes(cap))
            .unwrap_err();
    assert!(
        resource_limit(&error),
        "oversized snapshot must not fall back"
    );
}

#[test]
fn forged_snapshot_operation_count_is_typed() {
    let dir = TempDir::new("forged-count");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new_with_options(&path, options()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("forged-count"))
        .expect("create study");
    storage.create_trial(study, None).expect("create trial");
    storage.snapshot().expect("write snapshot");
    drop(storage);

    let snapshot = path.with_file_name("study.jsonl.snapshot");
    let mut value: Value =
        serde_json::from_slice(&fs::read(&snapshot).unwrap()).expect("parse snapshot");
    value["ops"] = Value::from(u64::MAX);
    fs::write(&snapshot, serde_json::to_vec(&value).unwrap()).expect("forge count");

    let error = JournalStorage::try_new_read_only_with_options(&path, options()).unwrap_err();
    assert!(
        resource_limit(&error),
        "forged operation count must be typed"
    );
}

#[test]
fn explicit_larger_finite_option_round_trips_valid_input() {
    let dir = TempDir::new("large-opt-in");
    let path = dir.join("study.jsonl");
    let small = options().max_record_bytes(512);
    let storage = JournalStorage::try_new_with_options(&path, small.clone()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("large-opt-in"))
        .expect("create study");
    let error = storage
        .set_study_user_attr(study, "large", Value::String("x".repeat(2_000)))
        .unwrap_err();
    assert!(resource_limit(&error));
    drop(storage);

    let larger = small.max_record_bytes(4 * 1024);
    let storage =
        JournalStorage::try_new_with_options(&path, larger.clone()).expect("open larger opt-in");
    storage
        .set_study_user_attr(study, "large", Value::String("x".repeat(2_000)))
        .expect("larger finite option admits valid input");
    drop(storage);
    let reopened =
        JournalStorage::try_new_read_only_with_options(&path, larger).expect("reopen opt-in");
    assert_eq!(
        reopened.study_user_attrs(study).unwrap()["large"],
        Value::String("x".repeat(2_000))
    );
}

#[test]
fn truncated_record_below_cap_keeps_committed_prefix_recovery() {
    let dir = TempDir::new("torn-prefix");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new_with_options(&path, options()).expect("open journal");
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
    let reopened =
        JournalStorage::try_new_read_only_with_options(&path, options()).expect("replay prefix");
    reopened.study_config(study).unwrap();
}

// ---------------------------------------------------------------- compaction
//
// The record and byte caps used to count a journal's whole
// lifetime, so a study that renewed leases long enough became unwritable.
// Compaction folds the replayed state into one `base` record and restarts the
// counted totals there.

/// A count cap small enough to cross many times in one test. This regression
/// is 10⁶ one-second renewals against the 1,048,576-record default; this is
/// the same ratio of renewals to cap, at a size that runs in seconds.
const RENEWAL_CAP: usize = 64;

fn data_files(path: &Path) -> usize {
    fs::read_dir(journal_support::data_dir(path))
        .expect("read the data directory")
        .filter(|entry| {
            entry
                .as_ref()
                .expect("data directory entry")
                .file_name()
                .to_string_lossy()
                .starts_with("data-")
        })
        .count()
}

fn header(path: &Path) -> Value {
    let canonical = fs::read_to_string(path).expect("read the canonical journal");
    serde_json::from_str(canonical.lines().next().expect("header line")).expect("header JSON")
}

fn claimed(storage: &JournalStorage, study: StudyId, worker: WorkerId) -> TrialOwnerToken {
    let lifecycle = storage.trial_lifecycle().expect("journal lifecycle");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .expect("reserve a trial")
    {
        ReservationOutcome::Created(reservation) => Some(reservation),
        ReservationOutcome::Exhausted => None,
    }
    .expect("an unbounded study reserves");
    lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            worker,
            1_000,
        ))
        .expect("claim the trial")
}

#[test]
fn renewals_far_past_the_record_cap_stay_admitted() {
    let dir = TempDir::new("renewal-cap");
    let path = dir.join("study.jsonl");
    let limited = options().max_records(RENEWAL_CAP);
    let storage =
        JournalStorage::try_new_with_options(&path, limited.clone()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("renewal-cap"))
        .expect("create study");
    let worker = WorkerId::new(3);
    let token = claimed(&storage, study, worker);
    let lifecycle = storage.trial_lifecycle().expect("journal lifecycle");

    let renewals = 16 * RENEWAL_CAP as u64;
    for at in 1..=renewals {
        lifecycle
            .renew(RenewRequest::new(token, 1_000 + at))
            .unwrap_or_else(|error| panic!("renewal {at} of {renewals} refused: {error}"));
    }

    let ops = storage.ops().expect("count the live records");
    assert!(
        (1..=RENEWAL_CAP as u64).contains(&ops),
        "the live journal stays under the cap: {ops} records"
    );
    assert!(
        header(&path)["compaction"]["generation"].as_u64() > Some(1),
        "the renewals crossed the cap more than once: {}",
        header(&path)
    );
    assert!(
        data_files(&path) <= 2,
        "compaction collects the data files it superseded: {}",
        data_files(&path)
    );
    let observed = lifecycle.observe(token.trial_id()).expect("observe");
    assert_eq!(observed.owner(), Some(worker));
    assert_eq!(observed.heartbeat_seq(), renewals + 1);
    drop(storage);

    let reopened = JournalStorage::try_new_read_only_with_options(&path, limited)
        .expect("the compacted journal reopens under the same cap");
    let observed = reopened
        .trial_lifecycle()
        .expect("journal lifecycle")
        .observe(token.trial_id())
        .expect("observe after reopen");
    assert_eq!(observed.heartbeat_seq(), renewals + 1);
}

/// batched renewals of several live trials cross the record cap as
/// lone renewals do. A batch the cap refuses compacts the journal and is
/// published behind the base, so the live journal stays under the cap and
/// every renewal in every batch is kept.
#[test]
fn batched_renewals_far_past_the_record_cap_stay_admitted() {
    const TRIALS: u64 = 8;
    let dir = TempDir::new("batched-renewal-cap");
    let path = dir.join("study.jsonl");
    let limited = options().max_records(RENEWAL_CAP);
    let storage =
        JournalStorage::try_new_with_options(&path, limited.clone()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("batched-renewal-cap"))
        .expect("create study");
    let tokens: Vec<_> = (1..=TRIALS)
        .map(|worker| claimed(&storage, study, WorkerId::new(worker)))
        .collect();
    let lifecycle = storage.trial_lifecycle().expect("journal lifecycle");

    let ticks = 16 * RENEWAL_CAP as u64 / TRIALS;
    for tick in 1..=ticks {
        let requests: Vec<_> = tokens
            .iter()
            .map(|token| RenewRequest::new(*token, 1_000 + tick))
            .collect();
        let results = lifecycle
            .renew_batch(&requests)
            .unwrap_or_else(|error| panic!("batch {tick} of {ticks} refused: {error}"));
        assert!(
            results.iter().all(Result::is_ok),
            "batch {tick}: a renewal was refused: {results:?}"
        );
    }

    let ops = storage.ops().expect("count the live records");
    assert!(
        (1..=RENEWAL_CAP as u64).contains(&ops),
        "the live journal stays under the cap: {ops} records"
    );
    assert!(
        header(&path)["compaction"]["generation"].as_u64() > Some(1),
        "the batches crossed the cap more than once: {}",
        header(&path)
    );
    drop(storage);
    let reopened = JournalStorage::try_new_read_only_with_options(&path, limited)
        .expect("the compacted journal reopens under the same cap");
    let reader = reopened.trial_lifecycle().expect("journal lifecycle");
    for token in &tokens {
        assert_eq!(
            reader
                .observe(token.trial_id())
                .expect("observe after reopen")
                .heartbeat_seq(),
            ticks + 1,
            "no renewal of any batch was lost to compaction"
        );
    }
}

/// The soak: 64 live trials renewing once a second for 4.5 hours,
/// the load that once spent the lifetime record cap, stay admitted under the
/// default caps; the live journal stays under them, compaction stays rare
/// rather than churning, and the result reopens under the same options.
#[test]
#[ignore = "about 10^6 durable appends. Run with --ignored --nocapture"]
fn a_million_renewals_of_64_live_trials_stay_admitted() {
    renewal_soak("renewal-soak", |lifecycle, tokens, at| {
        for token in tokens {
            lifecycle
                .renew(RenewRequest::new(*token, at))
                .unwrap_or_else(|error| {
                    panic!(
                        "renewal at {at} ms of trial {} refused: {error}",
                        token.trial_id()
                    )
                });
        }
    });
}

/// Models a study handle renewing all live leases with one durable write per second.
#[test]
#[ignore = "about 10^6 batched renewals. Run with --ignored --nocapture"]
fn a_million_batched_renewals_of_64_live_trials_stay_admitted() {
    renewal_soak("batched-renewal-soak", |lifecycle, tokens, at| {
        let requests: Vec<_> = tokens
            .iter()
            .map(|token| RenewRequest::new(*token, at))
            .collect();
        let answers = lifecycle
            .renew_batch(&requests)
            .unwrap_or_else(|error| panic!("batch at {at} ms refused: {error}"));
        assert!(
            answers.iter().all(Result::is_ok),
            "batch at {at} ms: a renewal was refused: {answers:?}"
        );
    });
}

/// Renews 64 live trials once a simulated second for 4.5 hours through
/// `tick(lifecycle, tokens, at_millis)`, then checks the admission bounds.
fn renewal_soak(name: &str, tick: impl Fn(&dyn TrialLifecycleStorage, &[TrialOwnerToken], u64)) {
    const TRIALS: u64 = 64;
    const RENEWALS_PER_TRIAL: u64 = 4 * 3_600 + 1_800;
    let dir = TempDir::new(name);
    let path = dir.join("study.jsonl");
    let defaults = JournalOptions::new();
    let storage =
        JournalStorage::try_new_with_options(&path, defaults.clone()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new(name))
        .expect("create study");
    let tokens: Vec<_> = (0..TRIALS)
        .map(|worker| claimed(&storage, study, WorkerId::new(worker)))
        .collect();
    let lifecycle = storage.trial_lifecycle().expect("journal lifecycle");

    let started = Instant::now();
    for second in 1..=RENEWALS_PER_TRIAL {
        tick(lifecycle, &tokens, 1_000 * (1 + second));
    }
    let elapsed = started.elapsed();
    let renewals = TRIALS * RENEWALS_PER_TRIAL;
    let ops = storage.ops().expect("count the live records");
    let generation = header(&path)["compaction"]["generation"]
        .as_u64()
        .unwrap_or(0);
    eprintln!(
        "soak {name}: {renewals} renewals of {TRIALS} trials in {:.1} s ({}/s); {ops} live records; compaction generation {generation}; {} data files",
        elapsed.as_secs_f64(),
        renewals / elapsed.as_secs().max(1),
        data_files(&path)
    );
    assert!(renewals > 1_000_000, "the soak covers 10^6 renewals");
    assert!(
        ops <= 1_048_576,
        "the live journal stays under the default record cap: {ops} records"
    );
    assert!(
        generation <= 8,
        "compaction stays rare under the default caps, not one per append: generation {generation}"
    );
    assert!(
        data_files(&path) <= 2,
        "compaction collects the data files it superseded: {}",
        data_files(&path)
    );
    for token in &tokens {
        let observed = lifecycle.observe(token.trial_id()).expect("observe");
        assert_eq!(observed.heartbeat_seq(), RENEWALS_PER_TRIAL + 1);
    }
    drop(storage);

    let reopened = JournalStorage::try_new_read_only_with_options(&path, defaults)
        .expect("the soaked journal reopens under the default caps");
    let reader = reopened.trial_lifecycle().expect("journal lifecycle");
    for token in &tokens {
        assert_eq!(
            reader
                .observe(token.trial_id())
                .expect("observe after reopen")
                .heartbeat_seq(),
            RENEWALS_PER_TRIAL + 1
        );
    }
}

#[test]
fn the_cap_still_refuses_when_compaction_is_off() {
    let dir = TempDir::new("renewal-cap-off");
    let path = dir.join("study.jsonl");
    let limited = options().max_records(RENEWAL_CAP).compaction(false);
    let storage = JournalStorage::try_new_with_options(&path, limited).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("renewal-cap-off"))
        .expect("create study");
    let token = claimed(&storage, study, WorkerId::new(3));
    let lifecycle = storage.trial_lifecycle().expect("journal lifecycle");
    let admitted = (1..=1_000)
        .map(|at| lifecycle.renew(RenewRequest::new(token, 1_000 + at)))
        .take_while(Result::is_ok)
        .count();
    assert_eq!(
        admitted,
        RENEWAL_CAP - 3,
        "study, reservation and claim count"
    );
    let error = lifecycle
        .renew(RenewRequest::new(token, 9_999))
        .expect_err("the cap refuses");
    assert!(resource_limit(&error), "the refusal is typed: {error:?}");
    assert!(header(&path).get("compaction").is_none());
}

#[test]
fn a_base_too_large_for_one_record_leaves_the_cap_refusal() {
    let dir = TempDir::new("renewal-cap-big-base");
    let path = dir.join("study.jsonl");
    // Each attribute fits a record; the base holding both does not.
    let limited = options()
        .max_records(RENEWAL_CAP)
        .max_record_bytes(4 * 1024);
    let storage = JournalStorage::try_new_with_options(&path, limited).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("renewal-cap-big-base"))
        .expect("create study");
    for key in ["first", "second"] {
        storage
            .set_study_user_attr(study, key, Value::String("x".repeat(2_500)))
            .expect("an attribute fits one record");
    }
    let token = claimed(&storage, study, WorkerId::new(4));
    let lifecycle = storage.trial_lifecycle().expect("journal lifecycle");
    let admitted = (1..=1_000)
        .map(|at| lifecycle.renew(RenewRequest::new(token, 1_000 + at)))
        .take_while(Result::is_ok)
        .count();
    assert_eq!(
        admitted,
        RENEWAL_CAP - 5,
        "study, two attributes, reservation and claim count"
    );
    let error = lifecycle
        .renew(RenewRequest::new(token, 9_999))
        .expect_err("the cap refuses");
    assert!(
        matches!(&error, Error::ResourceLimit { resource, limit }
            if resource == "journal records" && *limit == RENEWAL_CAP),
        "the record cap refuses, not the base that could not be written: {error:?}"
    );
    assert!(header(&path).get("compaction").is_none());
    let error = storage
        .compact()
        .expect_err("an explicit compaction reports");
    assert!(
        matches!(&error, Error::ResourceLimit { resource, .. } if resource == "journal record bytes"),
        "{error:?}"
    );
}

#[test]
fn every_compacted_journal_reopens_under_the_options_that_wrote_it() {
    let dir = TempDir::new("compaction-reopens");
    let path = dir.join("study.jsonl");
    let capped = options().max_records(RENEWAL_CAP);
    let storage =
        JournalStorage::try_new_with_options(&path, capped.clone()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("compaction-reopens"))
        .expect("create study");
    // Renewals add records but no state, so their base fits and compacts.
    let token = claimed(&storage, study, WorkerId::new(5));
    let lifecycle = storage.trial_lifecycle().expect("journal lifecycle");
    for at in 1..=200 {
        lifecycle
            .renew(RenewRequest::new(token, 1_000 + at))
            .expect("renewals compact");
    }
    assert!(header(&path).get("compaction").is_some());
    // The record cap also bounds a base's collection entries, which every
    // trial adds to, so the base soon stops fitting it.
    let created = (0..200)
        .map(|_| storage.create_trial(study, None))
        .take_while(Result::is_ok)
        .count();
    assert!(
        created < 200,
        "a base past the cap refuses a trial: {created}"
    );
    drop(storage);

    let reopened = JournalStorage::try_new_read_only_with_options(&path, capped).expect("reopen");
    let SyncPage { deltas: trials, .. } = reopened.sync(study, Cursor::BEGIN).expect("whole study");
    assert_eq!(
        trials.len(),
        created + 1,
        "the claimed trial and the created"
    );
}

#[test]
fn a_reader_follows_a_compaction_it_did_not_see() {
    let dir = TempDir::new("compaction-reader");
    let path = dir.join("study.jsonl");
    let writer = JournalStorage::try_new_with_options(&path, options()).expect("open writer");
    let study = writer
        .create_study(StudyConfig::new("compaction-reader"))
        .expect("create study");
    writer.create_trial(study, None).expect("trial 0");
    let reader =
        JournalStorage::try_new_read_only_with_options(&path, options()).expect("open reader");
    let SyncPage {
        deltas: seen,
        cursor,
        ..
    } = reader.sync(study, Cursor::BEGIN).expect("first page");
    assert_eq!(seen.len(), 1);

    // The reader has not seen trial 1 when the extent holding it is collected.
    writer.create_trial(study, None).expect("trial 1");
    writer.compact().expect("compact on demand");
    assert_eq!(
        writer.ops().expect("live records"),
        1,
        "only the base is live"
    );
    assert_eq!(header(&path)["format"], 7);
    assert_eq!(header(&path)["compaction"]["generation"], 1);
    writer.create_trial(study, None).expect("trial 2");

    let SyncPage { deltas: later, .. } = reader.sync(study, cursor).expect("page after compaction");
    let numbers: Vec<u64> = later.iter().map(|delta| delta.trial.number.get()).collect();
    assert_eq!(
        numbers,
        [1, 2],
        "a cursor from before the compaction pages on"
    );
    assert_eq!(reader.ops().expect("reader live records"), 2);
    let SyncPage { deltas: all, .. } = reader.sync(study, Cursor::BEGIN).expect("whole study");
    assert_eq!(all.len(), 3);
}

#[test]
fn a_writer_that_lost_its_data_file_to_compaction_starts_another() {
    let dir = TempDir::new("compaction-writers");
    let path = dir.join("study.jsonl");
    let first = JournalStorage::try_new_with_options(&path, options()).expect("open first");
    let study = first
        .create_study(StudyConfig::new("compaction-writers"))
        .expect("create study");
    let second = JournalStorage::try_new_with_options(&path, options()).expect("open second");
    second.create_trial(study, None).expect("trial 0");
    // `first` still holds its open data file when `second` collects it.
    second.compact().expect("compact");
    let trial = first.create_trial(study, None).expect("trial 1");
    drop((first, second));

    let reopened =
        JournalStorage::try_new_read_only_with_options(&path, options()).expect("reopen");
    assert_eq!(
        reopened.get_trial(trial.id).expect("trial 1").number.get(),
        1
    );
    assert_eq!(reopened.ops().expect("live records"), 2);
}

#[test]
fn a_snapshot_from_before_a_compaction_is_ignored() {
    let dir = TempDir::new("compaction-snapshot");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::try_new_with_options(&path, options()).expect("open journal");
    let study = storage
        .create_study(StudyConfig::new("compaction-snapshot"))
        .expect("create study");
    storage.create_trial(study, None).expect("trial 0");
    storage.snapshot().expect("snapshot");
    storage.compact().expect("compact");
    storage.create_trial(study, None).expect("trial 1");
    drop(storage);

    let reopened =
        JournalStorage::try_new_read_only_with_options(&path, options()).expect("reopen");
    let SyncPage { deltas: all, .. } = reopened.sync(study, Cursor::BEGIN).expect("whole study");
    assert_eq!(all.len(), 2);
    assert_eq!(reopened.ops().expect("live records"), 2);
}
