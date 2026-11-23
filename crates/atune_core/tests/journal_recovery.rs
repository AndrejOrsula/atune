#![allow(
    missing_docs,
    reason = "without the `system` feature this whole file compiles away, and the empty crate has \
              nothing to document"
)]
#![cfg(feature = "system")]
//! Crash recovery.
//!
//! A journal is crash-tolerant *by construction* (`docs/concepts/storage.md`): a worker killed mid-write leaves an unterminated final line, which is
//! discarded on read and truncated away before the next append, because a
//! record that was never finished is a record that never happened. This file
//! proves that end to end, three ways:
//!
//! 1. **an exhaustive truncation sweep** — for a journal of `N` records, the
//!    file is truncated at *every byte offset* in the last few records (and at
//!    scattered offsets deep in the file), reopened, and checked: opening
//!    succeeds, every complete record before the cut survives *exactly*, and the
//!    reopened study can be appended to and replayed again cleanly;
//! 2. **the malformed-file cases** the sweep does not reach — an empty file, a
//!    header-only file, a truncated (partial) header, a header from a newer
//!    format version, and garbage bytes spliced into the middle;
//! 3. **a real `kill -9`** — a child process writing trials is `SIGKILL`ed
//!    mid-run and the parent reopens and resumes (see
//!    [`a_real_sigkill_child_leaves_a_recoverable_journal`]).
//!
//! ## What the truncation sweep proves, and what the `kill -9` adds
//!
//! The sweep is the *exhaustive* proof: it forces a torn record at every single
//! byte boundary a real crash could produce, which no timing-based test can
//! guarantee to hit. What it does **not** exercise is a genuine process death —
//! the operating system reclaiming a killed worker's file descriptors and the
//! renewable lease it may have been holding. That is what the `kill -9` test
//! adds: a separate process, a real `SIGKILL`, and a parent whose local
//! unchanged-epoch observation recovers the abandoned lease. Together they
//! cover both the byte-level torn-record logic and the process-level crash it
//! models.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a failing assertion is the point of a test"
)]

#[path = "support/journal.rs"]
mod journal_support;
mod support;

use atune_core::clock::{Clock, ManualClock};
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::lifecycle::TrialLifecycleStorage;
use atune_core::storage::{
    ClaimRequest, ClaimTarget, Cursor, Durability, FencedMutation, FencedMutationRequest,
    FinalizationIntent, JournalOptions, JournalStorage, OutboxEffectIntent, ParamWrite,
    ReplacementSpec, ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob, Storage,
    SyncPage, TerminalOutcome, TerminalRequest,
};
use atune_core::study::{Direction, StudyConfig};
use atune_core::trial::{TrialState, TrialTemplate};
use serde_json::Value;
use std::collections::BTreeSet;
use std::f64::consts;
#[cfg(unix)]
use std::io;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;
use std::{env, fs, thread};
use support::TempDir;

fn options(clock: &Arc<ManualClock>) -> JournalOptions {
    JournalOptions::new()
        .worker(WorkerId::new(0))
        .clock(Arc::clone(clock) as Arc<dyn Clock>)
        .durability(Durability::Record)
        .snapshot_every(None)
}

/// A canonical, deterministic dump of a study's observable state.
///
/// Uses `Debug` rather than a new `serde_json` dependency; every map it touches
/// (`params`, `distributions`) is a sorted `BTreeMap`, so the string is stable
/// and two equal states stringify identically.
fn canonical(storage: &JournalStorage, study: StudyId) -> String {
    let cfg = storage.study_config(study);
    let SyncPage { mut deltas, .. } = storage.sync(study, Cursor::BEGIN).unwrap();
    deltas.sort_by_key(|d| d.trial.number.get());
    let trials: Vec<_> = deltas.into_iter().map(|d| d.trial).collect();
    format!("{cfg:?}||{trials:?}")
}

/// Rewrites complete JSONL records while preserving their line framing.
fn rewrite_log(path: &Path, edit: impl FnOnce(&mut [Value])) {
    let text = String::from_utf8(journal_support::virtual_bytes(path)).unwrap();
    let mut lines: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    edit(&mut lines);
    let mut rewritten = String::new();
    for line in lines {
        rewritten.push_str(&serde_json::to_string(&line).unwrap());
        rewritten.push('\n');
    }
    journal_support::write_v6(path, rewritten.as_bytes());
}

/// Rewrites the parsed state of a syntactically valid snapshot.
fn rewrite_snapshot(path: &Path, edit: impl FnOnce(&mut Value)) {
    let mut snapshot: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    edit(&mut snapshot);
    fs::write(path, serde_json::to_vec(&snapshot).unwrap()).unwrap();
}

fn assert_replay_corruption(error: Error, detail: &str) {
    match error {
        Error::Storage(message) => assert!(
            message.contains("journal replay") && message.contains(detail),
            "expected journal replay corruption containing {detail:?}, got {message}"
        ),
        other => panic!("expected Error::Storage corruption, got {other:?}"),
    }
}

/// One observation point in the reference build: the file's byte length and the
/// canonical state, captured right after an op was made durable.
struct Point {
    len: u64,
    state: String,
    trials: usize,
}

/// Builds a reference journal op-by-op, capturing a [`Point`] after each op.
///
/// Returns the reference path (kept alive by `dir`), the header length, and one
/// point per op. Point `k` (0-based) is the state after `k + 1` ops.
fn build_reference(dir: &TempDir) -> (PathBuf, u64, Vec<Point>) {
    let path = dir.join("reference.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let header_len = journal_support::logical_len(&path);

    let study = storage
        .create_study(StudyConfig::new("recover").with_seed(9))
        .unwrap();
    let mut points = Vec::new();
    let op = |storage: &JournalStorage, points: &mut Vec<Point>| {
        let SyncPage { deltas, .. } = storage.sync(study, Cursor::BEGIN).unwrap();
        points.push(Point {
            len: journal_support::logical_len(&path),
            state: canonical(storage, study),
            trials: deltas.len(),
        });
    };
    op(&storage, &mut points); // after create_study

    for i in 0..5 {
        clock.advance(10);
        let t = storage.create_trial(study, None).unwrap().id;
        op(&storage, &mut points);
        storage
            .try_transition(t, TrialState::Waiting, TrialState::Running)
            .unwrap();
        op(&storage, &mut points);
        storage
            .write_params(
                t,
                &[ParamWrite {
                    name: "lr".to_owned(),
                    distribution: Distribution::try_new_with_float(0.0, 1.0).unwrap(),
                    value: ParamValue::F64(f64::from(i) / 8.0),
                }],
            )
            .unwrap();
        op(&storage, &mut points);
        storage.report(t, 1, &[0.5]).unwrap();
        op(&storage, &mut points);
        storage.heartbeat(t, 1_234).unwrap();
        op(&storage, &mut points);
        storage.set_values(t, &[0.25]).unwrap();
        op(&storage, &mut points);
        storage
            .try_transition(t, TrialState::Running, TrialState::Complete)
            .unwrap();
        op(&storage, &mut points);
    }
    drop(storage);
    // The legacy truncation sweep remains a v5 compatibility test. V6's
    // published extent truncation is separately required to fail hard.
    journal_support::write_legacy(&path);
    (path, header_len, points)
}

/// The number of complete op records fully contained in a `t`-byte prefix.
///
/// The boundary of op `k` (1-based) is `points[k - 1].len`, and the lengths are
/// strictly increasing, so this is the count of records that end at or before
/// `t` — i.e. the records a truncation to `t` bytes leaves whole.
fn surviving_ops(points: &[Point], t: u64) -> usize {
    points.iter().take_while(|p| p.len <= t).count()
}

#[test]
fn truncating_at_every_offset_recovers_the_exact_prefix() {
    let dir = TempDir::new("sweep");
    let (reference, header_len, points) = build_reference(&dir);
    let full = fs::read(&reference).unwrap();
    let total = full.len() as u64;
    let n = points.len();
    assert!(n >= 20, "need a reasonably long journal; got {n} ops");

    // Every byte offset within the last few records…
    let last_few = 4.min(n);
    let start = points[n - last_few].len.saturating_sub(1);
    let mut offsets: BTreeSet<u64> = (start..=total).collect();
    // …plus header-region offsets and scattered offsets deep in the file.
    offsets.insert(header_len);
    offsets.insert(header_len + 1);
    for p in &points {
        offsets.insert(p.len); // a clean record boundary
        offsets.insert(p.len.saturating_sub(1)); // one byte short (torn)
        offsets.insert(p.len + 1); // one byte into the next record (torn)
    }
    offsets.retain(|&t| t >= header_len && t <= total);

    let work = TempDir::new("sweep-work");
    let mut checked = 0_usize;
    for &t in &offsets {
        let k = surviving_ops(&points, t);
        let path = work.join(&format!("s{t}.jsonl"));
        fs::write(&path, &full[..usize::try_from(t).unwrap()]).unwrap();

        // (a) opening the truncated file must succeed.
        let clock = Arc::new(ManualClock::new(5_000));
        let storage = JournalStorage::try_new_with_options(&path, options(&clock))
            .unwrap_or_else(|err| panic!("truncation to {t} bytes (k={k}) failed to open: {err}"));

        if k == 0 {
            // Header only (or header + a torn first record): no study yet.
            let _ = storage
                .study_config(StudyId::new(0))
                .expect_err(&format!("truncation to {t} bytes should leave no study"));
            continue;
        }

        // (b) every complete record before the cut survived, exactly.
        let observed = canonical(&storage, StudyId::new(0));
        assert_eq!(
            observed,
            points[k - 1].state,
            "truncation to {t} bytes: recovered state must equal the state after exactly {k} ops"
        );

        // (c) the reopened study can be appended to and replays cleanly.
        let appended = storage.create_trial(StudyId::new(0), None).unwrap();
        assert_eq!(
            appended.number.get(),
            points[k - 1].trials as u64,
            "the appended trial must take the next contiguous number"
        );
        drop(storage);

        let reopened = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
        let SyncPage { deltas, .. } = reopened.sync(StudyId::new(0), Cursor::BEGIN).unwrap();
        assert_eq!(
            deltas.len(),
            points[k - 1].trials + 1,
            "after append + reopen, the new trial must survive"
        );
        drop(reopened);
        // Reclaim space so the sweep does not accumulate hundreds of files.
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(work.join(&format!("s{t}.jsonl.lock")));
        checked += 1;
    }
    assert!(
        checked > 50,
        "the sweep must actually exercise many offsets; ran {checked}"
    );
}

// =========================================================================
// the malformed-file cases the sweep does not reach
// =========================================================================

#[test]
fn an_empty_file_becomes_a_fresh_journal() {
    let dir = TempDir::new("empty");
    let path = dir.join("study.jsonl");
    fs::write(&path, b"").unwrap();

    // A zero-byte file is exactly what a worker that died between `create(2)`
    // and its first `write(2)` leaves. Opening initialises it as a new journal.
    let storage = JournalStorage::try_new(&path).unwrap();
    let _ = storage
        .study_config(StudyId::new(0))
        .expect_err("no study yet");
    let study = storage.create_study(StudyConfig::new("fresh")).unwrap();
    assert_eq!(storage.create_trial(study, None).unwrap().number.get(), 0);
}

#[test]
fn a_header_only_file_opens_to_an_empty_journal() {
    let dir = TempDir::new("header-only");
    let path = dir.join("study.jsonl");
    // Opening then dropping a fresh journal leaves exactly a header line.
    drop(JournalStorage::try_new(&path).unwrap());
    assert_eq!(
        fs::read_to_string(&path).unwrap().lines().count(),
        2,
        "a fresh v6 journal is a header and bounded empty head"
    );

    let resumed = JournalStorage::try_new(&path).unwrap();
    let _ = resumed
        .study_config(StudyId::new(0))
        .expect_err("no study yet");
    let study = resumed.create_study(StudyConfig::new("later")).unwrap();
    assert_eq!(resumed.create_trial(study, None).unwrap().number.get(), 0);
}

#[test]
fn a_partial_header_is_a_clean_error() {
    let dir = TempDir::new("partial-header");
    let path = dir.join("study.jsonl");
    // A header line cut off before its newline — a crash during the very first
    // write. This is what truncating below the header length looks like.
    fs::write(&path, br#"{"record":"header","format":1,"atune":"0.1"#).unwrap();
    let err = JournalStorage::try_new(&path).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("missing or incomplete"),
        "a partial header must be a clean, descriptive error, got: {msg}"
    );
}

#[test]
fn a_newer_format_version_is_a_clean_error_not_a_panic() {
    let dir = TempDir::new("newer");
    let path = dir.join("study.jsonl");
    fs::write(
        &path,
        b"{\"record\":\"header\",\"format\":999,\"atune\":\"99.0.0\",\"created_at_millis\":0,\"created_by\":0}\n",
    )
    .unwrap();
    let err = JournalStorage::try_new(&path).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("newer atune") && msg.contains("999"),
        "a newer format version must be refused with a clear message, got: {msg}"
    );
}

#[test]
fn garbage_bytes_in_the_middle_are_a_clean_error_not_a_panic() {
    let dir = TempDir::new("garbage-mid");
    let ref_dir = TempDir::new("garbage-ref");
    let (reference, _header_len, points) = build_reference(&ref_dir);
    let full = fs::read(&reference).unwrap();

    // Splice a complete-but-invalid line into the middle of the file, right at
    // a record boundary a few ops in. A newline-terminated non-record is *not*
    // the torn-final-record case: it is corruption in already-durable history,
    // and replay must refuse it rather than guess.
    let cut = usize::try_from(points[3].len).unwrap();
    let mut corrupted = Vec::new();
    corrupted.extend_from_slice(&full[..cut]);
    corrupted.extend_from_slice(b"this is not a journal record\n");
    corrupted.extend_from_slice(&full[cut..]);

    let path = dir.join("study.jsonl");
    fs::write(&path, &corrupted).unwrap();

    let err = JournalStorage::try_new(&path).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("bad record") || msg.contains("gap or a repeat"),
        "mid-file garbage must be a clean error, got: {msg}"
    );
    // And it never touched the good file it was copied from.
    JournalStorage::try_new(&reference).unwrap();
}

#[test]
fn a_sequence_gap_deep_in_the_file_is_a_clean_error() {
    // A record whose sequence number is wrong (a duplicate or a skip) is
    // corruption the sweep cannot produce — the sweep only ever *removes*
    // trailing bytes. Splicing one in proves replay validates the chain.
    let dir = TempDir::new("gap");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("g")).unwrap();
    storage.create_trial(study, None).unwrap();
    drop(storage);

    // Append a record that skips ahead in the sequence.
    let mut bytes = journal_support::legacy_bytes(&path);
    bytes.extend_from_slice(
        b"{\"record\":\"op\",\"seq\":99,\"worker\":0,\"at_millis\":0,\"op\":{\"kind\":\"heartbeat\",\"trial\":0,\"at_millis\":0}}\n",
    );
    fs::write(&path, &bytes).unwrap();

    let err = JournalStorage::try_new(&path).unwrap_err();
    assert!(err.to_string().contains("gap or a repeat"), "{err}");
}

#[test]
fn replay_rejects_a_transition_whose_from_is_not_current() {
    let dir = TempDir::new("semantic-transition-from");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("semantic")).unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    storage
        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();
    drop(storage);

    rewrite_log(&path, |lines| {
        let transition = lines
            .iter_mut()
            .find(|line| line["op"]["kind"] == "transition")
            .unwrap();
        transition["op"]["from"] = Value::String("Complete".to_owned());
    });

    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "from");
}

#[test]
fn replay_rejects_a_lifecycle_claim_whose_from_is_not_current() {
    let dir = TempDir::new("semantic-claim-from");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("semantic")).unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("reservation should fit"),
    };
    lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            2_000,
        ))
        .unwrap();
    drop(storage);

    rewrite_log(&path, |lines| {
        let claim = lines
            .iter_mut()
            .find(|line| line["op"]["kind"] == "lifecycle-claim")
            .unwrap();
        claim["op"]["from"] = Value::String("Running".to_owned());
    });

    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "claim applied to non-claimable");
}

#[test]
fn replay_rejects_an_illegal_transition_even_when_from_is_current() {
    let dir = TempDir::new("semantic-transition-illegal");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("semantic")).unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    storage
        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();
    drop(storage);

    rewrite_log(&path, |lines| {
        let transition = lines
            .iter_mut()
            .find(|line| line["op"]["kind"] == "transition")
            .unwrap();
        transition["op"]["to"] = Value::String("Complete".to_owned());
    });

    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "illegal");
}

#[test]
fn replay_rejects_set_values_with_the_wrong_study_arity() {
    let dir = TempDir::new("semantic-values-arity");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage
        .create_study(
            StudyConfig::new("semantic")
                .with_directions([Direction::Minimize, Direction::Maximize])
                .unwrap(),
        )
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    storage.set_values(trial.id, &[0.25, 0.75]).unwrap();
    drop(storage);

    rewrite_log(&path, |lines| {
        let values = lines
            .iter_mut()
            .find(|line| line["op"]["kind"] == "set-values")
            .unwrap();
        values["op"]["values"] = serde_json::json!([0.25]);
    });

    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "set-values");
}

#[test]
fn replay_rejects_put_state_with_a_missing_owner_for_each_scope_kind() {
    let cases = vec![
        ("study", Scope::Study(StudyId::new(99))),
        ("sampler", Scope::Sampler(StudyId::new(99))),
        ("scheduler", Scope::Scheduler(StudyId::new(99))),
        (
            "named",
            Scope::Named(StudyId::new(99), "arbitrary".to_owned()),
        ),
        ("trial", Scope::Trial(TrialId::new(99))),
    ];

    for (tag, forged_scope) in cases {
        let dir = TempDir::new(&format!("semantic-state-{tag}"));
        let path = dir.join("study.jsonl");
        let clock = Arc::new(ManualClock::new(1_000));
        let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
        let study = storage.create_study(StudyConfig::new("semantic")).unwrap();
        let trial = storage.create_trial(study, None).unwrap();
        let valid_scope = match &forged_scope {
            Scope::Study(_) => Scope::Study(study),
            Scope::Sampler(_) => Scope::Sampler(study),
            Scope::Scheduler(_) => Scope::Scheduler(study),
            Scope::Named(_, name) => Scope::Named(study, name.clone()),
            Scope::Trial(_) => Scope::Trial(trial.id),
        };
        storage
            .put_state(
                valid_scope,
                StateBlob::new("semantic", 1, serde_json::json!({"tag": tag})),
            )
            .unwrap();
        drop(storage);

        rewrite_log(&path, |lines| {
            let state = lines
                .iter_mut()
                .find(|line| line["op"]["kind"] == "put-state")
                .unwrap();
            state["op"]["scope"] = serde_json::to_value(&forged_scope).unwrap();
        });

        let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
        assert_replay_corruption(error, "state scope");
    }
}

#[test]
fn replay_preserves_arbitrary_named_state_keys() {
    let dir = TempDir::new("semantic-state-named");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("semantic")).unwrap();
    let scope = Scope::Named(study, "not-a-reserved-prefix".to_owned());
    let blob = StateBlob::new("semantic", 7, serde_json::json!({"ok": true}));
    storage.put_state(scope.clone(), blob.clone()).unwrap();
    drop(storage);

    let reopened = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    assert_eq!(reopened.get_state(&scope).unwrap(), Some(blob));
}

#[test]
fn snapshot_reconstruction_rejects_wrong_final_value_arity() {
    let dir = TempDir::new("semantic-snapshot-values");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage
        .create_study(
            StudyConfig::new("semantic")
                .with_directions([Direction::Minimize, Direction::Maximize])
                .unwrap(),
        )
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    storage.set_values(trial.id, &[0.25, 0.75]).unwrap();
    storage.snapshot().unwrap();
    drop(storage);

    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["state"]["trials"][0]["trial"]["values"] = serde_json::json!([0.25]);
    });

    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "final value");
}

#[test]
fn snapshot_reconstruction_rejects_foreign_trial_ownership() {
    let dir = TempDir::new("semantic-snapshot-owner");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("semantic")).unwrap();
    storage.create_trial(study, None).unwrap();
    storage.snapshot().unwrap();
    drop(storage);

    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["state"]["trials"][0]["study"] = serde_json::json!(99);
    });

    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "study");
}

#[test]
fn snapshot_reconstruction_rejects_state_with_a_missing_owner() {
    let dir = TempDir::new("semantic-snapshot-state-owner");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("semantic")).unwrap();
    storage
        .put_state(
            Scope::Study(study),
            StateBlob::new("semantic", 1, serde_json::json!({"ok": true})),
        )
        .unwrap();
    storage.snapshot().unwrap();
    drop(storage);

    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["state"]["states"][0][0] = serde_json::json!({"Study": 99});
    });

    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "state scope");
}

#[test]
fn snapshot_reconstruction_rejects_running_managed_trial_without_owner() {
    let dir = TempDir::new("semantic-snapshot-running-owner");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("semantic")).unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation must fit"),
    };
    let worker = WorkerId::new(7);
    lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            worker,
            1_000,
        ))
        .unwrap();
    storage.snapshot().unwrap();
    drop(storage);

    let control = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let observation = control
        .trial_lifecycle()
        .unwrap()
        .observe(reservation.trial_id())
        .unwrap();
    assert_eq!(observation.state(), TrialState::Running);
    assert_eq!(observation.owner(), Some(worker));
    drop(control);

    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["state"]["lifecycle"][0]["owner"] = Value::Null;
    });

    let result = JournalStorage::try_new_with_options(&path, options(&clock));
    match result {
        Err(error) => assert_replay_corruption(error, "Running trial"),
        Ok(_) => panic!("snapshot accepted a managed Running trial without an owner"),
    }
}

#[test]
fn snapshot_reconstruction_preserves_unmanaged_running_and_ownerless_managed_states() {
    let dir = TempDir::new("semantic-snapshot-ownerless-states");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("semantic")).unwrap();
    let legacy_running = storage.create_trial(study, None).unwrap();
    assert!(
        storage
            .try_transition(legacy_running.id, TrialState::Waiting, TrialState::Running,)
            .unwrap()
    );

    let lifecycle = storage.trial_lifecycle().unwrap();
    let reserve = |lifecycle: &dyn TrialLifecycleStorage| match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation must fit"),
    };
    let waiting = reserve(lifecycle);
    let paused = reserve(lifecycle);
    let paused_token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(paused),
            WorkerId::new(8),
            1_000,
        ))
        .unwrap();
    lifecycle
        .fenced_mutate(FencedMutationRequest::new(
            paused_token,
            FencedMutation::Pause,
        ))
        .unwrap();
    let terminal = reserve(lifecycle);
    let terminal_token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(terminal),
            WorkerId::new(9),
            1_000,
        ))
        .unwrap();
    lifecycle
        .terminal(TerminalRequest::new(
            terminal_token,
            TerminalOutcome::Failed("fixture".to_owned()),
        ))
        .unwrap();
    storage.snapshot().unwrap();
    drop(storage);

    let reopened = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let lifecycle = reopened.trial_lifecycle().unwrap();
    assert_eq!(
        lifecycle.observe(waiting.trial_id()).unwrap().state(),
        TrialState::Waiting
    );
    let paused_observation = lifecycle.observe(paused.trial_id()).unwrap();
    assert_eq!(paused_observation.state(), TrialState::Paused);
    assert_eq!(paused_observation.owner(), None);
    let terminal_observation = lifecycle.observe(terminal.trial_id()).unwrap();
    assert_eq!(terminal_observation.state(), TrialState::Failed);
    assert_eq!(terminal_observation.owner(), None);
    assert_eq!(
        reopened.get_trial(legacy_running.id).unwrap().state,
        TrialState::Running
    );
}

#[test]
fn legacy_snapshot_without_lifecycle_field_preserves_running_trial() {
    let dir = TempDir::new("legacy-snapshot-no-lifecycle-field");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("legacy")).unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    assert!(
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running,)
            .unwrap()
    );
    storage.snapshot().unwrap();
    drop(storage);

    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["format"] = serde_json::json!(3);
        assert!(
            snapshot["state"]
                .as_object_mut()
                .unwrap()
                .remove("lifecycle")
                .is_some()
        );
    });
    let snapshot: Value = serde_json::from_slice(&fs::read(&snapshot_path).unwrap()).unwrap();
    assert_eq!(snapshot["format"], 3);
    assert!(snapshot["state"].get("lifecycle").is_none());

    let reopened = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    assert_eq!(
        reopened.get_trial(trial.id).unwrap().state,
        TrialState::Running
    );
}

#[test]
fn journal_persists_study_and_trial_user_attrs_through_snapshot_replay() {
    let dir = TempDir::new("user-attrs-replay");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("attrs")).unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    storage
        .set_study_user_attr(study, "dataset", serde_json::json!({"sha": "abc"}))
        .unwrap();
    storage
        .set_trial_user_attr(trial.id, "metrics", serde_json::json!([1, null, "x"]))
        .unwrap();
    storage.snapshot().unwrap();
    storage
        .set_study_user_attr(study, "dataset", serde_json::json!({"sha": "def"}))
        .unwrap();
    storage
        .set_trial_user_attr(trial.id, "metrics", serde_json::json!([2, false]))
        .unwrap();
    assert!(fs::read_to_string(&path).unwrap().contains("\"format\":7"));
    drop(storage);

    let reopened = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    assert_eq!(
        reopened.study_user_attrs(study).unwrap().get("dataset"),
        Some(&serde_json::json!({"sha": "def"}))
    );
    assert_eq!(
        reopened
            .get_trial(trial.id)
            .unwrap()
            .user_attrs
            .get("metrics"),
        Some(&serde_json::json!([2, false]))
    );
}

#[test]
fn journal_rejects_reserved_user_attr_keys() {
    let dir = TempDir::new("user-attrs-reserved");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("attrs")).unwrap();
    let trial = storage.create_trial(study, None).unwrap();

    assert!(matches!(
        storage.set_study_user_attr(study, "atune:study_id", serde_json::json!(1)),
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        storage.set_trial_user_attr(trial.id, "atune:trial_id", serde_json::json!(1)),
        Err(Error::Conflict(_))
    ));
}

#[test]
fn lifecycle_fenced_user_attrs_replay_through_the_journal() {
    let dir = TempDir::new("user-attrs-fenced");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let study = storage.create_study(StudyConfig::new("attrs")).unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("reservation should fit"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            2_000,
        ))
        .unwrap();
    assert!(matches!(
        lifecycle.fenced_mutate(FencedMutationRequest::new(
            token,
            FencedMutation::SetUserAttr {
                key: "atune:owner".to_owned(),
                value: serde_json::json!(true),
            },
        )),
        Err(Error::Conflict(_))
    ));
    lifecycle
        .fenced_mutate(FencedMutationRequest::new(
            token,
            FencedMutation::SetUserAttr {
                key: "owner".to_owned(),
                value: serde_json::json!({"worker": 1}),
            },
        ))
        .unwrap();
    drop(storage);

    let reopened = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    let trial = reopened.get_trial(token.trial_id()).unwrap();
    assert_eq!(
        trial.user_attrs.get("owner"),
        Some(&serde_json::json!({"worker": 1}))
    );
}

// =========================================================================
// a real kill -9
// =========================================================================

/// Child entrypoint (re-executed by [`a_real_sigkill_child_leaves_a_recoverable_journal`]).
///
/// When invoked without the coordinating environment variable — i.e. as a
/// normal test in the suite — it returns immediately and does nothing.
#[test]
fn kill9_worker_child() {
    let Ok(path) = env::var("ATUNE_JOURNAL_KILL9_PATH") else {
        return;
    };
    let marker = env::var("ATUNE_JOURNAL_KILL9_MARKER").unwrap();
    let grace: u64 = env::var("ATUNE_JOURNAL_KILL9_GRACE")
        .unwrap()
        .parse()
        .unwrap();
    write_until_killed(&path, &marker, grace);
}

/// Opens the journal and completes trials until the parent's SIGKILL lands.
#[expect(
    clippy::expect_used,
    reason = "a re-executed test child aborts loudly on any journal failure"
)]
fn write_until_killed(path: &str, marker: &str, grace: u64) -> ! {
    let options = JournalOptions::new()
        .worker(WorkerId::new(1))
        .durability(Durability::Record)
        .lock_grace_millis(grace)
        .lock_timeout_millis(10_000)
        .snapshot_every(None);
    let storage =
        JournalStorage::try_new_with_options(path, options).expect("child opens the journal");
    let study = StudyId::new(0); // the parent created it before spawning us.

    let mut written = 0_u64;
    loop {
        let trial = storage.create_trial(study, None).expect("create").id;
        storage
            .try_transition(trial, TrialState::Waiting, TrialState::Running)
            .expect("run");
        storage
            .write_params(
                trial,
                &[ParamWrite {
                    name: "lr".to_owned(),
                    distribution: Distribution::try_new_with_float(0.0, 1.0).unwrap(),
                    value: ParamValue::F64(0.5),
                }],
            )
            .expect("params");
        storage.set_values(trial, &[0.5]).expect("values");
        storage
            .try_transition(trial, TrialState::Running, TrialState::Complete)
            .expect("complete");
        written += 1;
        if written == 1 {
            // Tell the parent we are alive and have produced at least one
            // recoverable trial.
            fs::write(marker, b"alive").expect("marker");
        }
        // A short pause keeps the file from ballooning and widens the window in
        // which the kill can land between records as well as during one.
        thread::sleep(Duration::from_millis(2));
    }
}

#[test]
#[cfg(unix)]
fn a_real_sigkill_child_leaves_a_recoverable_journal() {
    const GRACE_MILLIS: u64 = 300;

    let dir = TempDir::new("kill9");
    let path = dir.join("study.jsonl");
    let marker = dir.join("child-alive");

    // The parent creates the study, then hands the file to a child worker.
    {
        let parent = JournalStorage::try_new_with_options(
            &path,
            JournalOptions::new()
                .worker(WorkerId::new(0))
                .durability(Durability::Record)
                .snapshot_every(None),
        )
        .unwrap();
        parent
            .create_study(StudyConfig::new("kill9").with_seed(1))
            .unwrap();
    }

    let exe = env::current_exe().expect("current exe");
    let mut child = Command::new(&exe)
        .args(["--exact", "kill9_worker_child", "--quiet"])
        .env("ATUNE_JOURNAL_KILL9_PATH", &path)
        .env("ATUNE_JOURNAL_KILL9_MARKER", &marker)
        .env("ATUNE_JOURNAL_KILL9_GRACE", GRACE_MILLIS.to_string())
        .stdout(Stdio::null())
        .spawn()
        .expect("spawn the worker child");

    // Wait until the child has produced at least one durable trial…
    let started = Instant::now();
    while !marker.exists() {
        if started.elapsed() > Duration::from_secs(20) {
            let _ = child.kill();
            panic!("the child never produced a trial");
        }
        thread::sleep(Duration::from_millis(5));
    }
    // …then let a handful more accumulate, and kill it dead mid-run.
    thread::sleep(Duration::from_millis(150));
    child.kill().expect("SIGKILL the child");
    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll the killed child") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            panic!("diagnostic timeout: SIGKILLed child did not exit");
        }
        thread::sleep(Duration::from_millis(5));
    };
    assert!(
        !status.success(),
        "a SIGKILLed worker does not exit cleanly"
    );

    // Wait past the lock grace period, so that if the child died holding the
    // append lease, the parent can complete its local unchanged-epoch proof.
    thread::sleep(Duration::from_millis(GRACE_MILLIS + 300));

    // The parent reopens with a matching (short) grace and recovers.
    let recovered = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new()
            .worker(WorkerId::new(0))
            .durability(Durability::Record)
            .lock_grace_millis(GRACE_MILLIS)
            .lock_timeout_millis(10_000)
            .snapshot_every(None),
    )
    .expect("the parent reopens the crashed journal");

    let study = StudyId::new(0);
    let SyncPage { mut deltas, .. } = recovered.sync(study, Cursor::BEGIN).unwrap();
    deltas.sort_by_key(|d| d.trial.number.get());
    let count = deltas.len();
    assert!(
        count >= 1,
        "at least the first trial must have survived the crash"
    );

    // Every surviving trial is a complete, well-formed replay: numbering is
    // contiguous from 0, and each individual record parsed (a torn final record
    // would have been discarded, never half-applied).
    for (i, delta) in deltas.iter().enumerate() {
        assert_eq!(
            delta.trial.number.get(),
            i as u64,
            "recovered trial numbers must be contiguous from 0"
        );
    }

    // The recovered study is writable, and the append replays cleanly.
    let appended = recovered.create_trial(study, None).unwrap();
    assert_eq!(appended.number.get(), count as u64);
    drop(recovered);

    let reopened = JournalStorage::try_new(&path).unwrap();
    let SyncPage { deltas: again, .. } = reopened.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(
        again.len(),
        count + 1,
        "the post-crash append must itself survive a reopen"
    );

    eprintln!("kill -9 recovery: {count} trials survived, then appended one more cleanly");
}

// =========================================================================
// a bare relative journal name
// =========================================================================

/// Child entrypoint (re-executed by
/// [`opening_a_bare_relative_name_sweeps_what_dead_generations_left`]): opens
/// the bare name it is given against the working directory its parent chose,
/// so this suite never changes its own process-wide working directory.
///
/// Run as a normal test, without the variable, it does nothing.
#[test]
fn relative_open_child() {
    let Ok(name) = env::var("ATUNE_JOURNAL_RELATIVE_NAME") else {
        return;
    };
    assert_eq!(
        Path::new(&name).parent(),
        Some(Path::new("")),
        "the child must open a bare name, whose parent is the empty path"
    );
    drop(JournalStorage::try_new(&name).unwrap());
}

/// A journal opened by a bare relative
/// name sweeps the working directory, where its dead generations' lease
/// sidecar and killed import's shadow sit, rather than the empty path
/// `Path::parent` gives the name.
#[test]
#[cfg(unix)]
fn opening_a_bare_relative_name_sweeps_what_dead_generations_left() {
    let dir = TempDir::new("relative-name-sweep");
    let path = dir.join("study.jsonl");
    drop(JournalStorage::try_new(&path).unwrap());
    // A heartbeat sidecar of a generation with no ticket or candidate.
    let orphan_sidecar = dir.join(&format!("study.jsonl.lock.lease-{}", u64::MAX - 17));
    fs::write(&orphan_sidecar, b"orphan").unwrap();
    let orphan_shadow = dir.join("study.jsonl.import-7");
    fs::create_dir(&orphan_shadow).unwrap();
    fs::write(orphan_shadow.join("journal.jsonl"), b"").unwrap();

    let output = Command::new(env::current_exe().unwrap())
        .args(["--exact", "relative_open_child", "--quiet"])
        .current_dir(dir.path())
        .env("ATUNE_JOURNAL_RELATIVE_NAME", "study.jsonl")
        .stdout(Stdio::null())
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "the child failed to open the bare name: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    for (orphan, what) in [
        (&orphan_sidecar, "lease sidecar"),
        (&orphan_shadow, "import shadow"),
    ] {
        assert!(
            fs::symlink_metadata(orphan)
                .is_err_and(|error| error.kind() == io::ErrorKind::NotFound),
            "opening by a bare relative name left the orphan {what}"
        );
    }
}

/// A value written to the journal must reopen **bit-for-bit** identical.
///
/// The write side is exact (ryu emits the shortest round-trippable decimal),
/// but `serde_json`'s default parser is a fast *approximate* one that can land
/// 1 ULP away — so without the `float_roundtrip` feature a study reopened by a
/// second handle replays subtly different floats than the writer holds in
/// memory. That silently breaks the "a resumed study IS the interrupted one"
/// guarantee and, worse, a history-dependent sampler (TPE) resumed from disk
/// diverges from a never-closed run. This pins the exactness so the feature
/// cannot be dropped unnoticed.
#[test]
fn reopened_floats_are_bit_for_bit_identical() {
    let dir = TempDir::new("float-exact");
    let path = dir.join("floats.jsonl");
    let clock = Arc::new(ManualClock::new(1_000));

    // A spread of awkward magnitudes, all within a comfortable finite range,
    // the kind a real objective produces: the decimal string of each is not
    // its own nearest double under an approximate parser. (Bit-exactness is a
    // property of the stored float, independent of the enclosing range, so a
    // single wide finite distribution is enough to accept them all.)
    let values: [f64; 8] = [
        -3.319_202_491_268_382_6,
        1.0 / 3.0,
        consts::PI,
        2.220_446_049_250_313e-6,
        -987_654.321_012_345_6,
        9.876_543_210_123_456e-5,
        123_456_789.987_654_32,
        0.1 + 0.2,
    ];

    let ids: Vec<_> = {
        let storage = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
        let study = storage
            .create_study(StudyConfig::new("floats").with_seed(1))
            .unwrap();
        values
            .iter()
            .map(|&v| {
                let rec = storage.create_trial(study, None).unwrap();
                let dist = Distribution::try_new_with_float(-1e9, 1e9).unwrap();
                storage
                    .write_params(
                        rec.id,
                        &[ParamWrite {
                            name: "x".to_owned(),
                            distribution: dist,
                            value: ParamValue::F64(v),
                        }],
                    )
                    .unwrap();
                storage
                    .try_transition(rec.id, TrialState::Waiting, TrialState::Running)
                    .unwrap();
                storage.report(rec.id, 0, &[v]).unwrap();
                storage.set_values(rec.id, &[v]).unwrap();
                storage
                    .try_transition(rec.id, TrialState::Running, TrialState::Complete)
                    .unwrap();
                (rec.id, v)
            })
            .collect()
    };

    // A genuinely fresh handle: replay from disk, nothing carried in memory.
    let reopened = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap();
    for (id, expected) in ids {
        let trial = reopened.get_trial(id).unwrap();
        let stored_param = match trial.params.get("x") {
            Some(ParamValue::F64(f)) => *f,
            other => panic!("param x should be an F64, got {other:?}"),
        };
        let stored_value = trial
            .values
            .as_ref()
            .and_then(|v| v.first().copied())
            .unwrap();
        let stored_report = trial
            .intermediates
            .first()
            .and_then(|report| report.values.first().copied())
            .unwrap();
        assert_eq!(
            stored_param.to_bits(),
            expected.to_bits(),
            "param drifted on reopen: {expected} -> {stored_param}"
        );
        assert_eq!(
            stored_value.to_bits(),
            expected.to_bits(),
            "objective value drifted on reopen"
        );
        assert_eq!(
            stored_report.to_bits(),
            expected.to_bits(),
            "intermediate value drifted on reopen"
        );
    }
}

// =========================================================================
// forged snapshots — the finalization outbox
// =========================================================================

/// Builds a snapshot-backed journal whose folded state carries one finalization
/// outbox, and returns the log and sidecar paths for forging.
///
/// The effect is a *replacement* rather than a resume, so the fixture needs no
/// second, paused trial to give the effect a legal target.
fn journal_with_an_outbox(
    dir: &TempDir,
    clock: &Arc<ManualClock>,
    directions: &[Direction],
    outcome: TerminalOutcome,
) -> (PathBuf, PathBuf) {
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");
    let storage = JournalStorage::try_new_with_options(&path, options(clock)).unwrap();
    let study = storage
        .create_study(
            StudyConfig::new("outbox")
                .with_directions(directions.to_vec())
                .unwrap(),
        )
        .unwrap();
    let life = storage.trial_lifecycle().unwrap();
    let ReservationOutcome::Created(reservation) = life
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    else {
        panic!("an unbudgeted reservation must be created");
    };
    let source = reservation.trial_id();
    let token = life
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(3),
            1_000,
        ))
        .unwrap();
    let intent = FinalizationIntent::new().with_effect(OutboxEffectIntent::new_with_replacement(
        1,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(source)),
    ));
    life.terminal_with_intent(TerminalRequest::new(token, outcome), intent)
        .unwrap();
    storage.snapshot().unwrap();
    drop(storage);
    (path, snapshot_path)
}

/// The default fixture: one single-objective study, one failed trial, one
/// outbox holding one outstanding replacement effect.
fn forged_outbox_case(tag: &str) -> (TempDir, Arc<ManualClock>, PathBuf, PathBuf) {
    let dir = TempDir::new(tag);
    let clock = Arc::new(ManualClock::new(1_000));
    let (path, snapshot_path) = journal_with_an_outbox(
        &dir,
        &clock,
        &[Direction::Minimize],
        TerminalOutcome::Failed("forged fixture".to_owned()),
    );
    (dir, clock, path, snapshot_path)
}

/// The outbox key names a trial the snapshot does not carry.
///
/// The log path refuses this in `apply_outbox_replacement`; before the snapshot
/// gained its own outbox validation, folding the same claim through the sidecar
/// accepted it, and `list_outbox` handed back a record finalizing a trial no
/// study reports.
#[test]
fn snapshot_reconstruction_rejects_an_outbox_for_an_unknown_trial() {
    let (_dir, clock, path, snapshot_path) = forged_outbox_case("semantic-outbox-trial");
    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["state"]["outboxes"][0]["key"]["trial"] = serde_json::json!(99);
    });
    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "unknown trial");
}

/// Two records for one trial and epoch collapse onto a single slot on restore,
/// so the later would silently replace the earlier.
#[test]
fn snapshot_reconstruction_rejects_a_repeated_outbox() {
    let (_dir, clock, path, snapshot_path) = forged_outbox_case("semantic-outbox-repeat");
    rewrite_snapshot(&snapshot_path, |snapshot| {
        let first = snapshot["state"]["outboxes"][0].clone();
        snapshot["state"]["outboxes"]
            .as_array_mut()
            .unwrap()
            .push(first);
    });
    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "repeats the outbox");
}

/// A completion naming an effect the intent never discovered.
#[test]
fn snapshot_reconstruction_rejects_an_outbox_completing_an_unknown_effect() {
    let (_dir, clock, path, snapshot_path) = forged_outbox_case("semantic-outbox-effect");
    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["state"]["outboxes"][0]["completed_effects"] = serde_json::json!([{
            "outbox": { "trial": 0, "worker": 3, "epoch": 1 },
            "effect": 7,
        }]);
    });
    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "unknown effect");
}

/// `Effects` is the phase that waits, and a done record can take no further
/// effects, so a finished record with an outstanding one is a state no writer
/// passed through.
#[test]
fn snapshot_reconstruction_rejects_a_done_outbox_with_an_outstanding_effect() {
    let (_dir, clock, path, snapshot_path) = forged_outbox_case("semantic-outbox-done");
    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["state"]["outboxes"][0]["phase"] = serde_json::json!("Done");
    });
    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "effect(s) complete");
}

/// A terminal outcome carries final values, and their arity is the study's
/// direction count — the same rule the trial record is already held to.
#[test]
fn snapshot_reconstruction_rejects_an_outbox_with_the_wrong_final_value_arity() {
    let dir = TempDir::new("semantic-outbox-values");
    let clock = Arc::new(ManualClock::new(1_000));
    let (path, snapshot_path) = journal_with_an_outbox(
        &dir,
        &clock,
        &[Direction::Minimize, Direction::Maximize],
        TerminalOutcome::Complete(vec![0.25, 0.75]),
    );
    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["state"]["outboxes"][0]["terminal"]["Complete"] = serde_json::json!([0.25]);
    });
    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "final value");
}

/// A replacement result whose parent outbox is not in the snapshot.
#[test]
fn snapshot_reconstruction_rejects_a_replacement_for_an_unknown_outbox() {
    let (_dir, clock, path, snapshot_path) = forged_outbox_case("semantic-replacement-outbox");
    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["state"]["replacement_effects"] = serde_json::json!([{
            "effect": {
                "outbox": { "trial": 0, "worker": 3, "epoch": 9 },
                "effect": 1,
            },
            "trial": 0,
        }]);
    });
    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "unknown outbox");
}

/// Reserving the replacement and marking its effect complete are one step, so a
/// recorded replacement whose effect is still outstanding is a torn half of it.
#[test]
fn snapshot_reconstruction_rejects_a_replacement_whose_effect_is_incomplete() {
    let (_dir, clock, path, snapshot_path) = forged_outbox_case("semantic-replacement-torn");
    rewrite_snapshot(&snapshot_path, |snapshot| {
        snapshot["state"]["replacement_effects"] = serde_json::json!([{
            "effect": {
                "outbox": { "trial": 0, "worker": 3, "epoch": 1 },
                "effect": 1,
            },
            "trial": 0,
        }]);
    });
    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, "not marked complete");
}

/// Opens the default outbox fixture after `edit` forges the state its
/// snapshot carries, and checks the open is refused as replay corruption
/// naming `detail`.
fn assert_forged_state_refused(tag: &str, edit: impl FnOnce(&mut Value), detail: &str) {
    let (_dir, clock, path, snapshot_path) = forged_outbox_case(tag);
    rewrite_snapshot(&snapshot_path, |snapshot| edit(&mut snapshot["state"]));
    let error = JournalStorage::try_new_with_options(&path, options(&clock)).unwrap_err();
    assert_replay_corruption(error, detail);
}

/// The default fixture's one outbox key, as its snapshot spells it.
fn fixture_outbox(epoch: u64) -> Value {
    serde_json::json!({ "trial": 0, "worker": 3, "epoch": epoch })
}

/// A completion or replacement key naming effect `effect` of the fixture's
/// outbox at `epoch`.
fn fixture_effect(epoch: u64, effect: u32) -> Value {
    serde_json::json!({ "outbox": fixture_outbox(epoch), "effect": effect })
}

#[test]
fn snapshot_reconstruction_rejects_a_study_identity_out_of_order() {
    assert_forged_state_refused(
        "semantic-study-identity",
        |state| state["studies"][0]["id"] = serde_json::json!(5),
        "replay-derived study#0",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_reserved_study_attribute_key() {
    assert_forged_state_refused(
        "semantic-study-attr",
        |state| state["studies"][0]["user_attrs"] = serde_json::json!({ "atune:forged": 1 }),
        "study user attribute key",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_study_next_number_its_trials_do_not_derive() {
    assert_forged_state_refused(
        "semantic-study-next-number",
        |state| state["studies"][0]["next_number"] = serde_json::json!(5),
        "derives next trial number 1, recorded 5",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_next_study_identity_the_studies_do_not_derive() {
    assert_forged_state_refused(
        "semantic-next-study",
        |state| state["next_study"] = serde_json::json!(3),
        "next study identity 3 does not match 1",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_trial_identity_out_of_order() {
    assert_forged_state_refused(
        "semantic-trial-identity",
        |state| state["trials"][0]["id"] = serde_json::json!(4),
        "replay-derived trial#0",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_trial_entry_holding_another_record() {
    assert_forged_state_refused(
        "semantic-trial-record-identity",
        |state| state["trials"][0]["trial"]["id"] = serde_json::json!(4),
        "contains record identity",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_trial_entry_and_record_naming_different_owners() {
    assert_forged_state_refused(
        "semantic-trial-record-owner",
        |state| state["trials"][0]["trial"]["study"] = serde_json::json!(4),
        "but record owner",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_trial_of_an_unknown_study() {
    assert_forged_state_refused(
        "semantic-trial-unknown-study",
        |state| {
            state["trials"][0]["study"] = serde_json::json!(9);
            state["trials"][0]["trial"]["study"] = serde_json::json!(9);
        },
        "belongs to unknown study",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_reserved_trial_attribute_key() {
    assert_forged_state_refused(
        "semantic-trial-attr",
        |state| {
            state["trials"][0]["trial"]["user_attrs"] = serde_json::json!({ "atune:forged": 1 });
        },
        "trial user attribute key",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_trial_sequence_beyond_its_study() {
    assert_forged_state_refused(
        "semantic-trial-seq",
        |state| state["trials"][0]["seq"] = serde_json::json!(1_000_000),
        "beyond study sequence",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_next_trial_identity_the_trials_do_not_derive() {
    assert_forged_state_refused(
        "semantic-next-trial",
        |state| state["next_trial"] = serde_json::json!(3),
        "next trial identity 3 does not match 1",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_study_listing_a_trial_twice() {
    assert_forged_state_refused(
        "semantic-listing-repeat",
        |state| {
            state["studies"][0]["trials"] = serde_json::json!([0, 0]);
            state["studies"][0]["next_number"] = serde_json::json!(2);
        },
        "repeats trial",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_study_listing_a_missing_trial() {
    assert_forged_state_refused(
        "semantic-listing-missing",
        |state| {
            state["studies"][0]["trials"] = serde_json::json!([0, 7]);
            state["studies"][0]["next_number"] = serde_json::json!(2);
        },
        "references missing trial",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_misnumbered_trial() {
    assert_forged_state_refused(
        "semantic-listing-number",
        |state| state["trials"][0]["trial"]["number"] = serde_json::json!(3),
        "foreign or misnumbered trial",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_trial_its_study_does_not_list() {
    assert_forged_state_refused(
        "semantic-listing-absent",
        |state| {
            state["studies"][0]["trials"] = serde_json::json!([]);
            state["studies"][0]["next_number"] = serde_json::json!(0);
        },
        "is not listed by owning study",
    );
}

#[test]
fn snapshot_reconstruction_rejects_state_for_an_unknown_trial() {
    assert_forged_state_refused(
        "semantic-state-trial",
        |state| {
            let blob = serde_json::json!({ "kind": "forged", "version": 1, "data": {} });
            state["states"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!([{ "Trial": 9 }, blob]));
        },
        "references unknown trial",
    );
}

#[test]
fn snapshot_reconstruction_rejects_an_unreadable_finalization_claim() {
    assert_forged_state_refused(
        "semantic-state-finalization",
        |state| {
            let blob = serde_json::json!({ "kind": "forged", "version": 1, "data": {} });
            state["states"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!([{ "Named": [0, "atune.finalization"] }, blob]));
        },
        "finalization claim state",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_lifecycle_entry_without_its_marker() {
    assert_forged_state_refused(
        "semantic-lifecycle-marker",
        |state| state["lifecycle"][0]["managed"] = serde_json::json!(false),
        "missing its managed marker",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_lifecycle_entry_for_an_unknown_trial() {
    assert_forged_state_refused(
        "semantic-lifecycle-trial",
        |state| state["lifecycle"][0]["trial"] = serde_json::json!(9),
        "lifecycle entry references unknown trial",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_lifecycle_owner_the_trial_never_recorded() {
    assert_forged_state_refused(
        "semantic-lifecycle-owner",
        |state| state["lifecycle"][0]["owner"] = serde_json::json!(8),
        "disagrees with trial worker provenance",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_repeated_lifecycle_entry() {
    assert_forged_state_refused(
        "semantic-lifecycle-repeat",
        |state| {
            let first = state["lifecycle"][0].clone();
            state["lifecycle"].as_array_mut().unwrap().push(first);
        },
        "repeats lifecycle entry",
    );
}

#[test]
fn snapshot_reconstruction_rejects_an_outbox_for_an_unmanaged_trial() {
    assert_forged_state_refused(
        "semantic-outbox-unmanaged",
        |state| state["lifecycle"] = serde_json::json!([]),
        "carries no lifecycle entry",
    );
}

#[test]
fn snapshot_reconstruction_rejects_an_outbox_repeating_an_effect_id() {
    assert_forged_state_refused(
        "semantic-outbox-effect-id",
        |state| {
            let effects = state["outboxes"][0]["intent"]["effects"]
                .as_array_mut()
                .unwrap();
            let first = effects[0].clone();
            effects.push(first);
        },
        "repeats effect id 1",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_resume_of_an_unknown_trial() {
    assert_forged_state_refused(
        "semantic-outbox-resume-unknown",
        |state| {
            state["outboxes"][0]["intent"]["effects"][0]["effect"] =
                serde_json::json!({ "Resume": { "trial": 9 } });
        },
        "resumes unknown trial",
    );
}

/// A second study with one trial is forged beside the fixture's, so the
/// fixture's outbox can name a trial of another study.
#[test]
fn snapshot_reconstruction_rejects_a_resume_of_another_studys_trial() {
    assert_forged_state_refused(
        "semantic-outbox-resume-foreign",
        |state| {
            let mut study = state["studies"][0].clone();
            study["id"] = serde_json::json!(1);
            study["trials"] = serde_json::json!([1]);
            state["studies"].as_array_mut().unwrap().push(study);
            let mut trial = state["trials"][0].clone();
            trial["id"] = serde_json::json!(1);
            trial["study"] = serde_json::json!(1);
            trial["trial"]["id"] = serde_json::json!(1);
            trial["trial"]["study"] = serde_json::json!(1);
            state["trials"].as_array_mut().unwrap().push(trial);
            state["next_study"] = serde_json::json!(2);
            state["next_trial"] = serde_json::json!(2);
            state["outboxes"][0]["intent"]["effects"][0]["effect"] =
                serde_json::json!({ "Resume": { "trial": 1 } });
        },
        "which is in another study",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_replacement_retrying_another_trial() {
    assert_forged_state_refused(
        "semantic-outbox-retry-source",
        |state| {
            state["outboxes"][0]["intent"]["effects"][0]["effect"]["CreateReplacement"]["retry_of"] =
                serde_json::json!(9);
        },
        "retries a trial other than its source",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_completion_of_another_outboxs_effect() {
    assert_forged_state_refused(
        "semantic-outbox-foreign-completion",
        |state| {
            state["outboxes"][0]["completed_effects"] = serde_json::json!([fixture_effect(2, 1)]);
        },
        "completes an effect belonging to another outbox",
    );
}

#[test]
fn snapshot_reconstruction_rejects_an_effect_completed_twice() {
    assert_forged_state_refused(
        "semantic-outbox-completed-twice",
        |state| {
            state["outboxes"][0]["completed_effects"] =
                serde_json::json!([fixture_effect(1, 1), fixture_effect(1, 1)]);
        },
        "completes effect 1 twice",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_replacement_reserving_an_unknown_trial() {
    assert_forged_state_refused(
        "semantic-replacement-trial",
        |state| {
            state["replacement_effects"] =
                serde_json::json!([{ "effect": fixture_effect(1, 1), "trial": 9 }]);
        },
        "reserves unknown trial",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_repeated_replacement() {
    assert_forged_state_refused(
        "semantic-replacement-repeat",
        |state| {
            state["outboxes"][0]["completed_effects"] = serde_json::json!([fixture_effect(1, 1)]);
            let entry = serde_json::json!({ "effect": fixture_effect(1, 1), "trial": 0 });
            state["replacement_effects"] = serde_json::json!([entry.clone(), entry]);
        },
        "repeats replacement effect 1",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_replacement_for_an_unknown_effect() {
    assert_forged_state_refused(
        "semantic-replacement-effect",
        |state| {
            state["replacement_effects"] =
                serde_json::json!([{ "effect": fixture_effect(1, 5), "trial": 0 }]);
        },
        "references unknown effect 5",
    );
}

#[test]
fn snapshot_reconstruction_rejects_a_replacement_recorded_for_a_resume() {
    assert_forged_state_refused(
        "semantic-replacement-kind",
        |state| {
            state["outboxes"][0]["intent"]["effects"][0]["effect"] =
                serde_json::json!({ "Resume": { "trial": 0 } });
            state["replacement_effects"] =
                serde_json::json!([{ "effect": fixture_effect(1, 1), "trial": 0 }]);
        },
        "is not a replacement",
    );
}

/// Another effect of the same outbox being complete does not complete this
/// one.
#[test]
fn snapshot_reconstruction_rejects_a_replacement_whose_sibling_effect_is_the_complete_one() {
    assert_forged_state_refused(
        "semantic-replacement-sibling",
        |state| {
            let effects = state["outboxes"][0]["intent"]["effects"]
                .as_array_mut()
                .unwrap();
            let mut sibling = effects[0].clone();
            sibling["id"] = serde_json::json!(2);
            effects.push(sibling);
            state["outboxes"][0]["completed_effects"] = serde_json::json!([fixture_effect(1, 2)]);
            state["replacement_effects"] =
                serde_json::json!([{ "effect": fixture_effect(1, 1), "trial": 0 }]);
        },
        "is not marked complete",
    );
}
