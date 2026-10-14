//! Read-only observer regressions.

#![cfg(feature = "system")]
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "integration-test fixtures use direct assertions"
)]

#[path = "support/journal.rs"]
mod journal_support;

use atune_core::error::Error;
use atune_core::id::{StudyId, WorkerId};
use atune_core::storage::{
    FinalizationIntent, JournalOptions, JournalStorage, OutboxAdvanceRequest, OutboxEffectIntent,
    OutboxEffectKey, OutboxKey, OutboxPhase, ReplacementOutcome, ReplacementSpec,
    ReservationOutcome, ReserveAndCreateRequest, SnapshotConsistency, StateBlob, Storage,
    TerminalOutcome, TerminalRequest, TrialOwnerToken,
};
use atune_core::study::{StudyConfig, StudyReader};
use atune_core::trial::TrialTemplate;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug)]
struct TempDir {
    path: std::path::PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "atune-observation-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock")
                .as_nanos()
        ));
        fs::create_dir_all(&path).expect("create temporary directory");
        Self { path }
    }

    fn path(&self) -> std::path::PathBuf {
        self.path.join("study.atj")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn writer(path: &Path) -> JournalStorage {
    JournalStorage::with_options(path, JournalOptions::new().snapshot_every(None))
        .expect("open journal")
}

#[test]
fn observer_retains_absolute_source_and_fixed_sidecar_provenance() {
    let dir = TempDir::new();
    let path = dir.path();
    let storage = Arc::new(writer(&path));
    let id = storage
        .create_study(StudyConfig::new("provenance"))
        .unwrap();
    let reader = StudyReader::new(storage, id).unwrap();
    let paths = reader
        .backing_paths()
        .expect("Journal has known provenance");
    assert!(paths.iter().all(|path| path.is_absolute()));
    assert!(paths.contains(&path));
    assert!(paths.contains(&dir.path.join("study.atj.lock")));
    assert!(paths.contains(&dir.path.join("study.atj.snapshot")));
    assert!(paths.contains(&dir.path.join("study.atj.d")));
    assert!(!dir.path.join("study.atj.lock").exists());
    assert!(!dir.path.join("study.atj.snapshot").exists());
}

fn terminal_with_intent(
    path: &Path,
    intent: FinalizationIntent,
) -> (JournalStorage, StudyId, TrialOwnerToken, OutboxKey) {
    let storage = writer(path);
    let study = storage
        .create_study(StudyConfig::new("observer"))
        .expect("create study");
    let lifecycle = storage.trial_lifecycle().expect("lifecycle capability");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .expect("reserve trial")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded budget cannot be exhausted"),
    };
    let token = lifecycle
        .claim(atune_core::storage::ClaimRequest::new(
            atune_core::storage::ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            1,
        ))
        .expect("claim trial");
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![1.0])),
            intent,
        )
        .expect("commit terminal intent");
    (storage, study, token, key)
}

fn directory_entries(path: &Path) -> Vec<std::ffi::OsString> {
    let mut entries: Vec<_> = fs::read_dir(path.parent().expect("journal parent"))
        .expect("read journal directory")
        .map(|entry| entry.expect("directory entry").file_name())
        .collect();
    entries.sort();
    entries
}

fn append_bytes(path: &Path, bytes: &[u8]) {
    let mut file = OpenOptions::new()
        .append(true)
        .open(path)
        .expect("open journal for fixture corruption");
    file.write_all(bytes).expect("append fixture bytes");
    file.sync_all().expect("sync fixture bytes");
}

fn duplicate_final_record(path: &Path) {
    let bytes = journal_support::virtual_bytes(path);
    assert!(bytes.ends_with(b"\n"), "journal records end with newlines");
    let end = bytes.len() - 1;
    let start = bytes[..end]
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |offset| offset + 1);
    assert!(start < end, "journal has a final record");
    journal_support::append_committed_payload(path, &bytes[start..]);
}

fn append_malformed_outbox_phase_record(path: &Path) {
    let bytes = journal_support::virtual_bytes(path);
    assert!(bytes.ends_with(b"\n"), "journal records end with newlines");
    let end = bytes.len() - 1;
    let start = bytes[..end]
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |offset| offset + 1);
    let mut record: serde_json::Value =
        serde_json::from_slice(&bytes[start..end]).expect("parse final journal record");
    assert_eq!(record["record"], "op");
    assert_eq!(record["op"]["kind"], "outbox-advance");
    let next_seq = record["seq"]
        .as_u64()
        .expect("journal sequence")
        .checked_add(1)
        .expect("journal sequence does not overflow");
    record["seq"] = serde_json::json!(next_seq);
    record["op"]["phase"] = serde_json::json!("Corrupt");
    let mut malformed = serde_json::to_vec(&record).expect("serialize malformed outbox record");
    malformed.push(b'\n');
    journal_support::append_committed_payload(path, &malformed);
}

#[test]
fn reader_exposes_pending_finalization_without_recovery_or_file_mutation() {
    let dir = TempDir::new();
    let path = dir.path();
    let (writer, study, token, key) = terminal_with_intent(&path, FinalizationIntent::default());
    drop(writer);

    let before = fs::read(&path).expect("read journal before observer");
    let before_entries = directory_entries(&path);

    let read_only = Arc::new(JournalStorage::open_read_only(&path).expect("open read-only"));
    let reader = StudyReader::new(read_only, study).expect("load observer");
    assert_eq!(reader.id(), study);
    assert_eq!(reader.config().name(), "observer");
    assert_eq!(reader.view().len(), 1);
    assert_eq!(reader.consistency(), SnapshotConsistency::Atomic);
    assert_eq!(reader.pending_finalizations().len(), 1);
    assert_eq!(reader.pending_finalizations()[0].key, key);
    assert_eq!(
        reader.pending_finalizations()[0].phase,
        OutboxPhase::Initial
    );
    assert_eq!(
        reader.pending_finalizations()[0].intent.effects,
        [] as [OutboxEffectIntent; 0]
    );
    assert_eq!(
        reader.pending_finalizations()[0].completed_effects,
        [] as [OutboxEffectKey; 0]
    );
    assert_eq!(key.trial_id(), token.trial_id());
    assert_eq!(
        fs::read(&path).expect("read journal after observer"),
        before
    );
    let after_entries = directory_entries(&path);
    assert_eq!(after_entries, before_entries);
}

#[test]
fn reader_exposes_partially_advanced_finalization_and_completed_effects() {
    let dir = TempDir::new();
    let path = dir.path();
    let first =
        OutboxEffectIntent::replacement(7, ReplacementSpec::new(TrialTemplate::default(), 1, None));
    let second =
        OutboxEffectIntent::replacement(8, ReplacementSpec::new(TrialTemplate::default(), 1, None));
    let (writer, study, _token, key) = terminal_with_intent(
        &path,
        FinalizationIntent::new()
            .with_effect(first)
            .with_effect(second),
    );
    let lifecycle = writer.trial_lifecycle().expect("lifecycle capability");
    let completed = OutboxEffectKey::new(key, 7);
    assert!(matches!(
        lifecycle.create_replacement(completed),
        Ok(ReplacementOutcome::Created(_))
    ));
    let sampler = StateBlob::new("sampler", 1, serde_json::json!({"generation": 2}));
    assert_eq!(
        lifecycle
            .advance_outbox(
                OutboxAdvanceRequest::new(key, OutboxPhase::Initial)
                    .with_sampler_state(sampler.clone()),
            )
            .expect("advance initial phase"),
        OutboxPhase::Sampler
    );
    drop(writer);

    let before = fs::read(&path).expect("read journal before observer");
    let before_entries = directory_entries(&path);
    let read_only = Arc::new(JournalStorage::open_read_only(&path).expect("open read-only"));
    let reader = StudyReader::new(read_only, study).expect("load observer");
    assert_eq!(reader.view().len(), 2);
    assert_eq!(reader.pending_finalizations().len(), 1);
    let pending = &reader.pending_finalizations()[0];
    assert_eq!(pending.key, key);
    assert_eq!(pending.phase, OutboxPhase::Sampler);
    assert_eq!(pending.completed_effects, vec![completed]);
    assert_eq!(pending.intent.sampler_state, Some(sampler));
    assert_eq!(
        pending
            .intent
            .effects
            .iter()
            .map(OutboxEffectIntent::id)
            .collect::<Vec<_>>(),
        vec![7, 8]
    );
    assert_eq!(
        fs::read(&path).expect("read journal after observer"),
        before
    );
    assert_eq!(directory_entries(&path), before_entries);
}

#[test]
fn reader_has_no_pending_finalizations_after_done_phase() {
    let dir = TempDir::new();
    let path = dir.path();
    let (writer, study, _token, key) = terminal_with_intent(&path, FinalizationIntent::default());
    let lifecycle = writer.trial_lifecycle().expect("lifecycle capability");
    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
        OutboxPhase::Effects,
    ] {
        assert_eq!(
            lifecycle
                .advance_outbox(OutboxAdvanceRequest::new(key, phase))
                .expect("advance outbox phase"),
            phase.next().expect("non-terminal phase has a successor")
        );
    }
    drop(writer);

    let read_only = Arc::new(JournalStorage::open_read_only(&path).expect("open read-only"));
    let reader = StudyReader::new(read_only, study).expect("load observer");
    assert_eq!(reader.pending_finalizations(), []);
}

#[test]
fn reader_observes_torn_tail_without_repairing_bytes() {
    let dir = TempDir::new();
    let path = dir.path();
    let (writer, study, _token, _key) = terminal_with_intent(&path, FinalizationIntent::default());
    drop(writer);

    let data_path = journal_support::tip_path(&path);
    append_bytes(&data_path, br#"{"record":"op""#);
    let before = fs::read(&data_path).expect("read data file with torn tail");
    assert!(!before.ends_with(b"\n"));
    let before_entries = directory_entries(&path);
    let read_only = Arc::new(JournalStorage::open_read_only(&path).expect("open read-only"));
    let mut reader = StudyReader::new(read_only, study).expect("load observer");
    assert_eq!(reader.view().len(), 1);
    assert_eq!(reader.pending_finalizations().len(), 1);
    reader.refresh().expect("refresh torn-tail observation");
    assert_eq!(reader.view().len(), 1);
    assert_eq!(
        fs::read(&data_path).expect("read data file after observer"),
        before
    );
    assert_eq!(directory_entries(&path), before_entries);
}

#[test]
fn reader_reports_semantic_corruption_without_rewriting_bytes() {
    let dir = TempDir::new();
    let path = dir.path();
    let (writer, study, _token, _key) = terminal_with_intent(&path, FinalizationIntent::default());
    drop(writer);

    let read_only = Arc::new(JournalStorage::open_read_only(&path).expect("open read-only"));
    let mut reader = StudyReader::new(read_only, study).expect("load baseline observer");
    duplicate_final_record(&path);
    let before = fs::read(&path).expect("read semantically corrupt journal");
    let before_entries = directory_entries(&path);
    let error = reader
        .refresh()
        .expect_err("semantic corruption must fail observation");
    assert!(matches!(
        error,
        Error::Storage(message) if message.contains("sequence")
    ));
    assert_eq!(reader.view().len(), 1);
    assert_eq!(
        fs::read(&path).expect("read journal after observer"),
        before
    );
    assert_eq!(directory_entries(&path), before_entries);
}

#[test]
fn reader_rejects_malformed_outbox_phase_without_rewriting_bytes() {
    let dir = TempDir::new();
    let path = dir.path();
    let (writer, study, _token, key) = terminal_with_intent(&path, FinalizationIntent::default());
    let lifecycle = writer.trial_lifecycle().expect("lifecycle capability");
    assert_eq!(
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Initial))
            .expect("advance initial phase"),
        OutboxPhase::Sampler
    );
    drop(writer);

    let read_only = Arc::new(JournalStorage::open_read_only(&path).expect("open read-only"));
    let mut reader = StudyReader::new(read_only, study).expect("load baseline observer");
    append_malformed_outbox_phase_record(&path);
    let before = fs::read(&path).expect("read journal with malformed outbox phase");
    let before_entries = directory_entries(&path);
    let error = reader
        .refresh()
        .expect_err("malformed outbox phase must fail observation");
    assert!(matches!(
        error,
        Error::Storage(message) if message.contains("Corrupt")
    ));
    assert_eq!(reader.view().len(), 1);
    assert_eq!(reader.pending_finalizations().len(), 1);
    assert_eq!(
        reader.pending_finalizations()[0].phase,
        OutboxPhase::Sampler
    );
    assert_eq!(
        fs::read(&path).expect("read journal after observer"),
        before
    );
    assert_eq!(directory_entries(&path), before_entries);
}

#[test]
fn reader_refreshes_after_active_writer_publishes_a_trial() {
    let dir = TempDir::new();
    let path = dir.path();
    let writer = writer(&path);
    let study = writer
        .create_study(StudyConfig::new("active-writer"))
        .expect("create study");
    let read_only = Arc::new(JournalStorage::open_read_only(&path).expect("open read-only"));
    let mut reader = StudyReader::new(read_only, study).expect("load observer");
    assert!(reader.view().all().next().is_none());
    let before_entries = directory_entries(&path);

    let trial = writer.create_trial(study, None).expect("create trial");
    let after_writer = fs::read(&path).expect("read journal after writer");
    reader.refresh().expect("refresh active-writer observation");
    assert_eq!(reader.view().len(), 1);
    assert_eq!(
        reader.view().all().next().expect("observed trial").id,
        trial.id
    );
    assert_eq!(
        fs::read(&path).expect("read journal after observer"),
        after_writer
    );
    assert_eq!(directory_entries(&path), before_entries);
}
