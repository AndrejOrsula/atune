#![allow(
    missing_docs,
    reason = "without the `system` feature this whole file compiles away, and the empty crate has \
              nothing to document"
)]
#![cfg(feature = "system")]
//! Byte-level goldens for a full study.
//!
//! Fixed public Storage/lifecycle operations with a [`ManualClock`] produce a
//! **byte-identical** journal every time. Background runtime renewal is not
//! part of this fixed schedule; it is covered by runtime integration tests.
//! This is the golden-trace
//! discipline used across the `shared Rust` ecosystem (`docs/concepts/determinism.md`:
//! *"golden tests replay full studies byte-for-byte"*), and it is what makes an
//! accidental change to the on-disk format impossible to land: any drift in the
//! record layout, the field order, the float spelling or the map ordering
//! changes the bytes, and this test goes red.
//!
//! # What is pinned, and what is normalised
//!
//! Everything a reader parses is pinned verbatim: every op record in sequence,
//! the JSON field order, the `NaN`/`Infinity` spellings, and the sorted-by-name
//! parameter maps. The volatile `atune` version string is compatibility-
//! normalised. Nothing else varies — the
//! writer data filename is normalized to the same width. The clock is manual,
//! the worker id is fixed, every timestamp is caller-controlled,
//! and no map is iterated in hash order.
//!
//! # Regenerating the golden
//!
//! The current golden lives at `tests/goldens/journal_full_study_v7.jsonl` and its `.d` data file
//! (format v7, immutable extents and a bounded head). When a **deliberate** format change
//! lands (which requires a `FORMAT_VERSION` bump), or a
//! deliberate change alters the valid operation schedule without
//! changing the format, regenerate it with:
//!
//! ```text
//! ATUNE_BLESS_JOURNAL_GOLDEN=1 cargo test -p atune_core --test journal_goldens
//! ```
//!
//! then read the diff to confirm the change is the one you intended before
//! committing the new golden. A regeneration is never automatic: without the
//! environment variable this test only ever *compares*.
//!
//! # Backward compatibility
//!
//! The previous-format goldens `tests/goldens/journal_full_study_v1.jsonl`
//! through `journal_full_study_v6.jsonl` (with its `.d` data file) and
//! `journal_policy_v6.jsonl` are **kept, unchanged**, as compatibility
//! fixtures: the compatibility tests replay them through this build to prove
//! older journals still open. The v4 golden is the same raw-CRUD trace with
//! the v4 header; lifecycle ops are covered by focused tests in the journal
//! module. A v7 journal that has never compacted differs from v6 only in its
//! header's format number; compaction's base record is covered by focused
//! tests in `journal_admission.rs` and the journal module.

#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    reason = "test helpers may panic, and one test drives a long linear study"
)]
#![allow(clippy::float_cmp, reason = "a test compares exact float constants")]

#[path = "support/journal.rs"]
mod journal_support;
mod support;

use atune_core::clock::{Clock, ManualClock};
use atune_core::id::{StudyId, WorkerId};
use atune_core::seed_protocol::SeedProtocol;
use atune_core::space::{Assignment, Distribution, ParamValue};
use atune_core::storage::{
    Durability, JournalOptions, JournalStorage, ParamWrite, Scope, StateBlob, Storage,
};
use atune_core::study::{Direction, StudyConfig};
use atune_core::trial::{TrialState, TrialTemplate};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use support::TempDir;

/// The placeholder the volatile `atune` version string is normalised to.
const VERSION_PLACEHOLDER: &str = "0.0.0";

/// The current committed golden, relative to the crate manifest.
fn golden_path() -> PathBuf {
    goldens_dir().join("journal_full_study_v7.jsonl")
}

/// The previous-format (v6) compatibility fixture, kept verbatim.
fn v6_golden_path() -> PathBuf {
    goldens_dir().join("journal_full_study_v6.jsonl")
}

/// The previous-format compatibility fixture, kept verbatim.
fn v1_golden_path() -> PathBuf {
    goldens_dir().join("journal_full_study_v1.jsonl")
}

/// The immediately previous-format compatibility fixture, kept verbatim.
fn v3_golden_path() -> PathBuf {
    goldens_dir().join("journal_full_study_v3.jsonl")
}

/// The immediately previous-format compatibility fixture, kept verbatim.
fn v4_golden_path() -> PathBuf {
    goldens_dir().join("journal_full_study_v4.jsonl")
}

/// The goldens directory.
fn goldens_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("goldens")
}

/// Drives a fixed, representative "full study" into the journal at `path`.
///
/// Exercises every op kind and every value shape that has a bespoke on-disk
/// encoding: multi-objective directions and metric names, all four parameter
/// kinds, a log-scaled distribution, an enqueued (templated) trial, a state
/// blob, and non-finite reported and final values. The clock is advanced at
/// deterministic points so the timestamp column is not constant.
fn build_full_study(path: &Path, clock: &Arc<ManualClock>) {
    let options = JournalOptions::new()
        .worker(WorkerId::new(0))
        .clock(Arc::clone(clock) as Arc<dyn Clock>)
        .durability(Durability::Record)
        // No automatic snapshots: the log is the sole artifact the golden pins.
        .snapshot_every(None);
    let storage = JournalStorage::try_new_with_options(path, options).unwrap();

    let cfg = StudyConfig::new("golden")
        .with_seed(0x00A7)
        .with_directions([Direction::Minimize, Direction::Maximize])
        .unwrap()
        .with_metric_names(["loss", "reward"])
        .unwrap();
    let study = storage.create_study(cfg).unwrap();
    storage
        .set_study_user_attr(study, "team", serde_json::json!("control"))
        .unwrap();

    // Trial 0 — the happy path, all four parameter kinds.
    let t0 = storage.create_trial(study, None).unwrap().id;
    storage
        .try_transition(t0, TrialState::Waiting, TrialState::Running)
        .unwrap();
    storage
        .write_params(
            t0,
            &[
                (
                    "lr".to_owned(),
                    Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
                    ParamValue::F64(0.01),
                ),
                (
                    "opt".to_owned(),
                    Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap(),
                    ParamValue::Cat(0),
                ),
                (
                    "layers".to_owned(),
                    Distribution::try_new_with_int(1, 8).unwrap(),
                    ParamValue::I64(4),
                ),
                (
                    "use_bn".to_owned(),
                    Distribution::new_with_boolean(),
                    ParamValue::Bool(true),
                ),
            ],
        )
        .unwrap();
    storage
        .set_trial_user_attr(
            t0,
            "dataset",
            serde_json::json!({"split": "train", "fold": 2}),
        )
        .unwrap();
    clock.advance(50);
    storage.heartbeat(t0, 1_000_050).unwrap();
    storage.report(t0, 1, &[0.9, 0.1]).unwrap();
    storage.report(t0, 2, &[0.5, 0.4]).unwrap();
    storage.set_values(t0, &[0.42, 0.58]).unwrap();
    storage
        .try_transition(t0, TrialState::Running, TrialState::Complete)
        .unwrap();

    // Trial 1 — pruned, adopting its last intermediate.
    clock.advance(1_000);
    let t1 = storage.create_trial(study, None).unwrap().id;
    storage
        .try_transition(t1, TrialState::Waiting, TrialState::Running)
        .unwrap();
    storage
        .write_params(
            t1,
            &[(
                "lr".to_owned(),
                Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
                ParamValue::F64(0.05),
            )],
        )
        .unwrap();
    storage.report(t1, 1, &[1.2, 0.05]).unwrap();
    storage
        .try_transition(t1, TrialState::Running, TrialState::Pruned)
        .unwrap();

    // Trial 2 — failed, error text recorded before the terminal transition.
    clock.advance(1_000);
    let t2 = storage.create_trial(study, None).unwrap().id;
    storage
        .try_transition(t2, TrialState::Waiting, TrialState::Running)
        .unwrap();
    storage
        .set_error(t2, "objective panicked: NaN loss at step 3")
        .unwrap();
    storage
        .try_transition(t2, TrialState::Running, TrialState::Failed)
        .unwrap();

    // Trial 3 — an enqueued (templated) configuration.
    clock.advance(1_000);
    let mut fixed = Assignment::new();
    fixed.insert("lr", ParamValue::F64(0.001));
    fixed.insert("opt", ParamValue::Cat(1));
    storage
        .create_trial(study, Some(TrialTemplate::new_with_fixed_params(fixed)))
        .unwrap();

    // A persisted sampler state blob (no delta, but a record on disk).
    storage
        .put_state(
            Scope::Sampler(study),
            StateBlob::new(
                "tpe",
                1,
                serde_json::json!({"gamma": 0.25, "observations": 3}),
            ),
        )
        .unwrap();

    // Trial 4 — non-finite reported and final values, to pin the NaN/Infinity
    // spellings into the golden bytes.
    clock.advance(1_000);
    let t4 = storage.create_trial(study, None).unwrap().id;
    storage
        .try_transition(t4, TrialState::Waiting, TrialState::Running)
        .unwrap();
    storage.report(t4, 0, &[f64::NAN, f64::INFINITY]).unwrap();
    storage
        .set_values(t4, &[f64::NAN, f64::NEG_INFINITY])
        .unwrap();
    storage
        .try_transition(t4, TrialState::Running, TrialState::Complete)
        .unwrap();

    drop(storage);
}

/// Replaces the volatile package version with the golden placeholder.
fn normalise(bytes: &[u8]) -> String {
    let text = String::from_utf8(bytes.to_vec()).expect("the journal is UTF-8");
    let from = format!("\"atune\":\"{}\"", env!("CARGO_PKG_VERSION"));
    let to = format!("\"atune\":\"{VERSION_PLACEHOLDER}\"");
    text.replace(&from, &to)
}

const GOLDEN_DATA_NAME: &str = "data-0000000000000000-00000000-0000000000000000";

/// Normalize only volatile version and exclusively-created writer filename.
/// The replacement name has exactly the writer name's fixed width, preserving
/// all extent offsets, lengths, checksums, and back-pointer framing.
fn normalised_layout(path: &Path) -> (String, Vec<u8>) {
    let name = journal_support::head(path)["tip"]["file"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(name.len(), GOLDEN_DATA_NAME.len());
    assert_eq!(env!("CARGO_PKG_VERSION").len(), VERSION_PLACEHOLDER.len());
    let canonical = normalise(&std::fs::read(path).unwrap()).replace(&name, GOLDEN_DATA_NAME);
    let data =
        String::from_utf8(std::fs::read(journal_support::data_dir(path).join(&name)).unwrap())
            .unwrap()
            .replace(&name, GOLDEN_DATA_NAME)
            .into_bytes();
    (canonical, data)
}

#[test]
fn a_full_study_produces_the_byte_golden() {
    let dir = TempDir::new("full");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000_000));
    build_full_study(&path, &clock);

    let (produced, produced_data) = normalised_layout(&path);

    if bless_requested() {
        std::fs::create_dir_all(golden_path().parent().unwrap()).unwrap();
        std::fs::write(golden_path(), produced.as_bytes()).unwrap();
        std::fs::create_dir_all(journal_support::data_dir(&golden_path())).unwrap();
        std::fs::write(
            journal_support::data_dir(&golden_path()).join(GOLDEN_DATA_NAME),
            &produced_data,
        )
        .unwrap();
        eprintln!("blessed golden at {}", golden_path().display());
        return;
    }

    let golden = String::from_utf8(
        std::fs::read(golden_path())
            .expect("the golden must exist; regenerate it with ATUNE_BLESS_JOURNAL_GOLDEN=1"),
    )
    .expect("the golden is UTF-8");

    assert_eq!(
        produced_data,
        std::fs::read(journal_support::data_dir(&golden_path()).join(GOLDEN_DATA_NAME)).unwrap(),
        "immutable extent byte golden"
    );
    if produced != golden {
        // Report the first differing line, which is far more useful than a
        // 3 KB blob diff.
        let (mut pl, mut gl) = (produced.lines(), golden.lines());
        let mut line = 0;
        loop {
            line += 1;
            match (pl.next(), gl.next()) {
                (Some(p), Some(g)) if p == g => {}
                (p, g) => panic!(
                    "journal byte golden mismatch at line {line}\n  produced: {p:?}\n  golden:   {g:?}\n\
                     If this change is intended, bump FORMAT_VERSION and regenerate with \
                     ATUNE_BLESS_JOURNAL_GOLDEN=1."
                ),
            }
        }
    }
}

/// The golden is not just bytes: it is a valid journal that replays to the
/// study that produced it. This guards against a golden that was blessed from
/// corrupt output.
#[test]
fn the_golden_is_a_replayable_journal() {
    // The golden stores the placeholder version in its header. To replay it we
    // need a header this build accepts, so we regenerate the bytes into a temp
    // file (the version there is real) and assert the *normalised* form matches
    // the golden, then replay the temp file.
    let dir = TempDir::new("replay");
    let path = dir.join("study.jsonl");
    let clock = Arc::new(ManualClock::new(1_000_000));
    build_full_study(&path, &clock);

    // The bytes on disk match the golden once normalised (proven by the sister
    // test); here we simply replay them.
    let resumed = JournalStorage::try_new(&path).unwrap();
    let study = StudyId::new(0);
    let cfg = resumed.study_config(study).unwrap();
    assert_eq!(cfg.name(), "golden");
    assert_eq!(cfg.seed(), 0x00A7);
    assert_eq!(cfg.directions().len(), 2);
    // The golden study is fan-free, so its config carries (and its bytes omit)
    // the single-seed default protocol.
    assert_eq!(cfg.seed_protocol(), SeedProtocol::new());
    assert_eq!(
        resumed.study_user_attrs(study).unwrap().get("team"),
        Some(&serde_json::json!("control"))
    );

    let (deltas, _) = resumed
        .sync(study, atune_core::storage::Cursor::BEGIN)
        .unwrap();
    // Five trials: 0 complete, 1 pruned, 2 failed, 3 enqueued (waiting), 4
    // complete with non-finite values.
    assert_eq!(deltas.len(), 5);
    let by_number: Vec<_> = {
        let mut v: Vec<_> = deltas.iter().map(|d| &d.trial).collect();
        v.sort_by_key(|t| t.number.get());
        v
    };
    assert_eq!(by_number[0].state, TrialState::Complete);
    assert_eq!(by_number[0].values, Some(vec![0.42, 0.58]));
    assert_eq!(
        by_number[0].user_attrs.get("dataset"),
        Some(&serde_json::json!({"split": "train", "fold": 2}))
    );
    assert_eq!(by_number[1].state, TrialState::Pruned);
    assert_eq!(by_number[1].objective_value(), Some(&[1.2, 0.05][..]));
    assert_eq!(by_number[2].state, TrialState::Failed);
    assert!(by_number[2].error.as_deref().unwrap().contains("NaN loss"));
    assert_eq!(by_number[3].state, TrialState::Waiting);
    assert_eq!(by_number[3].params.get("lr"), Some(&ParamValue::F64(0.001)));
    assert_eq!(by_number[4].state, TrialState::Complete);
    let final_values = by_number[4].values.as_ref().unwrap();
    assert!(final_values[0].is_nan());
    assert_eq!(final_values[1], f64::NEG_INFINITY);

    // The persisted state blob survived too.
    let blob = resumed.get_state(Scope::Sampler(study)).unwrap().unwrap();
    assert!(blob.is("tpe", 1));
}

/// The build routine is itself deterministic: two independent runs produce
/// byte-identical journals (after volatile filename normalisation). If this ever fails, the
/// golden's stability rests on luck, not construction.
#[test]
fn the_build_is_reproducible_byte_for_byte() {
    let build = || {
        let dir = TempDir::new("repro");
        let path = dir.join("study.jsonl");
        let clock = Arc::new(ManualClock::new(1_000_000));
        build_full_study(&path, &clock);
        let bytes = normalised_layout(&path);
        (bytes, dir)
    };
    let (a, _da) = build();
    let (b, _db) = build();
    assert_eq!(
        a, b,
        "two runs of the same seeded study must be byte-identical"
    );
}

/// A v1 journal — written before the multi-seed protocol existed — still opens
/// under this (v5) build and replays to the same study, with every trial reading
/// back as a single implicit replicate (an empty fan). This is the on-disk
/// backward-compatibility promise of the `FORMAT_VERSION` 1 -> 5 bump.
/// A v6 journal opens writable without a migration and keeps its v6 header,
/// so builds older than v7 can still read it, until its first compaction
/// writes v7. Its records replay unchanged on either side.
#[test]
fn a_v6_journal_keeps_its_header_until_it_compacts() {
    let dir = TempDir::new("v6-compat");
    let path = dir.join("v6.jsonl");
    std::fs::copy(v6_golden_path(), &path).expect("copy the v6 fixture");
    journal_support::copy_data(&v6_golden_path(), &path);
    let header = |path: &Path| -> serde_json::Value {
        let canonical = std::fs::read_to_string(path).unwrap();
        serde_json::from_str(canonical.lines().next().unwrap()).unwrap()
    };
    assert_eq!(
        header(&path)["format"],
        6,
        "the fixture must be a v6 journal"
    );
    let before = std::fs::read(&path).unwrap();

    let writer = JournalStorage::try_new(&path).expect("a v6 journal opens writable");
    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "opening rewrites nothing"
    );
    let study = StudyId::new(0);
    let (deltas, _) = writer
        .sync(study, atune_core::storage::Cursor::BEGIN)
        .unwrap();
    assert_eq!(deltas.len(), 5, "the five trials replay");
    writer
        .set_study_user_attr(study, "after", serde_json::json!(6))
        .unwrap();
    assert_eq!(header(&path)["format"], 6, "an append keeps the v6 header");

    writer.compact().expect("a v6 journal compacts");
    let compacted = header(&path);
    assert_eq!(compacted["format"], 7);
    assert_eq!(compacted["compaction"]["generation"], 1);
    assert_eq!(
        compacted["created_at_millis"],
        header_of(&before)["created_at_millis"]
    );
    drop(writer);

    let resumed = JournalStorage::try_new_read_only(&path).expect("the compacted journal opens");
    assert_eq!(resumed.ops().unwrap(), 1, "only the base is live");
    let (after, _) = resumed
        .sync(study, atune_core::storage::Cursor::BEGIN)
        .unwrap();
    assert_eq!(after.len(), 5);
    // Debug text, because trial 4's `NaN` is unequal to itself.
    let trials = |deltas: &[atune_core::trial::TrialDelta]| {
        deltas
            .iter()
            .map(|delta| format!("{delta:?}"))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        trials(&after),
        trials(&deltas),
        "compaction keeps every trial"
    );
    assert_eq!(
        resumed.study_user_attrs(study).unwrap().get("after"),
        Some(&serde_json::json!(6))
    );
    let blob = resumed.get_state(Scope::Sampler(study)).unwrap().unwrap();
    assert!(blob.is("tpe", 1));
}

/// The decoded header line of a canonical journal's bytes.
fn header_of(canonical: &[u8]) -> serde_json::Value {
    let end = canonical.iter().position(|byte| *byte == b'\n').unwrap();
    serde_json::from_slice(&canonical[..end]).unwrap()
}

#[test]
fn a_v1_journal_opens_under_the_v5_reader() {
    // Copy the committed v1 fixture into a temp dir, so nothing in the source
    // tree is touched, and replay it read-only.
    let dir = TempDir::new("v1-compat");
    let path = dir.join("v1.jsonl");
    std::fs::copy(v1_golden_path(), &path).expect("copy the v1 fixture");
    // The header still says format:1; the v5 reader accepts anything it
    // understands (<= FORMAT_VERSION), so opening must succeed.
    assert!(
        std::fs::read_to_string(&path)
            .unwrap()
            .contains("\"format\":1"),
        "the fixture must be a v1 journal"
    );

    let resumed =
        JournalStorage::try_new_read_only(&path).expect("a v1 journal must open under v5");
    let study = StudyId::new(0);
    let cfg = resumed.study_config(study).unwrap();
    assert_eq!(cfg.name(), "golden");
    assert_eq!(cfg.seed(), 0x00A7);
    // A v1 config has no `seed_protocol` field at all; `#[serde(default)]` fills
    // it with the single-seed default — exactly the fan-free behaviour.
    assert_eq!(
        cfg.seed_protocol(),
        SeedProtocol::new(),
        "a v1 journal reads back as the single-seed default protocol"
    );
    assert!(resumed.study_user_attrs(study).unwrap().is_empty());

    let (deltas, _) = resumed
        .sync(study, atune_core::storage::Cursor::BEGIN)
        .unwrap();
    assert_eq!(deltas.len(), 5, "the five trials replay");
    for delta in &deltas {
        assert!(
            delta.trial.replicates.is_empty(),
            "a v1 trial reads back as a single implicit replicate (an empty fan)"
        );
        assert!(delta.trial.user_attrs.is_empty());
    }
    // The v1 sampler state blob still reads back too.
    let blob = resumed.get_state(Scope::Sampler(study)).unwrap().unwrap();
    assert!(blob.is("tpe", 1));
}

#[test]
fn a_v2_journal_opens_under_the_v5_reader() {
    let dir = TempDir::new("v2-compat");
    let path = dir.join("v2.jsonl");
    std::fs::copy(goldens_dir().join("journal_full_study_v2.jsonl"), &path)
        .expect("copy the v2 fixture");
    let resumed =
        JournalStorage::try_new_read_only(&path).expect("a v2 journal must open under v5");
    assert_eq!(
        resumed.study_config(StudyId::new(0)).unwrap().name(),
        "golden"
    );
    assert!(
        resumed
            .study_user_attrs(StudyId::new(0))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn a_v3_journal_opens_under_the_v5_reader() {
    let dir = TempDir::new("v3-compat");
    let path = dir.join("v3.jsonl");
    std::fs::copy(v3_golden_path(), &path).expect("copy the v3 fixture");
    let resumed =
        JournalStorage::try_new_read_only(&path).expect("a v3 journal must open under v5");
    assert_eq!(
        resumed.study_config(StudyId::new(0)).unwrap().name(),
        "golden"
    );
    assert!(
        resumed
            .study_user_attrs(StudyId::new(0))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn a_v4_journal_opens_under_the_v5_reader_with_empty_attrs() {
    let dir = TempDir::new("v4-compat");
    let path = dir.join("v4.jsonl");
    std::fs::copy(v4_golden_path(), &path).expect("copy the v4 fixture");
    let resumed =
        JournalStorage::try_new_read_only(&path).expect("a v4 journal must open under v5");
    let study = StudyId::new(0);
    assert!(resumed.study_user_attrs(study).unwrap().is_empty());
    let (deltas, _) = resumed
        .sync(study, atune_core::storage::Cursor::BEGIN)
        .unwrap();
    assert!(deltas.iter().all(|delta| delta.trial.user_attrs.is_empty()));
}

/// The policy-bearing golden: a study whose growth policy writes one
/// `atune.space_policy.*` blob per open parameter, pinned byte for byte in its
/// own fixture so the blob's on-disk encoding — kind, version, and `Open`'s
/// serde shape — cannot drift silently. A study with no open parameter writes
/// no blob at all, which is why the ordinary v5 golden above is unchanged and
/// needs no serde guard.
fn policy_golden_path() -> PathBuf {
    goldens_dir().join("journal_policy_v7.jsonl")
}

/// Drives a fixed two-parameter open study through the **public** surface:
/// `StudyBuilder::policy` at create (the slot writes), then one deterministic
/// lifecycle schedule so the golden also carries a managed trial beside the
/// blobs without depending on the runtime's background renewal timing.
fn build_policy_study(path: &Path, clock: &Arc<ManualClock>) {
    use atune_core::OperationId;
    use atune_core::space::{Open, ParamSpec, SpacePolicy, Spread};
    use atune_core::storage::finalization::FinalizationAcquireRequest;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, FinalizationIntent, OutboxAdvanceRequest, OutboxPhase,
        ReservationOutcome, ReserveAndCreateRequest, TerminalOutcome, TerminalRequest,
    };
    use atune_core::study::Study;

    let options = JournalOptions::new()
        .worker(WorkerId::new(0))
        .clock(Arc::clone(clock) as Arc<dyn Clock>)
        .durability(Durability::Record)
        .snapshot_every(None);
    let storage: Arc<dyn Storage> =
        Arc::new(JournalStorage::try_new_with_options(path, options).expect("journal opens"));

    let schema = atune_core::space::SpaceSchema::try_new([
        ParamSpec::try_new(
            "lr",
            Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "width",
            Open::new_with_around_int(256, Spread::Times(2.0))
                .seed()
                .clone(),
        )
        .unwrap(),
    ])
    .unwrap();
    let policy = SpacePolicy::new()
        .insert("lr", Open::new_with_log(1e-5..=1e-2).up().limit(..=1.0))
        .unwrap()
        .insert("width", Open::new_with_around_int(256, Spread::Times(2.0)))
        .unwrap();

    let study = Study::builder()
        .storage(Arc::clone(&storage))
        .clock(Arc::clone(clock) as Arc<dyn Clock>)
        .policy(policy)
        .create(
            StudyConfig::new("policy-golden")
                .with_seed(7)
                .with_space(schema.clone()),
        )
        .expect("create writes the policy blobs");

    drop(study);
    clock.advance(10);
    let study = StudyId::new(0);
    let lifecycle = storage.trial_lifecycle().expect("fixture lifecycle");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded fixture exhausted"),
    };
    let token = lifecycle
        .claim(
            ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                WorkerId::new(0),
                1_000_010,
            )
            .with_params(vec![
                ParamWrite {
                    name: "lr".to_owned(),
                    distribution: schema.distribution("lr").unwrap().clone(),
                    value: ParamValue::F64(0.000_036_641_366_160_700_356),
                },
                ParamWrite {
                    name: "width".to_owned(),
                    distribution: schema.distribution("width").unwrap().clone(),
                    value: ParamValue::I64(495),
                },
            ]),
        )
        .unwrap();
    let owner = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .unwrap();
    let key = lifecycle
        .terminal_with_intent_owned(
            owner,
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.25])),
            FinalizationIntent::default(),
        )
        .unwrap();
    for phase in [
        OutboxPhase::Initial,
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
    lifecycle.release_finalization(owner).unwrap();
    assert!(
        lifecycle
            .list_outbox()
            .unwrap()
            .iter()
            .all(|record| record.phase == OutboxPhase::Done)
    );
}

#[test]
fn a_policy_bearing_study_produces_its_own_byte_golden() {
    let dir = TempDir::new("policy");
    let path = dir.join("policy.jsonl");
    let clock = Arc::new(ManualClock::new(1_000_000));
    build_policy_study(&path, &clock);

    let (produced, produced_data) = normalised_layout(&path);

    let repeated_path = dir.join("policy-repeated.jsonl");
    build_policy_study(&repeated_path, &Arc::new(ManualClock::new(1_000_000)));
    assert_eq!(
        produced,
        normalised_layout(&repeated_path).0,
        "the policy lifecycle schedule must be byte-identical before blessing"
    );

    if bless_requested() {
        std::fs::write(policy_golden_path(), produced.as_bytes()).unwrap();
        std::fs::create_dir_all(journal_support::data_dir(&policy_golden_path())).unwrap();
        std::fs::write(
            journal_support::data_dir(&policy_golden_path()).join(GOLDEN_DATA_NAME),
            &produced_data,
        )
        .unwrap();
        eprintln!("blessed golden at {}", policy_golden_path().display());
        return;
    }

    assert_eq!(
        produced_data,
        std::fs::read(journal_support::data_dir(&policy_golden_path()).join(GOLDEN_DATA_NAME))
            .unwrap(),
        "policy immutable extent bytes"
    );
    let golden = String::from_utf8(
        std::fs::read(policy_golden_path())
            .expect("the policy golden must exist; regenerate with ATUNE_BLESS_JOURNAL_GOLDEN=1"),
    )
    .expect("the golden is UTF-8");
    assert_eq!(
        produced, golden,
        "the policy-blob encoding drifted; if intended, bless with ATUNE_BLESS_JOURNAL_GOLDEN=1"
    );
}

/// The policy golden replays: a fresh handle on the same journal reads both
/// slots back equal to what was declared — the on-demand policy read, across a
/// process boundary in miniature.
#[test]
fn the_policy_golden_journal_replays_its_policy() {
    use atune_core::space::{Open, Spread};
    use atune_core::study::{Study, StudyLocator};

    let dir = TempDir::new("policy-replay");
    let path = dir.join("policy.jsonl");
    let clock = Arc::new(ManualClock::new(1_000_000));
    build_policy_study(&path, &clock);

    let storage: Arc<dyn Storage> = Arc::new(JournalStorage::try_new(&path).unwrap());
    let atune_core::study::StudyLoadOutcome::Loaded(id) = StudyLocator::new(&*storage)
        .find_only()
        .expect("locator reads")
    else {
        panic!("the golden journal holds exactly one study");
    };
    let study = Study::builder().storage(storage).load(id).unwrap();
    assert_eq!(
        study.policy_for("lr").unwrap(),
        Some(Open::new_with_log(1e-5..=1e-2).up().limit(..=1.0))
    );
    assert_eq!(
        study.policy_for("width").unwrap(),
        Some(Open::new_with_around_int(256, Spread::Times(2.0)))
    );
    assert_eq!(study.policy_for("dropout").unwrap(), None);
}

#[test]
fn committed_v6_and_v7_fixtures_replay_without_migration() {
    for path in [v6_golden_path(), golden_path()] {
        let reader = JournalStorage::try_new_read_only(&path).unwrap();
        assert_eq!(
            reader.study_config(StudyId::new(0)).unwrap().name(),
            "golden"
        );
        assert_eq!(
            reader
                .sync(StudyId::new(0), atune_core::storage::Cursor::BEGIN)
                .unwrap()
                .0
                .len(),
            5
        );
    }
}

#[test]
fn a_v5_journal_opens_read_only_without_migration() {
    let path = goldens_dir().join("journal_full_study_v5.jsonl");
    let before = std::fs::read(&path).unwrap();
    let reader = JournalStorage::try_new_read_only(&path).unwrap();
    assert_eq!(
        reader.study_config(StudyId::new(0)).unwrap().name(),
        "golden"
    );
    assert_eq!(std::fs::read(path).unwrap(), before);
}

/// The switch that rewrites this file's golden: set it to `1`.
const BLESS_JOURNAL_GOLDEN: &str = "ATUNE_BLESS_JOURNAL_GOLDEN";

/// Whether [`BLESS_JOURNAL_GOLDEN`] asks this run to rewrite the golden.
///
/// Any value but `1` fails, and so does blessing under CI: a leaked or
/// mistyped variable must not turn a golden gate into a pass that compares
/// nothing.
fn bless_requested() -> bool {
    let Some(value) = std::env::var_os(BLESS_JOURNAL_GOLDEN) else {
        return false;
    };
    assert!(
        value == "1",
        "{BLESS_JOURNAL_GOLDEN} must be unset or 1, not {}",
        value.display()
    );
    assert!(
        std::env::var_os("CI").is_none(),
        "{BLESS_JOURNAL_GOLDEN}=1 rewrites a committed golden; CI compares and never blesses"
    );
    true
}
