//! Facade checks over the canonical journals consumed by later surfaces.

#![cfg(all(feature = "system", feature = "importance", feature = "diagnose"))]
#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "cross-surface fixture checks use direct exact assertions"
)]
#![allow(
    clippy::float_cmp,
    reason = "cross-surface fixture checks use direct exact assertions"
)]

use atune::diagnose::Diagnosis;
use atune::{Study, StudyReader, importance};
use atune_core::clock::ManualClock;
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::objective::TrialCtx;
use atune_core::pareto::constraint;
use atune_core::pareto::constraint::CONSTRAINT_BLOB_KIND;
use atune_core::storage::{JournalStorage, SnapshotRequest, Storage};
use atune_core::trial::TrialState;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::{env, fs, process};

const FIXTURE_DIR: &str = "../atune_core/tests/fixtures/canonical";
const MANIFEST_BYTES: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../atune_core/tests/fixtures/canonical/manifest.json"
));
const SINGLE_BYTES: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../atune_core/tests/fixtures/canonical/single.atj"
));
const MULTI_BYTES: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../atune_core/tests/fixtures/canonical/multi.atj"
));

fn fixture_bytes(name: &str) -> &'static [u8] {
    match name {
        "single.atj" => SINGLE_BYTES,
        "multi.atj" => MULTI_BYTES,
        _ => panic!("fixture is not embedded in the canonical manifest: {name}"),
    }
}
fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURE_DIR)
        .join(name)
}

fn manifest() -> serde_json::Value {
    let path = fixture_path("manifest.json");
    let source = fs::read(&path).expect("read canonical fixture manifest");
    assert_eq!(
        source, MANIFEST_BYTES,
        "checked-in canonical manifest differs from embedded bytes"
    );
    serde_json::from_slice(MANIFEST_BYTES).expect("decode canonical fixture manifest")
}

fn verified_fixture_path(manifest: &serde_json::Value, key: &str) -> PathBuf {
    let expected_name = format!("{key}.atj");
    let manifest_name = manifest
        .get(key)
        .and_then(|entry| entry.get("file"))
        .and_then(serde_json::Value::as_str)
        .expect("canonical manifest fixture path");
    assert_eq!(
        manifest_name, expected_name,
        "canonical manifest path changed"
    );

    let path = fixture_path(manifest_name);
    let source = fs::read(&path).expect("read canonical fixture");
    assert_eq!(
        source,
        fixture_bytes(manifest_name),
        "checked-in canonical fixture differs from embedded bytes"
    );
    path
}

fn verified_fixture(name: &str) -> PathBuf {
    let manifest = manifest();
    match name {
        "single.atj" => verified_fixture_path(&manifest, "single"),
        "multi.atj" => verified_fixture_path(&manifest, "multi"),
        _ => panic!("fixture is not listed in the canonical manifest: {name}"),
    }
}
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            env::temp_dir().join(format!("atune-facade-canonical-{}-{serial}", process::id()));
        fs::create_dir_all(&path).expect("create facade fixture temp directory");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn read_only_fixture(name: &str) -> (TempDir, Arc<JournalStorage>, StudyReader) {
    let _source = verified_fixture(name);
    let temp = TempDir::new();
    let copied = temp.join(name);
    fs::write(&copied, fixture_bytes(name)).expect("copy embedded facade fixture");
    assert_eq!(
        fs::read(&copied).expect("read copied canonical facade fixture"),
        fixture_bytes(name),
        "copied canonical fixture must retain identical bytes"
    );
    let storage = Arc::new(
        JournalStorage::try_new_read_only(&copied).expect("open canonical fixture read-only"),
    );
    let reader = StudyReader::try_new(Arc::clone(&storage) as Arc<dyn Storage>, StudyId::new(0))
        .expect("hydrate canonical facade fixture");
    (temp, storage, reader)
}

#[test]
fn canonical_manifest_anchors_checked_in_fixture_paths_and_bytes() {
    let manifest = manifest();
    assert_eq!(
        manifest.get("format").and_then(serde_json::Value::as_u64),
        Some(1)
    );
    let _single = verified_fixture_path(&manifest, "single");
    let _multi = verified_fixture_path(&manifest, "multi");
}

#[test]
fn importance_and_diagnosis_use_the_same_hydrated_fixture_population() {
    let (_temp_a, storage_a, first) = read_only_fixture("single.atj");
    let (_temp_b, _storage_b, second) = read_only_fixture("single.atj");

    // Trial #0 has the much better objective but is infeasible; canonical
    // hydration therefore makes #1 the winner.
    assert_eq!(
        first.snapshot().best_trial().map(|trial| trial.number),
        Some(TrialNumber::new(1))
    );
    let pareto_front = first.snapshot().pareto_front();
    let [first_pareto_trial] = pareto_front.as_slice() else {
        panic!("expected exactly one Pareto trial");
    };
    assert_eq!(first_pareto_trial.number, TrialNumber::new(1));

    let constraints = storage_a
        .read_snapshot(
            &SnapshotRequest::new(StudyId::new(0)).with_trial_state_kind(CONSTRAINT_BLOB_KIND),
        )
        .expect("read canonical constraint state");
    assert_eq!(
        first
            .snapshot()
            .view()
            .get(TrialNumber::new(0))
            .map(|trial| trial.constraints.as_slice()),
        Some([1.0].as_slice())
    );
    assert_eq!(
        first
            .snapshot()
            .view()
            .get(TrialNumber::new(42))
            .map(|trial| trial.constraints.as_slice()),
        Some([].as_slice())
    );
    assert_eq!(
        first
            .snapshot()
            .view()
            .get(TrialNumber::new(43))
            .map(|trial| trial.constraints.as_slice()),
        Some([].as_slice())
    );
    assert!(
        constraints
            .state(&constraint::constraint_scope(
                StudyId::new(0),
                TrialId::new(42),
            ))
            .is_some()
    );
    assert!(
        constraints
            .state(&constraint::constraint_scope(
                StudyId::new(0),
                TrialId::new(43),
            ))
            .is_none()
    );

    let malformed = first
        .snapshot()
        .view()
        .get(TrialNumber::new(44))
        .expect("canonical malformed objective trial");
    assert_eq!(malformed.state, TrialState::Pruned);
    assert_eq!(malformed.objective_value().map(<[f64]>::len), Some(2));
    assert!(
        first
            .snapshot()
            .pareto_front()
            .iter()
            .all(|trial| trial.number != TrialNumber::new(44))
    );

    let first_importance = importance::param_importances_snapshot(first.snapshot(), 0).unwrap();
    let second_importance = importance::param_importances_snapshot(second.snapshot(), 0).unwrap();
    assert_eq!(first_importance, second_importance);
    let mut importance_names: Vec<_> = first_importance
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    importance_names.sort_unstable();
    assert_eq!(importance_names, vec!["x", "y"]);
    assert!(
        first_importance
            .iter()
            .all(|entry| entry.importance.is_finite() && entry.importance >= 0.0)
    );

    let first_diagnosis = Diagnosis::compute_snapshot(first.snapshot(), None);
    let second_diagnosis = Diagnosis::compute_snapshot(second.snapshot(), None);
    assert_eq!(first_diagnosis, second_diagnosis);
    assert_eq!(first_diagnosis.completed, 44);
    assert!(!first_diagnosis.insufficient_data);
    assert_eq!(
        first_diagnosis,
        Diagnosis::compute_with_policy(first.snapshot().view(), None, first.snapshot().policies())
    );
}

#[test]
fn reevaluation_writes_only_to_a_copy_and_preserves_canonical_tune_ranking() {
    let temp = TempDir::new();
    let source = verified_fixture("single.atj");
    let copied = temp.join("single.atj");
    fs::copy(&source, &copied).expect("copy canonical fixture before writable load");
    let source_before = fs::read(&source).expect("read canonical source before reevaluation");

    let storage = Arc::new(JournalStorage::try_new(&copied).expect("open fixture copy writable"));
    let study = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .clock(Arc::new(ManualClock::new(1_000_000)))
        .worker(WorkerId::new(7))
        .load(StudyId::new(0))
        .expect("load copied canonical study");
    let report = study
        .reevaluate(
            |ctx: &mut TrialCtx<'_>| {
                let replicate = f64::from(ctx.replicate_index().unwrap_or(0));
                Ok((5.0 + replicate).into())
            },
            1,
        )
        .expect("reevaluate copied canonical study");

    let [entry] = report.entries.as_slice() else {
        panic!("expected exactly one report entry");
    };
    assert_eq!(entry.trial, TrialId::new(1));
    assert_eq!(entry.number, TrialNumber::new(1));
    assert_eq!(entry.tune_value, 0.5);
    assert_eq!(entry.test_value, 5.5);
    assert_eq!(entry.overfit_gap, 5.0);
    assert_eq!(report.best, Some(TrialNumber::new(1)));
    assert!(!report.best_changed_under_test());

    let fan = study
        .trial_fan(TrialId::new(1))
        .expect("read reevaluated fan")
        .expect("canonical winner has a fan");
    assert_eq!(fan.tune.len(), 2);
    assert_eq!(fan.test.len(), 2);
    assert!(
        fan.tune
            .iter()
            .all(|replicate| replicate.constraints == [-1.0])
    );
    assert!(fan.test.iter().all(|replicate| replicate.values.len() == 1));
    assert!(
        fan.test
            .iter()
            .all(|replicate| replicate.constraints.is_empty())
    );
    assert_eq!(
        study
            .snapshot()
            .expect("refresh copied canonical snapshot")
            .view()
            .get(TrialNumber::new(1))
            .map(|trial| (trial.state, trial.constraints.clone())),
        Some((TrialState::Complete, vec![-1.0]))
    );
    assert_eq!(
        fs::read(source).expect("read canonical source after reevaluation"),
        source_before,
        "writable facade consumers must copy the static fixture first"
    );
}

#[test]
fn multi_objective_facade_reads_the_canonical_feasible_front() {
    let (_temp, _storage, reader) = read_only_fixture("multi.atj");
    assert!(reader.snapshot().best_trial().is_none());
    assert_eq!(
        reader
            .snapshot()
            .pareto_front()
            .into_iter()
            .map(|trial| trial.number)
            .collect::<Vec<_>>(),
        vec![TrialNumber::new(1), TrialNumber::new(2)]
    );
    assert_eq!(reader.snapshot().nadir_point(), Some(vec![6.0, 5.0]));
}
