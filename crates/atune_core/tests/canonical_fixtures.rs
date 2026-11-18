#![allow(
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::unwrap_used,
    missing_docs,
    reason = "fixture construction casts small counts and asserts directly in long helpers; without the \
              `system` feature this whole file compiles away, and the empty crate has nothing to document"
)]
#![cfg(feature = "system")]
//! Canonical persisted observations shared by the cross-surface tests.
//!
//! The checked-in journals are generated through the public `Storage` and
//! `Study` seams below.  They are deliberately copied before any writable
//! consumer opens them; the source bytes are immutable test input.

#[path = "support/journal.rs"]
mod journal_support;
mod support;

use atune_core::clock::{Clock, ManualClock};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::pareto::constraint;
use atune_core::pareto::constraint::{
    CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, TrialConstraints,
};
use atune_core::seed_protocol::{
    FAN_BLOB_KIND, FAN_BLOB_VERSION, ReplicateFan, ReplicateResult, SeedProtocol,
};
use atune_core::space::{Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune_core::storage::finalization::FinalizationAcquireRequest;
use atune_core::storage::{
    ClaimRequest, ClaimTarget, Durability, FencedMutation, FencedMutationRequest,
    FinalizationIntent, JournalOptions, JournalStorage, OutboxAdvanceRequest, OutboxPhase,
    ParamWrite, ReservationOutcome, ReserveAndCreateRequest, SnapshotConsistency, SnapshotRequest,
    StateBlob, Storage, TerminalOutcome, TerminalRequest,
};
use atune_core::study::{Direction, Study, StudyConfig, StudyReader};
use atune_core::trial::TrialState;
use atune_core::{OperationId, seed_protocol};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::{env, fs};
use support::TempDir;

const VERSION_PLACEHOLDER: &str = "0.0.0-CANONICAL";
const FIXTURE_DIR: &str = "tests/fixtures/canonical";

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_DIR)
}

fn fixture_path(name: &str) -> PathBuf {
    fixture_dir().join(name)
}

fn canonical_space() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_int(0, 9).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_int(0, 9).unwrap()).unwrap(),
    ])
    .unwrap()
}

fn journal(path: &Path, clock: &Arc<ManualClock>) -> Arc<JournalStorage> {
    Arc::new(
        JournalStorage::try_new_with_options(
            path,
            JournalOptions::new()
                .worker(WorkerId::new(7))
                .clock(Arc::clone(clock) as Arc<dyn Clock>)
                .durability(Durability::Record)
                .snapshot_every(None),
        )
        .expect("open fixture journal"),
    )
}

fn constraint_blob(values: Vec<f64>) -> StateBlob {
    StateBlob::encode(
        CONSTRAINT_BLOB_KIND,
        CONSTRAINT_BLOB_VERSION,
        &TrialConstraints::new(values),
    )
    .expect("encode fixture constraints")
}

struct RawComplete {
    expected_number: u64,
    x: i64,
    y: i64,
    values: Vec<f64>,
    constraints: Option<Vec<f64>>,
}

fn raw_complete(
    storage: &JournalStorage,
    study: StudyId,
    x_dist: &Distribution,
    y_dist: &Distribution,
    complete: RawComplete,
) -> TrialId {
    let RawComplete {
        expected_number,
        x,
        y,
        values,
        constraints,
    } = complete;
    let record = storage
        .create_trial(study, None)
        .expect("create raw fixture trial");
    assert_eq!(record.number.get(), expected_number);
    assert_eq!(record.id, TrialId::new(expected_number));
    storage
        .try_transition(record.id, TrialState::Waiting, TrialState::Running)
        .expect("start raw fixture trial");
    storage
        .write_params(
            record.id,
            &[
                ParamWrite {
                    name: "x".to_owned(),
                    distribution: x_dist.clone(),
                    value: ParamValue::I64(x),
                },
                ParamWrite {
                    name: "y".to_owned(),
                    distribution: y_dist.clone(),
                    value: ParamValue::I64(y),
                },
            ],
        )
        .expect("write raw fixture parameters");
    storage
        .set_values(record.id, &values)
        .expect("write raw fixture objective");
    storage
        .try_transition(record.id, TrialState::Running, TrialState::Complete)
        .expect("finish raw fixture trial");
    if let Some(values) = constraints {
        storage
            .put_state(
                constraint::constraint_scope(study, record.id),
                constraint_blob(values),
            )
            .expect("write raw fixture constraints");
    }
    record.id
}

fn raw_malformed(
    storage: &JournalStorage,
    study: StudyId,
    expected_number: u64,
    x_dist: &Distribution,
    y_dist: &Distribution,
    values: &[f64],
) {
    let record = storage
        .create_trial(study, None)
        .expect("create malformed fixture trial");
    assert_eq!(record.number.get(), expected_number);
    assert_eq!(record.id, TrialId::new(expected_number));
    storage
        .try_transition(record.id, TrialState::Waiting, TrialState::Running)
        .expect("start malformed fixture trial");
    storage
        .write_params(
            record.id,
            &[
                ParamWrite {
                    name: "x".to_owned(),
                    distribution: x_dist.clone(),
                    value: ParamValue::I64(9),
                },
                ParamWrite {
                    name: "y".to_owned(),
                    distribution: y_dist.clone(),
                    value: ParamValue::I64(9),
                },
            ],
        )
        .expect("write malformed fixture parameters");
    // `report` intentionally accepts an arbitrary vector.  A pruned trial
    // therefore supplies the persisted malformed objective without bypassing
    // the writer's valid-final-value arity gate.
    storage
        .report(record.id, 1, values)
        .expect("write malformed fixture report");
    storage
        .try_transition(record.id, TrialState::Running, TrialState::Pruned)
        .expect("prune malformed fixture trial");
}

fn build_single(path: &Path) {
    let clock = Arc::new(ManualClock::new(1_000_000));
    let storage = journal(path, &clock);
    let space = canonical_space();
    let x_dist = space.distribution("x").unwrap().clone();
    let y_dist = space.distribution("y").unwrap().clone();
    let protocol = SeedProtocol::new().with_tune_seeds(2).with_test_seeds(2);
    let config = StudyConfig::new("canonical-single")
        .with_seed(0xcafe_0001)
        .with_seed_protocol(protocol)
        .with_space(space);

    // Trials 0 and 1 are lifecycle-managed.  Keeping the canonical winner
    // under the lifecycle capability makes the copied fixture suitable for the
    // held-out reevaluation proof as well as for read-only observers.
    let study = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .clock(Arc::clone(&clock) as Arc<dyn Clock>)
        .worker(WorkerId::new(7))
        .create(config)
        .expect("create canonical single study");
    drop(study);

    // Fixed public lifecycle operations pin the persisted observation, not a
    // wall-clock-dependent renewal schedule. Runtime optimization and renewal
    // have their own integration tests; ManualClock alone cannot freeze them.
    let study = StudyId::new(0);
    let lifecycle = storage.trial_lifecycle().expect("fixture lifecycle");
    for number in 0..2 {
        let reservation = match lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
            .expect("reserve managed fixture trial")
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => panic!("unbounded fixture exhausted"),
        };
        let token = lifecycle
            .claim(
                ClaimRequest::new(
                    ClaimTarget::Reservation(reservation),
                    WorkerId::new(7),
                    1_000_000,
                )
                .with_params(vec![
                    ParamWrite {
                        name: "x".to_owned(),
                        distribution: x_dist.clone(),
                        value: ParamValue::I64(0),
                    },
                    ParamWrite {
                        name: "y".to_owned(),
                        distribution: y_dist.clone(),
                        value: ParamValue::I64(i64::try_from(number).unwrap()),
                    },
                ]),
            )
            .expect("claim managed fixture trial");
        assert_eq!(token.trial_id(), TrialId::new(number));
        let constraints = vec![if number == 0 { 1.0 } else { -1.0 }];
        lifecycle
            .fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::PutConstraints {
                    scope: constraint::constraint_scope(study, token.trial_id()),
                    blob: constraint_blob(constraints.clone()),
                    arity: 1,
                },
            ))
            .expect("managed fixture constraints");
        let base = if number == 0 { -100.0 } else { 0.0 };
        let fan = ReplicateFan::new_with_tune(
            (0..2)
                .map(|replicate| {
                    let mut result = ReplicateResult::new(
                        replicate,
                        protocol.tune_seed(0xcafe_0001, number, replicate),
                        vec![base + f64::from(replicate)],
                    );
                    result.constraints.clone_from(&constraints);
                    result
                })
                .collect(),
        );
        lifecycle
            .fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::PutState {
                    scope: seed_protocol::fan_scope(study, token.trial_id()),
                    blob: StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, &fan).unwrap(),
                },
            ))
            .expect("managed fixture fan");
        let owner = lifecycle
            .acquire_finalization(FinalizationAcquireRequest::new(study))
            .expect("fixture finalization owner");
        let key = lifecycle
            .terminal_with_intent_owned(
                owner,
                TerminalRequest::new(token, TerminalOutcome::Complete(vec![base + 0.5])),
                FinalizationIntent::default(),
            )
            .expect("fixture terminal");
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
                .expect("fixture outbox advance");
        }
        lifecycle
            .release_finalization(owner)
            .expect("release fixture owner");
    }
    assert!(
        lifecycle
            .list_outbox()
            .unwrap()
            .iter()
            .all(|record| record.phase == OutboxPhase::Done)
    );

    // Raw rows keep the persisted fixture small while exercising the frozen
    // Storage surface's accepted intermediate/objective shapes.  Rows 2..=41
    // are feasible and vary both parameters for importance/diagnosis.
    for index in 0_u64..40 {
        let x = i64::try_from(index % 10).unwrap();
        let y = i64::try_from((index / 10) % 4).unwrap();
        let value = 2.0 + (x as f64 - 4.0).abs() + (y as f64 * 0.25);
        raw_complete(
            &storage,
            StudyId::new(0),
            &x_dist,
            &y_dist,
            RawComplete {
                expected_number: index + 2,
                x,
                y,
                values: vec![value],
                constraints: Some(vec![-1.0]),
            },
        );
    }
    // Explicit empty state is semantically undeclared, but remains distinct
    // persisted evidence from the absent state on trial 43.
    raw_complete(
        &storage,
        StudyId::new(0),
        &x_dist,
        &y_dist,
        RawComplete {
            expected_number: 42,
            x: 0,
            y: 0,
            values: vec![50.0],
            constraints: Some(Vec::new()),
        },
    );
    // No constraint state at all: this is the undeclared case.
    raw_complete(
        &storage,
        StudyId::new(0),
        &x_dist,
        &y_dist,
        RawComplete {
            expected_number: 43,
            x: 1,
            y: 1,
            values: vec![51.0],
            constraints: None,
        },
    );
    raw_malformed(
        &storage,
        StudyId::new(0),
        44,
        &x_dist,
        &y_dist,
        &[52.0, -52.0],
    );
}

fn build_multi(path: &Path) {
    let clock = Arc::new(ManualClock::new(2_000_000));
    let storage = journal(path, &clock);
    let space = canonical_space();
    let x_dist = space.distribution("x").unwrap().clone();
    let y_dist = space.distribution("y").unwrap().clone();
    let config = StudyConfig::new("canonical-multi")
        .with_seed(0xcafe_0002)
        .with_directions([Direction::Minimize, Direction::Maximize])
        .unwrap()
        .with_metric_names(["loss", "reward"])
        .unwrap()
        .with_space(space);
    let study = storage
        .create_study(config)
        .expect("create canonical multi study");

    // #0 is attractive but infeasible. #1 and #2 are the canonical trade-off
    // front; #3 and #4 are feasible but dominated.
    for (number, x, y, values, constraints) in [
        (0, 0, 0, vec![0.0, 100.0], Some(vec![1.0])),
        (1, 1, 1, vec![1.0, 10.0], Some(vec![-1.0])),
        (2, 2, 2, vec![2.0, 20.0], Some(vec![-1.0])),
        (3, 3, 3, vec![3.0, 15.0], Some(vec![-1.0])),
        (4, 4, 4, vec![4.0, 5.0], Some(vec![-1.0])),
        (5, 5, 5, vec![5.0, 50.0], Some(Vec::new())),
        (6, 6, 6, vec![6.0, 60.0], None),
    ] {
        raw_complete(
            &storage,
            study,
            &x_dist,
            &y_dist,
            RawComplete {
                expected_number: number,
                x,
                y,
                values,
                constraints,
            },
        );
    }
    raw_malformed(&storage, study, 7, &x_dist, &y_dist, &[52.0]);
}

fn normalise(bytes: &[u8]) -> Vec<u8> {
    let text = String::from_utf8(bytes.to_vec()).expect("fixture journal is UTF-8");
    let from = format!("\"atune\":\"{}\"", env!("CARGO_PKG_VERSION"));
    text.replace(&from, &format!("\"atune\":\"{VERSION_PLACEHOLDER}\""))
        .into_bytes()
}

fn generated(name: &str, build: fn(&Path)) -> Vec<u8> {
    let dir = TempDir::new(name);
    let path = dir.join("study.atj");
    build(&path);
    // These shared fixtures remain v5 compatibility inputs. V6 physical
    // framing is pinned separately by journal_goldens; compare its virtual
    // record stream here to preserve the cross-surface observation contract.
    normalise(&journal_support::legacy_bytes(&path))
}

#[derive(Debug, Deserialize)]
struct Manifest {
    format: u32,
    single: StudyExpectation,
    multi: StudyExpectation,
}

#[derive(Debug, Deserialize)]
struct StudyExpectation {
    file: String,
    study_id: u64,
    name: String,
    trial_count: usize,
    completed_count: usize,
    order_first: u64,
    order_last: u64,
    best_trial_number: Option<u64>,
    front_trial_numbers: Vec<u64>,
    declared_infeasible: Vec<u64>,
    declared_feasible_first: u64,
    declared_feasible_last: u64,
    explicit_empty: Vec<u64>,
    undeclared: Vec<u64>,
    malformed_objective: Vec<u64>,
    malformed_objective_width: usize,
    fan: Option<FanExpectation>,
}

#[derive(Debug, Deserialize)]
struct FanExpectation {
    trial_numbers: Vec<u64>,
    tune_width: usize,
    test_width: usize,
}

fn manifest() -> Manifest {
    serde_json::from_slice(
        &fs::read(fixture_path("manifest.json")).expect("read canonical fixture manifest"),
    )
    .expect("decode canonical fixture manifest")
}

fn assert_fixture_matches_manifest(expectation: &StudyExpectation) {
    let source = fixture_path(&expectation.file);
    let temp = TempDir::new("reader");
    let copied = temp.join(&expectation.file);
    fs::copy(&source, &copied).expect("copy canonical fixture before reading");
    let storage = Arc::new(
        JournalStorage::try_new_read_only(&copied).expect("open canonical fixture read-only"),
    );
    let reader = StudyReader::try_new(
        Arc::clone(&storage) as Arc<dyn Storage>,
        StudyId::new(expectation.study_id),
    )
    .expect("hydrate canonical fixture");

    assert_eq!(reader.config().name(), expectation.name);
    assert_eq!(reader.snapshot().consistency(), SnapshotConsistency::Atomic);
    assert_eq!(reader.view().len(), expectation.trial_count);
    assert_eq!(
        reader.view().completed().count(),
        expectation.completed_count
    );
    let expected_order: Vec<u64> = (expectation.order_first..=expectation.order_last).collect();
    let actual_order: Vec<u64> = reader
        .view()
        .all()
        .map(|trial| {
            assert_eq!(trial.id, TrialId::new(trial.number.get()));
            trial.number.get()
        })
        .collect();
    assert_eq!(actual_order, expected_order);
    assert_eq!(
        reader
            .snapshot()
            .best_trial()
            .map(|trial| trial.number.get()),
        expectation.best_trial_number
    );
    assert_eq!(
        reader
            .snapshot()
            .pareto_front()
            .into_iter()
            .map(|trial| trial.number.get())
            .collect::<Vec<_>>(),
        expectation.front_trial_numbers
    );

    let raw = storage
        .read_snapshot(
            &SnapshotRequest::new(StudyId::new(expectation.study_id))
                .with_trial_state_kind(CONSTRAINT_BLOB_KIND),
        )
        .expect("read raw canonical fixture snapshot");
    for number in &expectation.declared_infeasible {
        let trial = reader.view().get((*number).into()).unwrap();
        assert_eq!(trial.constraints, vec![1.0]);
        assert!(trial.objective_value().is_some());
    }
    for number in expectation.declared_feasible_first..=expectation.declared_feasible_last {
        let trial = reader.view().get(number.into()).unwrap();
        assert_eq!(trial.constraints, vec![-1.0]);
    }
    for number in &expectation.explicit_empty {
        let trial = reader.view().get((*number).into()).unwrap();
        assert_eq!(trial.constraints, [] as [f64; 0]);
        assert!(
            raw.state(&constraint::constraint_scope(
                StudyId::new(expectation.study_id),
                TrialId::new(*number)
            ))
            .is_some()
        );
    }
    for number in &expectation.undeclared {
        let trial = reader.view().get((*number).into()).unwrap();
        assert_eq!(trial.constraints, [] as [f64; 0]);
        assert!(
            raw.state(&constraint::constraint_scope(
                StudyId::new(expectation.study_id),
                TrialId::new(*number)
            ))
            .is_none()
        );
    }
    for number in &expectation.malformed_objective {
        let trial = reader.view().get((*number).into()).unwrap();
        assert_eq!(trial.state, TrialState::Pruned);
        assert_eq!(
            trial.objective_value().unwrap().len(),
            expectation.malformed_objective_width
        );
        assert_ne!(
            expectation.malformed_objective_width,
            reader.config().directions().len()
        );
    }
    if let Some(fan) = &expectation.fan {
        for number in &fan.trial_numbers {
            let hydrated = reader
                .snapshot()
                .trial_fan(TrialId::new(*number))
                .expect("manifest fan trial exists");
            assert_eq!(hydrated.tune.len(), fan.tune_width);
            assert_eq!(hydrated.test.len(), fan.test_width);
        }
    }
}

fn assert_same_bytes(actual: &[u8], expected: &[u8], context: &str) {
    if actual == expected {
        return;
    }
    let first_difference = actual
        .iter()
        .zip(expected)
        .position(|(left, right)| left != right)
        .unwrap_or_else(|| actual.len().min(expected.len()));
    let line = String::from_utf8_lossy(&actual[..first_difference])
        .matches('\n')
        .count();
    panic!(
        "{context}: first difference at {first_difference}, lengths {} and {}; line {}:\nactual: {:?}\nexpected: {:?}",
        actual.len(),
        expected.len(),
        line + 1,
        String::from_utf8_lossy(actual).lines().nth(line),
        String::from_utf8_lossy(expected).lines().nth(line)
    );
}

#[test]
fn canonical_fixture_bytes_reproduce_from_public_writers() {
    let single = generated("single", build_single);
    let multi = generated("multi", build_multi);
    let single_again = generated("single-again", build_single);
    let multi_again = generated("multi-again", build_multi);
    assert_same_bytes(
        &single,
        &single_again,
        "single fixture is not deterministic",
    );
    assert_same_bytes(&multi, &multi_again, "multi fixture is not deterministic");

    if bless_requested() {
        fs::create_dir_all(fixture_dir()).expect("create canonical fixture directory");
        fs::write(fixture_path("single.atj"), &single).expect("write canonical single fixture");
        fs::write(fixture_path("multi.atj"), &multi).expect("write canonical multi fixture");
        return;
    }

    assert_same_bytes(
        &single,
        &fs::read(fixture_path("single.atj"))
            .expect("single fixture missing; regenerate with ATUNE_BLESS_CANONICAL_FIXTURES=1"),
        "single fixture bytes changed",
    );
    assert_same_bytes(
        &multi,
        &fs::read(fixture_path("multi.atj"))
            .expect("multi fixture missing; regenerate with ATUNE_BLESS_CANONICAL_FIXTURES=1"),
        "multi fixture bytes changed",
    );
}

#[test]
fn canonical_fixture_manifest_matches_hydrated_snapshots() {
    let manifest = manifest();
    assert_eq!(manifest.format, 1);
    assert_fixture_matches_manifest(&manifest.single);
    assert_fixture_matches_manifest(&manifest.multi);
}

#[test]
fn canonical_fixture_sources_are_not_mutated_by_reading() {
    let manifest = manifest();
    for expectation in [&manifest.single, &manifest.multi] {
        let source = fixture_path(&expectation.file);
        let before = fs::read(&source).expect("read fixture before observer");
        assert_fixture_matches_manifest(expectation);
        assert_eq!(
            fs::read(&source).expect("read fixture after observer"),
            before,
            "read-only hydration must not mutate the checked-in source"
        );
    }
}

/// The switch that rewrites this file's golden: set it to `1`.
const BLESS_CANONICAL_FIXTURES: &str = "ATUNE_BLESS_CANONICAL_FIXTURES";

/// Whether [`BLESS_CANONICAL_FIXTURES`] asks this run to rewrite the golden.
///
/// Any value but `1` fails, and so does blessing under CI: a leaked or
/// mistyped variable must not turn a golden gate into a pass that compares
/// nothing.
fn bless_requested() -> bool {
    let Some(value) = env::var_os(BLESS_CANONICAL_FIXTURES) else {
        return false;
    };
    assert!(
        value == "1",
        "{BLESS_CANONICAL_FIXTURES} must be unset or 1, not {}",
        value.display()
    );
    assert!(
        env::var_os("CI").is_none(),
        "{BLESS_CANONICAL_FIXTURES}=1 rewrites a committed golden; CI compares and never blesses"
    );
    true
}
