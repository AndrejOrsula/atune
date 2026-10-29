//! Canonical hydrated observation regressions.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "integration assertions use explicit panic messages"
)]

use atune_core::Error;
use atune_core::pareto::TrialConstraints;
use atune_core::seed_protocol::{FAN_BLOB_KIND, FAN_BLOB_VERSION, ReplicateFan, ReplicateResult};
use atune_core::space::{Assignment, Distribution, Open, ParamSpec, ParamValue, SpaceSchema};
#[cfg(feature = "system")]
use atune_core::storage::JournalStorage;
use atune_core::storage::{
    ClaimRequest, ClaimTarget, Cursor, FinalizationIntent, MemStorage, OutboxAdvanceRequest,
    OutboxPhase, Scope, SnapshotConsistency, SnapshotRequest, StateBlob, Storage, StorageSnapshot,
    TerminalOutcome, TerminalRequest,
};
use atune_core::study::{StudyBuilder, StudyConfig, StudyReader};
use atune_core::trial::{TrialState, TrialTemplate};
#[cfg(feature = "system")]
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};

#[cfg(feature = "system")]
#[derive(Debug)]
struct TempDir {
    path: std::path::PathBuf,
}

#[cfg(feature = "system")]
impl TempDir {
    fn new() -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        loop {
            let sequence = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("atune-snapshot-{}-{sequence}", std::process::id()));
            match Self::try_new(path) {
                Ok(directory) => return directory,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("create temporary directory: {error}"),
            }
        }
    }

    fn try_new(path: std::path::PathBuf) -> std::io::Result<Self> {
        // Own cleanup only after exclusively creating this directory. A stale
        // path or another live fixture must never acquire a second owner.
        fs::create_dir(&path)?;
        Ok(Self { path })
    }

    fn file(&self) -> std::path::PathBuf {
        self.path.join("study.atj")
    }
}

#[cfg(feature = "system")]
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
#[cfg(feature = "system")]
fn temporary_directory_does_not_adopt_an_occupied_path() {
    let owner = TempDir::new();
    fs::write(owner.file(), b"owned fixture").expect("write owned fixture");
    let error = TempDir::try_new(owner.path.clone())
        .expect_err("an existing directory must never receive a second cleanup owner");
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    let file_error = TempDir::try_new(owner.file())
        .expect_err("an existing file must not be adopted as a directory");
    assert_eq!(file_error.kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(
        fs::read(owner.file()).expect("original fixture remains"),
        b"owned fixture"
    );
}

fn complete_trial(
    storage: &dyn Storage,
    study: atune_core::id::StudyId,
    value: f64,
) -> atune_core::id::TrialId {
    complete_trial_values(storage, study, &[value])
}

fn complete_trial_values(
    storage: &dyn Storage,
    study: atune_core::id::StudyId,
    values: &[f64],
) -> atune_core::id::TrialId {
    let record = storage
        .create_trial(study, Some(TrialTemplate::default()))
        .expect("create trial");
    assert!(
        storage
            .try_transition(record.id, TrialState::Waiting, TrialState::Running)
            .expect("start trial")
    );
    storage.set_values(record.id, values).expect("set values");
    assert!(
        storage
            .try_transition(record.id, TrialState::Running, TrialState::Complete)
            .expect("complete trial")
    );
    record.id
}

fn prune_trial_values(
    storage: &dyn Storage,
    study: atune_core::id::StudyId,
    values: &[f64],
) -> atune_core::id::TrialId {
    let record = storage
        .create_trial(study, Some(TrialTemplate::default()))
        .expect("create trial");
    assert!(
        storage
            .try_transition(record.id, TrialState::Waiting, TrialState::Running)
            .expect("start trial")
    );
    storage
        .report(record.id, 7, values)
        .expect("store intermediate report");
    assert!(
        storage
            .try_transition(record.id, TrialState::Running, TrialState::Pruned)
            .expect("prune trial")
    );
    record.id
}

fn put_constraints(
    storage: &dyn Storage,
    study: atune_core::id::StudyId,
    trial: atune_core::id::TrialId,
    values: Vec<f64>,
) {
    storage
        .put_state(
            atune_core::pareto::constraint_scope(study, trial),
            StateBlob::encode("atune.constraints", 1, &TrialConstraints::new(values))
                .expect("encode constraints"),
        )
        .expect("store constraints");
}

fn put_fan(
    storage: &dyn Storage,
    study: atune_core::id::StudyId,
    trial: atune_core::id::TrialId,
    fan: &ReplicateFan,
) {
    storage
        .put_state(
            atune_core::seed_protocol::fan_scope(study, trial),
            StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, fan).expect("encode fan"),
        )
        .expect("store fan");
}

fn put_policy(storage: &dyn Storage, study: atune_core::id::StudyId, name: &str, policy: &Open) {
    storage
        .put_state(
            Scope::Named(study, format!("atune.space_policy.{name}")),
            StateBlob::encode("atune.space_policy", 1, policy).expect("encode policy"),
        )
        .expect("store policy");
}

fn create_pending(
    storage: &dyn Storage,
    study: atune_core::id::StudyId,
    worker: u64,
    value: f64,
) -> atune_core::storage::OutboxKey {
    let lifecycle = storage.trial_lifecycle().expect("lifecycle capability");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(atune_core::storage::ReserveAndCreateRequest::new(
            study, None,
        ))
        .expect("reserve trial")
    {
        atune_core::storage::ReservationOutcome::Created(reservation) => reservation,
        atune_core::storage::ReservationOutcome::Exhausted => {
            panic!("unbounded budget cannot be exhausted")
        }
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            atune_core::id::WorkerId::new(worker),
            1,
        ))
        .expect("claim trial");
    lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![value])),
            FinalizationIntent::default(),
        )
        .expect("commit terminal intent")
}

fn finish_outbox(storage: &dyn Storage, key: atune_core::storage::OutboxKey) {
    let lifecycle = storage.trial_lifecycle().expect("lifecycle capability");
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
                .expect("advance outbox"),
            phase.next().expect("non-done phase has successor")
        );
    }
}

fn assert_empty_reader(reader: &StudyReader, study: atune_core::id::StudyId) {
    assert_eq!(reader.id(), study);
    assert_eq!(reader.config().name(), "empty");
    assert!(reader.view().is_empty());
    assert_eq!(reader.snapshot().best_trial(), None);
    assert_eq!(
        reader.snapshot().pareto_front(),
        [] as [&atune_core::trial::FrozenTrial; 0]
    );
    assert_eq!(reader.snapshot().nadir_point(), None);
    assert_eq!(
        reader.trial_fan(atune_core::id::TrialId::new(0)).unwrap(),
        None
    );
    assert_eq!(reader.pending_finalizations(), []);
    assert!(reader.snapshot().policies().is_empty());
    assert_eq!(reader.consistency(), SnapshotConsistency::Atomic);
}

#[test]
fn empty_mem_snapshot_keeps_identity_and_atomic_marker() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let study = storage
        .create_study(StudyConfig::new("empty"))
        .expect("create study");
    let reader = StudyReader::try_new(storage, study).expect("read study");

    assert_empty_reader(&reader, study);
}

#[test]
#[cfg(feature = "system")]
fn empty_journal_snapshot_keeps_identity_and_atomic_marker() {
    let dir = TempDir::new();
    let path = dir.file();
    let writer = JournalStorage::try_new(&path).expect("open journal");
    let study = writer
        .create_study(StudyConfig::new("empty"))
        .expect("create study");
    drop(writer);

    let storage: Arc<dyn Storage> =
        Arc::new(JournalStorage::try_new_read_only(&path).expect("open read-only journal"));
    let reader = StudyReader::try_new(storage, study).expect("read study");

    assert_empty_reader(&reader, study);
}

fn assert_hydrated_constraints_fan_and_policy(storage: Arc<dyn Storage>) {
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "lr",
        Distribution::try_new_with_float(0.0, 1.0).expect("valid distribution"),
    )
    .expect("valid parameter")])
    .expect("valid space");
    let study = storage
        .create_study(StudyConfig::new("hydrated").with_space(space))
        .expect("create constrained study");

    let undeclared = complete_trial(storage.as_ref(), study, 0.0);
    let feasible = complete_trial(storage.as_ref(), study, 100.0);
    let badly_infeasible = complete_trial(storage.as_ref(), study, -100.0);
    let less_infeasible = complete_trial(storage.as_ref(), study, 50.0);
    put_constraints(storage.as_ref(), study, feasible, vec![-1.0]);
    put_constraints(storage.as_ref(), study, badly_infeasible, vec![3.0]);
    put_constraints(storage.as_ref(), study, less_infeasible, vec![1.0]);

    let fan = ReplicateFan::new(
        vec![
            ReplicateResult::new(0, 11, vec![100.0]),
            ReplicateResult::new(1, 13, vec![101.0]),
        ],
        vec![ReplicateResult::new(0, 17, vec![99.0])],
    );
    put_fan(storage.as_ref(), study, feasible, &fan);

    let lr_policy = Open::new_with_linear(0.0..=1.0).up();
    let late_policy = Open::new_with_linear(10.0..=20.0).down();
    put_policy(storage.as_ref(), study, "lr", &lr_policy);
    // This parameter is absent from both the declared schema and trial
    // assignments. Exact backends must still discover it through the named
    // prefix selector.
    put_policy(storage.as_ref(), study, "late", &late_policy);

    let reader = StudyReader::try_new(Arc::clone(&storage), study).expect("read hydrated study");
    let snapshot = reader.snapshot();
    assert_eq!(snapshot.consistency(), SnapshotConsistency::Atomic);
    let feasible_view = snapshot
        .view()
        .all()
        .find(|trial| trial.id == feasible)
        .expect("feasible trial in snapshot");
    assert_eq!(feasible_view.constraints, vec![-1.0]);
    assert_eq!(feasible_view.replicates, fan.tune);
    assert_eq!(snapshot.trial_fan(feasible), Some(&fan));
    assert_eq!(snapshot.policy_for("lr"), Some(&lr_policy));
    assert_eq!(snapshot.policy_for("late"), Some(&late_policy));
    assert_eq!(snapshot.best_trial().map(|trial| trial.id), Some(feasible));
    assert_eq!(
        snapshot
            .pareto_front()
            .into_iter()
            .map(|trial| trial.id)
            .collect::<Vec<_>>(),
        vec![feasible]
    );

    // An unchecked result cannot beat a declared result, even with a better
    // objective. A no-feasible population still exposes its least violation.
    assert_eq!(
        snapshot
            .view()
            .all()
            .find(|trial| trial.id == undeclared)
            .expect("undeclared trial in snapshot")
            .constraints,
        Vec::<f64>::new()
    );

    let all_infeasible = storage
        .create_study(StudyConfig::new("all-infeasible"))
        .expect("create all-infeasible study");
    let worse = complete_trial(storage.as_ref(), all_infeasible, 0.0);
    let better = complete_trial(storage.as_ref(), all_infeasible, 100.0);
    put_constraints(storage.as_ref(), all_infeasible, worse, vec![4.0]);
    put_constraints(storage.as_ref(), all_infeasible, better, vec![1.0]);
    let all_infeasible_reader =
        StudyReader::try_new(storage, all_infeasible).expect("read all-infeasible study");
    assert_eq!(
        all_infeasible_reader
            .snapshot()
            .best_trial()
            .map(|trial| trial.id),
        Some(better)
    );
    assert_eq!(
        all_infeasible_reader
            .snapshot()
            .pareto_front()
            .into_iter()
            .map(|trial| trial.id)
            .collect::<Vec<_>>(),
        vec![better]
    );
}

#[test]
fn mem_snapshot_hydrates_constraints_fans_policies_and_ranking() {
    assert_hydrated_constraints_fan_and_policy(Arc::new(MemStorage::new()));
}

#[test]
#[cfg(feature = "system")]
fn journal_snapshot_hydrates_constraints_fans_policies_and_ranking() {
    let dir = TempDir::new();
    let path = dir.file();
    let storage = Arc::new(JournalStorage::try_new(&path).expect("open journal"));
    assert_hydrated_constraints_fan_and_policy(storage);
}

fn assert_explicit_empty_constraints_are_undeclared(storage: Arc<dyn Storage>) {
    let study = storage
        .create_study(StudyConfig::new("empty-constraints"))
        .expect("create study");
    let unchecked = complete_trial(storage.as_ref(), study, 0.0);
    let infeasible = complete_trial(storage.as_ref(), study, 100.0);
    put_constraints(storage.as_ref(), study, unchecked, Vec::new());
    put_constraints(storage.as_ref(), study, infeasible, vec![1.0]);

    let reader = StudyReader::try_new(storage, study).expect("empty constraints are valid");
    let unchecked_view = reader
        .view()
        .all()
        .find(|trial| trial.id == unchecked)
        .expect("unchecked trial");
    assert_eq!(unchecked_view.constraints, [] as [f64; 0]);
    assert_eq!(
        reader.snapshot().best_trial().map(|trial| trial.id),
        Some(infeasible),
        "an explicit empty vector remains undeclared and cannot beat a declared trial"
    );
}

#[test]
fn mem_snapshot_accepts_explicit_empty_constraints_as_undeclared() {
    assert_explicit_empty_constraints_are_undeclared(Arc::new(MemStorage::new()));
}

#[test]
#[cfg(feature = "system")]
fn journal_snapshot_accepts_explicit_empty_constraints_as_undeclared() {
    let dir = TempDir::new();
    let storage: Arc<dyn Storage> =
        Arc::new(JournalStorage::try_new(dir.file()).expect("open journal"));
    assert_explicit_empty_constraints_are_undeclared(storage);
}

fn assert_constrained_multi_objective_without_feasible_trial(storage: Arc<dyn Storage>) {
    let config = StudyConfig::new("multi-no-feasible")
        .with_directions([
            atune_core::study::Direction::Minimize,
            atune_core::study::Direction::Maximize,
        ])
        .expect("valid directions");
    let study = storage.create_study(config).expect("create study");
    let high_violation = complete_trial_values(storage.as_ref(), study, &[0.0, 100.0]);
    let first_least_violation = complete_trial_values(storage.as_ref(), study, &[100.0, 0.0]);
    let second_least_violation = complete_trial_values(storage.as_ref(), study, &[50.0, 50.0]);
    put_constraints(storage.as_ref(), study, high_violation, vec![2.0]);
    put_constraints(storage.as_ref(), study, first_least_violation, vec![1.0]);
    put_constraints(storage.as_ref(), study, second_least_violation, vec![1.0]);

    let reader = StudyReader::try_new(storage, study).expect("read multi-objective study");
    assert_eq!(reader.snapshot().best_trial(), None);
    assert_eq!(
        reader
            .snapshot()
            .pareto_front()
            .into_iter()
            .map(|trial| trial.id)
            .collect::<Vec<_>>(),
        vec![first_least_violation, second_least_violation],
        "with no feasible trial, the least total violation defines the front"
    );
}

#[test]
fn mem_snapshot_ranks_constrained_multi_objective_without_feasible_trial() {
    assert_constrained_multi_objective_without_feasible_trial(Arc::new(MemStorage::new()));
}

#[test]
#[cfg(feature = "system")]
fn journal_snapshot_ranks_constrained_multi_objective_without_feasible_trial() {
    let dir = TempDir::new();
    let storage: Arc<dyn Storage> =
        Arc::new(JournalStorage::try_new(dir.file()).expect("open journal"));
    assert_constrained_multi_objective_without_feasible_trial(storage);
}

/// A canonical observer retains malformed objective records for diagnosis, but
/// never lets them win a ranking relation. Final `NaN` values are legal storage
/// observations; a pruned trial's last intermediate may also have the wrong
/// arity because reports are intentionally verbatim.
fn assert_malformed_objectives_are_visible_but_not_ranked(storage: Arc<dyn Storage>) {
    let study = storage
        .create_study(StudyConfig::new("malformed-objectives"))
        .expect("create study");
    let valid = complete_trial(storage.as_ref(), study, 5.0);
    let nan = complete_trial(storage.as_ref(), study, f64::NAN);
    let wrong_arity = prune_trial_values(storage.as_ref(), study, &[-100.0, 9_999.0]);

    let reader = StudyReader::try_new(storage, study).expect("read malformed objective study");
    let visible: Vec<_> = reader.view().visible().map(|trial| trial.id).collect();
    assert_eq!(visible, [valid, nan, wrong_arity]);
    assert!(
        reader
            .view()
            .all()
            .find(|trial| trial.id == nan)
            .expect("NaN trial remains visible")
            .objective_value()
            .expect("NaN objective is recorded")[0]
            .is_nan()
    );
    assert_eq!(
        reader
            .view()
            .all()
            .find(|trial| trial.id == wrong_arity)
            .expect("wrong-arity trial remains visible")
            .objective_value(),
        Some(&[-100.0, 9_999.0][..])
    );
    assert_eq!(
        reader.snapshot().best_trial().map(|trial| trial.id),
        Some(valid)
    );
    assert_eq!(
        reader
            .snapshot()
            .pareto_front()
            .into_iter()
            .map(|trial| trial.id)
            .collect::<Vec<_>>(),
        vec![valid]
    );
}

#[test]
fn mem_study_reader_keeps_malformed_objectives_visible_but_excludes_them_from_ranking() {
    assert_malformed_objectives_are_visible_but_not_ranked(Arc::new(MemStorage::new()));
}

#[test]
#[cfg(feature = "system")]
fn journal_study_reader_keeps_malformed_objectives_visible_but_excludes_them_from_ranking() {
    let dir = TempDir::new();
    let storage: Arc<dyn Storage> =
        Arc::new(JournalStorage::try_new(dir.file()).expect("open journal"));
    assert_malformed_objectives_are_visible_but_not_ranked(storage);
}

/// Canonical constraint vectors are one study-wide schema. Raw `put_state`
/// remains an opaque compatibility seam, so the hydrated snapshot must reject
/// a ragged set deterministically instead of letting the Pareto relation make
/// the rows incomparable.
fn snapshot_rejects_inconsistent_canonical_constraint_arity(storage: Arc<dyn Storage>) {
    let study = storage
        .create_study(StudyConfig::new("ragged-constraints"))
        .expect("create study");
    let first = complete_trial(storage.as_ref(), study, 0.0);
    let second = complete_trial(storage.as_ref(), study, 1.0);
    let third = complete_trial(storage.as_ref(), study, 2.0);

    // Insert out of trial order to pin that diagnostics follow the canonical
    // trial-number order, not state-write order.
    put_constraints(storage.as_ref(), study, third, vec![1.0, 2.0, 3.0]);
    put_constraints(storage.as_ref(), study, second, vec![1.0, 2.0]);
    put_constraints(storage.as_ref(), study, first, vec![1.0]);

    let error = StudyReader::try_new(storage, study)
        .expect_err("ragged canonical constraints must be rejected")
        .to_string();
    assert_eq!(
        error,
        "conflict: canonical constraint arity mismatch at trial-number#1: expected 1, got 2"
    );
}

#[test]
fn mem_snapshot_rejects_inconsistent_canonical_constraint_arity() {
    snapshot_rejects_inconsistent_canonical_constraint_arity(Arc::new(MemStorage::new()));
}

#[test]
#[cfg(feature = "system")]
fn journal_snapshot_rejects_inconsistent_canonical_constraint_arity() {
    let dir = TempDir::new();
    let storage: Arc<dyn Storage> =
        Arc::new(JournalStorage::try_new(dir.file()).expect("open journal"));
    snapshot_rejects_inconsistent_canonical_constraint_arity(storage);
}

fn assert_pending_outbox_filtering_and_order(storage: Arc<dyn Storage>) {
    let study = storage
        .create_study(StudyConfig::new("outbox"))
        .expect("create target study");
    let other_study = storage
        .create_study(StudyConfig::new("other"))
        .expect("create other study");
    let first = create_pending(storage.as_ref(), study, 20, 1.0);
    let second = create_pending(storage.as_ref(), study, 10, 2.0);
    let done = create_pending(storage.as_ref(), study, 30, 3.0);
    finish_outbox(storage.as_ref(), done);
    let foreign = create_pending(storage.as_ref(), other_study, 1, 4.0);

    let all = storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .list_outbox()
        .expect("list outboxes");
    assert_eq!(all.len(), 4);
    assert!(
        all.iter()
            .any(|record| record.key == done && record.phase.is_done())
    );
    assert!(all.iter().any(|record| record.key == foreign));

    let reader = StudyReader::try_new(storage, study).expect("read target study");
    assert_eq!(reader.consistency(), SnapshotConsistency::Atomic);
    let pending = reader.pending_finalizations();
    assert_eq!(pending.len(), 2);
    assert_eq!(
        pending.iter().map(|record| record.key).collect::<Vec<_>>(),
        [first, second]
    );
    assert!(pending.iter().all(|record| !record.phase.is_done()));
    assert_eq!(pending[0].phase, OutboxPhase::Initial);
    assert_eq!(pending[1].phase, OutboxPhase::Initial);
}

#[test]
fn mem_snapshot_filters_done_and_foreign_outboxes_in_key_order() {
    assert_pending_outbox_filtering_and_order(Arc::new(MemStorage::new()));
}

#[test]
#[cfg(feature = "system")]
fn journal_snapshot_filters_done_and_foreign_outboxes_in_key_order() {
    let dir = TempDir::new();
    let path = dir.file();
    let storage = Arc::new(JournalStorage::try_new(&path).expect("open journal"));
    assert_pending_outbox_filtering_and_order(storage);
}

#[test]
fn source_compatible_storage_default_snapshot_is_best_effort() {
    let storage: Arc<dyn Storage> = Arc::new(DefaultOnlyStorage::new());
    let study = storage
        .create_study(StudyConfig::new("default"))
        .expect("create study");
    let snapshot = storage
        .read_snapshot(&SnapshotRequest::new(study))
        .expect("read snapshot");
    assert_eq!(snapshot.consistency(), SnapshotConsistency::BestEffort);
    let reader = StudyReader::try_new(storage, study).expect("read study");
    assert_eq!(reader.consistency(), SnapshotConsistency::BestEffort);
}

#[test]
fn source_compatible_default_snapshot_has_bounded_structural_reads() {
    let storage = Arc::new(DefaultOnlyStorage::new());
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "declared",
        Distribution::try_new_with_float(0.0, 1.0).expect("valid distribution"),
    )
    .expect("valid parameter")])
    .expect("valid space");
    let study = storage
        .create_study(StudyConfig::new("default-bounded").with_space(space))
        .expect("create target study");
    let foreign = storage
        .create_study(StudyConfig::new("default-bounded-foreign"))
        .expect("create foreign study");

    let mut params = Assignment::new();
    params.insert("discovered", ParamValue::F64(0.25));
    storage
        .create_trial(study, Some(TrialTemplate::new_with_fixed_params(params)))
        .expect("create trial with discovered parameter");
    let _target_outbox = create_pending(storage.as_ref(), study, 7, 1.0);
    let _foreign_outbox = create_pending(storage.as_ref(), foreign, 8, 2.0);
    let discovered_policy = Open::new_with_linear(0.0..=1.0).up();
    put_policy(storage.as_ref(), study, "discovered", &discovered_policy);

    let reader = StudyReader::try_new(Arc::<DefaultOnlyStorage>::clone(&storage), study)
        .expect("read study");
    assert_eq!(reader.consistency(), SnapshotConsistency::BestEffort);
    assert_eq!(
        reader
            .policy_for("discovered")
            .expect("read discovered policy"),
        Some(discovered_policy)
    );
    // Each pass reads five canonical state slots per target trial (the
    // fourth is the `atune.lineage` record, the fifth the `atune.estimate`
    // record), then one configured policy slot on pass one and two policy
    // slots on pass two.
    assert_eq!(
        storage.read_counts(),
        DefaultReadCounts {
            trial_list: 2,
            state: 23,
            trial: 4,
            outbox_list: 2,
        },
        "one repeat discovers a policy name absent from immutable config"
    );
}

/// Raw storage snapshots intentionally keep exact scopes verbatim. Typed
/// [`StudyReader`] hydration owns the one-study isolation boundary.
fn assert_raw_snapshot_explicit_foreign_scope_remains_verbatim(storage: &dyn Storage) {
    let study = storage
        .create_study(StudyConfig::new("raw-target"))
        .expect("create target study");
    let foreign = storage
        .create_study(StudyConfig::new("raw-foreign"))
        .expect("create foreign study");
    let foreign_trial = storage
        .create_trial(foreign, None)
        .expect("create foreign trial")
        .id;
    let scopes = [
        Scope::Study(foreign),
        Scope::Sampler(foreign),
        Scope::Scheduler(foreign),
        Scope::Trial(foreign_trial),
        Scope::Named(foreign, "plugin.state".to_owned()),
    ];
    let blob = StateBlob::new("plugin", 1, serde_json::json!({ "foreign": true }));
    for scope in &scopes {
        storage
            .put_state(scope.clone(), blob.clone())
            .expect("store foreign state");
    }

    let snapshot = storage
        .read_snapshot(&SnapshotRequest::new(study).with_scopes(scopes.clone()))
        .expect("read raw snapshot");
    for scope in &scopes {
        assert_eq!(snapshot.state(scope), Some(&blob));
    }
}

#[test]
fn raw_snapshot_explicit_foreign_scope_remains_verbatim() {
    let storage = Arc::new(MemStorage::new());
    assert_raw_snapshot_explicit_foreign_scope_remains_verbatim(storage.as_ref());
}

#[test]
#[cfg(feature = "system")]
fn journal_raw_snapshot_explicit_foreign_scope_remains_verbatim() {
    let dir = TempDir::new();
    let storage: Arc<dyn Storage> =
        Arc::new(JournalStorage::try_new(dir.file()).expect("open journal"));
    assert_raw_snapshot_explicit_foreign_scope_remains_verbatim(storage.as_ref());
}

#[test]
fn reader_refresh_failure_preserves_previous_snapshot() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let study = storage
        .create_study(StudyConfig::new("refresh-failure"))
        .expect("create study");
    let trial = complete_trial(storage.as_ref(), study, 1.0);
    let mut reader = StudyReader::try_new(Arc::clone(&storage), study).expect("read study");
    let before = reader.snapshot().clone();

    storage
        .put_state(
            atune_core::pareto::constraint_scope(study, trial),
            StateBlob::new("atune.constraints", 1, serde_json::json!(null)),
        )
        .expect("store malformed constraints");

    assert!(matches!(reader.refresh(), Err(Error::Storage(_))));
    assert_eq!(reader.snapshot(), &before);
}

#[test]
fn reader_refresh_reuses_the_immutable_study_config() {
    let storage = Arc::new(DefaultOnlyStorage::new());
    let study = storage
        .create_study(StudyConfig::new("config-immutable"))
        .expect("create study");
    complete_trial(storage.as_ref(), study, 1.0);
    let mut reader = StudyReader::try_new(Arc::<DefaultOnlyStorage>::clone(&storage), study)
        .expect("read study");
    assert_eq!(storage.config_reads(), 1);

    reader.refresh().expect("refresh study");
    assert_eq!(storage.config_reads(), 1);
}

#[test]
fn reader_uses_only_config_and_snapshot_seams_and_preserves_failed_refresh() {
    let backend = Arc::new(MemStorage::new());
    let study = backend
        .create_study(StudyConfig::new("reader-seams"))
        .expect("create study");
    complete_trial(backend.as_ref(), study, 1.0);

    let spy = Arc::new(ReaderStorageSpy::new(backend));
    let mut reader =
        StudyReader::try_new(Arc::<ReaderStorageSpy>::clone(&spy), study).expect("read study");
    let before = reader.snapshot().clone();
    reader.refresh().expect("refresh study");
    spy.fail_next_snapshot();
    let _ = reader.refresh().expect_err("failed read must be returned");

    assert_eq!(reader.snapshot(), &before);
    assert_eq!(spy.config_reads(), 1, "refresh retains the original config");
    assert_eq!(spy.snapshot_reads(), 3, "new plus two refresh reads");
    assert_eq!(
        spy.calls(),
        [
            "study_config",
            "read_snapshot",
            "read_snapshot",
            "read_snapshot",
        ],
        "observer reads only its two read seams"
    );
    assert!(
        spy.forbidden_calls().is_empty(),
        "observer must not open recovery, restore, or writer seams"
    );
}

/// A read-only facade around a real backend. All CRUD and capability methods
/// record an attempted call and return an error; only the two seams an
/// observer is allowed to use are delegated.
struct ReaderStorageSpy {
    inner: Arc<MemStorage>,
    calls: Mutex<Vec<&'static str>>,
    forbidden_calls: Mutex<Vec<&'static str>>,
    fail_next_snapshot: AtomicUsize,
}

impl ReaderStorageSpy {
    fn new(inner: Arc<MemStorage>) -> Self {
        Self {
            inner,
            calls: Mutex::new(Vec::new()),
            forbidden_calls: Mutex::new(Vec::new()),
            fail_next_snapshot: AtomicUsize::new(0),
        }
    }

    fn record_read(&self, name: &'static str) {
        self.calls.lock().expect("spy calls lock").push(name);
    }

    fn forbidden<T>(&self, name: &'static str) -> atune_core::Result<T> {
        self.forbidden_calls
            .lock()
            .expect("spy forbidden calls lock")
            .push(name);
        Err(Error::Unsupported(format!("observer spy rejected {name}")))
    }

    fn config_reads(&self) -> usize {
        self.calls()
            .into_iter()
            .filter(|name| *name == "study_config")
            .count()
    }

    fn snapshot_reads(&self) -> usize {
        self.calls()
            .into_iter()
            .filter(|name| *name == "read_snapshot")
            .count()
    }

    fn calls(&self) -> Vec<&'static str> {
        self.calls.lock().expect("spy calls lock").clone()
    }

    fn forbidden_calls(&self) -> Vec<&'static str> {
        self.forbidden_calls
            .lock()
            .expect("spy forbidden calls lock")
            .clone()
    }

    fn fail_next_snapshot(&self) {
        self.fail_next_snapshot.store(1, Ordering::Relaxed);
    }
}

impl Storage for ReaderStorageSpy {
    fn create_study(&self, _cfg: StudyConfig) -> atune_core::Result<atune_core::id::StudyId> {
        self.forbidden("create_study")
    }

    fn study_config(&self, study: atune_core::id::StudyId) -> atune_core::Result<StudyConfig> {
        self.record_read("study_config");
        self.inner.study_config(study)
    }

    fn study_user_attrs(
        &self,
        _study: atune_core::id::StudyId,
    ) -> atune_core::Result<atune_core::attrs::UserAttrs> {
        self.forbidden("study_user_attrs")
    }

    fn set_study_user_attr(
        &self,
        _study: atune_core::id::StudyId,
        _key: &str,
        _value: serde_json::Value,
    ) -> atune_core::Result<()> {
        self.forbidden("set_study_user_attr")
    }

    fn create_trial(
        &self,
        _study: atune_core::id::StudyId,
        _template: Option<TrialTemplate>,
    ) -> atune_core::Result<atune_core::trial::TrialRecord> {
        self.forbidden("create_trial")
    }

    fn try_transition(
        &self,
        _trial: atune_core::id::TrialId,
        _from: TrialState,
        _to: TrialState,
    ) -> atune_core::Result<bool> {
        self.forbidden("try_transition")
    }

    fn write_params(
        &self,
        _trial: atune_core::id::TrialId,
        _batch: &[(String, Distribution, ParamValue)],
    ) -> atune_core::Result<()> {
        self.forbidden("write_params")
    }

    fn report(
        &self,
        _trial: atune_core::id::TrialId,
        _step: u64,
        _values: &[f64],
    ) -> atune_core::Result<()> {
        self.forbidden("report")
    }

    fn set_values(
        &self,
        _trial: atune_core::id::TrialId,
        _values: &[f64],
    ) -> atune_core::Result<()> {
        self.forbidden("set_values")
    }

    fn set_error(&self, _trial: atune_core::id::TrialId, _message: &str) -> atune_core::Result<()> {
        self.forbidden("set_error")
    }

    fn heartbeat(
        &self,
        _trial: atune_core::id::TrialId,
        _now_millis: u64,
    ) -> atune_core::Result<()> {
        self.forbidden("heartbeat")
    }

    fn put_state(&self, _scope: Scope, _blob: StateBlob) -> atune_core::Result<()> {
        self.forbidden("put_state")
    }

    fn get_state(&self, _scope: Scope) -> atune_core::Result<Option<StateBlob>> {
        self.forbidden("get_state")
    }

    fn read_snapshot(&self, request: &SnapshotRequest) -> atune_core::Result<StorageSnapshot> {
        self.record_read("read_snapshot");
        if self
            .fail_next_snapshot
            .compare_exchange(1, 0, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return Err(Error::Storage("observer spy snapshot failure".into()));
        }
        self.inner.read_snapshot(request)
    }

    fn trial_lifecycle(&self) -> Option<&dyn atune_core::storage::TrialLifecycleStorage> {
        self.forbidden_calls
            .lock()
            .expect("spy forbidden calls lock")
            .push("trial_lifecycle");
        None
    }

    fn study_catalog(&self) -> Option<&dyn atune_core::storage::StudyCatalog> {
        self.forbidden_calls
            .lock()
            .expect("spy forbidden calls lock")
            .push("study_catalog");
        None
    }

    fn sync(
        &self,
        _study: atune_core::id::StudyId,
        _cursor: Cursor,
    ) -> atune_core::Result<(Vec<atune_core::trial::TrialDelta>, Cursor)> {
        self.forbidden("sync")
    }

    fn get_trial(
        &self,
        _trial: atune_core::id::TrialId,
    ) -> atune_core::Result<atune_core::trial::FrozenTrial> {
        self.forbidden("get_trial")
    }

    fn set_trial_user_attr(
        &self,
        _trial: atune_core::id::TrialId,
        _key: &str,
        _value: serde_json::Value,
    ) -> atune_core::Result<()> {
        self.forbidden("set_trial_user_attr")
    }
}

fn assert_refresh_catches_state_only_writes<F>(
    writer: &dyn Storage,
    reader_storage: Arc<dyn Storage>,
    before_refresh: F,
) where
    F: FnOnce(),
{
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "lr",
        Distribution::try_new_with_float(0.0, 1.0).expect("valid distribution"),
    )
    .expect("valid parameter")])
    .expect("valid space");
    let study = writer
        .create_study(StudyConfig::new("refresh").with_space(space))
        .expect("create study");
    let worse_objective = complete_trial(writer, study, 0.0);
    let better_objective = complete_trial(writer, study, 100.0);
    let mut reader = StudyReader::try_new(reader_storage, study).expect("read study");
    assert_eq!(
        reader.snapshot().best_trial().map(|trial| trial.id),
        Some(worse_objective),
        "without declared constraints objective ranking remains unchanged"
    );

    let fan = ReplicateFan::new_with_tune(vec![ReplicateResult::new(0, 31, vec![100.0])]);
    put_constraints(writer, study, better_objective, vec![-1.0]);
    put_fan(writer, study, better_objective, &fan);
    let policy = Open::new_with_linear(0.0..=1.0).up();
    put_policy(writer, study, "lr", &policy);
    before_refresh();

    reader.refresh().expect("refresh reader");
    assert_eq!(
        reader.snapshot().best_trial().map(|trial| trial.id),
        Some(better_objective),
        "refresh must observe a state-only constraint write"
    );
    assert_eq!(
        reader
            .snapshot()
            .view()
            .all()
            .find(|trial| trial.id == better_objective)
            .expect("hydrated trial")
            .constraints,
        vec![-1.0]
    );
    assert_eq!(reader.snapshot().trial_fan(better_objective), Some(&fan));
    assert_eq!(reader.snapshot().policy_for("lr"), Some(&policy));
}

#[test]
fn mem_reader_refreshes_state_only_constraint_fan_and_policy_writes() {
    let storage = Arc::new(MemStorage::new());
    assert_refresh_catches_state_only_writes(Arc::clone(&storage).as_ref(), storage, || {});
}

#[test]
#[cfg(feature = "system")]
fn journal_read_only_refreshes_state_only_writes_without_mutating_file() {
    let dir = TempDir::new();
    let path = dir.file();
    let writer = Arc::new(JournalStorage::try_new(&path).expect("open journal"));
    let reader_storage: Arc<dyn Storage> =
        Arc::new(JournalStorage::try_new_read_only(&path).expect("open read-only journal"));
    let mut before = None;
    assert_refresh_catches_state_only_writes(writer.as_ref(), reader_storage, || {
        before = Some(fs::read(&path).expect("read journal before refresh"));
    });
    assert_eq!(
        fs::read(&path).expect("read journal after refresh"),
        before.expect("capture journal before refresh")
    );
}

/// Snapshot fan hydration keeps the historical shared-slot compatibility
/// rule: a legacy fan is accepted only when its canonical key is absent, and a
/// retry sibling is not mistaken for a fan.
#[test]
fn snapshot_legacy_fan_fallback_and_retry_sibling_are_explicit() {
    let storage = MemStorage::new();
    let study = storage
        .create_study(StudyConfig::new("legacy-fan-fallback"))
        .expect("create study");
    let legacy_trial = complete_trial(&storage, study, 0.0);
    let retry_trial = complete_trial(&storage, study, 1.0);
    let fan = ReplicateFan::new_with_tune(vec![ReplicateResult::new(0, 7, vec![0.75])]);

    storage
        .put_state(
            Scope::Trial(legacy_trial),
            StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, &fan).expect("encode legacy fan"),
        )
        .expect("store legacy fan");
    storage
        .put_state(
            Scope::Trial(retry_trial),
            StateBlob::new("atune.retry", 1, serde_json::json!({ "attempt": 1 })),
        )
        .expect("store retry sibling");

    let reader = StudyReader::try_new(Arc::new(storage), study).expect("read legacy fan");
    assert_eq!(reader.snapshot().trial_fan(legacy_trial), Some(&fan));
    assert_eq!(reader.snapshot().trial_fan(retry_trial), None);
}

/// A canonical fan blob is authoritative. Malformed, newer, or unknown
/// canonical state must fail closed rather than falling back to a valid legacy
/// shared-slot value.
#[test]
fn snapshot_canonical_fan_errors_never_fall_back_to_legacy() {
    let cases = [
        (
            "malformed",
            FAN_BLOB_VERSION,
            serde_json::json!(null),
            false,
        ),
        ("newer", FAN_BLOB_VERSION + 1, serde_json::json!({}), false),
        (
            "unknown-kind",
            FAN_BLOB_VERSION,
            serde_json::json!({}),
            true,
        ),
    ];

    for (name, version, data, unknown_kind) in cases {
        let storage = MemStorage::new();
        let study = storage
            .create_study(StudyConfig::new(format!("canonical-fan-{name}")))
            .expect("create study");
        let trial = complete_trial(&storage, study, 0.0);
        let legacy = ReplicateFan::new_with_tune(vec![ReplicateResult::new(0, 9, vec![0.5])]);
        storage
            .put_state(
                Scope::Trial(trial),
                StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, &legacy)
                    .expect("encode legacy fan"),
            )
            .expect("store legacy fan");
        storage
            .put_state(
                atune_core::seed_protocol::fan_scope(study, trial),
                StateBlob::new(
                    if unknown_kind {
                        "third-party.fan"
                    } else {
                        FAN_BLOB_KIND
                    },
                    version,
                    data,
                ),
            )
            .expect("store canonical fan");

        let result = StudyReader::try_new(Arc::new(storage), study);
        if unknown_kind || version != FAN_BLOB_VERSION {
            assert!(matches!(result, Err(Error::Incompatible { .. })));
        } else {
            assert!(matches!(result, Err(Error::Storage(_))));
        }
    }
}

/// A same-version fan payload must still satisfy the producer's row shape:
/// every replicate carries one objective value for this one-objective study.
/// Deserializing the outer struct alone is not enough; accepting this payload
/// would attach malformed rows to the canonical snapshot.
#[test]
fn snapshot_rejects_same_version_fan_with_wrong_row_arity() {
    let storage = MemStorage::new();
    let study = storage
        .create_study(StudyConfig::new("malformed-fan"))
        .expect("create study");
    let trial = complete_trial(&storage, study, 0.0);
    let malformed = ReplicateFan::new_with_tune(vec![ReplicateResult::new(0, 7, vec![0.0, 1.0])]);
    put_fan(&storage, study, trial, &malformed);

    assert!(matches!(
        StudyReader::try_new(Arc::new(storage), study),
        Err(Error::Conflict(_))
    ));
}

/// Unknown data in the historical shared slot is incompatible, not silently
/// absent. This preserves the existing typed-state contract for plugin data.
#[test]
fn snapshot_unknown_legacy_fan_kind_is_incompatible() {
    let storage = MemStorage::new();
    let study = storage
        .create_study(StudyConfig::new("unknown-legacy-fan"))
        .expect("create study");
    let trial = complete_trial(&storage, study, 0.0);
    storage
        .put_state(
            Scope::Trial(trial),
            StateBlob::new("third-party", 1, serde_json::json!({})),
        )
        .expect("store unknown legacy state");

    assert!(matches!(
        StudyReader::try_new(Arc::new(storage), study),
        Err(Error::Incompatible { .. })
    ));
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct SnapshotMetric {
    metric: String,
    outcome: String,
    value: Option<u64>,
    operation: Option<u64>,
}

impl tracing::field::Visit for SnapshotMetric {
    fn record_debug(&mut self, _field: &tracing::field::Field, _value: &dyn std::fmt::Debug) {}

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        match field.name() {
            "metric" => value.clone_into(&mut self.metric),
            "outcome" => value.clone_into(&mut self.outcome),
            _ => {}
        }
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        match field.name() {
            "value" => self.value = Some(value),
            "operation" => self.operation = Some(value),
            _ => {}
        }
    }
}

#[derive(Debug, Clone)]
struct SnapshotMetricCapture(Arc<Mutex<Vec<SnapshotMetric>>>);

impl tracing::Subscriber for SnapshotMetricCapture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == atune_core::telemetry::METRICS_TARGET
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut metric = SnapshotMetric::default();
        event.record(&mut metric);
        self.0.lock().expect("metric capture lock").push(metric);
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

/// Opens tracing's process-global interest gate before any snapshot metric is
/// recorded. A scoped capture alone is order-dependent: an earlier metric call
/// under `NoSubscriber` can cache a disabled callsite interest.
fn open_global_metrics_gate() {
    #[derive(Debug)]
    struct Permissive;

    impl tracing::Subscriber for Permissive {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, _event: &tracing::Event<'_>) {}

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    static OPEN: Once = Once::new();
    OPEN.call_once(|| {
        let _ = tracing::subscriber::set_global_default(Permissive);
    });
}

/// One hydrated read reports its structural work with bounded metric names,
/// exact counts, and no operation correlation because a snapshot is an
/// observation rather than a lifecycle operation.
#[test]
fn snapshot_emits_structural_counts_once_per_read() {
    open_global_metrics_gate();
    // Warm the callsite through the process-global gate before the scoped
    // capture is installed.
    atune_core::telemetry::record(
        atune_core::telemetry::Metric::SnapshotTrials,
        atune_core::telemetry::Outcome::Ok,
        0,
        atune_core::telemetry::OperationId::NONE,
    );
    let events = Arc::new(Mutex::new(Vec::new()));
    let capture = SnapshotMetricCapture(Arc::clone(&events));

    let storage = Arc::new(MemStorage::new());
    let study = storage
        .create_study(StudyConfig::new("snapshot-metrics"))
        .expect("create study");
    let first = complete_trial(storage.as_ref(), study, 0.0);
    let _second = complete_trial(storage.as_ref(), study, 1.0);
    let fan = ReplicateFan::new_with_tune(vec![ReplicateResult::new(0, 31, vec![0.5])]);
    put_fan(storage.as_ref(), study, first, &fan);
    let _pending = create_pending(storage.as_ref(), study, 7, 2.0);

    tracing::subscriber::with_default(capture, || {
        StudyReader::try_new(Arc::<MemStorage>::clone(&storage), study).expect("read study");
    });

    let events = events.lock().expect("metric capture lock").clone();
    assert_eq!(
        events,
        [
            SnapshotMetric {
                metric: "snapshot_trials".into(),
                outcome: "ok".into(),
                value: Some(3),
                operation: Some(0),
            },
            SnapshotMetric {
                metric: "snapshot_state_entries".into(),
                outcome: "ok".into(),
                value: Some(1),
                operation: Some(0),
            },
            SnapshotMetric {
                metric: "snapshot_pending_outbox".into(),
                outcome: "ok".into(),
                value: Some(1),
                operation: Some(0),
            },
        ]
    );
}

#[test]
#[cfg(feature = "system")]
fn journal_snapshot_emits_structural_counts_once_per_read() {
    open_global_metrics_gate();
    // Exercise the same order-independent gate as the in-memory snapshot.
    atune_core::telemetry::record(
        atune_core::telemetry::Metric::SnapshotTrials,
        atune_core::telemetry::Outcome::Ok,
        0,
        atune_core::telemetry::OperationId::NONE,
    );
    let events = Arc::new(Mutex::new(Vec::new()));
    let capture = SnapshotMetricCapture(Arc::clone(&events));

    let dir = TempDir::new();
    let storage = Arc::new(JournalStorage::try_new(dir.file()).expect("open journal"));
    let study = storage
        .create_study(StudyConfig::new("journal-snapshot-metrics"))
        .expect("create study");
    let first = complete_trial(storage.as_ref(), study, 0.0);
    let _second = complete_trial(storage.as_ref(), study, 1.0);
    let fan = ReplicateFan::new_with_tune(vec![ReplicateResult::new(0, 31, vec![0.5])]);
    put_fan(storage.as_ref(), study, first, &fan);
    let _pending = create_pending(storage.as_ref(), study, 7, 2.0);

    tracing::subscriber::with_default(capture, || {
        StudyReader::try_new(storage, study).expect("read journal study");
    });

    let events = events.lock().expect("metric capture lock").clone();
    assert_eq!(
        events,
        [
            SnapshotMetric {
                metric: "snapshot_trials".into(),
                outcome: "ok".into(),
                value: Some(3),
                operation: Some(0),
            },
            SnapshotMetric {
                metric: "snapshot_state_entries".into(),
                outcome: "ok".into(),
                value: Some(1),
                operation: Some(0),
            },
            SnapshotMetric {
                metric: "snapshot_pending_outbox".into(),
                outcome: "ok".into(),
                value: Some(1),
                operation: Some(0),
            },
        ]
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DefaultReadCounts {
    trial_list: usize,
    state: usize,
    trial: usize,
    outbox_list: usize,
}

/// Lifecycle forwarding seam used to count the default snapshot's outbox list.
struct CountingLifecycle {
    inner: Arc<MemStorage>,
    list_outbox_reads: AtomicUsize,
}

impl CountingLifecycle {
    fn new(inner: Arc<MemStorage>) -> Self {
        Self {
            inner,
            list_outbox_reads: AtomicUsize::new(0),
        }
    }

    fn list_outbox_reads(&self) -> usize {
        self.list_outbox_reads.load(Ordering::Relaxed)
    }
}

impl atune_core::storage::TrialLifecycleStorage for CountingLifecycle {
    fn reserve_and_create_if_budget(
        &self,
        request: atune_core::storage::ReserveAndCreateRequest,
    ) -> atune_core::Result<atune_core::storage::ReservationOutcome> {
        self.inner
            .trial_lifecycle()
            .expect("lifecycle capability")
            .reserve_and_create_if_budget(request)
    }

    fn abandon(&self, request: atune_core::storage::AbandonRequest) -> atune_core::Result<bool> {
        self.inner
            .trial_lifecycle()
            .expect("lifecycle capability")
            .abandon(request)
    }

    fn observe(
        &self,
        trial: atune_core::id::TrialId,
    ) -> atune_core::Result<atune_core::storage::LeaseObservation> {
        self.inner
            .trial_lifecycle()
            .expect("lifecycle capability")
            .observe(trial)
    }

    fn claim(
        &self,
        request: ClaimRequest,
    ) -> atune_core::Result<atune_core::storage::TrialOwnerToken> {
        self.inner
            .trial_lifecycle()
            .expect("lifecycle capability")
            .claim(request)
    }

    fn renew(
        &self,
        request: atune_core::storage::RenewRequest,
    ) -> atune_core::Result<atune_core::storage::LeaseObservation> {
        self.inner
            .trial_lifecycle()
            .expect("lifecycle capability")
            .renew(request)
    }

    fn fail_stale(
        &self,
        request: atune_core::storage::FailStaleRequest,
    ) -> atune_core::Result<bool> {
        self.inner
            .trial_lifecycle()
            .expect("lifecycle capability")
            .fail_stale(request)
    }

    fn fenced_mutate(
        &self,
        request: atune_core::storage::FencedMutationRequest,
    ) -> atune_core::Result<()> {
        self.inner
            .trial_lifecycle()
            .expect("lifecycle capability")
            .fenced_mutate(request)
    }

    fn terminal(&self, request: TerminalRequest) -> atune_core::Result<()> {
        self.inner
            .trial_lifecycle()
            .expect("lifecycle capability")
            .terminal(request)
    }

    fn terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> atune_core::Result<atune_core::storage::OutboxKey> {
        self.inner
            .trial_lifecycle()
            .expect("lifecycle capability")
            .terminal_with_intent(request, intent)
    }

    fn list_outbox(&self) -> atune_core::Result<Vec<atune_core::storage::OutboxRecord>> {
        self.list_outbox_reads.fetch_add(1, Ordering::Relaxed);
        self.inner
            .trial_lifecycle()
            .expect("lifecycle capability")
            .list_outbox()
    }
}

/// A source-compatible third-party backend that has not opted into the
/// built-in atomic snapshot override.
struct DefaultOnlyStorage {
    inner: Arc<MemStorage>,
    lifecycle: CountingLifecycle,
    config_reads: AtomicUsize,
    trial_list_reads: AtomicUsize,
    state_reads: AtomicUsize,
    trial_reads: AtomicUsize,
}

impl DefaultOnlyStorage {
    fn new() -> Self {
        let inner = Arc::new(MemStorage::new());
        Self {
            lifecycle: CountingLifecycle::new(Arc::clone(&inner)),
            inner,
            config_reads: AtomicUsize::new(0),
            trial_list_reads: AtomicUsize::new(0),
            state_reads: AtomicUsize::new(0),
            trial_reads: AtomicUsize::new(0),
        }
    }

    fn config_reads(&self) -> usize {
        self.config_reads.load(Ordering::Relaxed)
    }

    fn read_counts(&self) -> DefaultReadCounts {
        DefaultReadCounts {
            trial_list: self.trial_list_reads.load(Ordering::Relaxed),
            state: self.state_reads.load(Ordering::Relaxed),
            trial: self.trial_reads.load(Ordering::Relaxed),
            outbox_list: self.lifecycle.list_outbox_reads(),
        }
    }
}

impl Storage for DefaultOnlyStorage {
    fn create_study(&self, cfg: StudyConfig) -> atune_core::Result<atune_core::id::StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: atune_core::id::StudyId) -> atune_core::Result<StudyConfig> {
        self.config_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.study_config(study)
    }

    fn create_trial(
        &self,
        study: atune_core::id::StudyId,
        template: Option<TrialTemplate>,
    ) -> atune_core::Result<atune_core::trial::TrialRecord> {
        self.inner.create_trial(study, template)
    }

    fn try_transition(
        &self,
        trial: atune_core::id::TrialId,
        from: TrialState,
        to: TrialState,
    ) -> atune_core::Result<bool> {
        self.inner.try_transition(trial, from, to)
    }

    fn write_params(
        &self,
        trial: atune_core::id::TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> atune_core::Result<()> {
        self.inner.write_params(trial, batch)
    }

    fn report(
        &self,
        trial: atune_core::id::TrialId,
        step: u64,
        values: &[f64],
    ) -> atune_core::Result<()> {
        self.inner.report(trial, step, values)
    }

    fn set_values(&self, trial: atune_core::id::TrialId, values: &[f64]) -> atune_core::Result<()> {
        self.inner.set_values(trial, values)
    }

    fn set_error(&self, trial: atune_core::id::TrialId, message: &str) -> atune_core::Result<()> {
        self.inner.set_error(trial, message)
    }

    fn heartbeat(&self, trial: atune_core::id::TrialId, now_millis: u64) -> atune_core::Result<()> {
        self.inner.heartbeat(trial, now_millis)
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> atune_core::Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: Scope) -> atune_core::Result<Option<StateBlob>> {
        self.state_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.get_state(scope)
    }

    fn sync(
        &self,
        study: atune_core::id::StudyId,
        cursor: Cursor,
    ) -> atune_core::Result<(Vec<atune_core::trial::TrialDelta>, Cursor)> {
        self.trial_list_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.sync(study, cursor)
    }

    fn get_trial(
        &self,
        trial: atune_core::id::TrialId,
    ) -> atune_core::Result<atune_core::trial::FrozenTrial> {
        self.trial_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.get_trial(trial)
    }

    fn trial_lifecycle(&self) -> Option<&dyn atune_core::storage::TrialLifecycleStorage> {
        Some(&self.lifecycle)
    }
}

/// Counts the canonical snapshot seam while retaining the source-compatible
/// backend's default best-effort implementation underneath.
struct LineageStorageSpy {
    inner: DefaultOnlyStorage,
    snapshot_reads: AtomicUsize,
}

impl LineageStorageSpy {
    fn new() -> Self {
        Self {
            inner: DefaultOnlyStorage::new(),
            snapshot_reads: AtomicUsize::new(0),
        }
    }

    fn snapshot_reads(&self) -> usize {
        self.snapshot_reads.load(Ordering::Relaxed)
    }
}

impl Storage for LineageStorageSpy {
    fn create_study(&self, cfg: StudyConfig) -> atune_core::Result<atune_core::id::StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: atune_core::id::StudyId) -> atune_core::Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn create_trial(
        &self,
        study: atune_core::id::StudyId,
        template: Option<TrialTemplate>,
    ) -> atune_core::Result<atune_core::trial::TrialRecord> {
        self.inner.create_trial(study, template)
    }

    fn try_transition(
        &self,
        trial: atune_core::id::TrialId,
        from: TrialState,
        to: TrialState,
    ) -> atune_core::Result<bool> {
        self.inner.try_transition(trial, from, to)
    }

    fn write_params(
        &self,
        trial: atune_core::id::TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> atune_core::Result<()> {
        self.inner.write_params(trial, batch)
    }

    fn report(
        &self,
        trial: atune_core::id::TrialId,
        step: u64,
        values: &[f64],
    ) -> atune_core::Result<()> {
        self.inner.report(trial, step, values)
    }

    fn set_values(&self, trial: atune_core::id::TrialId, values: &[f64]) -> atune_core::Result<()> {
        self.inner.set_values(trial, values)
    }

    fn set_error(&self, trial: atune_core::id::TrialId, message: &str) -> atune_core::Result<()> {
        self.inner.set_error(trial, message)
    }

    fn heartbeat(&self, trial: atune_core::id::TrialId, now_millis: u64) -> atune_core::Result<()> {
        self.inner.heartbeat(trial, now_millis)
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> atune_core::Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: Scope) -> atune_core::Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn read_snapshot(&self, request: &SnapshotRequest) -> atune_core::Result<StorageSnapshot> {
        self.snapshot_reads.fetch_add(1, Ordering::Relaxed);
        Storage::read_snapshot(&self.inner, request)
    }

    fn sync(
        &self,
        study: atune_core::id::StudyId,
        cursor: Cursor,
    ) -> atune_core::Result<(Vec<atune_core::trial::TrialDelta>, Cursor)> {
        self.inner.sync(study, cursor)
    }

    fn get_trial(
        &self,
        trial: atune_core::id::TrialId,
    ) -> atune_core::Result<atune_core::trial::FrozenTrial> {
        self.inner.get_trial(trial)
    }

    fn trial_lifecycle(&self) -> Option<&dyn atune_core::storage::TrialLifecycleStorage> {
        // Writable load needs the current lifecycle capabilities. Snapshot
        // reads still exercise DefaultOnlyStorage's counted fallback above.
        self.inner.inner.trial_lifecycle()
    }
}

#[test]
fn lineage_uses_one_hydrated_snapshot_and_preserves_genealogy() {
    let storage = Arc::new(LineageStorageSpy::new());
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "lr",
        Distribution::try_new_with_float(0.0, 1.0).expect("valid distribution"),
    )
    .expect("valid parameter")])
    .expect("valid space");
    let study_id = storage
        .create_study(StudyConfig::new("lineage-snapshot").with_space(space))
        .expect("create study");

    let mut root_params = Assignment::new();
    root_params.insert("lr", ParamValue::F64(0.1));
    let root = storage
        .create_trial(
            study_id,
            Some(TrialTemplate::new_with_fixed_params(root_params)),
        )
        .expect("create root");
    assert!(
        storage
            .try_transition(root.id, TrialState::Waiting, TrialState::Running)
            .expect("start root")
    );
    storage
        .set_values(root.id, &[5.0])
        .expect("finish root values");
    assert!(
        storage
            .try_transition(root.id, TrialState::Running, TrialState::Complete)
            .expect("complete root")
    );

    let mut child_params = Assignment::new();
    child_params.insert("lr", ParamValue::F64(0.12));
    let child = storage
        .create_trial(
            study_id,
            Some(TrialTemplate::new_with_parent_and_mutation(
                root.id,
                child_params,
            )),
        )
        .expect("create child");
    assert!(
        storage
            .try_transition(child.id, TrialState::Waiting, TrialState::Running)
            .expect("start child")
    );
    storage
        .set_values(child.id, &[3.0])
        .expect("finish child values");
    assert!(
        storage
            .try_transition(child.id, TrialState::Running, TrialState::Complete)
            .expect("complete child")
    );

    let study = StudyBuilder::new()
        .storage(Arc::<LineageStorageSpy>::clone(&storage))
        .load(study_id)
        .expect("load study");
    assert_eq!(storage.snapshot_reads(), 0, "load uses the raw resume seam");

    let lineage = study.lineage().expect("read lineage");

    assert_eq!(storage.snapshot_reads(), 1, "lineage reads one snapshot");
    assert_eq!(
        lineage
            .iter()
            .map(|entry| entry.number.get())
            .collect::<Vec<_>>(),
        [0, 1]
    );
    assert_eq!(lineage[0].parent, None);
    assert_eq!(lineage[0].value, Some(5.0));
    assert_eq!(lineage[1].parent, Some(root.id));
    assert_eq!(lineage[1].mutation.get("lr"), Some(&ParamValue::F64(0.12)));
    assert_eq!(lineage[1].value, Some(3.0));
}
