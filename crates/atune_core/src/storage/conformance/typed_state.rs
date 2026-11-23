//! Typed-state conformance checks: state blobs, trial side resources, typed
//! trial interfaces, per-seed sub-results, and user attributes.

use super::support;
use crate::checkpoint::{CHECKPOINT_BLOB_KIND, CHECKPOINT_BLOB_VERSION, TrialCheckpoints};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, WorkerId};
use crate::pareto::constraint;
use crate::pareto::constraint::{CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION};
use crate::seed_protocol::{
    FAN_BLOB_KIND, FAN_BLOB_VERSION, ReplicateFan, ReplicateResult, SeedProtocol,
};
use crate::storage::{
    ClaimRequest, ClaimTarget, Cursor, FencedMutation, FencedMutationRequest,
    FinalizedStateRequest, Scope, StateBlob, Storage, SyncPage, TrialLifecycleStorage,
};
use crate::study::{RetryPolicy, RetryRecord, Study};
use crate::study_data::{Budget, StudyConfig};
use crate::trial::{Intermediate, TrialState};
use crate::{checkpoint, seed_protocol};
use core::fmt::Debug;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

// =========================================================================
// typed state
// =========================================================================

/// State blobs are typed, scoped, independent per scope, and overwritten in
/// place.
pub fn check_state_blobs_round_trip_and_overwrite(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_state_blobs_round_trip_and_overwrite";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "state");
    let trial = support::new_trial(CHECK, storage.as_ref(), study);

    let scopes = [
        Scope::Study(study),
        Scope::Sampler(study),
        Scope::Scheduler(study),
        Scope::Trial(trial),
        Scope::Named(study, "left".to_owned()),
        Scope::Named(study, "right".to_owned()),
    ];

    for (index, scope) in scopes.iter().enumerate() {
        let blob = StateBlob::encode("kind", u32::try_from(index).unwrap_or(0), &vec![index; 3])
            .expect("a Vec<usize> is serializable");
        support::expect_ok(
            CHECK,
            "put_state must accept a blob for an existing owner",
            storage.put_state(scope.clone(), blob),
        );
    }
    for (index, scope) in scopes.iter().enumerate() {
        let got = support::expect_ok(CHECK, "get_state must succeed", storage.get_state(scope));
        let Some(blob) = got else {
            support::fail(
                CHECK,
                "a written state blob must be readable back",
                &format!("{scope:?} reads back as None"),
            );
        };
        let payload: Vec<usize> = support::expect_ok(
            CHECK,
            "a blob must decode to what was encoded",
            blob.decode(),
        );
        support::expect_true(
            CHECK,
            "each scope stores its own blob, with its own kind and version",
            blob.is("kind", u32::try_from(index).unwrap_or(0)) && payload == vec![index; 3],
            &format!("{scope:?} holds {blob:?}"),
        );
    }

    // Overwrite: put_state replaces, it does not append or merge.
    let scope = Scope::Sampler(study);
    let replacement = StateBlob::new("tpe", 9, serde_json::json!({"observations": 12}));
    support::expect_ok(
        CHECK,
        "put_state must overwrite an existing blob",
        storage.put_state(scope.clone(), replacement.clone()),
    );
    let got = support::expect_ok(CHECK, "get_state must succeed", storage.get_state(&scope));
    support::expect_true(
        CHECK,
        "put_state replaces the previous blob of that scope",
        got.as_ref() == Some(&replacement),
        &format!("{got:?}"),
    );
    let neighbour = support::expect_ok(
        CHECK,
        "get_state must succeed",
        storage.get_state(&Scope::Scheduler(study)),
    );
    support::expect_true(
        CHECK,
        "overwriting one scope must not disturb another",
        neighbour.is_some_and(|blob| blob.is("kind", 2)),
        "the scheduler scope changed when the sampler scope was overwritten",
    );
}

/// Retry, fan, constraint and checkpoint side-resources are four independent
/// keys; overwriting one can never erase or reinterpret another.
pub fn check_trial_side_resources_are_independently_keyed(
    new_storage: &dyn Fn() -> Box<dyn Storage>,
) {
    const CHECK: &str = "check_trial_side_resources_are_independently_keyed";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "trial-side-state");
    let trial = support::new_trial(CHECK, storage.as_ref(), study);
    let retry = Scope::Named(study, format!("atune.retry.{}", trial.get()));
    let fan = seed_protocol::fan_scope(study, trial);
    let constraints = constraint::constraint_scope(study, trial);
    let checkpoints = checkpoint::checkpoint_scope(study, trial);

    let resources = [
        (
            retry.clone(),
            StateBlob::new("atune.retry", 1, serde_json::json!({"attempt": 2})),
        ),
        (
            fan.clone(),
            StateBlob::new(
                FAN_BLOB_KIND,
                FAN_BLOB_VERSION,
                serde_json::json!({"tune": [], "test": []}),
            ),
        ),
        (
            constraints.clone(),
            StateBlob::new(
                CONSTRAINT_BLOB_KIND,
                CONSTRAINT_BLOB_VERSION,
                serde_json::json!({"values": [-1.0]}),
            ),
        ),
        (
            checkpoints.clone(),
            StateBlob::new(
                CHECKPOINT_BLOB_KIND,
                CHECKPOINT_BLOB_VERSION,
                serde_json::json!({"refs": {"3": "run/3"}}),
            ),
        ),
    ];

    for (scope, blob) in &resources {
        support::expect_ok(
            CHECK,
            "each typed trial resource must be writable",
            storage.put_state(scope.clone(), blob.clone()),
        );
    }
    for (scope, expected) in &resources {
        let got = support::expect_ok(
            CHECK,
            "each typed resource must remain readable",
            storage.get_state(scope),
        );
        support::expect_true(
            CHECK,
            "all four typed resources coexist without collision",
            got.as_ref() == Some(expected),
            &format!("{scope:?}: expected {expected:?}, got {got:?}"),
        );
    }

    let replacement = StateBlob::new(
        FAN_BLOB_KIND,
        FAN_BLOB_VERSION,
        serde_json::json!({"tune": [1], "test": []}),
    );
    support::expect_ok(
        CHECK,
        "overwriting the fan resource must succeed",
        storage.put_state(fan.clone(), replacement.clone()),
    );
    support::expect_true(
        CHECK,
        "the fan key is replaced",
        support::expect_ok(CHECK, "fan read after overwrite", storage.get_state(&fan)).as_ref()
            == Some(&replacement),
        "the replacement fan was not retained",
    );
    for (scope, expected) in [
        (&retry, &resources[0].1),
        (&constraints, &resources[2].1),
        (&checkpoints, &resources[3].1),
    ] {
        support::expect_true(
            CHECK,
            "overwriting fan must leave every sibling resource unchanged",
            support::expect_ok(
                CHECK,
                "sibling read after fan overwrite",
                storage.get_state(scope),
            )
            .as_ref()
                == Some(expected),
            &format!("sibling {scope:?} changed"),
        );
    }
}

fn typed_study(
    check: &str,
    storage: &Arc<dyn Storage>,
    name: &str,
    budget: u64,
    protocol: Option<SeedProtocol>,
    retry: RetryPolicy,
) -> Study {
    let mut builder = Study::builder()
        .storage(Arc::clone(storage))
        .budget(Budget::new_with_trials(budget))
        .retry_policy(retry);
    if let Some(protocol) = protocol {
        builder = builder.seed_protocol(protocol);
    }
    support::expect_ok(
        check,
        "the public Study builder must create a study on the conformance backend",
        builder.create(StudyConfig::new(name)),
    )
}

fn loaded_typed_study(check: &str, storage: &Arc<dyn Storage>, study: StudyId) -> Study {
    support::expect_ok(
        check,
        "the public Study builder must reopen a conformance study",
        Study::builder().storage(Arc::clone(storage)).load(study),
    )
}

fn incompatible_variants(kind: &str) -> [StateBlob; 2] {
    [
        StateBlob::new(
            format!("{kind}.foreign"),
            1,
            serde_json::json!({"unreadable": true}),
        ),
        StateBlob::new(kind, 99, serde_json::json!({"unreadable": true})),
    ]
}

fn lifecycle_for<'a>(check: &str, storage: &'a dyn Storage) -> &'a dyn TrialLifecycleStorage {
    storage.trial_lifecycle().unwrap_or_else(|| {
        support::fail(
            check,
            "Study/Trial ownership must be supported",
            "no lifecycle capability",
        )
    })
}

fn assert_state_preserved(check: &str, storage: &dyn Storage, scope: &Scope, expected: &StateBlob) {
    let got = support::expect_ok(
        check,
        "an incompatible typed write must leave its canonical bytes unchanged",
        storage.get_state(scope),
    );
    support::expect_true(
        check,
        "an incompatible typed write must preserve the exact StateBlob",
        got.as_ref() == Some(expected),
        &format!("{scope:?}: expected {expected:?}, got {got:?}"),
    );
}

fn public_reader_rejects_incompatible<T, S, R>(
    check: &str,
    new_storage: &dyn Fn() -> Box<dyn Storage>,
    kind: &str,
    scope_of: S,
    read: R,
) where
    T: Debug,
    S: Fn(StudyId, TrialId) -> Scope,
    R: Fn(&Study, TrialId) -> Result<T>,
{
    for wrong in incompatible_variants(kind) {
        let storage: Arc<dyn Storage> = Arc::from(new_storage());
        let study_id = support::single_objective(check, storage.as_ref(), "typed-reader");
        let trial = support::new_trial(check, storage.as_ref(), study_id);
        let scope = scope_of(study_id, trial);
        support::expect_ok(
            check,
            "a conformance fixture must write the incompatible canonical blob",
            storage.put_state(scope.clone(), wrong.clone()),
        );
        let study = loaded_typed_study(check, &storage, study_id);
        drop(support::expect_incompatible(
            check,
            "public typed readers must reject wrong-kind and newer-version canonical state",
            read(&study, trial),
        ));
        assert_state_preserved(check, storage.as_ref(), &scope, &wrong);
    }
}

const TYPED_INTERFACES_CHECK: &str = "check_typed_trial_interfaces_preserve_incompatible_state";

/// Public Study/Trial round trips for every typed trial resource, including
/// legacy reads and a same-backend resume.
///
/// Incompatible fixtures are installed through the lifecycle owner capability
/// because raw `put_state` is correctly forbidden for managed trials.
pub fn check_typed_trial_interfaces_preserve_incompatible_state(
    new_storage: &dyn Fn() -> Box<dyn Storage>,
) {
    typed_checkpoint_and_constraints_round_trip(new_storage);
    typed_fan_and_test_replicates_round_trip(new_storage);
    typed_retry_writer_round_trips(new_storage);
    legacy_fan_slot_is_read(new_storage);
    legacy_retry_slot_is_read(new_storage);
    public_readers_reject_incompatible(new_storage);
    live_checkpoint_writer_keeps_incompatible_state(new_storage);
    live_constraint_writer_keeps_incompatible_state(new_storage);
    live_fan_writer_keeps_incompatible_state(new_storage);
    finalized_fan_writer_keeps_incompatible_state(new_storage);
    retry_claim_keeps_incompatible_state(new_storage);
}

/// Checkpoint and constraints use the public `TrialCtx` writer methods, then
/// the public Study readers after a terminal transition and resume.
fn typed_checkpoint_and_constraints_round_trip(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage: Arc<dyn Storage> = Arc::from(new_storage());
    let study = typed_study(
        TYPED_INTERFACES_CHECK,
        &storage,
        "typed-live",
        1,
        None,
        RetryPolicy::new(),
    );
    let Some(mut ctx) = support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "Study::ask must return a live typed trial",
        study.ask(),
    ) else {
        support::fail(
            TYPED_INTERFACES_CHECK,
            "a one-trial budget must produce a trial",
            "Study::ask returned None",
        )
    };
    let trial = ctx.meta().id;
    support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "TrialCtx::record_checkpoint must write canonical checkpoint state",
        ctx.record_checkpoint(3, "run/checkpoint"),
    );
    support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "TrialCtx::record_constraints must write canonical constraint state",
        ctx.record_constraints(&[-1.0]),
    );
    support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "Study::tell must finish the typed trial",
        study.tell(ctx, 0.5.into()),
    );

    let checkpoints = support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "Study must read checkpoints",
        study.trial_checkpoints(trial),
    );
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "the public checkpoint reader must return the canonical write",
        checkpoints
            .as_ref()
            .and_then(TrialCheckpoints::latest)
            .map(|checkpoint| (checkpoint.step, checkpoint.reference.to_owned()))
            == Some((3, "run/checkpoint".to_owned())),
        &format!("{checkpoints:?}"),
    );
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "the public constraint reader must return the canonical write",
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "Study must read constraints",
            study.trial_constraints(trial),
        ) == Some(vec![-1.0]),
        "constraints did not round-trip",
    );

    let resumed = loaded_typed_study(TYPED_INTERFACES_CHECK, &storage, study.id());
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "reopened Study handles must retain typed checkpoint state",
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "resumed Study must read checkpoints",
            resumed.trial_checkpoints(trial),
        )
        .as_ref()
        .and_then(TrialCheckpoints::latest)
        .map(|checkpoint| (checkpoint.step, checkpoint.reference.to_owned()))
            == Some((3, "run/checkpoint".to_owned())),
        "checkpoint disappeared after resume",
    );
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "reopened Study handles must retain typed constraint state",
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "resumed Study must read constraints",
            resumed.trial_constraints(trial),
        ) == Some(vec![-1.0]),
        "constraints disappeared after resume",
    );
}

/// The fanned public path writes the fan and its aggregate constraints, and
/// the public final re-evaluation path writes test replicates.
fn typed_fan_and_test_replicates_round_trip(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage: Arc<dyn Storage> = Arc::from(new_storage());
    let study = typed_study(
        TYPED_INTERFACES_CHECK,
        &storage,
        "typed-fan",
        1,
        Some(SeedProtocol::new().with_tune_seeds(2).with_test_seeds(1)),
        RetryPolicy::new(),
    );
    let trial_slot = AtomicU64::new(u64::MAX);
    support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "Study::optimize must write a canonical public fan",
        study.optimize(|ctx| {
            trial_slot.store(ctx.meta().id.get(), Ordering::SeqCst);
            ctx.record_constraints(&[-0.25])?;
            Ok(1.0.into())
        }),
    );
    let trial = TrialId::new(trial_slot.load(Ordering::SeqCst));
    let fan = support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "Study must read the tune fan",
        study.trial_fan(trial),
    );
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "the public fan reader must return all tune replicates",
        fan.as_ref().is_some_and(|fan| fan.tune.len() == 2),
        &format!("{fan:?}"),
    );
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "the public fan-constraint reader must return the aggregate",
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "Study must read fan constraints",
            study.trial_constraints(trial),
        ) == Some(vec![-0.25]),
        "fan constraints did not round-trip",
    );
    let report = support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "Study::reevaluate must write finalized test fan state",
        study.reevaluate(|_| Ok(2.0.into()), 1),
    );
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "public re-evaluation must report one finalized entry",
        report.entries.len() == 1,
        &format!("{} entries", report.entries.len()),
    );
    let finalized = support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "Study must read finalized fan state",
        study.trial_fan(trial),
    );
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "the public fan reader must return held-out replicates after re-evaluation",
        finalized.as_ref().is_some_and(|fan| fan.test.len() == 1),
        &format!("{finalized:?}"),
    );

    let resumed = loaded_typed_study(TYPED_INTERFACES_CHECK, &storage, study.id());
    let resumed_fan = support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "resumed Study must read fan state",
        resumed.trial_fan(trial),
    );
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "reopened Study handles must retain both fan stages",
        resumed_fan
            .as_ref()
            .is_some_and(|fan| fan.tune.len() == 2 && fan.test.len() == 1),
        &format!("{resumed_fan:?}"),
    );

    estimate_record_sits_beside_the_fan(&storage, &study, trial);
}

/// A final-stage estimand writes its trial-keyed `atune.estimate`
/// record through the same finalized-state operation, beside the fan
/// and without touching it.
fn estimate_record_sits_beside_the_fan(storage: &Arc<dyn Storage>, study: &Study, trial: TrialId) {
    support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "Study::replay_recipes must write finalized estimate state",
        study.replay_recipes(|_| Ok(3.0.into()), 1),
    );
    let replicates = |study: &Study| {
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "Study must read a snapshot",
            study.snapshot(),
        )
        .estimate(trial)
        .and_then(|estimates| estimates.recipe.as_ref())
        .map(|record| record.replicates.len())
    };
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "the estimate record must hold one replicate per test seed",
        replicates(study) == Some(1),
        &format!("{:?}", replicates(study)),
    );
    let reopened = loaded_typed_study(TYPED_INTERFACES_CHECK, storage, study.id());
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "reopened Study handles must retain the estimate record and both fan stages",
        replicates(&reopened) == Some(1)
            && support::expect_ok(
                TYPED_INTERFACES_CHECK,
                "Study must read fan state",
                reopened.trial_fan(trial),
            )
            .is_some_and(|fan| fan.tune.len() == 2 && fan.test.len() == 1),
        &format!("{:?}", replicates(&reopened)),
    );
}

/// The actual retry writer is exercised through `Study::optimize`, not by
/// manufacturing a retry blob with raw storage.
fn typed_retry_writer_round_trips(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage: Arc<dyn Storage> = Arc::from(new_storage());
    let study = typed_study(
        TYPED_INTERFACES_CHECK,
        &storage,
        "typed-retry",
        2,
        None,
        RetryPolicy::new_with_max_retries(1),
    );
    let calls = AtomicUsize::new(0);
    let trial_ids = Arc::new(Mutex::new(Vec::new()));
    let observed_ids = Arc::clone(&trial_ids);
    support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "Study::optimize must persist a public retry lineage",
        study.optimize(move |ctx| {
            observed_ids.lock().unwrap().push(ctx.meta().id);
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                Err(Error::Conflict("expected objective failure".into()))
            } else {
                Ok(1.0.into())
            }
        }),
    );
    let ids = trial_ids.lock().unwrap().clone();
    let &[_, retry] = ids.as_slice() else {
        support::fail(
            TYPED_INTERFACES_CHECK,
            "retry optimization must evaluate an original and one retry",
            &format!("{ids:?}"),
        );
    };
    let record = support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "Study must read retry lineage",
        study.retry_record(retry),
    );
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "the public retry reader must return the canonical retry write",
        record.is_some_and(|record| record.attempt == 1 && record.retry_of == ids[0]),
        &format!("{record:?}"),
    );
    let resumed = loaded_typed_study(TYPED_INTERFACES_CHECK, &storage, study.id());
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "reopened Study handles must retain retry lineage",
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "resumed Study must read retry lineage",
            resumed.retry_record(retry),
        )
        .is_some_and(|record| record.attempt == 1 && record.retry_of == ids[0]),
        "retry lineage disappeared after resume",
    );
}

/// Fan and retry state can still be read from the shared slot of the same study.
fn legacy_fan_slot_is_read(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage: Arc<dyn Storage> = Arc::from(new_storage());
    let study_id =
        support::single_objective(TYPED_INTERFACES_CHECK, storage.as_ref(), "typed-legacy-fan");
    let trial = support::new_trial(TYPED_INTERFACES_CHECK, storage.as_ref(), study_id);
    let legacy = ReplicateFan::new_with_tune(vec![ReplicateResult::new(0, 7, vec![0.75])]);
    support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "the legacy fan fixture must be writable",
        storage.put_state(
            Scope::Trial(trial),
            StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, &legacy).unwrap(),
        ),
    );
    let study = loaded_typed_study(TYPED_INTERFACES_CHECK, &storage, study_id);
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "Study::trial_fan must fall back to the historical shared slot",
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "Study must read legacy fan state",
            study.trial_fan(trial),
        ) == Some(legacy),
        "legacy fan was not read",
    );
}

/// The retry half of the legacy fallback: a retry record in the historical
/// shared slot is still read.
fn legacy_retry_slot_is_read(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage: Arc<dyn Storage> = Arc::from(new_storage());
    let study_id = support::single_objective(
        TYPED_INTERFACES_CHECK,
        storage.as_ref(),
        "typed-legacy-retry",
    );
    let trial = support::new_trial(TYPED_INTERFACES_CHECK, storage.as_ref(), study_id);
    let legacy = RetryRecord {
        attempt: 1,
        retry_of: TrialId::new(0),
    };
    support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "the legacy retry fixture must be writable",
        storage.put_state(
            Scope::Trial(trial),
            StateBlob::encode("atune.retry", 1, &legacy).unwrap(),
        ),
    );
    let study = loaded_typed_study(TYPED_INTERFACES_CHECK, &storage, study_id);
    let record = support::expect_ok(
        TYPED_INTERFACES_CHECK,
        "Study must read legacy retry state",
        study.retry_record(trial),
    );
    support::expect_true(
        TYPED_INTERFACES_CHECK,
        "Study::retry_record must fall back to the historical shared slot",
        record == Some(legacy),
        &format!("{record:?}"),
    );
}

/// Public readers must fail closed on incompatible canonical data and the
/// raw fixture must remain byte-for-byte unchanged.
fn public_readers_reject_incompatible(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    public_reader_rejects_incompatible(
        TYPED_INTERFACES_CHECK,
        new_storage,
        FAN_BLOB_KIND,
        seed_protocol::fan_scope,
        Study::trial_fan,
    );
    public_reader_rejects_incompatible(
        TYPED_INTERFACES_CHECK,
        new_storage,
        CONSTRAINT_BLOB_KIND,
        constraint::constraint_scope,
        Study::trial_constraints,
    );
    public_reader_rejects_incompatible(
        TYPED_INTERFACES_CHECK,
        new_storage,
        CHECKPOINT_BLOB_KIND,
        checkpoint::checkpoint_scope,
        Study::trial_checkpoints,
    );
    public_reader_rejects_incompatible(
        TYPED_INTERFACES_CHECK,
        new_storage,
        "atune.retry",
        |study, trial| Scope::Named(study, format!("atune.retry.{}", trial.get())),
        Study::retry_record,
    );
}

/// Live checkpoint and constraint writers preflight through their public
/// `TrialCtx` methods, then the owning lifecycle operation independently
/// proves that a concurrent replacement cannot erase the incompatible blob.
fn live_checkpoint_writer_keeps_incompatible_state(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    for wrong in incompatible_variants(CHECKPOINT_BLOB_KIND) {
        let storage: Arc<dyn Storage> = Arc::from(new_storage());
        let study = typed_study(
            TYPED_INTERFACES_CHECK,
            &storage,
            "typed-checkpoint-fence",
            1,
            None,
            RetryPolicy::new(),
        );
        let Some(mut ctx) = support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "Study::ask must return a live checkpoint trial",
            study.ask(),
        ) else {
            support::fail(
                TYPED_INTERFACES_CHECK,
                "a one-trial budget must produce a trial",
                "Study::ask returned None",
            )
        };
        let trial = ctx.meta().id;
        let scope = checkpoint::checkpoint_scope(study.id(), trial);
        let token = support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "TrialCtx must expose its owner fence",
            ctx.handoff_token(),
        );
        let lifecycle = lifecycle_for(TYPED_INTERFACES_CHECK, storage.as_ref());
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "the owner must be able to install the incompatible checkpoint fixture",
            lifecycle.fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::PutState {
                    scope: scope.clone(),
                    blob: wrong.clone(),
                },
            )),
        );
        drop(support::expect_incompatible(
            TYPED_INTERFACES_CHECK,
            "TrialCtx::record_checkpoint must reject an incompatible canonical blob",
            ctx.record_checkpoint(4, "replacement"),
        ));
        let replacement = StateBlob::new(
            CHECKPOINT_BLOB_KIND,
            CHECKPOINT_BLOB_VERSION,
            serde_json::json!({"refs": {"4": "replacement"}}),
        );
        drop(support::expect_incompatible(
            TYPED_INTERFACES_CHECK,
            "the fenced checkpoint owner operation must reject the same replacement",
            lifecycle.fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::PutState {
                    scope: scope.clone(),
                    blob: replacement,
                },
            )),
        ));
        assert_state_preserved(TYPED_INTERFACES_CHECK, storage.as_ref(), &scope, &wrong);
    }
}

/// The live constraint writer preflights and fences like the checkpoint
/// writer: neither path erases an incompatible constraint blob.
fn live_constraint_writer_keeps_incompatible_state(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    for wrong in incompatible_variants(CONSTRAINT_BLOB_KIND) {
        let storage: Arc<dyn Storage> = Arc::from(new_storage());
        let study = typed_study(
            TYPED_INTERFACES_CHECK,
            &storage,
            "typed-constraint-fence",
            1,
            None,
            RetryPolicy::new(),
        );
        let Some(mut ctx) = support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "Study::ask must return a live constraint trial",
            study.ask(),
        ) else {
            support::fail(
                TYPED_INTERFACES_CHECK,
                "a one-trial budget must produce a trial",
                "Study::ask returned None",
            )
        };
        let trial = ctx.meta().id;
        let scope = constraint::constraint_scope(study.id(), trial);
        let token = support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "TrialCtx must expose its owner fence",
            ctx.handoff_token(),
        );
        let lifecycle = lifecycle_for(TYPED_INTERFACES_CHECK, storage.as_ref());
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "the owner must be able to install the incompatible constraint fixture",
            lifecycle.fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::PutConstraints {
                    scope: scope.clone(),
                    blob: wrong.clone(),
                    arity: 1,
                },
            )),
        );
        drop(support::expect_incompatible(
            TYPED_INTERFACES_CHECK,
            "TrialCtx::record_constraints must reject an incompatible canonical blob",
            ctx.record_constraints(&[-1.0]),
        ));
        let replacement = StateBlob::new(
            CONSTRAINT_BLOB_KIND,
            CONSTRAINT_BLOB_VERSION,
            serde_json::json!({"values": [-1.0]}),
        );
        drop(support::expect_incompatible(
            TYPED_INTERFACES_CHECK,
            "the fenced constraint owner operation must reject the same replacement",
            lifecycle.fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::PutConstraints {
                    scope: scope.clone(),
                    blob: replacement,
                    arity: 1,
                },
            )),
        ));
        assert_state_preserved(TYPED_INTERFACES_CHECK, storage.as_ref(), &scope, &wrong);
    }
}

/// Fan storage has a public reader and public optimize path, while its
/// finalized writer is intentionally owned by the lifecycle capability.
fn live_fan_writer_keeps_incompatible_state(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    for wrong in incompatible_variants(FAN_BLOB_KIND) {
        let storage: Arc<dyn Storage> = Arc::from(new_storage());
        let study = typed_study(
            TYPED_INTERFACES_CHECK,
            &storage,
            "typed-fan-fence",
            1,
            None,
            RetryPolicy::new(),
        );
        let Some(ctx) = support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "Study::ask must return a live fan trial",
            study.ask(),
        ) else {
            support::fail(
                TYPED_INTERFACES_CHECK,
                "a one-trial budget must produce a trial",
                "Study::ask returned None",
            )
        };
        let trial = ctx.meta().id;
        let scope = seed_protocol::fan_scope(study.id(), trial);
        let token = support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "TrialCtx must expose its owner fence",
            ctx.handoff_token(),
        );
        let lifecycle = lifecycle_for(TYPED_INTERFACES_CHECK, storage.as_ref());
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "the owner must be able to install the incompatible fan fixture",
            lifecycle.fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::PutState {
                    scope: scope.clone(),
                    blob: wrong.clone(),
                },
            )),
        );
        let replacement = StateBlob::new(
            FAN_BLOB_KIND,
            FAN_BLOB_VERSION,
            serde_json::json!({"tune": [], "test": []}),
        );
        drop(support::expect_incompatible(
            TYPED_INTERFACES_CHECK,
            "the live fan owner operation must reject an incompatible replacement",
            lifecycle.fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::PutState {
                    scope: scope.clone(),
                    blob: replacement,
                },
            )),
        ));
        assert_state_preserved(TYPED_INTERFACES_CHECK, storage.as_ref(), &scope, &wrong);
        drop(ctx);
    }
}

/// The finalized fan writer, owned by the lifecycle capability, cannot
/// replace an incompatible fan blob either.
fn finalized_fan_writer_keeps_incompatible_state(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    for wrong in incompatible_variants(FAN_BLOB_KIND) {
        let storage: Arc<dyn Storage> = Arc::from(new_storage());
        let study = typed_study(
            TYPED_INTERFACES_CHECK,
            &storage,
            "typed-final-fan-fence",
            1,
            None,
            RetryPolicy::new(),
        );
        let Some(ctx) = support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "Study::ask must return a live finalized-fan trial",
            study.ask(),
        ) else {
            support::fail(
                TYPED_INTERFACES_CHECK,
                "a one-trial budget must produce a trial",
                "Study::ask returned None",
            )
        };
        let trial = ctx.meta().id;
        let scope = seed_protocol::fan_scope(study.id(), trial);
        let token = support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "TrialCtx must expose its owner fence",
            ctx.handoff_token(),
        );
        let lifecycle = lifecycle_for(TYPED_INTERFACES_CHECK, storage.as_ref());
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "the owner must be able to install the incompatible finalized-fan fixture",
            lifecycle.fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::PutState {
                    scope: scope.clone(),
                    blob: wrong.clone(),
                },
            )),
        );
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "Study::tell must finalize the source trial",
            study.tell(ctx, 1.0.into()),
        );
        let replacement = StateBlob::new(
            FAN_BLOB_KIND,
            FAN_BLOB_VERSION,
            serde_json::json!({"tune": [], "test": [{"replicate": 0, "seed": 1, "values": [2.0]}]}),
        );
        drop(support::expect_incompatible(
            TYPED_INTERFACES_CHECK,
            "the finalized fan owner operation must reject an incompatible replacement",
            lifecycle.put_finalized_state(FinalizedStateRequest::new(
                trial,
                scope.clone(),
                replacement,
            )),
        ));
        assert_state_preserved(TYPED_INTERFACES_CHECK, storage.as_ref(), &scope, &wrong);
    }
}

/// Retry state is written as part of claim. A paused owned trial gives the
/// conformance check the same atomic claim seam without manufacturing a
/// private retry queue entry.
fn retry_claim_keeps_incompatible_state(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    for wrong in incompatible_variants("atune.retry") {
        let storage: Arc<dyn Storage> = Arc::from(new_storage());
        let study = typed_study(
            TYPED_INTERFACES_CHECK,
            &storage,
            "typed-retry-fence",
            1,
            None,
            RetryPolicy::new(),
        );
        let Some(mut ctx) = support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "Study::ask must return a live retry trial",
            study.ask(),
        ) else {
            support::fail(
                TYPED_INTERFACES_CHECK,
                "a one-trial budget must produce a trial",
                "Study::ask returned None",
            )
        };
        let trial = ctx.meta().id;
        let scope = Scope::Named(study.id(), format!("atune.retry.{}", trial.get()));
        let token = support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "TrialCtx must expose its owner fence",
            ctx.handoff_token(),
        );
        let lifecycle = lifecycle_for(TYPED_INTERFACES_CHECK, storage.as_ref());
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "the owner must be able to install the incompatible retry fixture",
            lifecycle.fenced_mutate(FencedMutationRequest::new(
                token,
                FencedMutation::PutState {
                    scope: scope.clone(),
                    blob: wrong.clone(),
                },
            )),
        );
        ctx.stop_lease();
        support::expect_ok(
            TYPED_INTERFACES_CHECK,
            "the owner must be able to pause the retry claim fixture",
            lifecycle.fenced_mutate(FencedMutationRequest::new(token, FencedMutation::Pause)),
        );
        let replacement = StateBlob::encode(
            "atune.retry",
            1,
            &RetryRecord {
                attempt: 1,
                retry_of: trial,
            },
        )
        .unwrap();
        drop(support::expect_incompatible(
            TYPED_INTERFACES_CHECK,
            "the claim owner operation must reject an incompatible retry replacement",
            lifecycle.claim(
                ClaimRequest::new(ClaimTarget::new_with_paused(trial), WorkerId::new(99), 0)
                    .with_state(scope.clone(), replacement),
            ),
        ));
        assert_state_preserved(TYPED_INTERFACES_CHECK, storage.as_ref(), &scope, &wrong);
    }
}

/// A multi-seed trial's **per-seed sub-results round-trip through the backend**.
///
/// The [replicate fan](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)
/// is the RL protocol's
/// per-seed data, and it must survive a store/load cycle on any conformant
/// backend or the protocol silently loses the very numbers it exists to keep.
/// It is not a new storage *operation* — the fan rides the existing typed state
/// blob on its independent [`crate::seed_protocol::fan_scope`], so this check pins that the
/// [`put_state`](Storage::put_state)/[`get_state`](Storage::get_state) path
/// carries the fan (non-finite values included) exactly, on a finished trial as
/// well as a running one (a state write is legal on a finished trial).
pub fn check_per_seed_sub_results_round_trip(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_per_seed_sub_results_round_trip";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "fans");
    let trial = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Complete);

    let fan = ReplicateFan {
        tune: vec![
            ReplicateResult::new(0, 0xabcd, vec![0.25]),
            ReplicateResult {
                replicate: 1,
                seed: 0x1234,
                // A diverging replicate: +inf must survive, not become null.
                values: vec![f64::INFINITY],
                intermediates: vec![
                    Intermediate {
                        step: 1,
                        values: vec![0.5],
                    },
                    Intermediate {
                        step: 2,
                        values: vec![0.4],
                    },
                ],
                // A per-seed constraint vector rides the fan too.
                constraints: vec![0.75],
            },
        ],
        test: vec![ReplicateResult::new(0, 0x9999, vec![0.30])],
    };

    let blob = StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, &fan)
        .expect("a replicate fan is serializable");
    support::expect_ok(
        CHECK,
        "put_state must accept a replicate fan on a finished trial's scope",
        storage.put_state(seed_protocol::fan_scope(study, trial), blob),
    );

    let got = support::expect_ok(
        CHECK,
        "get_state must return the stored fan blob",
        storage.get_state(&seed_protocol::fan_scope(study, trial)),
    );
    let Some(blob) = got else {
        support::fail(
            CHECK,
            "a stored replicate fan must be readable back",
            "get_state returned None",
        );
    };
    support::expect_true(
        CHECK,
        "the fan blob keeps its kind and version",
        blob.is(FAN_BLOB_KIND, FAN_BLOB_VERSION),
        &format!("{blob:?}"),
    );
    let back: ReplicateFan = support::expect_ok(
        CHECK,
        "the fan blob must decode back to a ReplicateFan",
        blob.decode(),
    );
    support::expect_true(
        CHECK,
        "every tune and test replicate round-trips, non-finite values and per-seed constraints \
         included",
        back == fan
            && back.tune[1].values[0] == f64::INFINITY
            && back.tune[1].intermediates.len() == 2
            && back.tune[1].constraints == vec![0.75]
            && back.tune[0].constraints.is_empty()
            && back.test.len() == 1,
        &format!("stored {fan:?}, read {back:?}"),
    );
}

/// Reading a scope that was never written is `Ok(None)`, not an error.
pub fn check_missing_state_is_none_not_an_error(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_missing_state_is_none_not_an_error";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "empty-state");
    let trial = support::new_trial(CHECK, storage.as_ref(), study);

    for scope in [
        Scope::Study(study),
        Scope::Sampler(study),
        Scope::Scheduler(study),
        Scope::Trial(trial),
        Scope::Named(study, String::new()),
        Scope::Named(study, "never-written".to_owned()),
    ] {
        let got = support::expect_ok(
            CHECK,
            "get_state of a never-written scope must not be an error",
            storage.get_state(&scope),
        );
        support::expect_true(
            CHECK,
            "a scope that was never written reads back as Ok(None)",
            got.is_none(),
            &format!("{scope:?} reads back as {got:?}"),
        );
    }
}

/// Study and trial user attributes preserve arbitrary nested JSON, replace by
/// key, remain visible through sync, and reject the reserved interop namespace.
pub fn check_user_attrs_round_trip_and_reserve_atune_prefix(
    new_storage: &dyn Fn() -> Box<dyn Storage>,
) {
    const CHECK: &str = "check_user_attrs_round_trip_and_reserve_atune_prefix";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "user-attrs");

    let empty = support::expect_ok(
        CHECK,
        "a new study has readable empty attrs",
        storage.study_user_attrs(study),
    );
    support::expect_true(
        CHECK,
        "new study attrs are empty",
        empty.is_empty(),
        &format!("{empty:?}"),
    );

    let nested = serde_json::json!({"sha": "abc", "folds": [1, 2], "ok": true});
    support::expect_ok(
        CHECK,
        "study attr accepts nested JSON",
        storage.set_study_user_attr(study, "dataset", nested.clone()),
    );
    support::expect_ok(
        CHECK,
        "study attr replacement succeeds",
        storage.set_study_user_attr(study, "dataset", serde_json::json!({"sha": "def"})),
    );
    let attrs = support::expect_ok(CHECK, "study attrs read", storage.study_user_attrs(study));
    support::expect_true(
        CHECK,
        "study attr replacement is exact",
        attrs.get("dataset") == Some(&serde_json::json!({"sha": "def"})) && attrs.len() == 1,
        &format!("{attrs:?}"),
    );
    support::expect_err(
        CHECK,
        "the generated interop namespace is reserved on studies",
        storage.set_study_user_attr(study, "atune:seed", serde_json::json!(1)),
    );

    let trial = support::new_trial(CHECK, storage.as_ref(), study);
    let SyncPage { cursor, .. } = support::expect_ok(
        CHECK,
        "sync before trial attr",
        storage.sync(study, Cursor::BEGIN),
    );
    support::expect_ok(
        CHECK,
        "trial attr accepts nested JSON",
        storage.set_trial_user_attr(trial, "metrics", nested),
    );
    support::expect_ok(
        CHECK,
        "trial attr replacement succeeds",
        storage.set_trial_user_attr(trial, "metrics", serde_json::json!([3, null, "x"])),
    );
    let frozen = support::expect_ok(CHECK, "trial with attrs reads", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "trial attrs are retained exactly",
        frozen.user_attrs.get("metrics") == Some(&serde_json::json!([3, null, "x"]))
            && frozen.user_attrs.len() == 1,
        &format!("{:?}", frozen.user_attrs),
    );
    let SyncPage { deltas, .. } =
        support::expect_ok(CHECK, "trial attr sync", storage.sync(study, cursor));
    support::expect_true(
        CHECK,
        "the latest synced snapshot includes trial attrs",
        deltas.len() == 1
            && deltas[0].trial.id == trial
            && deltas[0].trial.user_attrs == frozen.user_attrs,
        &format!("{deltas:?}"),
    );
    support::expect_err(
        CHECK,
        "the generated interop namespace is reserved on trials",
        storage.set_trial_user_attr(trial, "atune:trial_id", serde_json::json!(9)),
    );

    support::expect_ok(
        CHECK,
        "Waiting -> Failed",
        storage.try_transition(trial, TrialState::Waiting, TrialState::Failed),
    );
    support::expect_err(
        CHECK,
        "finished trial attrs are immutable",
        storage.set_trial_user_attr(trial, "late", serde_json::json!(true)),
    );
}
