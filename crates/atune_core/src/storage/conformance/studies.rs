//! Study catalog, creation, configuration, and unknown-id conformance checks.

use super::support;
use crate::direction::Direction;
#[cfg(doc)]
use crate::error::Error;
use crate::id::{StudyId, TrialId};
use crate::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use crate::space::{Distribution, ParamSpec, SpaceSchema};
use crate::storage::{
    Cursor, Scope, StateBlob, Storage, StudyCreateOutcome, StudyLoadOutcome, StudySummary, SyncPage,
};
use crate::study::StudyLocator;
use crate::study_data::{ResourceUnit, StudyConfig};
use crate::trial::TrialState;
use std::sync::{Arc, Barrier};
use std::thread;

// =========================================================================
// studies
// =========================================================================

/// The opt-in catalog capability creates only into an empty backend, lists in
/// stable study-id order, and distinguishes a missing name from a storage
/// failure.
pub fn check_study_catalog_create_list_and_find(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_study_catalog_create_list_and_find";
    let storage = new_storage();
    if storage.study_catalog().is_none() {
        return;
    }
    let locator = StudyLocator::new(storage.as_ref());

    support::expect_true(
        CHECK,
        "an empty catalog must report no single study",
        support::expect_ok(
            CHECK,
            "find_only on an empty catalog must return an outcome",
            locator.find_only(),
        ) == StudyLoadOutcome::NotFound,
        "empty catalog was not reported as NotFound",
    );

    let created = support::expect_ok(
        CHECK,
        "an empty catalog must accept create_if_empty",
        locator.create_if_empty(StudyConfig::new("catalog")),
    );
    let id = match created {
        StudyCreateOutcome::Created(id) => id,
        StudyCreateOutcome::Occupied => {
            support::fail(CHECK, "an empty catalog creates one study", "Occupied")
        }
    };

    let listed = support::expect_ok(
        CHECK,
        "catalog listing must succeed",
        locator.list_studies(),
    );
    support::expect_true(
        CHECK,
        "catalog listing must return one summary in deterministic order",
        listed == [StudySummary::new(id, "catalog")],
        &format!("{listed:?}"),
    );
    support::expect_true(
        CHECK,
        "find_by_name must load the unique matching study",
        support::expect_ok(
            CHECK,
            "find_by_name must succeed",
            locator.find_by_name("catalog"),
        ) == StudyLoadOutcome::Loaded(id),
        "unique name was not loaded",
    );
    support::expect_true(
        CHECK,
        "find_by_name must distinguish a missing name",
        support::expect_ok(
            CHECK,
            "find_by_name of an absent name must return an outcome",
            locator.find_by_name("missing"),
        ) == StudyLoadOutcome::NotFound,
        "missing name was not reported as NotFound",
    );
    support::expect_true(
        CHECK,
        "find_only must load the sole study from the catalog list",
        support::expect_ok(
            CHECK,
            "find_only must return an outcome",
            locator.find_only(),
        ) == StudyLoadOutcome::Loaded(id),
        "the sole study was not loaded",
    );
    support::expect_true(
        CHECK,
        "load_only must share find_only's one-study policy",
        support::expect_ok(
            CHECK,
            "load_only must return an outcome",
            locator.load_only(),
        ) == StudyLoadOutcome::Loaded(id),
        "load_only disagreed with find_only",
    );
}

/// A catalog must not turn duplicate names into an arbitrary study identity.
pub fn check_study_catalog_duplicate_names_are_conflict(
    new_storage: &dyn Fn() -> Box<dyn Storage>,
) {
    const CHECK: &str = "check_study_catalog_duplicate_names_are_conflict";
    let storage = new_storage();
    if storage.study_catalog().is_none() {
        return;
    }
    let first = support::single_objective(CHECK, storage.as_ref(), "duplicate");
    let second = support::single_objective(CHECK, storage.as_ref(), "duplicate");
    support::expect_true(
        CHECK,
        "the legacy Storage seam must still allow duplicate study names",
        first != second,
        "duplicate study creation reused an identity",
    );

    let locator = StudyLocator::new(storage.as_ref());
    support::expect_true(
        CHECK,
        "find_by_name must report ambiguity as a typed conflict",
        support::expect_ok(
            CHECK,
            "ambiguous find_by_name must return an outcome",
            locator.find_by_name("duplicate"),
        ) == StudyLoadOutcome::Conflict,
        "duplicate name was loaded arbitrarily",
    );
    support::expect_true(
        CHECK,
        "find_only must reject a catalog containing multiple studies",
        support::expect_ok(
            CHECK,
            "ambiguous find_only must return an outcome",
            locator.find_only(),
        ) == StudyLoadOutcome::Conflict,
        "find_only selected one study from a multi-study catalog",
    );
}

/// The empty-catalog check and insert are one atomic operation: exactly one
/// concurrent caller creates the study and all others observe Occupied.
pub fn check_study_catalog_create_if_empty_is_atomic(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_study_catalog_create_if_empty_is_atomic";
    if !support::THREADED {
        return;
    }
    let storage: Arc<dyn Storage> = Arc::from(new_storage());
    if storage.study_catalog().is_none() {
        return;
    }
    let barrier = Arc::new(Barrier::new(16));
    let mut workers = Vec::new();
    for _ in 0..16 {
        let storage = Arc::clone(&storage);
        let barrier = Arc::clone(&barrier);
        workers.push(thread::spawn(move || {
            barrier.wait();
            StudyLocator::new(storage.as_ref()).create_if_empty(StudyConfig::new("race"))
        }));
    }

    let mut created = None;
    let mut occupied = 0;
    for worker in workers {
        match worker
            .join()
            .expect("catalog worker must not panic")
            .expect("catalog operation")
        {
            StudyCreateOutcome::Created(id) => {
                support::expect_true(
                    CHECK,
                    "create_if_empty must have one winner",
                    created.is_none(),
                    "two concurrent callers both created",
                );
                created = Some(id);
            }
            StudyCreateOutcome::Occupied => occupied += 1,
        }
    }
    support::expect_true(
        CHECK,
        "all but one concurrent create_if_empty callers must observe Occupied",
        created.is_some() && occupied == 15,
        &format!("created={created:?}, occupied={occupied}"),
    );
    let listed = support::expect_ok(
        CHECK,
        "the concurrent catalog must remain readable",
        StudyLocator::new(storage.as_ref()).list_studies(),
    );
    support::expect_true(
        CHECK,
        "the atomic race must leave exactly one study",
        listed.len() == 1,
        &format!("{listed:?}"),
    );
}

/// A backend without the optional catalog capability is rejected explicitly;
/// callers never fall back to probing conventional numeric study ids.
pub fn check_study_catalog_unsupported_is_explicit(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_study_catalog_unsupported_is_explicit";
    let storage = new_storage();
    let locator = StudyLocator::new(storage.as_ref());
    if storage.study_catalog().is_none() {
        support::expect_unsupported(
            CHECK,
            "a storage without StudyCatalog must fail closed",
            locator.load_only(),
        );
    }
}

/// A study's configuration survives the round trip through storage verbatim.
///
/// Pins: the seed, directions, declared space, resource unit, metric names and
/// **the multi-seed [`SeedProtocol`]** come back exactly as written — that is
/// what lets a second process reproduce the first one's sampling *and* its
/// per-trial fan — and two studies are independent identities. The protocol is
/// deliberately a non-default one (a fan with a tune/test split), so a backend
/// that dropped or defaulted it would fail here rather than pass on the
/// serialize-to-nothing default.
pub fn check_study_creation_and_config_round_trip(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_study_creation_and_config_round_trip";
    let storage = new_storage();

    let space = SpaceSchema::try_new([
        ParamSpec::try_new(
            "lr",
            Distribution::try_new_with_log_float(1e-5, 1.0).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "opt",
            Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();
    let protocol = SeedProtocol::new()
        .with_tune_seeds(4)
        .with_test_seeds(2)
        .with_pairing(Pairing::Independent)
        .with_aggregate(Aggregate::MeanMinusStd(0.5));
    let cfg = StudyConfig::new("round-trip")
        .with_seed(0xdead_beef)
        .with_space(space)
        .with_resource_unit(ResourceUnit::Episodes)
        .with_directions([Direction::Minimize, Direction::Maximize])
        .unwrap()
        .with_metric_names(["loss", "reward"])
        .unwrap()
        .with_seed_protocol(protocol);

    let study = support::expect_ok(
        CHECK,
        "create_study must accept a valid configuration",
        storage.create_study(cfg.clone()),
    );
    let back = support::expect_ok(
        CHECK,
        "study_config must find a study that was just created",
        storage.study_config(study),
    );
    support::expect_true(
        CHECK,
        "study_config must return exactly the stored configuration",
        back == cfg,
        &format!("wrote {cfg:?}, read {back:?}"),
    );
    support::expect_true(
        CHECK,
        "study_config must restore the multi-seed protocol",
        back.seed_protocol() == protocol,
        &format!(
            "wrote protocol {protocol:?}, read {:?}",
            back.seed_protocol()
        ),
    );

    let other = support::expect_ok(
        CHECK,
        "a second study must be creatable",
        storage.create_study(StudyConfig::new("other")),
    );
    support::expect_true(
        CHECK,
        "two studies must have distinct identities",
        other != study,
        "create_study returned the same StudyId twice",
    );
    let other_cfg = support::expect_ok(
        CHECK,
        "study_config must find the second study",
        storage.study_config(other),
    );
    support::expect_true(
        CHECK,
        "each study keeps its own configuration",
        other_cfg.name() == "other" && other_cfg.seed() == 0,
        &format!("second study reads back as {other_cfg:?}"),
    );

    let SyncPage { deltas, cursor, .. } = support::expect_ok(
        CHECK,
        "sync of a fresh study must succeed",
        storage.sync(study, Cursor::BEGIN),
    );
    support::expect_true(
        CHECK,
        "a study with no trials has nothing to sync",
        deltas.is_empty(),
        &format!("{} deltas from an empty study", deltas.len()),
    );
    support::expect_true(
        CHECK,
        "the cursor of an empty study must not move backwards",
        cursor >= Cursor::BEGIN,
        &format!("{cursor}"),
    );
}

/// Unknown study and trial identifiers produce [`Error::NotFound`], never a
/// panic and never a silent success.
pub fn check_unknown_ids_are_not_found(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_unknown_ids_are_not_found";
    let storage = new_storage();
    let ghost_study = StudyId::new(u64::MAX);
    let ghost_trial = TrialId::new(u64::MAX);

    support::expect_not_found(
        CHECK,
        "study_config of an unknown study",
        storage.study_config(ghost_study),
    );
    support::expect_not_found(
        CHECK,
        "create_trial in an unknown study",
        storage.create_trial(ghost_study, None),
    );
    support::expect_not_found(
        CHECK,
        "sync of an unknown study",
        storage.sync(ghost_study, Cursor::BEGIN),
    );
    support::expect_not_found(
        CHECK,
        "get_trial of an unknown trial",
        storage.get_trial(ghost_trial),
    );
    support::expect_not_found(
        CHECK,
        "try_transition of an unknown trial",
        storage.try_transition(ghost_trial, TrialState::Waiting, TrialState::Running),
    );
    support::expect_not_found(
        CHECK,
        "write_params of an unknown trial",
        storage.write_params(ghost_trial, &[support::float_param("x", 0.0, 1.0, 0.5)]),
    );
    support::expect_not_found(
        CHECK,
        "report on an unknown trial",
        storage.report(ghost_trial, 1, &[0.0]),
    );
    support::expect_not_found(
        CHECK,
        "set_values on an unknown trial",
        storage.set_values(ghost_trial, &[0.0]),
    );
    support::expect_not_found(
        CHECK,
        "heartbeat on an unknown trial",
        storage.heartbeat(ghost_trial, 0),
    );
    support::expect_not_found(
        CHECK,
        "set_error on an unknown trial",
        storage.set_error(ghost_trial, "boom"),
    );
    support::expect_not_found(
        CHECK,
        "put_state for an unknown study",
        storage.put_state(
            Scope::Study(ghost_study),
            StateBlob::new("k", 1, serde_json::json!(0)),
        ),
    );
    support::expect_not_found(
        CHECK,
        "put_state for an unknown trial",
        storage.put_state(
            Scope::Trial(ghost_trial),
            StateBlob::new("k", 1, serde_json::json!(0)),
        ),
    );

    // Reads of absent state are the one exception: `Ok(None)`, not an error.
    let absent = support::expect_ok(
        CHECK,
        "get_state of an unknown scope must not be an error",
        storage.get_state(&Scope::Study(ghost_study)),
    );
    support::expect_true(
        CHECK,
        "get_state of an unknown scope must be Ok(None)",
        absent.is_none(),
        &format!("{absent:?}"),
    );
}
