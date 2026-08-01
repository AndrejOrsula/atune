//! The shared [`Storage`] conformance suite — *"write your own backend"*.
//!
//! Every storage backend in the ecosystem — the in-memory reference
//! ([`MemStorage`](super::MemStorage), the journal sqlite remote
//! and anything you write out of tree — must uphold the same invariants
//! ([writing your own backend](https://andrejorsula.github.io/atune/latest/concepts/storage/)).
//! Those invariants are subtle, mostly
//! concurrent, and easy to *almost* get right, so they are not re-tested per
//! backend: they are asserted **once**, here, against a factory.
//!
//! # Running the suite against your backend
//!
//! 1. Depend on `atune_core` with the `conformance` feature enabled — for a
//!    backend crate that is usually a dev-dependency, so the battery never
//!    ships in release builds:
//!
//!    ```toml
//!    [dev-dependencies]
//!    atune_core = { version = "0.1", features = ["conformance"] }
//!    ```
//!
//! 2. Write a **factory**: a closure returning a *fresh, empty* backend as a
//!    `Box<dyn Storage>`. It is called once per check, so no check can be
//!    polluted by another's state.
//!
//! 3. Invoke [`storage_conformance_tests!`](crate::storage_conformance_tests),
//!    which expands to one `#[test]` per check, each named after the invariant
//!    it pins. Put it in its own module: the macro defines items with fixed
//!    names.
//!
//!    ```
//!    mod conformance {
//!        use atune_core::storage::{MemStorage, Storage};
//!
//!        atune_core::storage_conformance_tests!(
//!            || Box::new(MemStorage::new()) as Box<dyn Storage>
//!        );
//!    }
//!    ```
//!
//!    One test per check is the point: a failure names the invariant that
//!    broke instead of reporting "the storage suite failed".
//!
//! If you would rather have a single test — for a smoke check in a doc
//! example, say — call [`run_all`] instead.
//!
//! # What a check is
//!
//! A check is a `pub fn check_*(new_storage: &dyn Fn() -> Box<dyn Storage>)`
//! that panics with a message naming the invariant and the observed
//! violation. Checks use nothing but the [`Storage`] trait, so they are
//! genuinely backend-agnostic; they never read a clock, never sleep, and use
//! [`Barrier`](std::sync::Barrier)s rather than timing to make the concurrent
//! ones deterministic and fast.
//!
//! # Concurrency and portability
//!
//! Three checks spawn threads:
//! [`check_race_free_trial_numbering`],
//! [`check_exactly_one_thread_wins_a_transition`] and
//! [`check_sync_survives_interleaved_writers`]. They exist unconditionally so
//! that the macro's expansion does not depend on your crate's feature set, but
//! their bodies compile only with `atune_core`'s `system` feature on a
//! non-`wasm` target. Everywhere else — a `wasm32` build, a
//! `--no-default-features` build — they compile to a no-op, because there are
//! no threads to race with.
//!
//! # What the suite does *not* check
//!
//! Durability, cross-process visibility and crash recovery: they are not
//! expressible through the trait and are backend-specific (the journal backend
//! brings its own). Nor does it require unique study names — the trait leaves
//! that to the backend.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::missing_panics_doc,
    reason = "a conformance check reports a violation by panicking; that is its documented output, \
              so a `# Panics` section on every check would say only what the module docs already do"
)]

use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::seed_protocol::{
    Aggregate, FAN_BLOB_KIND, FAN_BLOB_VERSION, Pairing, ReplicateFan, ReplicateResult,
    SeedProtocol,
};
use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use crate::storage::{Cursor, Scope, StateBlob, Storage};
use crate::study::{Direction, ResourceUnit, StudyConfig, StudyView};
use crate::trial::{TrialState, TrialTemplate};

/// Every state, in a fixed order, for exhaustive matrix checks.
const ALL_STATES: [TrialState; 6] = [
    TrialState::Waiting,
    TrialState::Running,
    TrialState::Paused,
    TrialState::Complete,
    TrialState::Pruned,
    TrialState::Failed,
];

// =========================================================================
// failure reporting
// =========================================================================

/// Aborts the current check, naming the invariant and what was seen instead.
fn fail(check: &str, invariant: &str, observed: &str) -> ! {
    panic!(
        "storage conformance failure\n  check:     {check}\n  invariant: {invariant}\n  observed:  {observed}"
    );
}

fn expect_ok<T>(check: &str, invariant: &str, got: Result<T>) -> T {
    match got {
        Ok(value) => value,
        Err(err) => fail(check, invariant, &format!("Err({err:?})")),
    }
}

fn expect_not_found<T: core::fmt::Debug>(check: &str, invariant: &str, got: Result<T>) {
    match got {
        Err(Error::NotFound(_)) => {}
        other => fail(
            check,
            invariant,
            &format!("expected Error::NotFound, got {other:?}"),
        ),
    }
}

fn expect_conflict<T: core::fmt::Debug>(check: &str, invariant: &str, got: Result<T>) {
    match got {
        Err(Error::Conflict(_)) => {}
        other => fail(
            check,
            invariant,
            &format!("expected Error::Conflict, got {other:?}"),
        ),
    }
}

fn expect_incompatible<T: core::fmt::Debug>(
    check: &str,
    invariant: &str,
    got: Result<T>,
) -> String {
    match got {
        Err(Error::Incompatible { param, .. }) => param,
        other => fail(
            check,
            invariant,
            &format!("expected Error::Incompatible, got {other:?}"),
        ),
    }
}

fn expect_err<T: core::fmt::Debug>(check: &str, invariant: &str, got: Result<T>) {
    if let Ok(value) = got {
        fail(
            check,
            invariant,
            &format!("expected an error, got Ok({value:?})"),
        );
    }
}

fn expect_true(check: &str, invariant: &str, condition: bool, observed: &str) {
    if !condition {
        fail(check, invariant, observed);
    }
}

// =========================================================================
// shared fixtures
// =========================================================================

fn single_objective(check: &str, storage: &dyn Storage, name: &str) -> StudyId {
    expect_ok(
        check,
        "create_study must accept a valid configuration",
        storage.create_study(StudyConfig::new(name).with_seed(7)),
    )
}

fn multi_objective(check: &str, storage: &dyn Storage, name: &str) -> StudyId {
    let cfg = StudyConfig::new(name)
        .with_directions([Direction::Minimize, Direction::Maximize])
        .expect("two directions are valid");
    expect_ok(
        check,
        "create_study must accept a multi-objective configuration",
        storage.create_study(cfg),
    )
}

fn new_trial(check: &str, storage: &dyn Storage, study: StudyId) -> TrialId {
    expect_ok(
        check,
        "create_trial must succeed",
        storage.create_trial(study, None),
    )
    .id
}

/// Creates a trial and walks it into `state` along a legal path.
fn trial_in(check: &str, storage: &dyn Storage, study: StudyId, state: TrialState) -> TrialId {
    let trial = new_trial(check, storage, study);
    let path: &[TrialState] = match state {
        TrialState::Waiting => &[],
        TrialState::Running => &[TrialState::Running],
        TrialState::Paused => &[TrialState::Running, TrialState::Paused],
        TrialState::Complete => &[TrialState::Running, TrialState::Complete],
        TrialState::Pruned => &[TrialState::Running, TrialState::Pruned],
        TrialState::Failed => &[TrialState::Failed],
    };
    let mut current = TrialState::Waiting;
    for next in path {
        let won = expect_ok(
            check,
            "a legal transition on an uncontended trial must succeed",
            storage.try_transition(trial, current, *next),
        );
        expect_true(
            check,
            "a legal transition on an uncontended trial must return Ok(true)",
            won,
            &format!("{current:?} -> {next:?} returned Ok(false)"),
        );
        current = *next;
    }
    let observed = expect_ok(check, "get_trial must succeed", storage.get_trial(trial)).state;
    expect_true(
        check,
        "a trial driven along a legal path must end in the requested state",
        observed == state,
        &format!("wanted {state:?}, storage reports {observed:?}"),
    );
    trial
}

fn float_param(name: &str, low: f64, high: f64, value: f64) -> (String, Distribution, ParamValue) {
    (
        name.to_owned(),
        Distribution::float(low, high).expect("valid float distribution"),
        ParamValue::F64(value),
    )
}

fn cat_param(name: &str, labels: &[&str], index: u32) -> (String, Distribution, ParamValue) {
    (
        name.to_owned(),
        Distribution::cat_labels(labels.iter().copied()).expect("valid categorical"),
        ParamValue::Cat(index),
    )
}

/// True when the concurrent checks have a thread implementation to use.
#[cfg(all(feature = "system", not(target_family = "wasm")))]
const THREADED: bool = true;
/// True when the concurrent checks have a thread implementation to use.
#[cfg(not(all(feature = "system", not(target_family = "wasm"))))]
const THREADED: bool = false;

// =========================================================================
// studies
// =========================================================================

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

    let space = SpaceSchema::new([
        ParamSpec::new("lr", Distribution::float_log(1e-5, 1.0).unwrap()).unwrap(),
        ParamSpec::new("opt", Distribution::cat_labels(["adam", "sgd"]).unwrap()).unwrap(),
    ])
    .unwrap();
    let protocol = SeedProtocol::new()
        .with_tune_seeds(4)
        .with_test_seeds(2)
        .with_pairing(Pairing::Independent)
        .with_aggregate(Aggregate::MeanMinusStd(0.5));
    let cfg = StudyConfig::new("round-trip")
        .with_seed(0xDEAD_BEEF)
        .with_space(space)
        .with_resource_unit(ResourceUnit::Episodes)
        .with_directions([Direction::Minimize, Direction::Maximize])
        .unwrap()
        .with_metric_names(["loss", "reward"])
        .unwrap()
        .with_seed_protocol(protocol);

    let study = expect_ok(
        CHECK,
        "create_study must accept a valid configuration",
        storage.create_study(cfg.clone()),
    );
    let back = expect_ok(
        CHECK,
        "study_config must find a study that was just created",
        storage.study_config(study),
    );
    expect_true(
        CHECK,
        "study_config must return exactly the stored configuration",
        back == cfg,
        &format!("wrote {cfg:?}, read {back:?}"),
    );
    expect_true(
        CHECK,
        "study_config must restore the multi-seed protocol",
        back.seed_protocol() == protocol,
        &format!(
            "wrote protocol {protocol:?}, read {:?}",
            back.seed_protocol()
        ),
    );

    let other = expect_ok(
        CHECK,
        "a second study must be creatable",
        storage.create_study(StudyConfig::new("other")),
    );
    expect_true(
        CHECK,
        "two studies must have distinct identities",
        other != study,
        "create_study returned the same StudyId twice",
    );
    let other_cfg = expect_ok(
        CHECK,
        "study_config must find the second study",
        storage.study_config(other),
    );
    expect_true(
        CHECK,
        "each study keeps its own configuration",
        other_cfg.name() == "other" && other_cfg.seed() == 0,
        &format!("second study reads back as {other_cfg:?}"),
    );

    let (deltas, cursor) = expect_ok(
        CHECK,
        "sync of a fresh study must succeed",
        storage.sync(study, Cursor::BEGIN),
    );
    expect_true(
        CHECK,
        "a study with no trials has nothing to sync",
        deltas.is_empty(),
        &format!("{} deltas from an empty study", deltas.len()),
    );
    expect_true(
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

    expect_not_found(
        CHECK,
        "study_config of an unknown study",
        storage.study_config(ghost_study),
    );
    expect_not_found(
        CHECK,
        "create_trial in an unknown study",
        storage.create_trial(ghost_study, None),
    );
    expect_not_found(
        CHECK,
        "sync of an unknown study",
        storage.sync(ghost_study, Cursor::BEGIN),
    );
    expect_not_found(
        CHECK,
        "get_trial of an unknown trial",
        storage.get_trial(ghost_trial),
    );
    expect_not_found(
        CHECK,
        "try_transition of an unknown trial",
        storage.try_transition(ghost_trial, TrialState::Waiting, TrialState::Running),
    );
    expect_not_found(
        CHECK,
        "write_params of an unknown trial",
        storage.write_params(ghost_trial, &[float_param("x", 0.0, 1.0, 0.5)]),
    );
    expect_not_found(
        CHECK,
        "report on an unknown trial",
        storage.report(ghost_trial, 1, &[0.0]),
    );
    expect_not_found(
        CHECK,
        "set_values on an unknown trial",
        storage.set_values(ghost_trial, &[0.0]),
    );
    expect_not_found(
        CHECK,
        "heartbeat on an unknown trial",
        storage.heartbeat(ghost_trial, 0),
    );
    expect_not_found(
        CHECK,
        "set_error on an unknown trial",
        storage.set_error(ghost_trial, "boom"),
    );
    expect_not_found(
        CHECK,
        "put_state for an unknown study",
        storage.put_state(
            Scope::Study(ghost_study),
            StateBlob::new("k", 1, serde_json::json!(0)),
        ),
    );
    expect_not_found(
        CHECK,
        "put_state for an unknown trial",
        storage.put_state(
            Scope::Trial(ghost_trial),
            StateBlob::new("k", 1, serde_json::json!(0)),
        ),
    );

    // Reads of absent state are the one exception: `Ok(None)`, not an error.
    let absent = expect_ok(
        CHECK,
        "get_state of an unknown scope must not be an error",
        storage.get_state(Scope::Study(ghost_study)),
    );
    expect_true(
        CHECK,
        "get_state of an unknown scope must be Ok(None)",
        absent.is_none(),
        &format!("{absent:?}"),
    );
}

// =========================================================================
// trial numbering
// =========================================================================

/// Trial numbers are contiguous from 0 within a study, and identifiers are
/// unique.
///
/// This is the determinism key: [seeds are derived from the
/// *number*](https://andrejorsula.github.io/atune/latest/concepts/determinism/),
/// so a gap or a duplicate would silently
/// change which configurations a study evaluates.
pub fn check_contiguous_trial_numbers(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_contiguous_trial_numbers";
    const COUNT: u64 = 64;
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "numbering");

    let mut ids = Vec::new();
    for expected in 0..COUNT {
        let record = expect_ok(
            CHECK,
            "create_trial must succeed",
            storage.create_trial(study, None),
        );
        expect_true(
            CHECK,
            "the n-th trial of a study must have number n - 1",
            record.number.get() == expected,
            &format!("call {expected} returned number {}", record.number.get()),
        );
        expect_true(
            CHECK,
            "a freshly created trial starts in TrialState::Waiting",
            record.state == TrialState::Waiting,
            &format!("{:?}", record.state),
        );
        expect_true(
            CHECK,
            "create_trial must report the study it created the trial in",
            record.study == study,
            &format!("{}", record.study),
        );
        ids.push(record.id);

        let frozen = expect_ok(
            CHECK,
            "get_trial must find a trial that was just created",
            storage.get_trial(record.id),
        );
        expect_true(
            CHECK,
            "get_trial must agree with create_trial about identity and ordinal",
            frozen.id == record.id
                && frozen.number == record.number
                && frozen.state == record.state,
            &format!("{frozen:?} vs {record:?}"),
        );
    }

    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();
    expect_true(
        CHECK,
        "trial identifiers must be unique",
        sorted.len() == ids.len(),
        &format!("{} identifiers collapsed to {}", ids.len(), sorted.len()),
    );
}

/// `create_trial` **honours** its [`TrialTemplate`] instead of discarding it.
///
/// Enqueued trials (a user's fixed configuration) and forks (the PBT lineage
/// both arrive as a template, and a backend that quietly dropped one would
/// evaluate a different configuration than the caller asked for — silently,
/// and only for the callers that use the feature. So: every fixed parameter
/// lands, with exactly the value written; the parent reference round-trips; and
/// the trial is in every other respect a normal fresh trial.
pub fn check_create_trial_honours_the_template(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_create_trial_honours_the_template";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "templates");

    // A first, ordinary trial — both to be a fork parent and to pin that the
    // templated trial gets the *next* number rather than a special one.
    let parent = new_trial(CHECK, storage.as_ref(), study);

    let mut fixed = Assignment::new();
    fixed.insert("lr", ParamValue::F64(0.125));
    fixed.insert("layers", ParamValue::I64(7));
    let template = TrialTemplate {
        fixed: fixed.clone(),
        parent: Some(parent),
    };

    let record = expect_ok(
        CHECK,
        "create_trial must accept a template",
        storage.create_trial(study, Some(template)),
    );
    expect_true(
        CHECK,
        "a templated trial takes the next contiguous number like any other",
        record.number.get() == 1,
        &format!(
            "second trial of the study has number {}",
            record.number.get()
        ),
    );
    expect_true(
        CHECK,
        "a templated trial still starts in TrialState::Waiting",
        record.state == TrialState::Waiting,
        &format!("{:?}", record.state),
    );

    let frozen = expect_ok(
        CHECK,
        "get_trial must succeed",
        storage.get_trial(record.id),
    );
    for (name, value) in [
        ("lr", ParamValue::F64(0.125)),
        ("layers", ParamValue::I64(7)),
    ] {
        expect_true(
            CHECK,
            "every fixed parameter of the template is present, with exactly the value written",
            frozen.params.get(name) == Some(&value),
            &format!(
                "wrote {name} = {value:?}, storage reports {:?}",
                frozen.params.get(name)
            ),
        );
    }
    expect_true(
        CHECK,
        "a template contributes no distributions — those are unknown until sampling",
        frozen.distributions.is_empty(),
        &format!("{:?}", frozen.distributions),
    );
    expect_true(
        CHECK,
        "TrialTemplate::parent round-trips onto FrozenTrial::parent (PBT lineage)",
        frozen.parent == Some(parent),
        &format!("forked {parent}, storage reports {:?}", frozen.parent),
    );
    expect_true(
        CHECK,
        "a templated trial is otherwise fresh: no values, no reports, no error",
        frozen.values.is_none() && frozen.intermediates.is_empty() && frozen.error.is_none(),
        &format!("{frozen:?}"),
    );

    // The template is also visible to a reader that never called `get_trial`.
    let (deltas, _) = expect_ok(
        CHECK,
        "sync must succeed",
        storage.sync(study, Cursor::BEGIN),
    );
    let synced = deltas.iter().find(|delta| delta.trial.id == record.id);
    expect_true(
        CHECK,
        "the templated trial's parameters and parent are visible through sync too",
        synced
            .is_some_and(|delta| delta.trial.params == fixed && delta.trial.parent == Some(parent)),
        &format!("{synced:?}"),
    );

    // An empty template and `None` are the same request.
    let plain = expect_ok(
        CHECK,
        "an empty template must be accepted",
        storage.create_trial(study, Some(TrialTemplate::default())),
    );
    let plain = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(plain.id));
    expect_true(
        CHECK,
        "an empty template fixes nothing and forks nothing",
        plain.params.is_empty() && plain.parent.is_none(),
        &format!("{:?} / {:?}", plain.params, plain.parent),
    );
}

/// Numbering is per study: two studies both start at 0 and never interleave.
pub fn check_trial_numbers_are_per_study(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_trial_numbers_are_per_study";
    let storage = new_storage();
    let a = single_objective(CHECK, storage.as_ref(), "a");
    let b = single_objective(CHECK, storage.as_ref(), "b");

    let mut in_a = Vec::new();
    let mut in_b = Vec::new();
    for _ in 0..5 {
        in_a.push(
            expect_ok(
                CHECK,
                "create_trial in study a",
                storage.create_trial(a, None),
            )
            .number
            .get(),
        );
        in_b.push(
            expect_ok(
                CHECK,
                "create_trial in study b",
                storage.create_trial(b, None),
            )
            .number
            .get(),
        );
    }
    expect_true(
        CHECK,
        "each study numbers its own trials contiguously from 0",
        in_a == [0, 1, 2, 3, 4] && in_b == [0, 1, 2, 3, 4],
        &format!("study a: {in_a:?}, study b: {in_b:?}"),
    );

    let (deltas, _) = expect_ok(CHECK, "sync must succeed", storage.sync(a, Cursor::BEGIN));
    expect_true(
        CHECK,
        "a study's sync must not leak another study's trials",
        deltas.len() == 5 && deltas.iter().all(|delta| delta.trial.study == a),
        &format!(
            "{} deltas, studies {:?}",
            deltas.len(),
            deltas.iter().map(|d| d.trial.study).collect::<Vec<_>>()
        ),
    );
}

/// Concurrent `create_trial` calls yield every number exactly once: no gaps,
/// no duplicates.
///
/// Compiles to a no-op without threads (see the [module docs](self)).
pub fn check_race_free_trial_numbering(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    #[cfg(all(feature = "system", not(target_family = "wasm")))]
    {
        use std::sync::{Arc, Barrier};

        const CHECK: &str = "check_race_free_trial_numbering";
        const THREADS: usize = 8;
        const PER_THREAD: usize = 16;

        let storage: Arc<dyn Storage> = Arc::from(new_storage());
        let study = single_objective(CHECK, storage.as_ref(), "race");
        let barrier = Arc::new(Barrier::new(THREADS));

        let mut handles = Vec::new();
        for _ in 0..THREADS {
            let storage = Arc::clone(&storage);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                // A barrier, not a sleep: every thread is released at once and
                // the check stays fast and non-flaky.
                barrier.wait();
                let mut mine = Vec::with_capacity(PER_THREAD);
                for _ in 0..PER_THREAD {
                    match storage.create_trial(study, None) {
                        Ok(record) => mine.push(record.number.get()),
                        Err(err) => {
                            panic!("[{CHECK}] concurrent create_trial must not fail: {err:?}")
                        }
                    }
                }
                mine
            }));
        }

        let mut observed: Vec<u64> = Vec::new();
        for handle in handles {
            observed.extend(handle.join().unwrap_or_else(|_| {
                fail(
                    CHECK,
                    "a worker creating trials must not panic",
                    "worker thread panicked",
                )
            }));
        }
        observed.sort_unstable();

        let expected: Vec<u64> = (0..(THREADS * PER_THREAD) as u64).collect();
        expect_true(
            CHECK,
            "N threads creating M trials each must observe every number in 0..N*M exactly once",
            observed == expected,
            &format!(
                "{} numbers, {} distinct, first mismatch at {:?}",
                observed.len(),
                {
                    let mut d = observed.clone();
                    d.dedup();
                    d.len()
                },
                observed
                    .iter()
                    .zip(expected.iter())
                    .position(|(a, b)| a != b)
            ),
        );
    }
    #[cfg(not(all(feature = "system", not(target_family = "wasm"))))]
    {
        let _ = new_storage;
    }
}

// =========================================================================
// state machine
// =========================================================================

/// The full 6x6 transition matrix agrees with
/// [`TrialState::can_transition_to`], and terminal states admit nothing.
pub fn check_transition_matrix(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_transition_matrix";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "matrix");

    for from in ALL_STATES {
        for to in ALL_STATES {
            let trial = trial_in(CHECK, storage.as_ref(), study, from);
            let got = storage.try_transition(trial, from, to);
            if from.can_transition_to(to) {
                let won = expect_ok(
                    CHECK,
                    "a legal transition from the trial's current state must succeed",
                    got,
                );
                expect_true(
                    CHECK,
                    "a legal, uncontended transition must return Ok(true)",
                    won,
                    &format!("{from:?} -> {to:?} returned Ok(false)"),
                );
                let now =
                    expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial)).state;
                expect_true(
                    CHECK,
                    "after a won transition the trial is in the target state",
                    now == to,
                    &format!("{from:?} -> {to:?} left the trial in {now:?}"),
                );
            } else {
                expect_err(
                    CHECK,
                    &format!(
                        "the illegal transition {from:?} -> {to:?} must be rejected, not silently applied"
                    ),
                    got,
                );
                let now =
                    expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial)).state;
                expect_true(
                    CHECK,
                    "a rejected transition must leave the trial untouched",
                    now == from,
                    &format!("{from:?} -> {to:?} was rejected but the trial is now {now:?}"),
                );
            }
        }
    }
}

/// Losing a race is `Ok(false)`, never an error — including when the winner
/// has already driven the trial into a terminal state.
pub fn check_lost_transitions_are_ok_false(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_lost_transitions_are_ok_false";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "races");

    let running = trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    let lost = expect_ok(
        CHECK,
        "a stale `from` must not be an error",
        storage.try_transition(running, TrialState::Waiting, TrialState::Running),
    );
    expect_true(
        CHECK,
        "try_transition returns Ok(false) when the trial is not in `from`",
        !lost,
        "a transition from a state the trial is not in returned Ok(true)",
    );

    let complete = trial_in(CHECK, storage.as_ref(), study, TrialState::Complete);
    for (from, to) in [
        (TrialState::Running, TrialState::Complete),
        (TrialState::Waiting, TrialState::Failed),
        (TrialState::Running, TrialState::Pruned),
    ] {
        let lost = expect_ok(
            CHECK,
            "a race lost against a worker that finished the trial must not be an error",
            storage.try_transition(complete, from, to),
        );
        expect_true(
            CHECK,
            "a race lost against a finished trial is Ok(false)",
            !lost,
            &format!("{from:?} -> {to:?} on a Complete trial returned Ok(true)"),
        );
    }

    // The state check comes *before* the legality check: a caller whose `from`
    // is stale has lost a race, whatever it asked for.
    let waiting = trial_in(CHECK, storage.as_ref(), study, TrialState::Waiting);
    let lost = expect_ok(
        CHECK,
        "a stale `from` is a lost race even when the requested transition could never be legal",
        storage.try_transition(waiting, TrialState::Complete, TrialState::Running),
    );
    expect_true(
        CHECK,
        "the current-state check precedes the legality check",
        !lost,
        "expected Ok(false)",
    );
    let now = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(waiting)).state;
    expect_true(
        CHECK,
        "a lost race must not modify the trial",
        now == TrialState::Waiting,
        &format!("{now:?}"),
    );
}

/// Under concurrent `try_transition` on the same trial, exactly one caller
/// wins and nobody errors.
///
/// Compiles to a no-op without threads (see the [module docs](self)).
pub fn check_exactly_one_thread_wins_a_transition(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    #[cfg(all(feature = "system", not(target_family = "wasm")))]
    {
        use std::sync::{Arc, Barrier};

        const CHECK: &str = "check_exactly_one_thread_wins_a_transition";
        const THREADS: usize = 8;
        const ROUNDS: usize = 16;

        let storage: Arc<dyn Storage> = Arc::from(new_storage());
        let study = single_objective(CHECK, storage.as_ref(), "one-winner");

        for round in 0..ROUNDS {
            let trial = new_trial(CHECK, storage.as_ref(), study);
            let barrier = Arc::new(Barrier::new(THREADS));
            let mut handles = Vec::new();
            for _ in 0..THREADS {
                let storage = Arc::clone(&storage);
                let barrier = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    barrier.wait();
                    storage.try_transition(trial, TrialState::Waiting, TrialState::Running)
                }));
            }

            let mut winners = 0_usize;
            for handle in handles {
                let outcome = handle.join().unwrap_or_else(|_| {
                    fail(
                        CHECK,
                        "a contending worker must not panic",
                        "worker thread panicked",
                    )
                });
                match outcome {
                    Ok(true) => winners += 1,
                    Ok(false) => {}
                    Err(err) => fail(
                        CHECK,
                        "losing a try_transition race must never be an error",
                        &format!("round {round}: Err({err:?})"),
                    ),
                }
            }
            expect_true(
                CHECK,
                "exactly one concurrent try_transition may win",
                winners == 1,
                &format!("round {round}: {winners} of {THREADS} callers won"),
            );
            let now = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial)).state;
            expect_true(
                CHECK,
                "the winner's transition is the one that took effect",
                now == TrialState::Running,
                &format!("round {round}: trial is {now:?}"),
            );
        }
    }
    #[cfg(not(all(feature = "system", not(target_family = "wasm"))))]
    {
        let _ = new_storage;
    }
}

/// Finished trials are immutable: every write against `Complete`, `Pruned` or
/// `Failed` is an [`Error::Conflict`], and the record is left alone.
pub fn check_finished_trials_are_immutable(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_finished_trials_are_immutable";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "immutable");

    for state in [TrialState::Complete, TrialState::Pruned, TrialState::Failed] {
        let trial = trial_in(CHECK, storage.as_ref(), study, state);
        let before = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));

        expect_conflict(
            CHECK,
            &format!("write_params against a {state:?} trial"),
            storage.write_params(trial, &[float_param("lr", 0.0, 1.0, 0.5)]),
        );
        expect_conflict(
            CHECK,
            &format!("report against a {state:?} trial"),
            storage.report(trial, 1, &[0.5]),
        );
        expect_conflict(
            CHECK,
            &format!("set_values against a {state:?} trial"),
            storage.set_values(trial, &[0.5]),
        );
        expect_conflict(
            CHECK,
            &format!("heartbeat against a {state:?} trial"),
            storage.heartbeat(trial, 1_234),
        );
        expect_conflict(
            CHECK,
            &format!("set_error against a {state:?} trial"),
            storage.set_error(trial, "after the fact"),
        );

        let after = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
        expect_true(
            CHECK,
            "a rejected write must not alter a finished trial",
            after == before,
            &format!("{state:?} trial changed from {before:?} to {after:?}"),
        );
    }
}

// =========================================================================
// parameters
// =========================================================================

/// `write_params` is all-or-nothing: a batch containing one rejected entry
/// writes none of them.
pub fn check_write_params_is_atomic(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_write_params_is_atomic";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "atomic");

    let first = trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    expect_ok(
        CHECK,
        "a well-formed batch must be accepted",
        storage.write_params(
            first,
            &[
                float_param("lr", 0.0, 1.0, 0.5),
                cat_param("opt", &["adam", "sgd"], 0),
            ],
        ),
    );
    let written = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(first));
    expect_true(
        CHECK,
        "an accepted batch writes every entry, with its distribution",
        written.params.len() == 2
            && written.params.get("lr") == Some(&ParamValue::F64(0.5))
            && written.params.get("opt") == Some(&ParamValue::Cat(0))
            && written.distributions.len() == 2,
        &format!("{:?} / {:?}", written.params, written.distributions),
    );

    // "lr" is now recorded study-wide as a float; writing it as a categorical
    // is incompatible, and the *good* entry in front of it must not survive.
    let second = trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    let param = expect_incompatible(
        CHECK,
        "an incompatible entry rejects the whole batch",
        storage.write_params(
            second,
            &[
                float_param("fresh", 0.0, 1.0, 0.25),
                cat_param("lr", &["a", "b"], 1),
            ],
        ),
    );
    expect_true(
        CHECK,
        "the rejection must name the offending parameter",
        param == "lr",
        &format!("Error::Incompatible named `{param}`"),
    );

    let untouched = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(second));
    expect_true(
        CHECK,
        "a rejected batch writes nothing at all — not even the entries before the failure",
        untouched.params.is_empty() && untouched.distributions.is_empty(),
        &format!("{:?} / {:?}", untouched.params, untouched.distributions),
    );
}

/// The compatibility gate is study-wide and directional: numeric bound drift
/// is accepted, a changed categorical choice set (or kind, or log flag) is
/// [`Error::Incompatible`].
pub fn check_distribution_compatibility_gate(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_distribution_compatibility_gate";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "gate");
    let other = single_objective(CHECK, storage.as_ref(), "unrelated");

    let first = trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    expect_ok(
        CHECK,
        "the first write of a parameter records its distribution",
        storage.write_params(
            first,
            &[
                float_param("lr", 0.0, 1.0, 0.5),
                cat_param("opt", &["adam", "sgd"], 0),
            ],
        ),
    );

    // ---- accepted: numeric bounds may drive between trials ------------------
    let second = trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    expect_ok(
        CHECK,
        "numeric bound drift must be accepted (a define-by-run space may widen)",
        storage.write_params(second, &[float_param("lr", -10.0, 10.0, -5.0)]),
    );
    let drifted = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(second));
    expect_true(
        CHECK,
        "the widened distribution is recorded on the trial that used it",
        drifted.distributions.get("lr") == Some(&Distribution::float(-10.0, 10.0).unwrap()),
        &format!("{:?}", drifted.distributions.get("lr")),
    );

    // ---- rejected: choice set, kind, scale ---------------------------------
    let third = trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    for (invariant, batch) in [
        (
            "a changed categorical choice set must be rejected",
            vec![cat_param("opt", &["adam", "sgd", "rmsprop"], 2)],
        ),
        (
            "a reordered categorical choice set must be rejected (indices would change meaning)",
            vec![cat_param("opt", &["sgd", "adam"], 0)],
        ),
        (
            "a changed distribution kind must be rejected",
            vec![(
                "lr".to_owned(),
                Distribution::int(0, 10).unwrap(),
                ParamValue::I64(3),
            )],
        ),
        (
            "a flipped log scale must be rejected",
            vec![(
                "lr".to_owned(),
                Distribution::float_log(0.1, 1.0).unwrap(),
                ParamValue::F64(0.5),
            )],
        ),
    ] {
        expect_incompatible(CHECK, invariant, storage.write_params(third, &batch));
    }
    let untouched = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(third));
    expect_true(
        CHECK,
        "a rejected incompatible write leaves the trial empty",
        untouched.params.is_empty(),
        &format!("{:?}", untouched.params),
    );

    // ---- the gate is per study, not global ---------------------------------
    let elsewhere = trial_in(CHECK, storage.as_ref(), other, TrialState::Running);
    expect_ok(
        CHECK,
        "the compatibility gate must be scoped to one study",
        storage.write_params(elsewhere, &[cat_param("opt", &["p", "q", "r"], 2)]),
    );
}

// =========================================================================
// intermediate values and objectives
// =========================================================================

/// Intermediate reports are kept in acceptance order and keyed by step: a
/// repeated step **overwrites** rather than appending a second entry.
pub fn check_intermediate_values_are_ordered_and_keyed_by_step(
    new_storage: &dyn Fn() -> Box<dyn Storage>,
) {
    const CHECK: &str = "check_intermediate_values_are_ordered_and_keyed_by_step";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "reports");
    let trial = trial_in(CHECK, storage.as_ref(), study, TrialState::Running);

    for (step, value) in [(10_u64, 0.9_f64), (20, 0.8), (30, 0.7)] {
        expect_ok(
            CHECK,
            "report must be accepted on a running trial",
            storage.report(trial, step, &[value]),
        );
    }
    let frozen = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "reports are retained in the order they were accepted",
        frozen.intermediates == vec![(10, vec![0.9]), (20, vec![0.8]), (30, vec![0.7])],
        &format!("{:?}", frozen.intermediates),
    );

    // Re-reporting a step overwrites in place: the vector does not grow and
    // the earlier steps do not move.
    expect_ok(
        CHECK,
        "re-reporting an existing step must be accepted",
        storage.report(trial, 20, &[0.1]),
    );
    let frozen = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "a repeated step overwrites its entry instead of duplicating it",
        frozen.intermediates == vec![(10, vec![0.9]), (20, vec![0.1]), (30, vec![0.7])],
        &format!("{:?}", frozen.intermediates),
    );
    expect_true(
        CHECK,
        "the most advanced accepted report is the last one",
        frozen.last_intermediate() == Some(&(30, vec![0.7])),
        &format!("{:?}", frozen.last_intermediate()),
    );

    // A never-seen step still appends, even when it is numerically earlier:
    // the vector is acceptance-ordered, not step-sorted.
    expect_ok(
        CHECK,
        "a new step must be appended",
        storage.report(trial, 5, &[0.6]),
    );
    let frozen = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "a new step is appended in acceptance order",
        frozen.intermediates.len() == 4 && frozen.intermediates.last() == Some(&(5, vec![0.6])),
        &format!("{:?}", frozen.intermediates),
    );

    // Multi-objective reports are a slice from day one.
    let multi = multi_objective(CHECK, storage.as_ref(), "multi-reports");
    let trial = trial_in(CHECK, storage.as_ref(), multi, TrialState::Running);
    expect_ok(
        CHECK,
        "a multi-objective report must be accepted",
        storage.report(trial, 1, &[0.5, 1.5]),
    );
    let frozen = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "reported values are stored verbatim, however many there are",
        frozen.intermediates == vec![(1, vec![0.5, 1.5])],
        &format!("{:?}", frozen.intermediates),
    );
}

/// A pruned trial's objective value is its last intermediate value — the rule
/// successive-halving schedulers depend on — end to end through storage.
pub fn check_pruned_trials_adopt_their_last_intermediate(
    new_storage: &dyn Fn() -> Box<dyn Storage>,
) {
    const CHECK: &str = "check_pruned_trials_adopt_their_last_intermediate";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "pruning");

    let trial = trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    expect_ok(
        CHECK,
        "report must be accepted",
        storage.report(trial, 1, &[0.9]),
    );
    expect_ok(
        CHECK,
        "report must be accepted",
        storage.report(trial, 2, &[0.4]),
    );
    let won = expect_ok(
        CHECK,
        "Running -> Pruned must be legal",
        storage.try_transition(trial, TrialState::Running, TrialState::Pruned),
    );
    expect_true(
        CHECK,
        "Running -> Pruned must win",
        won,
        "returned Ok(false)",
    );

    let frozen = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "a pruned trial's objective value is its last intermediate value",
        frozen.objective_value() == Some(&[0.4][..]),
        &format!(
            "{:?} (intermediates {:?})",
            frozen.objective_value(),
            frozen.intermediates
        ),
    );

    // An explicitly recorded value wins over the intermediate.
    let trial = trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    expect_ok(
        CHECK,
        "report must be accepted",
        storage.report(trial, 1, &[0.9]),
    );
    expect_ok(
        CHECK,
        "set_values must be accepted on a running trial",
        storage.set_values(trial, &[0.25]),
    );
    expect_ok(
        CHECK,
        "Running -> Pruned must be legal",
        storage.try_transition(trial, TrialState::Running, TrialState::Pruned),
    );
    let frozen = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "a recorded value takes precedence over the last intermediate",
        frozen.objective_value() == Some(&[0.25][..]),
        &format!("{:?}", frozen.objective_value()),
    );

    // And a completed trial reports what was set, durably, before the state
    // moved — which is the order the trait mandates.
    let trial = trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    expect_ok(
        CHECK,
        "set_values must be accepted",
        storage.set_values(trial, &[1.5]),
    );
    expect_ok(
        CHECK,
        "Running -> Complete must be legal",
        storage.try_transition(trial, TrialState::Running, TrialState::Complete),
    );
    let frozen = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "a completed trial reports the values recorded before it finished",
        frozen.objective_value() == Some(&[1.5][..]),
        &format!("{:?}", frozen.objective_value()),
    );
}

/// `set_values` accepts exactly as many values as the study declares
/// directions.
pub fn check_set_values_matches_the_direction_count(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_set_values_matches_the_direction_count";
    let storage = new_storage();

    let single = single_objective(CHECK, storage.as_ref(), "single");
    let trial = trial_in(CHECK, storage.as_ref(), single, TrialState::Running);
    expect_err(
        CHECK,
        "a single-objective study must reject two values",
        storage.set_values(trial, &[1.0, 2.0]),
    );
    expect_err(
        CHECK,
        "a single-objective study must reject an empty value list",
        storage.set_values(trial, &[]),
    );
    expect_ok(
        CHECK,
        "a single-objective study accepts one value",
        storage.set_values(trial, &[1.0]),
    );

    let multi = multi_objective(CHECK, storage.as_ref(), "multi");
    let trial = trial_in(CHECK, storage.as_ref(), multi, TrialState::Running);
    expect_err(
        CHECK,
        "a two-objective study must reject one value",
        storage.set_values(trial, &[1.0]),
    );
    expect_err(
        CHECK,
        "a two-objective study must reject three values",
        storage.set_values(trial, &[1.0, 2.0, 3.0]),
    );
    expect_ok(
        CHECK,
        "a two-objective study accepts two values",
        storage.set_values(trial, &[1.0, 2.0]),
    );
    let frozen = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "set_values stores the values verbatim",
        frozen.values == Some(vec![1.0, 2.0]),
        &format!("{:?}", frozen.values),
    );
}

/// A failed trial's **error text survives**: `set_error` records it on an
/// unfinished trial, and it is still there after the trial is failed.
///
/// The model's rule is that failed trials are invisible to samplers but their
/// record, parameters *and error text* survive. Since finished trials are
/// immutable, the only order that can uphold
/// it is *write the message, then transition* — so that is the order this check
/// walks, and it is the one the study loop uses.
pub fn check_error_text_survives_onto_a_failed_trial(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_error_text_survives_onto_a_failed_trial";
    /// A message with awkward content, to pin "verbatim".
    const MESSAGE: &str = "panic in objective: \"x\" ✗ \n\tat step 3";

    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "errors");

    let trial = trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    let fresh = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "a trial has no error until one is recorded",
        fresh.error.is_none(),
        &format!("{:?}", fresh.error),
    );

    let (_, before) = expect_ok(
        CHECK,
        "sync must succeed",
        storage.sync(study, Cursor::BEGIN),
    );
    expect_ok(
        CHECK,
        "set_error must be accepted on an unfinished trial",
        storage.set_error(trial, MESSAGE),
    );
    let stored = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "set_error stores the message verbatim",
        stored.error.as_deref() == Some(MESSAGE),
        &format!("wrote {MESSAGE:?}, read {:?}", stored.error),
    );

    // Exactly one delta, like every other trial mutation, and visible there.
    let (deltas, _) = expect_ok(CHECK, "sync must succeed", storage.sync(study, before));
    expect_true(
        CHECK,
        "set_error produces exactly one delta, carrying the message",
        deltas.len() == 1
            && deltas.first().is_some_and(|delta| {
                delta.trial.id == trial && delta.trial.error.as_deref() == Some(MESSAGE)
            }),
        &format!("{deltas:?}"),
    );

    // A second call replaces rather than appends.
    expect_ok(
        CHECK,
        "set_error must be repeatable",
        storage.set_error(trial, "the second attempt also failed"),
    );
    let replaced = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "a later set_error replaces the message rather than appending to it",
        replaced.error.as_deref() == Some("the second attempt also failed"),
        &format!("{:?}", replaced.error),
    );

    // …and it survives the transition into the terminal state.
    let won = expect_ok(
        CHECK,
        "Running -> Failed must be legal",
        storage.try_transition(trial, TrialState::Running, TrialState::Failed),
    );
    expect_true(
        CHECK,
        "Running -> Failed must win",
        won,
        "returned Ok(false)",
    );
    let failed = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "a failed trial keeps its error text",
        failed.state == TrialState::Failed
            && failed.error.as_deref() == Some("the second attempt also failed"),
        &format!("{:?} / {:?}", failed.state, failed.error),
    );

    // Immutability applies to this write like to every other.
    for state in [TrialState::Complete, TrialState::Pruned, TrialState::Failed] {
        let finished = trial_in(CHECK, storage.as_ref(), study, state);
        expect_conflict(
            CHECK,
            &format!("set_error against a {state:?} trial"),
            storage.set_error(finished, "too late"),
        );
    }
    expect_not_found(
        CHECK,
        "set_error on an unknown trial",
        storage.set_error(TrialId::new(u64::MAX), "ghost"),
    );
}

/// `heartbeat` stores the caller's timestamp verbatim; storage never reads a
/// clock of its own.
pub fn check_heartbeat_records_the_supplied_timestamp(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_heartbeat_records_the_supplied_timestamp";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "heartbeats");

    let trial = new_trial(CHECK, storage.as_ref(), study);
    let fresh = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "a trial has no heartbeat until one is recorded",
        fresh.heartbeat_millis.is_none(),
        &format!("{:?}", fresh.heartbeat_millis),
    );

    for stamp in [0_u64, 1, 1_700_000_000_000, u64::MAX] {
        expect_ok(
            CHECK,
            "heartbeat must be accepted on an unfinished trial",
            storage.heartbeat(trial, stamp),
        );
        let frozen = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
        expect_true(
            CHECK,
            "heartbeat stores the caller-supplied timestamp verbatim",
            frozen.heartbeat_millis == Some(stamp),
            &format!("wrote {stamp}, read {:?}", frozen.heartbeat_millis),
        );
    }

    // Heartbeats are legal in every non-terminal state.
    for state in [TrialState::Running, TrialState::Paused] {
        let trial = trial_in(CHECK, storage.as_ref(), study, state);
        expect_ok(
            CHECK,
            &format!("heartbeat must be accepted on a {state:?} trial"),
            storage.heartbeat(trial, 42),
        );
    }
}

// =========================================================================
// typed state
// =========================================================================

/// State blobs are typed, scoped, independent per scope, and overwritten in
/// place.
pub fn check_state_blobs_round_trip_and_overwrite(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_state_blobs_round_trip_and_overwrite";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "state");
    let trial = new_trial(CHECK, storage.as_ref(), study);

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
        expect_ok(
            CHECK,
            "put_state must accept a blob for an existing owner",
            storage.put_state(scope.clone(), blob),
        );
    }
    for (index, scope) in scopes.iter().enumerate() {
        let got = expect_ok(
            CHECK,
            "get_state must succeed",
            storage.get_state(scope.clone()),
        );
        let Some(blob) = got else {
            fail(
                CHECK,
                "a written state blob must be readable back",
                &format!("{scope:?} reads back as None"),
            );
        };
        let payload: Vec<usize> = expect_ok(
            CHECK,
            "a blob must decode to what was encoded",
            blob.decode(),
        );
        expect_true(
            CHECK,
            "each scope stores its own blob, with its own kind and version",
            blob.is("kind", u32::try_from(index).unwrap_or(0)) && payload == vec![index; 3],
            &format!("{scope:?} holds {blob:?}"),
        );
    }

    // Overwrite: put_state replaces, it does not append or merge.
    let scope = Scope::Sampler(study);
    let replacement = StateBlob::new("tpe", 9, serde_json::json!({"observations": 12}));
    expect_ok(
        CHECK,
        "put_state must overwrite an existing blob",
        storage.put_state(scope.clone(), replacement.clone()),
    );
    let got = expect_ok(
        CHECK,
        "get_state must succeed",
        storage.get_state(scope.clone()),
    );
    expect_true(
        CHECK,
        "put_state replaces the previous blob of that scope",
        got.as_ref() == Some(&replacement),
        &format!("{got:?}"),
    );
    let neighbour = expect_ok(
        CHECK,
        "get_state must succeed",
        storage.get_state(Scope::Scheduler(study)),
    );
    expect_true(
        CHECK,
        "overwriting one scope must not disturb another",
        neighbour.is_some_and(|blob| blob.is("kind", 2)),
        "the scheduler scope changed when the sampler scope was overwritten",
    );
}

/// A multi-seed trial's **per-seed sub-results round-trip through the backend**.
///
/// The [replicate fan](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)
/// is the RL protocol's
/// per-seed data, and it must survive a store/load cycle on any conformant
/// backend or the protocol silently loses the very numbers it exists to keep.
/// It is not a new storage *operation* — the fan rides the existing typed state
/// blob on [`Scope::Trial`], so this check pins that the
/// [`put_state`](Storage::put_state)/[`get_state`](Storage::get_state) path
/// carries the fan (non-finite values included) exactly, on a finished trial as
/// well as a running one (a state write is legal on a finished trial).
pub fn check_per_seed_sub_results_round_trip(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_per_seed_sub_results_round_trip";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "fans");
    let trial = trial_in(CHECK, storage.as_ref(), study, TrialState::Complete);

    let fan = ReplicateFan {
        tune: vec![
            ReplicateResult::new(0, 0xABCD, vec![0.25]),
            ReplicateResult {
                replicate: 1,
                seed: 0x1234,
                // A diverging replicate: +inf must survive, not become null.
                values: vec![f64::INFINITY],
                intermediates: vec![(1, vec![0.5]), (2, vec![0.4])],
                // A per-seed constraint vector rides the fan too.
                constraints: vec![0.75],
            },
        ],
        test: vec![ReplicateResult::new(0, 0x9999, vec![0.30])],
    };

    let blob = StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, &fan)
        .expect("a replicate fan is serializable");
    expect_ok(
        CHECK,
        "put_state must accept a replicate fan on a finished trial's scope",
        storage.put_state(Scope::Trial(trial), blob),
    );

    let got = expect_ok(
        CHECK,
        "get_state must return the stored fan blob",
        storage.get_state(Scope::Trial(trial)),
    );
    let Some(blob) = got else {
        fail(
            CHECK,
            "a stored replicate fan must be readable back",
            "get_state returned None",
        );
    };
    expect_true(
        CHECK,
        "the fan blob keeps its kind and version",
        blob.is(FAN_BLOB_KIND, FAN_BLOB_VERSION),
        &format!("{blob:?}"),
    );
    let back: ReplicateFan = expect_ok(
        CHECK,
        "the fan blob must decode back to a ReplicateFan",
        blob.decode(),
    );
    expect_true(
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
    let study = single_objective(CHECK, storage.as_ref(), "empty-state");
    let trial = new_trial(CHECK, storage.as_ref(), study);

    for scope in [
        Scope::Study(study),
        Scope::Sampler(study),
        Scope::Scheduler(study),
        Scope::Trial(trial),
        Scope::Named(study, String::new()),
        Scope::Named(study, "never-written".to_owned()),
    ] {
        let got = expect_ok(
            CHECK,
            "get_state of a never-written scope must not be an error",
            storage.get_state(scope.clone()),
        );
        expect_true(
            CHECK,
            "a scope that was never written reads back as Ok(None)",
            got.is_none(),
            &format!("{scope:?} reads back as {got:?}"),
        );
    }
}

// =========================================================================
// sync
// =========================================================================

/// Folds every delta of a sync into `view`, asserting the ordering contract on
/// the way, and returns the new cursor.
fn fold(check: &str, storage: &dyn Storage, study: StudyId, view: &mut StudyView) -> Cursor {
    let before = view.cursor();
    let (deltas, cursor) = expect_ok(
        check,
        "sync must succeed for an existing study",
        storage.sync(study, before),
    );

    // Starting from the cursor makes one comparison do both jobs: the first
    // delta must be strictly after the cursor, and each later one strictly
    // after its predecessor.
    let mut previous = before.get();
    for delta in &deltas {
        expect_true(
            check,
            "sync returns deltas strictly after the cursor, in strictly increasing sequence order",
            delta.seq > previous,
            &format!(
                "cursor {before}, sequence {previous} followed by {}",
                delta.seq
            ),
        );
        previous = delta.seq;
        expect_true(
            check,
            "every delta belongs to the study that was synced",
            delta.trial.study == study,
            &format!("delta for {}", delta.trial.study),
        );
    }
    expect_true(
        check,
        "the returned cursor is monotone",
        cursor >= before,
        &format!("cursor moved from {before} to {cursor}"),
    );
    expect_true(
        check,
        "the returned cursor covers every delta it returned",
        deltas.last().is_none_or(|delta| cursor.get() >= delta.seq),
        &format!("cursor {cursor} does not cover the last delta"),
    );

    expect_ok(
        check,
        "the folded deltas must apply to a view",
        view.apply(deltas, cursor),
    );
    cursor
}

/// `sync` returns exactly what happened after the cursor, and folding the
/// increments reproduces a full re-read.
pub fn check_sync_returns_deltas_after_the_cursor(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_sync_returns_deltas_after_the_cursor";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "sync");

    let mut incremental = StudyView::new(study, vec![Direction::Minimize], None);
    fold(CHECK, storage.as_ref(), study, &mut incremental);

    // Build a small history, folding after every step.
    let mut trials = Vec::new();
    for _ in 0..4 {
        let trial = new_trial(CHECK, storage.as_ref(), study);
        trials.push(trial);
        fold(CHECK, storage.as_ref(), study, &mut incremental);
    }
    for (index, trial) in trials.iter().enumerate() {
        expect_ok(
            CHECK,
            "Waiting -> Running",
            storage.try_transition(*trial, TrialState::Waiting, TrialState::Running),
        );
        expect_ok(
            CHECK,
            "write_params must be accepted",
            #[expect(clippy::cast_precision_loss, reason = "a test index below 2^53")]
            storage.write_params(*trial, &[float_param("lr", 0.0, 1.0, index as f64 / 8.0)]),
        );
        expect_ok(
            CHECK,
            "report must be accepted",
            storage.report(*trial, 1, &[0.5]),
        );
        expect_ok(
            CHECK,
            "set_values must be accepted",
            storage.set_values(*trial, &[0.5]),
        );
        expect_ok(
            CHECK,
            "Running -> Complete",
            storage.try_transition(*trial, TrialState::Running, TrialState::Complete),
        );
        fold(CHECK, storage.as_ref(), study, &mut incremental);
    }

    // A full re-read from the beginning must agree with the incremental fold.
    let mut full = StudyView::new(study, vec![Direction::Minimize], None);
    fold(CHECK, storage.as_ref(), study, &mut full);
    let folded: Vec<_> = incremental.all().cloned().collect();
    let reread: Vec<_> = full.all().cloned().collect();
    expect_true(
        CHECK,
        "folding increments must reproduce a full re-read from Cursor::BEGIN",
        folded == reread,
        &format!("incremental: {folded:?}\n             full: {reread:?}"),
    );
    expect_true(
        CHECK,
        "Cursor::BEGIN returns the whole study",
        reread.len() == trials.len(),
        &format!("{} trials created, {} returned", trials.len(), reread.len()),
    );
    expect_true(
        CHECK,
        "the synced snapshots carry the writes that produced them",
        reread.iter().all(|trial| {
            trial.state == TrialState::Complete
                && trial.values == Some(vec![0.5])
                && trial.params.contains("lr")
                && trial.intermediates.len() == 1
        }),
        &format!("{reread:?}"),
    );
}

/// A sync that has nothing new returns no deltas and the same cursor, however
/// often it is repeated.
pub fn check_sync_at_head_is_empty_and_idempotent(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_sync_at_head_is_empty_and_idempotent";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "head");
    new_trial(CHECK, storage.as_ref(), study);

    let (_, head) = expect_ok(
        CHECK,
        "sync must succeed",
        storage.sync(study, Cursor::BEGIN),
    );
    for round in 0..3 {
        let (deltas, cursor) = expect_ok(CHECK, "sync must succeed", storage.sync(study, head));
        expect_true(
            CHECK,
            "a sync at the head returns nothing",
            deltas.is_empty(),
            &format!("round {round}: {} deltas", deltas.len()),
        );
        expect_true(
            CHECK,
            "the cursor equals the input exactly when there is nothing new",
            cursor == head,
            &format!("round {round}: {head} -> {cursor}"),
        );
    }
}

/// A cursor from the future is tolerated: no deltas, no error, no backwards
/// cursor.
pub fn check_sync_tolerates_a_cursor_from_the_future(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_sync_tolerates_a_cursor_from_the_future";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "future");
    new_trial(CHECK, storage.as_ref(), study);

    for far in [Cursor::new(u64::MAX), Cursor::new(u64::MAX / 2)] {
        let (deltas, cursor) = expect_ok(
            CHECK,
            "a cursor beyond the study's head must not be an error",
            storage.sync(study, far),
        );
        expect_true(
            CHECK,
            "nothing is strictly after a cursor from the future",
            deltas.is_empty(),
            &format!("{} deltas after {far}", deltas.len()),
        );
        expect_true(
            CHECK,
            "the returned cursor never moves backwards, even for a bogus input",
            cursor >= far,
            &format!("{far} -> {cursor}"),
        );
    }
}

/// Every trial mutation produces exactly one delta.
pub fn check_every_trial_mutation_produces_one_delta(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_every_trial_mutation_produces_one_delta";
    let storage = new_storage();
    let study = single_objective(CHECK, storage.as_ref(), "deltas");

    let (_, mut cursor) = expect_ok(
        CHECK,
        "sync must succeed",
        storage.sync(study, Cursor::BEGIN),
    );

    let expect_one = |what: &str, cursor: &mut Cursor, trial: TrialId| {
        let (deltas, next) = expect_ok(CHECK, "sync must succeed", storage.sync(study, *cursor));
        expect_true(
            CHECK,
            "a single trial mutation produces exactly one delta",
            deltas.len() == 1,
            &format!("after {what}: {} deltas", deltas.len()),
        );
        expect_true(
            CHECK,
            "the delta describes the trial that was mutated",
            deltas.first().is_some_and(|delta| delta.trial.id == trial),
            &format!(
                "after {what}: delta for {:?}",
                deltas.first().map(|d| d.trial.id)
            ),
        );
        expect_true(
            CHECK,
            "a mutation advances the study's cursor",
            next > *cursor,
            &format!("after {what}: cursor stayed at {next}"),
        );
        *cursor = next;
    };

    let trial = new_trial(CHECK, storage.as_ref(), study);
    expect_one("create_trial", &mut cursor, trial);

    expect_ok(
        CHECK,
        "Waiting -> Running",
        storage.try_transition(trial, TrialState::Waiting, TrialState::Running),
    );
    expect_one("try_transition", &mut cursor, trial);

    expect_ok(
        CHECK,
        "write_params",
        storage.write_params(trial, &[float_param("lr", 0.0, 1.0, 0.5)]),
    );
    expect_one("write_params", &mut cursor, trial);

    expect_ok(CHECK, "report", storage.report(trial, 1, &[0.5]));
    expect_one("report", &mut cursor, trial);

    expect_ok(CHECK, "set_values", storage.set_values(trial, &[0.5]));
    expect_one("set_values", &mut cursor, trial);

    expect_ok(CHECK, "heartbeat", storage.heartbeat(trial, 99));
    expect_one("heartbeat", &mut cursor, trial);

    expect_ok(CHECK, "set_error", storage.set_error(trial, "note"));
    expect_one("set_error", &mut cursor, trial);

    // A second trial's creation is that trial's delta and nobody else's.
    let second = new_trial(CHECK, storage.as_ref(), study);
    expect_one("create_trial (second trial)", &mut cursor, second);
}

/// With several writers hammering one study, an incremental reader still ends
/// up with exactly the study a full re-read reports.
///
/// Compiles to a no-op without threads (see the [module docs](self)).
pub fn check_sync_survives_interleaved_writers(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    #[cfg(all(feature = "system", not(target_family = "wasm")))]
    {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier};

        const CHECK: &str = "check_sync_survives_interleaved_writers";
        const WRITERS: usize = 4;
        const PER_WRITER: usize = 8;
        /// Bounds the reader's spin so a broken backend fails instead of hanging.
        const MAX_SPINS: usize = 1_000_000;

        let storage: Arc<dyn Storage> = Arc::from(new_storage());
        let study = single_objective(CHECK, storage.as_ref(), "interleaved");
        let barrier = Arc::new(Barrier::new(WRITERS + 1));
        let done = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for _ in 0..WRITERS {
            let storage = Arc::clone(&storage);
            let barrier = Arc::clone(&barrier);
            let done = Arc::clone(&done);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for _ in 0..PER_WRITER {
                    let trial = storage
                        .create_trial(study, None)
                        .unwrap_or_else(|err| panic!("[{CHECK}] create_trial: {err:?}"))
                        .id;
                    let run = |result: Result<()>| {
                        result.unwrap_or_else(|err| panic!("[{CHECK}] concurrent write: {err:?}"));
                    };
                    let won = storage
                        .try_transition(trial, TrialState::Waiting, TrialState::Running)
                        .unwrap_or_else(|err| panic!("[{CHECK}] try_transition: {err:?}"));
                    assert!(won, "[{CHECK}] a private trial's first transition must win");
                    run(storage.write_params(trial, &[float_param("lr", 0.0, 1.0, 0.5)]));
                    run(storage.report(trial, 1, &[0.5]));
                    run(storage.heartbeat(trial, 1));
                    run(storage.set_values(trial, &[0.5]));
                    let won = storage
                        .try_transition(trial, TrialState::Running, TrialState::Complete)
                        .unwrap_or_else(|err| panic!("[{CHECK}] try_transition: {err:?}"));
                    assert!(won, "[{CHECK}] a private trial's completion must win");
                }
                done.fetch_add(1, Ordering::SeqCst);
            }));
        }

        // The reader is this thread: it folds increments while the writers run.
        let mut view = StudyView::new(study, vec![Direction::Minimize], None);
        barrier.wait();
        let mut spins = 0_usize;
        while done.load(Ordering::SeqCst) < WRITERS {
            fold(CHECK, storage.as_ref(), study, &mut view);
            spins += 1;
            if spins > MAX_SPINS {
                fail(
                    CHECK,
                    "writers must finish in bounded time",
                    "reader spun without the writers finishing",
                );
            }
            std::thread::yield_now();
        }
        for handle in handles {
            handle.join().unwrap_or_else(|_| {
                fail(CHECK, "a writer must not panic", "writer thread panicked")
            });
        }
        fold(CHECK, storage.as_ref(), study, &mut view);

        let mut full = StudyView::new(study, vec![Direction::Minimize], None);
        fold(CHECK, storage.as_ref(), study, &mut full);

        let folded: Vec<_> = view.all().cloned().collect();
        let reread: Vec<_> = full.all().cloned().collect();
        expect_true(
            CHECK,
            "an incremental reader converges on the same study a full re-read reports",
            folded == reread,
            &format!("{} incremental vs {} full", folded.len(), reread.len()),
        );
        expect_true(
            CHECK,
            "every trial every writer created is visible, exactly once, and complete",
            folded.len() == WRITERS * PER_WRITER
                && folded
                    .iter()
                    .all(|trial| trial.state == TrialState::Complete),
            &format!("{} of {} trials", folded.len(), WRITERS * PER_WRITER),
        );
    }
    #[cfg(not(all(feature = "system", not(target_family = "wasm"))))]
    {
        let _ = new_storage;
    }
}

// =========================================================================
// robustness
// =========================================================================

/// Absurd but well-typed inputs produce a `Result`, never a panic.
pub fn check_absurd_inputs_do_not_panic(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_absurd_inputs_do_not_panic";
    let storage = new_storage();

    let study = expect_ok(
        CHECK,
        "an empty study name must be accepted or rejected, not panic",
        storage.create_study(StudyConfig::new(String::new()).with_seed(u64::MAX)),
    );
    let long = "x".repeat(10_000);
    let _ = storage.create_study(StudyConfig::new(long.clone()));

    // A template with nothing in it, and one with a parent that will never be
    // resolvable by anything.
    let trial = expect_ok(
        CHECK,
        "an empty template must be accepted",
        storage.create_trial(study, Some(TrialTemplate::default())),
    )
    .id;
    let _ = storage.create_trial(
        study,
        Some(TrialTemplate::fork(
            TrialId::new(u64::MAX),
            Assignment::new(),
        )),
    );

    expect_ok(
        CHECK,
        "an empty parameter batch must be accepted",
        storage.write_params(trial, &[]),
    );
    expect_ok(
        CHECK,
        "an empty report must be accepted",
        storage.report(trial, u64::MAX, &[]),
    );
    expect_ok(
        CHECK,
        "non-finite reported values must be stored, not rejected or rounded",
        storage.report(trial, 0, &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY]),
    );
    expect_ok(
        CHECK,
        "a non-finite objective value must be storable",
        storage.set_values(trial, &[f64::NAN]),
    );
    expect_ok(
        CHECK,
        "an extreme heartbeat must be storable",
        storage.heartbeat(trial, u64::MAX),
    );

    let stored = expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    expect_true(
        CHECK,
        "a NaN objective value is stored verbatim, not silently dropped",
        stored
            .values
            .as_ref()
            .is_some_and(|values| values.len() == 1 && values[0].is_nan()),
        &format!("{:?}", stored.values),
    );

    // Extreme scopes.
    for scope in [
        Scope::Named(study, String::new()),
        Scope::Named(study, long),
    ] {
        expect_ok(
            CHECK,
            "an extreme scope name must round-trip like any other",
            storage.put_state(
                scope.clone(),
                StateBlob::new("k", u32::MAX, serde_json::json!(null)),
            ),
        );
        let got = expect_ok(CHECK, "get_state must succeed", storage.get_state(scope));
        expect_true(
            CHECK,
            "an extreme scope name is still a distinct, readable key",
            got.is_some_and(|blob| blob.is("k", u32::MAX)),
            "the blob did not come back",
        );
    }

    expect_ok(
        CHECK,
        "syncing with an extreme cursor must not panic",
        storage.sync(study, Cursor::new(u64::MAX)),
    );
    expect_not_found(
        CHECK,
        "get_trial of an absurd id",
        storage.get_trial(TrialId::new(u64::MAX)),
    );
}

// =========================================================================
// aggregate runner
// =========================================================================

/// Runs every check against `new_storage`, panicking on the first violation.
///
/// Prefer [`storage_conformance_tests!`](crate::storage_conformance_tests),
/// which gives one `#[test]` per invariant and therefore a far better failure
/// report. This entry point exists for smoke checks and for callers that want
/// the suite inside a single test.
///
/// ```
/// use atune_core::storage::{MemStorage, Storage};
///
/// atune_core::storage::conformance::run_all(
///     &(|| Box::new(MemStorage::new()) as Box<dyn Storage>)
/// );
/// ```
pub fn run_all(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    check_study_creation_and_config_round_trip(new_storage);
    check_unknown_ids_are_not_found(new_storage);
    check_contiguous_trial_numbers(new_storage);
    check_create_trial_honours_the_template(new_storage);
    check_trial_numbers_are_per_study(new_storage);
    check_race_free_trial_numbering(new_storage);
    check_transition_matrix(new_storage);
    check_lost_transitions_are_ok_false(new_storage);
    check_exactly_one_thread_wins_a_transition(new_storage);
    check_finished_trials_are_immutable(new_storage);
    check_write_params_is_atomic(new_storage);
    check_distribution_compatibility_gate(new_storage);
    check_intermediate_values_are_ordered_and_keyed_by_step(new_storage);
    check_pruned_trials_adopt_their_last_intermediate(new_storage);
    check_set_values_matches_the_direction_count(new_storage);
    check_error_text_survives_onto_a_failed_trial(new_storage);
    check_heartbeat_records_the_supplied_timestamp(new_storage);
    check_state_blobs_round_trip_and_overwrite(new_storage);
    check_per_seed_sub_results_round_trip(new_storage);
    check_missing_state_is_none_not_an_error(new_storage);
    check_sync_returns_deltas_after_the_cursor(new_storage);
    check_sync_at_head_is_empty_and_idempotent(new_storage);
    check_sync_tolerates_a_cursor_from_the_future(new_storage);
    check_every_trial_mutation_produces_one_delta(new_storage);
    check_sync_survives_interleaved_writers(new_storage);
    check_absurd_inputs_do_not_panic(new_storage);
}

/// `true` if the concurrent checks have a thread implementation on this
/// target and feature set.
///
/// Useful in a backend's own test suite to assert that CI is exercising the
/// racy invariants rather than skipping them: assert it is `true` in whichever
/// build you consider your release gate.
///
/// ```
/// use atune_core::storage::conformance::runs_concurrent_checks;
///
/// if !runs_concurrent_checks() {
///     eprintln!("note: the concurrent storage checks are inert on this target");
/// }
/// ```
#[must_use]
pub const fn runs_concurrent_checks() -> bool {
    THREADED
}

/// Generates one `#[test]` per storage conformance check.
///
/// Takes an expression that evaluates to a factory closure returning a fresh
/// `Box<dyn Storage>`. See the [module documentation](crate::storage::conformance)
/// for the full walkthrough.
///
/// ```
/// mod conformance {
///     use atune_core::storage::{MemStorage, Storage};
///
///     atune_core::storage_conformance_tests!(
///         || Box::new(MemStorage::new()) as Box<dyn Storage>
///     );
/// }
/// ```
///
/// Requires `atune_core`'s `conformance` feature. The generated items have
/// fixed names, so give the macro its own module.
#[macro_export]
macro_rules! storage_conformance_tests {
    ($factory:expr $(,)?) => {
        $crate::storage_conformance_tests!(
            @emit $factory,
            check_study_creation_and_config_round_trip,
            check_unknown_ids_are_not_found,
            check_contiguous_trial_numbers,
            check_create_trial_honours_the_template,
            check_trial_numbers_are_per_study,
            check_race_free_trial_numbering,
            check_transition_matrix,
            check_lost_transitions_are_ok_false,
            check_exactly_one_thread_wins_a_transition,
            check_finished_trials_are_immutable,
            check_write_params_is_atomic,
            check_distribution_compatibility_gate,
            check_intermediate_values_are_ordered_and_keyed_by_step,
            check_pruned_trials_adopt_their_last_intermediate,
            check_set_values_matches_the_direction_count,
            check_error_text_survives_onto_a_failed_trial,
            check_heartbeat_records_the_supplied_timestamp,
            check_state_blobs_round_trip_and_overwrite,
            check_per_seed_sub_results_round_trip,
            check_missing_state_is_none_not_an_error,
            check_sync_returns_deltas_after_the_cursor,
            check_sync_at_head_is_empty_and_idempotent,
            check_sync_tolerates_a_cursor_from_the_future,
            check_every_trial_mutation_produces_one_delta,
            check_sync_survives_interleaved_writers,
            check_absurd_inputs_do_not_panic,
        );
    };
    (@emit $factory:expr, $($check:ident),+ $(,)?) => {
        $(
            #[test]
            fn $check() {
                let factory = $factory;
                $crate::storage::conformance::$check(&factory);
            }
        )+
    };
}

#[cfg(test)]
mod tests {
    //! The suite's own tests: a battery that cannot fail is worthless, so each
    //! headline invariant is re-checked against a backend that deliberately
    //! violates exactly that one invariant, and the check must panic.

    use super::{
        Defect, check_contiguous_trial_numbers, check_create_trial_honours_the_template,
        check_distribution_compatibility_gate, check_error_text_survives_onto_a_failed_trial,
        check_finished_trials_are_immutable, check_heartbeat_records_the_supplied_timestamp,
        check_intermediate_values_are_ordered_and_keyed_by_step,
        check_lost_transitions_are_ok_false, check_sync_at_head_is_empty_and_idempotent,
        check_sync_returns_deltas_after_the_cursor, check_write_params_is_atomic,
    };
    use crate::storage::Storage;

    /// Asserts that `check` rejects a backend carrying `defect`.
    ///
    /// The panic message the check emits is captured by the test harness; only
    /// the fact that it panicked is asserted here.
    fn must_reject(defect: Defect, check: fn(&dyn Fn() -> Box<dyn Storage>), check_name: &str) {
        let factory = move || Box::new(super::BrokenStorage::new(defect)) as Box<dyn Storage>;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&factory)));
        assert!(
            outcome.is_err(),
            "{check_name} passed against a backend that {defect:?} — the check does not bite"
        );
    }

    #[test]
    fn every_headline_invariant_is_actually_enforced() {
        must_reject(
            Defect::SkipsATrialNumber,
            check_contiguous_trial_numbers,
            "check_contiguous_trial_numbers",
        );
        must_reject(
            Defect::ReportsALostRaceAsAnError,
            check_lost_transitions_are_ok_false,
            "check_lost_transitions_are_ok_false",
        );
        must_reject(
            Defect::LetsFinishedTrialsBeWritten,
            check_finished_trials_are_immutable,
            "check_finished_trials_are_immutable",
        );
        must_reject(
            Defect::SkipsTheCompatibilityGate,
            check_distribution_compatibility_gate,
            "check_distribution_compatibility_gate",
        );
        must_reject(
            Defect::WritesParamsOneByOne,
            check_write_params_is_atomic,
            "check_write_params_is_atomic",
        );
        must_reject(
            Defect::IgnoresARepeatedReportStep,
            check_intermediate_values_are_ordered_and_keyed_by_step,
            "check_intermediate_values_are_ordered_and_keyed_by_step",
        );
        must_reject(
            Defect::IgnoresTheSyncCursor,
            check_sync_returns_deltas_after_the_cursor,
            "check_sync_returns_deltas_after_the_cursor",
        );
        must_reject(
            Defect::MovesTheCursorBackwards,
            check_sync_at_head_is_empty_and_idempotent,
            "check_sync_at_head_is_empty_and_idempotent",
        );
        must_reject(
            Defect::InventsItsOwnHeartbeatTime,
            check_heartbeat_records_the_supplied_timestamp,
            "check_heartbeat_records_the_supplied_timestamp",
        );
        must_reject(
            Defect::DropsTheTemplate,
            check_create_trial_honours_the_template,
            "check_create_trial_honours_the_template",
        );
        must_reject(
            Defect::SwallowsTheErrorText,
            check_error_text_survives_onto_a_failed_trial,
            "check_error_text_survives_onto_a_failed_trial",
        );
    }

    /// The reference backend must, of course, still pass everything.
    #[test]
    fn the_reference_backend_passes_the_whole_suite() {
        super::run_all(&(|| Box::new(crate::storage::MemStorage::new()) as Box<dyn Storage>));
    }
}

/// One deliberately broken invariant, for the suite's own tests.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Defect {
    /// Leaves a gap in the per-study trial numbering.
    SkipsATrialNumber,
    /// Turns a lost `try_transition` race into an error.
    ReportsALostRaceAsAnError,
    /// Pretends a write to a finished trial succeeded.
    LetsFinishedTrialsBeWritten,
    /// Accepts an incompatible distribution for an existing name.
    SkipsTheCompatibilityGate,
    /// Applies a parameter batch entry by entry, so a failure leaves debris.
    WritesParamsOneByOne,
    /// Drops a report whose step was already seen instead of overwriting it.
    IgnoresARepeatedReportStep,
    /// Returns the whole study from every `sync`, cursor or no cursor.
    IgnoresTheSyncCursor,
    /// Hands back a cursor that moves backwards.
    MovesTheCursorBackwards,
    /// Substitutes a timestamp of its own for the caller's.
    InventsItsOwnHeartbeatTime,
    /// Creates the trial but throws the [`TrialTemplate`] away.
    DropsTheTemplate,
    /// Accepts `set_error` and records nothing.
    SwallowsTheErrorText,
}

/// A [`MemStorage`](crate::storage::MemStorage) with exactly one invariant
/// sabotaged, used to prove the checks above are not decorative.
#[cfg(test)]
#[derive(Debug)]
struct BrokenStorage {
    inner: crate::storage::MemStorage,
    defect: Defect,
    creations: core::sync::atomic::AtomicU64,
}

#[cfg(test)]
impl BrokenStorage {
    fn new(defect: Defect) -> Self {
        Self {
            inner: crate::storage::MemStorage::new(),
            defect,
            creations: core::sync::atomic::AtomicU64::new(0),
        }
    }
}

#[cfg(test)]
impl Storage for BrokenStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn create_trial(
        &self,
        study: StudyId,
        template: Option<TrialTemplate>,
    ) -> Result<crate::trial::TrialRecord> {
        if self.defect == Defect::SkipsATrialNumber {
            let nth = self
                .creations
                .fetch_add(1, core::sync::atomic::Ordering::SeqCst);
            if nth == 3 {
                // Burn a number: the caller never sees this one.
                self.inner.create_trial(study, None)?;
            }
        }
        if self.defect == Defect::DropsTheTemplate {
            // The exact shape of a backend that forgets enqueued trials and
            // fork lineage: everything else about creation is correct.
            return self.inner.create_trial(study, None);
        }
        self.inner.create_trial(study, template)
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        let outcome = self.inner.try_transition(trial, from, to)?;
        if !outcome && self.defect == Defect::ReportsALostRaceAsAnError {
            return Err(Error::LostRace);
        }
        Ok(outcome)
    }

    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        match self.defect {
            Defect::WritesParamsOneByOne => {
                for entry in batch {
                    self.inner
                        .write_params(trial, core::slice::from_ref(entry))?;
                }
                Ok(())
            }
            Defect::SkipsTheCompatibilityGate | Defect::LetsFinishedTrialsBeWritten => {
                match self.inner.write_params(trial, batch) {
                    Err(Error::Incompatible { .. } | Error::Conflict(_)) => Ok(()),
                    other => other,
                }
            }
            _ => self.inner.write_params(trial, batch),
        }
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        if self.defect == Defect::IgnoresARepeatedReportStep
            && let Ok(frozen) = self.inner.get_trial(trial)
            && frozen.intermediates.iter().any(|(seen, _)| *seen == step)
        {
            return Ok(());
        }
        match self.inner.report(trial, step, values) {
            Err(Error::Conflict(_)) if self.defect == Defect::LetsFinishedTrialsBeWritten => Ok(()),
            other => other,
        }
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        match self.inner.set_values(trial, values) {
            Err(Error::Conflict(_)) if self.defect == Defect::LetsFinishedTrialsBeWritten => Ok(()),
            other => other,
        }
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        if self.defect == Defect::SwallowsTheErrorText {
            // Reports success, records nothing — the failure mode that loses
            // the most interesting data a tuning run produces.
            return self.inner.get_trial(trial).map(|_| ());
        }
        match self.inner.set_error(trial, message) {
            Err(Error::Conflict(_)) if self.defect == Defect::LetsFinishedTrialsBeWritten => Ok(()),
            other => other,
        }
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        let stamp = if self.defect == Defect::InventsItsOwnHeartbeatTime {
            now_millis.wrapping_add(1)
        } else {
            now_millis
        };
        match self.inner.heartbeat(trial, stamp) {
            Err(Error::Conflict(_)) if self.defect == Defect::LetsFinishedTrialsBeWritten => Ok(()),
            other => other,
        }
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn sync(
        &self,
        study: StudyId,
        cursor: Cursor,
    ) -> Result<(Vec<crate::trial::TrialDelta>, Cursor)> {
        match self.defect {
            Defect::IgnoresTheSyncCursor => self.inner.sync(study, Cursor::BEGIN),
            Defect::MovesTheCursorBackwards => {
                let (deltas, _) = self.inner.sync(study, cursor)?;
                Ok((deltas, Cursor::BEGIN))
            }
            _ => self.inner.sync(study, cursor),
        }
    }

    fn get_trial(&self, trial: TrialId) -> Result<crate::trial::FrozenTrial> {
        self.inner.get_trial(trial)
    }
}
