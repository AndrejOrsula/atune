//! The shared [`Storage`] conformance suite — *"write your own backend"*.
//!
//! Every storage backend in the ecosystem — the in-memory reference
//! ([`MemStorage`](super::MemStorage)), the journal, sqlite, remote, and
//! anything you write out of tree — must uphold the same invariants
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
//! Four checks spawn threads:
//! [`check_race_free_trial_numbering`],
//! [`check_exactly_one_thread_wins_a_transition`] and
//! [`check_sync_survives_interleaved_writers`], plus
//! [`check_study_catalog_create_if_empty_is_atomic`]. They exist unconditionally so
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

#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::missing_panics_doc,
    reason = "a conformance check reports a violation by panicking; that is its documented output, \
              so a `# Panics` section on every check would say only what the module docs already do"
)]

use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::space::{Assignment, Distribution, ParamValue};
use crate::storage::{Cursor, Scope, StateBlob, Storage};
use crate::study::{Direction, StudyConfig};
use crate::trial::{TrialState, TrialTemplate};
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};

mod studies;
mod sync;
mod trials;
mod typed_state;

pub use studies::{
    check_study_catalog_create_if_empty_is_atomic, check_study_catalog_create_list_and_find,
    check_study_catalog_duplicate_names_are_conflict, check_study_catalog_unsupported_is_explicit,
    check_study_creation_and_config_round_trip, check_unknown_ids_are_not_found,
};
pub use sync::{
    check_sync_at_head_is_empty_and_idempotent,
    check_sync_coalesces_latest_snapshot_per_changed_trial,
    check_sync_limited_pages_fold_to_one_full_sync, check_sync_returns_deltas_after_the_cursor,
    check_sync_survives_interleaved_writers, check_sync_tolerates_a_cursor_from_the_future,
};
pub use trials::{
    check_contiguous_trial_numbers, check_create_trial_honours_the_template,
    check_distribution_compatibility_gate, check_error_text_survives_onto_a_failed_trial,
    check_exactly_one_thread_wins_a_transition, check_finished_trials_are_immutable,
    check_heartbeat_records_the_supplied_timestamp,
    check_intermediate_values_are_ordered_and_keyed_by_step, check_lost_transitions_are_ok_false,
    check_pruned_trials_adopt_their_last_intermediate, check_race_free_trial_numbering,
    check_set_values_matches_the_direction_count, check_transition_matrix,
    check_trial_numbers_are_per_study, check_write_params_is_atomic,
};
pub use typed_state::{
    check_missing_state_is_none_not_an_error, check_per_seed_sub_results_round_trip,
    check_state_blobs_round_trip_and_overwrite, check_trial_side_resources_are_independently_keyed,
    check_typed_trial_interfaces_preserve_incompatible_state,
    check_user_attrs_round_trip_and_reserve_atune_prefix,
};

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

fn expect_unsupported<T: core::fmt::Debug>(check: &str, invariant: &str, got: Result<T>) {
    match got {
        Err(Error::Unsupported(_)) => {}
        other => fail(
            check,
            invariant,
            &format!("expected Error::Unsupported, got {other:?}"),
        ),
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
    // resolvable.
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
    check_study_catalog_create_list_and_find(new_storage);
    check_study_catalog_duplicate_names_are_conflict(new_storage);
    check_study_catalog_create_if_empty_is_atomic(new_storage);
    check_study_catalog_unsupported_is_explicit(new_storage);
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
    check_trial_side_resources_are_independently_keyed(new_storage);
    check_typed_trial_interfaces_preserve_incompatible_state(new_storage);
    check_per_seed_sub_results_round_trip(new_storage);
    check_missing_state_is_none_not_an_error(new_storage);
    check_user_attrs_round_trip_and_reserve_atune_prefix(new_storage);
    check_sync_returns_deltas_after_the_cursor(new_storage);
    check_sync_at_head_is_empty_and_idempotent(new_storage);
    check_sync_tolerates_a_cursor_from_the_future(new_storage);
    check_sync_coalesces_latest_snapshot_per_changed_trial(new_storage);
    check_sync_limited_pages_fold_to_one_full_sync(new_storage);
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
            check_study_catalog_create_list_and_find,
            check_study_catalog_duplicate_names_are_conflict,
            check_study_catalog_create_if_empty_is_atomic,
            check_study_catalog_unsupported_is_explicit,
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
            check_trial_side_resources_are_independently_keyed,
            check_typed_trial_interfaces_preserve_incompatible_state,
            check_per_seed_sub_results_round_trip,
            check_missing_state_is_none_not_an_error,
            check_user_attrs_round_trip_and_reserve_atune_prefix,
            check_sync_returns_deltas_after_the_cursor,
            check_sync_at_head_is_empty_and_idempotent,
            check_sync_tolerates_a_cursor_from_the_future,
            check_sync_coalesces_latest_snapshot_per_changed_trial,
            check_sync_limited_pages_fold_to_one_full_sync,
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
        check_sync_limited_pages_fold_to_one_full_sync, check_sync_returns_deltas_after_the_cursor,
        check_write_params_is_atomic,
    };
    use crate::storage::Storage;

    /// Asserts that `check` rejects a backend carrying `defect`.
    ///
    /// The panic message the check emits is captured by the test harness; only
    /// the fact that it panicked is asserted here.
    fn must_reject(defect: Defect, check: fn(&dyn Fn() -> Box<dyn Storage>), check_name: &str) {
        let factory = move || Box::new(super::BrokenStorage::new(defect)) as Box<dyn Storage>;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&factory)));
        match outcome {
            Err(_) => {}
            Ok(()) => {
                panic!(
                    "{check_name} passed against a backend that {defect:?} — the check does not bite"
                );
            }
        }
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
        must_reject(
            Defect::LosesDeltasWhenPaging,
            check_sync_limited_pages_fold_to_one_full_sync,
            "check_sync_limited_pages_fold_to_one_full_sync",
        );
        must_reject(
            Defect::ClaimsMoreOnAFullPage,
            check_sync_limited_pages_fold_to_one_full_sync,
            "check_sync_limited_pages_fold_to_one_full_sync",
        );
    }

    /// The reference backend must, of course, still pass everything.
    #[test]
    fn the_reference_backend_passes_the_whole_suite() {
        super::run_all(&(|| Box::new(crate::storage::MemStorage::new()) as Box<dyn Storage>));
    }

    #[test]
    fn locator_rejects_a_backend_without_the_catalog_capability() {
        let storage = super::BrokenStorage::new(Defect::SkipsATrialNumber);
        let locator = crate::study::StudyLocator::new(&storage);
        assert!(matches!(
            locator.find_by_name("anything"),
            Err(crate::error::Error::Unsupported(_))
        ));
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
    /// Truncates a bounded sync to the page but returns the *head* cursor, so
    /// every delta it left out is silently skipped.
    LosesDeltasWhenPaging,
    /// Marks an exactly full page as truncated, so the caller always comes
    /// back for an empty page that the bound never cut off.
    ClaimsMoreOnAFullPage,
}

/// A [`MemStorage`](crate::storage::MemStorage) with exactly one invariant
/// sabotaged, used to prove the checks above are not decorative.
#[cfg(test)]
#[derive(Debug)]
struct BrokenStorage {
    inner: crate::storage::MemStorage,
    defect: Defect,
    creations: AtomicU64,
}

#[cfg(test)]
impl BrokenStorage {
    fn new(defect: Defect) -> Self {
        Self {
            inner: crate::storage::MemStorage::new(),
            defect,
            creations: AtomicU64::new(0),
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
            let nth = self.creations.fetch_add(1, Ordering::SeqCst);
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

    fn sync_limited(
        &self,
        study: StudyId,
        cursor: Cursor,
        max_trials: usize,
    ) -> Result<crate::storage::SyncPage> {
        if self.defect == Defect::LosesDeltasWhenPaging {
            let (mut deltas, next) = self.inner.sync(study, cursor)?;
            let more = max_trials != 0 && deltas.len() > max_trials;
            if more {
                deltas.truncate(max_trials);
            }
            // The defect: the cursor covers changes this page never handed out.
            return Ok(crate::storage::SyncPage {
                deltas,
                cursor: next,
                more,
            });
        }
        let mut page = self.inner.sync_limited(study, cursor, max_trials)?;
        if self.defect == Defect::ClaimsMoreOnAFullPage
            && max_trials != 0
            && page.deltas.len() == max_trials
            && !page.more
        {
            page.more = true;
            page.cursor = page
                .deltas
                .last()
                .map_or(cursor, |delta| Cursor::new(delta.seq));
        }
        Ok(page)
    }

    fn get_trial(&self, trial: TrialId) -> Result<crate::trial::FrozenTrial> {
        self.inner.get_trial(trial)
    }
}
