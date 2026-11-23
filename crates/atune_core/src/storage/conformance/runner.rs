//! Public aggregate runners for the storage conformance suite.

use super::support;
use crate::id::TrialId;
use crate::space::Assignment;
use crate::storage::{Cursor, Scope, StateBlob, Storage};
use crate::study_data::StudyConfig;
use crate::trial::TrialTemplate;

/// Absurd but well-typed inputs produce a `Result`, never a panic.
pub fn check_absurd_inputs_do_not_panic(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_absurd_inputs_do_not_panic";
    let storage = new_storage();

    let study = support::expect_ok(
        CHECK,
        "an empty study name must be accepted or rejected, not panic",
        storage.create_study(StudyConfig::new(String::new()).with_seed(u64::MAX)),
    );
    let long = "x".repeat(10_000);
    let _ = storage.create_study(StudyConfig::new(long.clone()));

    // A template with nothing in it, and one with a parent that will never be
    // resolvable.
    let trial = support::expect_ok(
        CHECK,
        "an empty template must be accepted",
        storage.create_trial(study, Some(TrialTemplate::default())),
    )
    .id;
    let _ = storage.create_trial(
        study,
        Some(TrialTemplate::new_with_parent_and_mutation(
            TrialId::new(u64::MAX),
            Assignment::new(),
        )),
    );

    support::expect_ok(
        CHECK,
        "an empty parameter batch must be accepted",
        storage.write_params(trial, &[]),
    );
    support::expect_ok(
        CHECK,
        "an empty report must be accepted",
        storage.report(trial, u64::MAX, &[]),
    );
    support::expect_ok(
        CHECK,
        "non-finite reported values must be stored, not rejected or rounded",
        storage.report(trial, 0, &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY]),
    );
    support::expect_ok(
        CHECK,
        "a non-finite objective value must be storable",
        storage.set_values(trial, &[f64::NAN]),
    );
    support::expect_ok(
        CHECK,
        "an extreme heartbeat must be storable",
        storage.heartbeat(trial, u64::MAX),
    );

    let stored = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "a NaN objective value is stored verbatim, not silently dropped",
        stored
            .values
            .as_ref()
            .is_some_and(|values| matches!(values.as_slice(), [value] if value.is_nan())),
        &format!("{:?}", stored.values),
    );

    // Extreme scopes.
    for scope in [
        Scope::Named(study, String::new()),
        Scope::Named(study, long),
    ] {
        support::expect_ok(
            CHECK,
            "an extreme scope name must round-trip like any other",
            storage.put_state(
                scope.clone(),
                StateBlob::new("k", u32::MAX, serde_json::json!(null)),
            ),
        );
        let got = support::expect_ok(CHECK, "get_state must succeed", storage.get_state(&scope));
        support::expect_true(
            CHECK,
            "an extreme scope name is still a distinct, readable key",
            got.is_some_and(|blob| blob.is("k", u32::MAX)),
            "the blob did not come back",
        );
    }

    support::expect_ok(
        CHECK,
        "syncing with an extreme cursor must not panic",
        storage.sync(study, Cursor::new(u64::MAX)),
    );
    support::expect_not_found(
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
    super::studies::check_study_catalog_create_list_and_find(new_storage);
    super::studies::check_study_catalog_duplicate_names_are_conflict(new_storage);
    super::studies::check_study_catalog_create_if_empty_is_atomic(new_storage);
    super::studies::check_study_catalog_unsupported_is_explicit(new_storage);
    super::studies::check_study_creation_and_config_round_trip(new_storage);
    super::studies::check_unknown_ids_are_not_found(new_storage);
    super::trials::check_contiguous_trial_numbers(new_storage);
    super::trials::check_create_trial_honours_the_template(new_storage);
    super::trials::check_trial_numbers_are_per_study(new_storage);
    super::trials::check_race_free_trial_numbering(new_storage);
    super::trials::check_transition_matrix(new_storage);
    super::trials::check_lost_transitions_are_ok_false(new_storage);
    super::trials::check_exactly_one_thread_wins_a_transition(new_storage);
    super::trials::check_finished_trials_are_immutable(new_storage);
    super::trials::check_write_params_is_atomic(new_storage);
    super::trials::check_distribution_compatibility_gate(new_storage);
    super::trials::check_intermediate_values_are_ordered_and_keyed_by_step(new_storage);
    super::trials::check_pruned_trials_adopt_their_last_intermediate(new_storage);
    super::trials::check_set_values_matches_the_direction_count(new_storage);
    super::trials::check_error_text_survives_onto_a_failed_trial(new_storage);
    super::trials::check_heartbeat_records_the_supplied_timestamp(new_storage);
    super::typed_state::check_state_blobs_round_trip_and_overwrite(new_storage);
    super::typed_state::check_trial_side_resources_are_independently_keyed(new_storage);
    super::typed_state::check_typed_trial_interfaces_preserve_incompatible_state(new_storage);
    super::typed_state::check_per_seed_sub_results_round_trip(new_storage);
    super::typed_state::check_missing_state_is_none_not_an_error(new_storage);
    super::typed_state::check_user_attrs_round_trip_and_reserve_atune_prefix(new_storage);
    super::sync::check_sync_returns_deltas_after_the_cursor(new_storage);
    super::sync::check_sync_at_head_is_empty_and_idempotent(new_storage);
    super::sync::check_refused_writes_leave_sync_at_the_head(new_storage);
    super::sync::check_sync_tolerates_a_cursor_from_the_future(new_storage);
    super::sync::check_sync_coalesces_latest_snapshot_per_changed_trial(new_storage);
    super::sync::check_sync_limited_pages_fold_to_one_full_sync(new_storage);
    super::sync::check_sync_head_is_the_full_sync_cursor(new_storage);
    super::sync::check_sync_survives_interleaved_writers(new_storage);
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
    support::THREADED
}
