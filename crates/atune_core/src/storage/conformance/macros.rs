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
