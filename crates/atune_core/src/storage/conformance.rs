//! Shared conformance checks for [`Storage`](crate::storage::Storage).
//!
//! Every backend, including [`MemStorage`](crate::storage::MemStorage), journal,
//! `SQLite`, remote, and out-of-tree implementations, must uphold the same
//! invariants described in the
//! [storage guide](https://andrejorsula.github.io/atune/latest/concepts/storage/).
//! Backend authors can run these checks against each implementation through a
//! factory.
//!
//! # Running the suite against your backend
//!
//! 1. Add `atune_core` with the `conformance` feature enabled. Backend crates
//!    usually add it as a dev-dependency, keeping the suite out of release
//!    builds:
//!
//!    ```toml
//!    [dev-dependencies]
//!    atune_core = { version = "0.1", features = ["conformance"] }
//!    ```
//!
//! 2. Write a factory that returns a fresh, empty backend as a
//!    `Box<dyn Storage>`. The suite calls it once per check, so checks start
//!    with independent state.
//!
//! 3. Invoke [`storage_conformance_tests!`](crate::storage_conformance_tests),
//!    which expands to one `#[test]` per check. Each test name identifies its
//!    invariant. Put the macro in its own module because it defines items with
//!    fixed names.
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
//!    Each failing test names the invariant it found broken.
//!
//! To run all checks inside one test, call [`run_all`].
//!
//! # What a check is
//!
//! A check is a `pub fn check_*(new_storage: &dyn Fn() -> Box<dyn Storage>)`
//! that panics with the invariant and observed violation. Checks use only the
//! [`Storage`](crate::storage::Storage) trait. They do not read a clock or sleep;
//! concurrent checks use [`Barrier`](std::sync::Barrier)s for deterministic
//! synchronization.
//!
//! # Concurrency and portability
//!
//! Four checks spawn threads:
//! [`check_race_free_trial_numbering`],
//! [`check_exactly_one_thread_wins_a_transition`] and
//! [`check_sync_survives_interleaved_writers`], plus
//! [`check_study_catalog_create_if_empty_is_atomic`]. Their declarations are
//! unconditional, so macro expansion does not depend on your feature set. The
//! threaded bodies compile only when `atune_core` has its `system` feature on a
//! non-`wasm` target. On `wasm32` and with `--no-default-features`, they are
//! no-ops because those builds cannot run the thread races.
//!
//! # Locations: reopening and several handles
//!
//! A backend whose handles share a location, such as a file, database, or
//! server, can also run
//! [`storage_location_conformance_tests!`](crate::storage_location_conformance_tests).
//! Its factory returns an opener for a fresh, empty location. Each call opens
//! another independent handle, as a restarted process or second worker would:
//!
//! ```
//! # #[cfg(feature = "system")]
//! fn fresh_location() -> Box<dyn Fn() -> Box<dyn atune_core::storage::Storage>> {
//!     use atune_core::storage::{JournalStorage, Storage};
//!     let path = std::env::temp_dir().join(format!("atune-doc-{}.jsonl", std::process::id()));
//!     Box::new(move || Box::new(JournalStorage::try_new(&path).unwrap()) as Box<dyn Storage>)
//! }
//! ```
//!
//! These checks cover guarantees the storage guide adds on top of the trait: an
//! acknowledged write is observed unchanged by a handle opened after the
//! writer was dropped ([`check_committed_state_survives_reopen`]); a refused
//! or lost write leaves nothing behind
//! ([`check_refused_writes_leave_nothing_after_reopen`]); live handles see
//! each other's commits ([`check_two_handles_see_each_others_commits`]); and
//! handles racing one another keep numbering, transitions and catalog
//! creation exact ([`check_handles_number_trials_race_free`],
//! [`check_exactly_one_handle_wins_a_transition`],
//! [`check_study_catalog_create_if_empty_is_atomic_across_handles`]). The
//! suite is opt-in: a backend whose state dies with its handle, such as
//! [`MemStorage`](crate::storage::MemStorage), has no location to reopen. The
//! racing checks run their handles one after another where there are no
//! threads (see the previous section), so they are never inert.
//!
//! # What the suite does *not* check
//!
//! The suite does not test crash recovery or visibility between operating
//! system processes. It can drop handles, but cannot kill a process, and all
//! opened handles live in the test process. Backends must test crash recovery
//! themselves; the journal backend has its own checks. The trait also leaves
//! study-name uniqueness to each backend.

#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::missing_panics_doc,
    reason = "a conformance check reports a violation by panicking; that is its documented output, \
              so a `# Panics` section on every check would say only what the module docs already do"
)]

mod location;
mod runner;
mod studies;
mod support;
mod sync;
#[cfg(test)]
mod tests;
mod trials;
mod typed_state;

mod macros;
pub(crate) use support::on_every_handle;

pub use location::{
    check_committed_state_survives_reopen, check_exactly_one_handle_wins_a_transition,
    check_handles_number_trials_race_free, check_refused_writes_leave_nothing_after_reopen,
    check_study_catalog_create_if_empty_is_atomic_across_handles,
    check_two_handles_see_each_others_commits,
};
pub use runner::{check_absurd_inputs_do_not_panic, run_all, runs_concurrent_checks};

pub use studies::{
    check_study_catalog_create_if_empty_is_atomic, check_study_catalog_create_list_and_find,
    check_study_catalog_duplicate_names_are_conflict, check_study_catalog_unsupported_is_explicit,
    check_study_creation_and_config_round_trip, check_unknown_ids_are_not_found,
};
pub use sync::{
    check_refused_writes_leave_sync_at_the_head, check_sync_at_head_is_empty_and_idempotent,
    check_sync_coalesces_latest_snapshot_per_changed_trial,
    check_sync_head_is_the_full_sync_cursor, check_sync_limited_pages_fold_to_one_full_sync,
    check_sync_returns_deltas_after_the_cursor, check_sync_survives_interleaved_writers,
    check_sync_tolerates_a_cursor_from_the_future,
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
