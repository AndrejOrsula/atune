//! The shared [`Storage`](crate::storage::Storage) conformance suite — *"write your own backend"*.
//!
//! Every storage backend in the ecosystem — the in-memory reference
//! ([`MemStorage`](crate::storage::MemStorage)), the journal, sqlite, remote, and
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
//! violation. Checks use nothing but the [`Storage`](crate::storage::Storage) trait, so they are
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
//! # Locations: reopening and several handles
//!
//! A backend whose handles share a *location* — a file, a database, a server —
//! also runs [`storage_location_conformance_tests!`](crate::storage_location_conformance_tests).
//! Its factory returns an **opener** for a fresh, empty location instead of a
//! backend, and every call of the opener opens one more independent handle on
//! it, as a restarted process or a second worker would:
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
//! These checks pin what the storage guide promises on top of the trait: an
//! acknowledged write is observed, unchanged, by a handle opened after the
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
//! Crash recovery — a process killed in the middle of a write — and visibility
//! between real operating-system processes: a check can drop a handle, but it
//! cannot kill one, and every handle it opens lives in the test's own process.
//! Those stay backend-specific (the journal backend brings its own). Nor does
//! the suite require unique study names — the trait leaves that to the
//! backend.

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
