//! Backend-independent conformance checks for
//! [`TrialLifecycleStorage`](crate::storage::lifecycle::TrialLifecycleStorage).
//!
//! The checks use only the public [`Storage`](crate::storage::Storage) and lifecycle capability seams, so
//! journal, `SQLite`, and remote adapters can reuse them without sharing the
//! memory backend's private maps.  A factory must return a fresh backend whose
//! [`Storage::trial_lifecycle`](crate::storage::Storage::trial_lifecycle) is present.
//!
//! Each exported test macro expands to functions with fixed invariant names.
//! Put each invocation in a dedicated module so another expansion or local
//! test with the same name cannot collide.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    clippy::missing_panics_doc,
    reason = "conformance checks report violations by panicking"
)]

mod finalization;
mod location;
mod ownership;
mod runner;
mod state_compatibility;
mod support;
#[cfg(test)]
mod tests;

mod macros;
pub use runner::{run_all, run_outbox_all};

pub use finalization::{
    check_fail_stale_outbox_atomicity, check_finalized_state, check_outbox_atomic_intent,
    check_outbox_fault_order_and_replay, check_terminal_atomicity,
};
pub use location::{check_budget_is_global_across_handles, check_one_owner_across_handles};
pub use ownership::{
    check_abandon, check_batched_renewal, check_budget_concurrency, check_claim_and_heartbeat,
    check_constraint_arity, check_pause_and_reclaim_epoch, check_pause_with_state_atomicity,
    check_raw_mutators_reject_lifecycle_records, check_renew_vs_stale_fail_race,
    check_stale_token_rejection,
};
pub use state_compatibility::check_state_compatibility_matrix;
