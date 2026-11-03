//! Aggregate runners for lifecycle conformance checks.

use super::finalization;
use super::ownership;
use super::state_compatibility;
use crate::storage::Storage;

/// Runs the -OUTBOX and finalized-state checks against a fresh backend.
pub fn run_outbox_all(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    finalization::check_outbox_atomic_intent(new_storage);
    finalization::check_outbox_fault_order_and_replay(new_storage);
    finalization::check_finalized_state(new_storage);
    finalization::check_fail_stale_outbox_atomicity(new_storage);
}

/// Runs every lifecycle invariant against a fresh backend for each check.
pub fn run_all(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    ownership::check_budget_concurrency(new_storage);
    ownership::check_claim_and_heartbeat(new_storage);
    ownership::check_batched_renewal(new_storage);
    ownership::check_abandon(new_storage);
    ownership::check_raw_mutators_reject_lifecycle_records(new_storage);
    ownership::check_renew_vs_stale_fail_race(new_storage);
    ownership::check_stale_token_rejection(new_storage);
    ownership::check_constraint_arity(new_storage);
    ownership::check_pause_and_reclaim_epoch(new_storage);
    ownership::check_pause_with_state_atomicity(new_storage);
    finalization::check_terminal_atomicity(new_storage);
    state_compatibility::check_state_compatibility_matrix(new_storage);
    run_outbox_all(new_storage);
}
