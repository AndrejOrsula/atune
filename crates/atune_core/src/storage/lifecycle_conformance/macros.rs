/// Generates one test per lifecycle invariant for a backend factory.
///
/// Each generated test has a fixed invariant name. Invoke this macro in its
/// own module to prevent name collisions with another expansion or local test.
#[macro_export]
macro_rules! lifecycle_conformance_tests {
    ($factory:expr $(,)?) => {
        $crate::lifecycle_conformance_tests!(
            @emit $factory,
            check_budget_concurrency,
            check_claim_and_heartbeat,
            check_batched_renewal,
            check_abandon,
            check_raw_mutators_reject_lifecycle_records,
            check_renew_vs_stale_fail_race,
            check_stale_token_rejection,
            check_constraint_arity,
            check_pause_and_reclaim_epoch,
            check_terminal_atomicity,
            check_state_compatibility_matrix,
        );
    };
    (@emit $factory:expr, $($check:ident),+ $(,)?) => {
        $(
            #[test]
            fn $check() {
                let factory = $factory;
                $crate::storage::lifecycle_conformance::$check(&factory);
            }
        )+
    };
}

/// Generates the outbox checks for an adapter that implements the outbox
/// extension of the lifecycle capability.
///
/// The extension is separate from the older lifecycle macro so an adapter can
/// land ownership first and opt into terminal finalization only once its
/// durable outbox is implemented.
///
/// Generated tests have fixed invariant names. Put this invocation in its own
/// module to prevent name collisions with another expansion or local test.
#[macro_export]
macro_rules! outbox_conformance_tests {
    ($factory:expr $(,)?) => {
        $crate::outbox_conformance_tests!(
            @emit $factory,
            check_outbox_atomic_intent,
            check_outbox_fault_order_and_replay,
            check_finalized_state,
            check_fail_stale_outbox_atomicity,
        );
    };
    (@emit $factory:expr, $($check:ident),+ $(,)?) => {
        $(
            #[test]
            fn $check() {
                let factory = $factory;
                $crate::storage::lifecycle_conformance::$check(&factory);
            }
        )+
    };
}

/// Generates the additive pause-with-state checks for an adapter that supports
/// atomic seam-state persistence on the fenced pause operation.
///
/// The generated test has a fixed name. Put this invocation in its own module
/// to prevent name collisions with another expansion or local test.
#[macro_export]
macro_rules! lifecycle_state_conformance_tests {
    ($factory:expr $(,)?) => {
        #[test]
        fn check_pause_with_state_atomicity() {
            let factory = $factory;
            $crate::storage::lifecycle_conformance::check_pause_with_state_atomicity(&factory);
        }
    };
}

/// Generates the lifecycle checks for a backend whose handles share a
/// location, from the same opener factory as
/// [`storage_location_conformance_tests!`](crate::storage_location_conformance_tests).
///
/// The generated tests have fixed names. Put this invocation in its own module
/// to prevent name collisions with another expansion or local test.
#[macro_export]
macro_rules! lifecycle_location_conformance_tests {
    ($factory:expr $(,)?) => {
        $crate::lifecycle_conformance_tests!(
            @emit $factory,
            check_budget_is_global_across_handles,
            check_one_owner_across_handles,
        );
    };
}
