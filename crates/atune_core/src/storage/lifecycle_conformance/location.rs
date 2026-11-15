//! Opt-in lifecycle checks for a backend whose handles share a location.
//!
//! The factory returns an opener for a fresh, empty location; every call of the
//! opener opens one more independent handle on it (see
//! [`storage_location_conformance_tests!`](crate::storage_location_conformance_tests)).

use super::support;
use crate::direction::Direction;
use crate::error::Error;
use crate::id::WorkerId;
use crate::storage::Storage;
use crate::storage::conformance::on_every_handle;
use crate::storage::lifecycle::{
    ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest, ReservationOutcome,
    ReserveAndCreateRequest, TerminalOutcome, TerminalRequest,
};
use crate::trial::TrialState;

/// Checks that a trial budget counts the records every handle created.
///
/// Pins the guide's "the limit counts durable trial records across handles
/// and processes" and
/// [`reserve_and_create_if_budget`](crate::storage::TrialLifecycleStorage::reserve_and_create_if_budget)'s
/// "`Created` consumes a trial number; `Exhausted` consumes nothing".
pub fn check_budget_is_global_across_handles(
    new_location: &dyn Fn() -> Box<dyn Fn() -> Box<dyn Storage>>,
) {
    const HANDLES: usize = 4;
    const ATTEMPTS: usize = 3;
    const MAX_TRIALS: u64 = 5;
    let open = new_location();
    let storage = open();
    let study = support::make_study(
        &*storage,
        "lifecycle-location-budget",
        &[Direction::Minimize],
    );

    let outcomes = on_every_handle(open.as_ref(), HANDLES, |handle| {
        (0..ATTEMPTS)
            .map(|_| {
                support::lifecycle(handle)
                    .reserve_and_create_if_budget(ReserveAndCreateRequest::new(
                        study,
                        Some(MAX_TRIALS),
                    ))
                    .expect("a reservation on its own handle")
            })
            .collect::<Vec<_>>()
    });
    let mut numbers = outcomes
        .iter()
        .flatten()
        .filter_map(|outcome| match outcome {
            ReservationOutcome::Created(reservation) => Some(
                storage
                    .get_trial(reservation.trial_id())
                    .expect("a trial another handle reserved")
                    .number
                    .get(),
            ),
            ReservationOutcome::Exhausted => None,
        })
        .collect::<Vec<_>>();
    numbers.sort_unstable();
    assert_eq!(
        numbers,
        (0..MAX_TRIALS).collect::<Vec<_>>(),
        "handles sharing one budget create exactly the budget, numbered contiguously"
    );
    assert!(
        matches!(
            support::lifecycle(&*open())
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(MAX_TRIALS)))
                .expect("a reservation on a fresh handle"),
            ReservationOutcome::Exhausted
        ),
        "a handle opened after the budget was spent finds it exhausted"
    );
}

/// Checks that one owner at a time holds a trial, whichever handle each
/// owner used.
///
/// Pins the guide's "exactly one owner per running trial … every
/// ownership-scoped write checks that token", and the
/// [`TrialLifecycleStorage`](crate::storage::TrialLifecycleStorage) contracts
/// it rests on: `claim` returns `LeaseLost` once the target is no longer
/// claimable, a reclaim starts a new epoch, a stale token's `fenced_mutate`
/// is `LeaseLost` and performs no write, and the fenced terminal commit is
/// what every handle then reads.
pub fn check_one_owner_across_handles(
    new_location: &dyn Fn() -> Box<dyn Fn() -> Box<dyn Storage>>,
) {
    let open = new_location();
    let (one, two) = (open(), open());
    let study = support::make_study(&*one, "lifecycle-location-owner", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*one, study, Some(1));
    let trial = reservation.trial_id();

    let first = support::claim(&*two, reservation, 1, 10);
    assert!(
        matches!(
            support::lifecycle(&*one).claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                WorkerId::new(2),
                11,
            )),
            Err(Error::LeaseLost)
        ),
        "a reservation another handle claimed is no longer claimable"
    );
    assert_eq!(
        support::lifecycle(&*one)
            .observe(trial)
            .expect("observe another handle's claim")
            .owner(),
        Some(WorkerId::new(1)),
        "every handle observes the one owner"
    );

    support::lifecycle(&*two)
        .fenced_mutate(FencedMutationRequest::new(first, FencedMutation::Pause))
        .expect("pause");
    let second = support::lifecycle(&*one)
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(trial),
            WorkerId::new(2),
            20,
        ))
        .expect("reclaim a trial another handle paused");
    assert!(
        second.epoch() > first.epoch(),
        "a reclaim starts a new epoch"
    );
    assert!(
        matches!(
            support::lifecycle(&*two).fenced_mutate(FencedMutationRequest::new(
                first,
                FencedMutation::Report {
                    step: 1,
                    values: vec![0.5],
                },
            )),
            Err(Error::LeaseLost)
        ),
        "the superseded owner's token is stale on its own handle too"
    );

    support::lifecycle(&*one)
        .terminal(TerminalRequest::new(
            second,
            TerminalOutcome::Complete(vec![0.25]),
        ))
        .expect("the current owner's terminal commit");
    let seen = two.get_trial(trial).expect("read the terminal commit");
    assert_eq!(
        seen.state,
        TrialState::Complete,
        "the terminal commit completes the trial"
    );
    assert_eq!(
        seen.values,
        Some(vec![0.25]),
        "every handle reads the committed result"
    );
    assert_eq!(
        seen.worker,
        Some(WorkerId::new(2)),
        "the reclaiming owner owns the terminal trial"
    );
    assert!(
        seen.intermediates.is_empty(),
        "the stale owner's refused report left nothing behind: {seen:?}"
    );
}
