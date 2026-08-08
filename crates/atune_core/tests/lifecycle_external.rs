//! Compile coverage for a lifecycle adapter implemented outside `atune_core`.

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "this test asserts an external adapter can compile against the public seam"
)]

use atune_core::error::Result;
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest, LeaseObservation,
    RenewRequest, ReservationOutcome, ReserveAndCreateRequest, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
};
use atune_core::trial::TrialState;

#[derive(Debug, Default)]
struct ExternalLifecycle;

impl TrialLifecycleStorage for ExternalLifecycle {
    fn reserve_and_create_if_budget(
        &self,
        _request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        Ok(ReservationOutcome::Created(TrialReservation::from_parts(
            TrialId::new(1),
        )))
    }

    fn abandon(&self, _request: AbandonRequest) -> Result<bool> {
        Ok(false)
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        Ok(LeaseObservation::from_parts(
            trial,
            TrialState::Waiting,
            None,
            0,
            None,
            0,
        ))
    }

    fn claim(&self, _request: ClaimRequest) -> Result<TrialOwnerToken> {
        Ok(TrialOwnerToken::from_parts(
            TrialId::new(1),
            WorkerId::new(2),
            1,
        ))
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        self.observe(request.token.trial_id())
    }

    fn fail_stale(&self, _request: FailStaleRequest) -> Result<bool> {
        Ok(false)
    }

    fn fenced_mutate(&self, _request: FencedMutationRequest) -> Result<()> {
        Ok(())
    }

    fn terminal(&self, _request: TerminalRequest) -> Result<()> {
        Ok(())
    }
}

#[test]
fn external_lifecycle_adapters_can_construct_capability_values() {
    let adapter: &dyn TrialLifecycleStorage = &ExternalLifecycle;
    let reservation = match adapter
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(StudyId::new(0), Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("compile adapter must create its fixture"),
    };
    assert_eq!(reservation.trial_id(), TrialId::new(1));
    let observation = adapter.observe(reservation.trial_id()).unwrap();
    assert_eq!(observation.state(), TrialState::Waiting);
    let token = adapter
        .claim(ClaimRequest::new(
            atune_core::storage::ClaimTarget::Reservation(reservation),
            WorkerId::new(2),
            10,
        ))
        .unwrap();
    assert_eq!(token.epoch(), 1);
}
