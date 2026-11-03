//! Shared lifecycle-conformance fixtures and aggregate runners.

use crate::direction::Direction;
use crate::id::{StudyId, WorkerId};
use crate::storage::Storage;
use crate::storage::lifecycle::{
    ClaimRequest, ClaimTarget, ReservationOutcome, ReserveAndCreateRequest, TrialLifecycleStorage,
};
use crate::study_data::StudyConfig;

pub(super) fn lifecycle(storage: &dyn Storage) -> &dyn TrialLifecycleStorage {
    storage
        .trial_lifecycle()
        .unwrap_or_else(|| panic!("storage has no trial lifecycle capability"))
}

pub(super) fn make_study(storage: &dyn Storage, name: &str, directions: &[Direction]) -> StudyId {
    let cfg = StudyConfig::new(name)
        .with_directions(directions.iter().copied())
        .expect("directions are valid");
    storage.create_study(cfg).expect("create study")
}

pub(super) fn make_reservation(
    storage: &dyn Storage,
    study: StudyId,
    max_trials: Option<u64>,
) -> crate::storage::TrialReservation {
    match lifecycle(storage)
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, max_trials))
        .expect("reserve trial")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unexpected exhausted budget"),
    }
}

pub(super) fn claim(
    storage: &dyn Storage,
    trial: crate::storage::TrialReservation,
    worker: u64,
    heartbeat_millis: u64,
) -> crate::storage::TrialOwnerToken {
    lifecycle(storage)
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(trial),
            WorkerId::new(worker),
            heartbeat_millis,
        ))
        .expect("claim trial")
}
