//! Atomic trial ownership and lifecycle capability.
//!
//! [`Storage`](crate::storage::Storage) remains the compatible CRUD/read-model
//! seam. This module is a
//! deliberately narrow opt-in capability for backends that can make trial
//! ownership, leases, and terminal transitions one transaction.  The types in
//! this module are capability values, not wire DTOs: backends may encode them
//! privately when a transport adapter is added later.

mod planner;
mod storage;
mod types;
mod validation;

pub use planner::{
    LifecycleEffectTarget, LifecycleFacts, LifecyclePlan, LifecycleRequest, LifecycleTrialFacts,
    plan_lifecycle,
};
pub use storage::TrialLifecycleStorage;
pub use types::{
    AbandonRequest, ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizedStateRequest, LeaseObservation, ParamWrite, RenewRequest,
    ReservationOutcome, ReserveAndCreateRequest, ReserveOutcome, TerminalOutcome, TerminalRequest,
    TrialOwnerToken, TrialReservation,
};
pub(crate) use validation::validate_outbox_trial;
pub use validation::{named_trial_scope_id, plan_state_replacement, validate_outbox_terminal};
