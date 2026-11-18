//! The ask path's internal records: a queued template, a durable replacement
//! reservation rebuilt from the outbox, and the outcome of starting a trial.

use super::{ReplacementRestart, TrialCtx, TrialId, TrialReservation, TrialTemplate};

/// One entry of the template queue: what to fix, its attempt, and the failure
/// that produced it when it is a retry.
#[derive(Clone)]
pub(super) struct Queued {
    pub(super) template: TrialTemplate,
    pub(super) attempt: u32,
    pub(super) retry_of: Option<TrialId>,
}

/// One durable replacement reservation reconstructed from an outbox effect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct PendingReplacement {
    pub(super) reservation: TrialReservation,
    pub(super) attempt: u32,
    pub(super) retry_of: Option<TrialId>,
    /// The donor and mode of a restart replacement.
    pub(super) restart: Option<ReplacementRestart>,
}

/// Internal result of storage-authoritative trial reservation.
#[expect(
    clippy::large_enum_variant,
    reason = "the context is returned immediately; boxing would add allocation to every ask"
)]
pub(super) enum StartTrial<'runtime> {
    /// The durable budget allowed and the atomic claim completed.
    Started(TrialCtx<'runtime>),
    /// Another process consumed the last durable trial slot.
    BudgetExhausted,
    /// A durable replacement reservation was already claimed or retired.
    ReplacementUnavailable,
}
