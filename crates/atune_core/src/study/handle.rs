//! The study handle: ask/tell, budgets, retries and `optimize`.
//!
//! [`Study`] binds the four seams together and is the only place in the crate
//! that drives them. Everything it offers is ask/tell underneath
//! [`optimize`](Study::optimize) is a
//! convenience loop over [`ask`](Study::ask) and [`tell`](Study::tell), which
//! is what keeps in-process threads, CLI workers and (later) remote workers on
//! one code path.
// Design provenance:
// the execution model, the storage seam and the trial lifecycle —
// `docs/extending/objective-and-executor.md`, `docs/concepts/storage.md`, `docs/concepts/study-and-trial.md`;
// the determinism contract — `docs/concepts/determinism.md`.

use crate::clock::Clock;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::objective::{Objective, Outcome, TrialCtx};
use crate::pareto::constraint::{CONSTRAINT_STATE, TrialConstraints};
use crate::sampler::{Random, Sampler};
use crate::scheduler::{
    Command, FanReportMode, NopScheduler, Scheduler, ScriptedSchedulerCapability,
};
use crate::seed_protocol::{FAN_STATE, ReplicateFan, ReplicateResult, SeedProtocol};
use crate::space::{Assignment, Distribution, SpacePolicy, SpaceSchema};
use crate::storage::outbox::REPLACEMENT_STATE;
use crate::storage::trial_state::TrialStateSpec;
use crate::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, FencedMutation, FinalizationAcquireRequest,
    FinalizationIntent, FinalizedStateRequest, OutboxAdvanceRequest, OutboxEffect,
    OutboxEffectCompletion, OutboxEffectIntent, OutboxKey, OutboxPhase, ReplacementOutcome,
    ReplacementSpec, ReservationOutcome, ReserveAndCreateRequest, Scope, Storage, TerminalOutcome,
    TerminalRequest, TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
};
use crate::study::finalization::{Finalization, FinalizationLease, FinalizationRuntime};
use crate::study::observer::{StudyEvent, StudyObserver};
use crate::study::runtime::{LeaseGuard, TrialRuntime, WriteScope};
use crate::study::{Budget, StudyConfig, StudySnapshot, StudyView};
use crate::telemetry::OperationId;
use crate::trial::{FrozenTrial, TrialMeta, TrialState, TrialTemplate};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

mod builder;
mod coordination;
mod fan;
mod fidelity;
mod fork;
mod growth;
mod identity;
mod lease;
mod optimize;
mod outbox_group;
mod outbox_walk;
mod queries;
mod reevaluation;
mod retry;
mod study;
mod terminal;
mod types;

use crate::storage::ReplacementRestart;
pub use builder::StudyBuilder;
use fidelity::CachedView;
#[cfg(test)]
pub(in crate::study) use fidelity::fidelity_used;
use growth::GrowthCache;
pub use study::Study;
pub(crate) use study::{CheckpointOrigin, CheckpointReference};
pub use types::{FinalReport, ReevalEntry, RetryPolicy, RetryRecord};

/// One entry of the template queue: what to fix, its attempt, and the failure
/// that produced it when it is a retry.
#[derive(Clone)]
struct Queued {
    template: TrialTemplate,
    attempt: u32,
    retry_of: Option<TrialId>,
}

/// One durable replacement reservation reconstructed from an outbox effect.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PendingReplacement {
    reservation: TrialReservation,
    attempt: u32,
    retry_of: Option<TrialId>,
    /// The donor and mode of a restart replacement.
    restart: Option<ReplacementRestart>,
}

/// Internal result of storage-authoritative trial reservation.
#[expect(
    clippy::large_enum_variant,
    reason = "the context is returned immediately; boxing would add allocation to every ask"
)]
enum StartTrial<'runtime> {
    /// The durable budget allowed and the atomic claim completed.
    Started(TrialCtx<'runtime>),
    /// Another process consumed the last durable trial slot.
    BudgetExhausted,
    /// A durable replacement reservation was already claimed or retired.
    ReplacementUnavailable,
}

/// The `kind` of the state blob a retried trial carries.
const RETRY_BLOB_KIND: &str = "atune.retry";

/// The schema version of [`RETRY_BLOB_KIND`].
const RETRY_BLOB_VERSION: u32 = 1;

const RETRY_STATE: TrialStateSpec = TrialStateSpec::new(RETRY_BLOB_KIND, RETRY_BLOB_VERSION, true);

#[cfg(test)]
#[path = "handle/carryover_tests.rs"]
mod carryover_tests;

#[cfg(test)]
#[path = "handle/resume_dispatch_tests.rs"]
mod resume_dispatch_tests;

#[cfg(test)]
#[path = "handle/user_attr_tests.rs"]
mod user_attr_tests;

#[cfg(test)]
#[path = "handle/telemetry_tests.rs"]
mod telemetry_tests;

#[cfg(test)]
#[path = "handle/shared_queue_tests.rs"]
mod shared_queue_tests;
