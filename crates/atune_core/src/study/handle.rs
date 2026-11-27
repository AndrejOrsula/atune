//! The study handle: ask/tell, budgets, retries and `optimize`.
//!
//! [`Study`] connects storage, sampling, scheduling, and objective evaluation.
//! Its methods use ask/tell.
//! [`optimize`](Study::optimize) is a convenience loop over [`ask`](Study::ask)
//! and [`tell`](Study::tell), keeping in-process threads and CLI workers on
//! one code path.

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
    FinalizationIntent, OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion,
    OutboxEffectIntent, OutboxKey, OutboxPhase, ReplacementOutcome, ReplacementSpec,
    ReservationOutcome, ReserveAndCreateRequest, Scope, Storage, TerminalOutcome, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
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
mod pending;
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
use pending::{PendingReplacement, Queued, StartTrial};
use retry::RETRY_STATE;
pub use study::Study;
pub(crate) use study::{CheckpointOrigin, CheckpointReference};
pub use types::{FinalReport, ReevalEntry, RetryPolicy, RetryRecord};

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
