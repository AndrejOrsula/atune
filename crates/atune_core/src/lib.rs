#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
//! Core model, traits and reference implementations for `atune`, a Rust-native
//! hyperparameter optimization framework built for reinforcement learning.
//!
//! This crate is the mandatory, dependency-light layer: the domain model
//! (studies, trials, search spaces), the four plugin seams
//! ([`Storage`](storage::Storage), [`Sampler`](sampler::Sampler),
//! [`Scheduler`](scheduler::Scheduler), [`Objective`](objective::Objective)),
//! the in-memory storage backend and the built-in stateless samplers. Most
//! users should depend on the `atune` facade instead, which re-exports
//! everything here and adds the optional, heavier-dependency algorithms behind
//! feature flags.
//!
//! # Orientation
//!
//! A **study** ([`study`]) owns a search space ([`space`]), a seed, a budget
//! and a growing set of **trials** ([`trial`]). Everything is ask/tell
//! underneath: a worker asks storage for a trial, a
//! [`Sampler`](sampler::Sampler) fills in its parameters, the user's
//! [`Objective`](objective::Objective) evaluates it while a
//! [`Scheduler`](scheduler::Scheduler) decides whether it may continue, and
//! the result is told back to [`Storage`](storage::Storage). Workers
//! coordinate through storage alone — there is no coordinator process.
//!
//! The four seams are the extension points; each is object-safe,
//! `Send + Sync`, and documented with the invariants an implementation must
//! uphold.
//!
//! | Module | What it holds |
//! |---|---|
//! | [`error`] | [`Error`], [`Result`], the `TrialPruned` sentinel |
//! | [`id`] | identifiers, including the determinism-critical [`TrialNumber`](id::TrialNumber) |
//! | [`seed`] | the stable seed-derivation function and the pinned RNG |
//! | [`seed_protocol`] | the RL multi-seed protocol: fans, paired CRN seeds, aggregation |
//! | [`clock`] | injected time; no `std::time` anywhere else |
//! | [`space`] | values, distributions, the single transform layer, schemas |
//! | [`pareto`] | multi-objective comparison: dominance, fronts, crowding, constraints, hypervolume |
//! | [`trial`] | trial state machine, snapshots, deltas |
//! | [`storage`] | the persistence seam |
//! | [`sampler`] | the sampling seam |
//! | [`scheduler`] | the pruning/pause/fork seam |
//! | [`objective`] | the user-code seam and [`TrialCtx`](objective::TrialCtx) |
//! | [`online`] | the in-loop real-time tuner ([`OnlineTuner`](online::OnlineTuner)) |
//! | `exec` | the subprocess executor (`system` feature) — run any program as a trial |
//! | [`study`] | study configuration, budgets, [`StudyView`](study::StudyView) |
//! | [`telemetry`] | the correlation id [`OperationId`] and the bounded metric hook |
//!
//! # Determinism
//!
//! Three promises, kept by construction (the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)):
//! seed derivation is a stable, golden-tested pure function ([`seed::seed_for`]);
//! the parameters of trial *n* under a stateless sampler depend only on
//! `(study seed, n, space)`; and the RNG algorithm is pinned to `ChaCha8Rng`.
//! Iteration orders are stable everywhere — [`Assignment`](space::Assignment)
//! is sorted by name, [`SpaceSchema`](space::SpaceSchema) keeps declaration
//! order, and nothing reaches a decision through a hash map's order.
//!
//! # Portability
//!
//! `atune_core` stays green on `wasm32-unknown-unknown`. Everything that needs
//! an operating system — the system clock, thread-parallel `optimize`, and
//! later filesystem-backed storage — sits behind the [`system`](self#features)
//! feature. The feature is deliberately *not* named `std`: the crate always
//! links `std`; what the flag gates is the OS surface that
//! `wasm32-unknown-unknown` does not provide.
//!
//! # Features
//!
//! - **`system`** *(default)* — OS facilities: system clock, thread-parallel
//!   `optimize`.
//! - **`conformance`** — exports the storage conformance suite so out-of-tree
//!   storage backends can run it against their own implementations.
//!
//! # Status
//!
//! Implemented so far: the RL-first core includes the leaf model
//! (errors, ids, seeds, clocks, spaces, trials, study config,
//! [`StudyView`](study::StudyView)); the reference storage backends
//! ([`MemStorage`](storage::MemStorage) and the flagship
//! [`JournalStorage`](storage::JournalStorage)); the samplers
//! [`sampler::Random`]/[`sampler::Grid`]/[`sampler::Tpe`]/[`sampler::Qmc`];
//! the schedulers [`scheduler::MedianPruner`]/[`scheduler::AshaPruner`]/
//! [`scheduler::HyperbandPruner`] and the
//! [`scheduler::Patient`]/[`scheduler::WilcoxonPruner`] wrappers (plus
//! [`scheduler::NopScheduler`]); the study loop ([`study::Study`], ask/tell,
//! [`objective::TrialCtx`], `optimize`); the [`Subprocess`](exec) executor; and
//! the multi-seed protocol [`seed_protocol::SeedProtocol`] (CRN fans,
//! aggregation, tune/test split).

pub mod checkpoint;
pub mod clock;
pub mod error;
// The subprocess executor. Its documentation lives in the module's own inner
// `//!` doc rather than here: an outer doc comment on a `pub mod` line would
// merge with the inner doc and force every intra-doc link in it to resolve in
// *this* (crate-root) scope, where `Subprocess` and friends are not in scope.
pub mod attrs;
#[cfg(feature = "system")]
pub mod exec;
pub mod id;
pub mod objective;
pub mod online;
pub mod pareto;
pub mod sampler;
pub mod scheduler;
pub mod seed;
pub mod seed_protocol;
pub mod space;
pub mod storage;
pub mod study;
pub mod telemetry;
pub mod trial;

pub use attrs::{RESERVED_USER_ATTR_PREFIX, UserAttrs, validate_user_attr_key};
pub use error::{Error, Result};
pub use storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizationAdvanceRequest, FinalizationIntent, FinalizationPhase,
    FinalizedStateRequest, LeaseObservation, OutboxAdvanceRequest, OutboxEffect,
    OutboxEffectCompletion, OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPhase,
    OutboxRecord, ParamWrite, ReplacementOutcome, ReplacementSpec, ReservationOutcome,
    ReserveAndCreateRequest, ReserveOutcome, TerminalOutcome, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
};
// Only the correlation id is re-exported at the root. `telemetry::Metric` and
// `telemetry::Outcome` stay behind their module path on purpose: `Outcome` is
// already the name of the objective result type every user writes, and a
// crate-root collision between the two would be a daily papercut.
pub use telemetry::OperationId;

/// The everyday types, for `use atune_core::prelude::*;`.
///
/// Deliberately small: the model types a caller writing an objective or a
/// custom sampler touches constantly, and nothing else.
pub mod prelude {
    #[cfg(feature = "system")]
    pub use crate::clock::SystemClock;
    pub use crate::clock::{Clock, ManualClock};
    pub use crate::error::{Error, Result};
    pub use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
    pub use crate::objective::{Objective, Outcome, TrialCtx};
    pub use crate::online::{Choice, Mabc, OnlineTuner, PbtLite};
    pub use crate::sampler::{Sampler, SamplerState};
    pub use crate::scheduler::{Command, Decision, FanReportMode, Scheduler, SchedulerState};
    pub use crate::seed::{Stream, rng_for, rng_from_seed, seed_for};
    pub use crate::seed_protocol::{
        Aggregate, Pairing, ReplicateFan, ReplicateResult, SeedProtocol,
    };
    pub use crate::space::{
        Assignment, CatChoiceValue, CatChoices, Distribution, ParamSpec, ParamValue, Scale,
        SpaceSchema,
    };
    pub use crate::storage::{
        AbandonRequest, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest, FencedMutation,
        FencedMutationRequest, LeaseObservation, ParamWrite, RenewRequest, ReservationOutcome,
        ReserveAndCreateRequest, ReserveOutcome, Scope, StateBlob, Storage, TerminalOutcome,
        TerminalRequest, TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
    };
    pub use crate::study::{
        Budget, Direction, ResourceUnit, StudyConfig, StudyReader, StudySnapshot, StudyView,
    };
    pub use crate::trial::{
        FrozenTrial, TrialDelta, TrialMeta, TrialRecord, TrialState, TrialTemplate,
    };
}
