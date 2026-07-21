#![forbid(unsafe_code)]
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
//! | [`clock`] | injected time; no `std::time` anywhere else |
//! | [`space`] | values, distributions, the single transform layer, schemas |
//! | [`trial`] | trial state machine, snapshots, deltas |
//! | [`storage`] | the persistence seam |
//! | [`sampler`] | the sampling seam |
//! | [`scheduler`] | the pruning/pause/fork seam |
//! | [`objective`] | the user-code seam and [`TrialCtx`](objective::TrialCtx) |
//! | `exec` | the subprocess executor (`system` feature) — run any program as a trial |
//! | [`study`] | study configuration, budgets, [`StudyView`](study::StudyView) |
//!
//! # Determinism
//!
//! Three promises, kept by construction: seed
//! derivation is a stable, golden-tested pure function ([`seed::seed_for`]);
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
//! Implemented so far: the leaf model — errors, ids, seeds,
//! clocks, spaces, trials, study configuration and
//! [`StudyView`](study::StudyView) — is complete, as are the reference
//! implementations of the four seams ([`MemStorage`](storage::MemStorage),
//! [`Random`](sampler::Random), [`Grid`](sampler::Grid),
//! [`NopScheduler`](scheduler::NopScheduler)) and the study loop
//! ([`Study`](study::Study), ask/tell, [`TrialCtx`](objective::TrialCtx),
//! `optimize`). The curated public facade, the worked example and the
//! remaining milestones follow.

pub mod clock;
pub mod error;
// The subprocess executor. Its documentation lives in the module's own inner
// `//!` doc rather than here: an outer doc comment on a `pub mod` line would
// merge with the inner doc and force every intra-doc link in it to resolve in
// *this* (crate-root) scope, where `Subprocess` and friends are not in scope.
#[cfg(feature = "system")]
pub mod exec;
pub mod id;
pub mod objective;
pub mod sampler;
pub mod scheduler;
pub mod seed;
pub mod space;
pub mod storage;
pub mod study;
pub mod trial;

pub use error::{Error, Result};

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
    pub use crate::sampler::{Sampler, SamplerState};
    pub use crate::scheduler::{Command, Decision, Scheduler, SchedulerState};
    pub use crate::seed::{Stream, rng_for, rng_from_seed, seed_for};
    pub use crate::space::{
        Assignment, CatChoices, Distribution, ParamSpec, ParamValue, Scale, SpaceSchema,
    };
    pub use crate::storage::{Cursor, Scope, StateBlob, Storage};
    pub use crate::study::{Budget, Direction, ResourceUnit, StudyConfig, StudyView};
    pub use crate::trial::{
        FrozenTrial, TrialDelta, TrialMeta, TrialRecord, TrialState, TrialTemplate,
    };
}
