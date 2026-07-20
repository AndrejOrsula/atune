#![forbid(unsafe_code)]
//! `atune` — Rust-native hyperparameter optimization, built for reinforcement
//! learning.
//!
//! This crate is the facade, and its re-export surface **is** the project's
//! public contract. It curates [`atune_core`] into the
//! shape a caller should program against and wires the optional,
//! heavier-dependency algorithms and storage backends behind feature flags.
//! Depend on this crate rather than on `atune_core` directly, so that feature
//! unification happens in exactly one place.
//!
//! # Quickstart
//!
//! Three statements — create, optimize, read the best trial — tune the 2-D
//! Rastrigin function on four threads, reproducibly:
//!
//! ```
//! use atune::prelude::*;
//!
//! let study = Study::builder()
//!     .parallelism(4)
//!     .budget(Budget::trials(256))
//!     .create(StudyConfig::new("rastrigin").with_seed(42))?;
//!
//! study.optimize(|ctx| {
//!     let x = ctx.suggest_f64("x", -5.12..=5.12, Scale::Linear)?;
//!     let y = ctx.suggest_f64("y", -5.12..=5.12, Scale::Linear)?;
//!     let bowl = |v: f64| v.mul_add(v, -10.0 * (std::f64::consts::TAU * v).cos());
//!     Ok((20.0 + bowl(x) + bowl(y)).into())
//! })?;
//!
//! let best = study.best_trial()?.expect("256 trials were evaluated");
//! # assert_eq!(study.trial_count()?, 256);
//! # assert!(best.single_objective_value().is_some());
//! # Ok::<(), atune::Error>(())
//! ```
//!
//! Three *statements*, not three lines: the objective is user code and takes as
//! many lines as the problem does. Note what is **not** there — no storage
//! backend (in memory by default; call
//! [`storage`](study::StudyBuilder::storage) for anything durable), no sampler
//! (uniform [`Random`]), no clock, and no type annotation on the closure
//! ([`optimize`](study::Study::optimize) is bound by a function trait so that
//! inference works; [`optimize_with`](study::Study::optimize_with) takes a
//! `&dyn Objective` for everything else). The same program, runnable and
//! slightly more talkative, is `cargo run -p atune --example rastrigin`.
//!
//! The seed is the whole reproducibility story: the parameters of trial number
//! *n* are a pure function of `(study seed, n, space)` for the stateless
//! samplers ([`Random`], [`Grid`]), so the run above evaluates the same 256
//! configurations whether it runs on four threads or one
//! (as required by the determinism contract). `tests/determinism.rs` asserts
//! exactly that, through this facade.
//!
//! That promise has one precondition, and it is worth stating next to the
//! claim: it holds for a stateless sampler **with an empty template queue**.
//! [`enqueue`](study::Study::enqueue) and a non-zero
//! [`RetryPolicy`](study::RetryPolicy) both make the number-to-template mapping
//! order-dependent — *when* a template is queued is itself thread-scheduling
//! dependent — so such a study is **replayable** (its recorded history explains
//! itself) rather than **pre-determined** (computable from the seed before it
//! runs). Under `parallelism(1)` the mapping is fixed in every case.
//!
//! # What this crate exports
//!
//! | Layer | Contents |
//! |---|---|
//! | [`prelude`] | what writing an *objective* needs, and nothing else |
//! | crate root | the same handful of names, for callers who dislike glob imports |
//! | [`clock`], [`error`], [`id`], [`objective`], [`sampler`], [`scheduler`], [`seed`], [`space`], [`storage`], [`study`], [`trial`] | one module per `atune_core` module, complete enough to *implement* a seam |
//! | [`atune_core`] | the escape hatch — everything, uncurated |
//!
//! A few `atune_core` items are deliberately **not** re-exported, because they
//! serve one narrow purpose each and would only make the surface above harder
//! to read. They stay one path segment away:
//! `atune_core::space::MAX_GRID_POINTS` (the `Grid` allocation bound),
//! `atune_core::seed::seed_for_name` (the per-name mixing a custom sampler
//! reproduces draws with) and `atune_core::trial::require_objective_value`.
//!
//! # Features
//!
//! - **`system`** *(default)* — forwards `atune_core/system`: OS facilities
//!   (system clock, thread-parallel `optimize`). Without it the facade is
//!   `wasm32`-compatible and [`Study::optimize`](study::Study::optimize)
//!   refuses a `parallelism` above 1.
//! - **`conformance`** — forwards `atune_core/conformance` and re-exports the
//!   storage conformance suite as `atune::storage::conformance`, so an
//!   out-of-tree
//!   backend can run it without naming `atune_core`.
//!
//! Optional algorithm and backend features are listed in Cargo.toml.
//!
//! # Status
//!
//! Implemented so far. What exists is
//! what is exported: the domain model, [`MemStorage`] and the flagship
//! [`JournalStorage`](storage::JournalStorage) (resume-by-replay, shared-fs
//! safe), the [`Random`], [`Grid`], [`Tpe`] and [`Qmc`] samplers, and the
//! ask/tell study loop. `#[derive(Space)]`, the string DSL and the CLI's
//! These features are not implemented yet. The public API may still evolve.

pub use atune_core;

// The crate root carries exactly the prelude's own names (minus `Arc`), for
// callers who prefer `atune::Study` to a glob import. Anything larger belongs
// in a module below.
pub use atune_core::objective::{Objective, Outcome, TrialCtx};
pub use atune_core::sampler::{Grid, Qmc, Random, Sampler, Tpe};
pub use atune_core::scheduler::{Decision, NopScheduler, Scheduler};
pub use atune_core::seed::Stream;
pub use atune_core::space::{Distribution, ParamSpec, ParamValue, Scale, SpaceSchema};
pub use atune_core::storage::{MemStorage, Storage};
pub use atune_core::study::{Budget, Direction, Study, StudyConfig, StudyView};
pub use atune_core::trial::{FrozenTrial, TrialState};
pub use atune_core::{Error, Result};

/// Everything an objective needs, for `use atune::prelude::*;`.
///
/// Deliberately the *author of an objective*'s working set — the study handle,
/// its configuration and budget, the context the suggest API hangs off, the
/// default storage and samplers, and the error type. Implementing a seam
/// (a storage backend, a sampler, a scheduler) needs more; take it from the
/// modules below, which mirror `atune_core`'s module map.
///
/// [`Arc`](std::sync::Arc) is re-exported because every seam is injected as
/// `Arc<dyn _>` — a study cannot be built without naming it, so the quickstart
/// would otherwise open with a `std` import before it says anything about
/// tuning.
pub mod prelude {
    pub use std::sync::Arc;

    pub use crate::{Error, Result};
    pub use atune_core::objective::{Objective, Outcome, TrialCtx};
    pub use atune_core::sampler::{Grid, Qmc, Random, Sampler, Tpe};
    pub use atune_core::scheduler::{Decision, NopScheduler, Scheduler};
    pub use atune_core::seed::Stream;
    pub use atune_core::space::{Distribution, ParamSpec, ParamValue, Scale, SpaceSchema};
    pub use atune_core::storage::{MemStorage, Storage};
    pub use atune_core::study::{Budget, Direction, Study, StudyConfig, StudyView};
    pub use atune_core::trial::{FrozenTrial, TrialState};
}

/// Injected time: the only source of "now" in the framework.
pub mod clock {
    #[cfg(feature = "system")]
    pub use atune_core::clock::SystemClock;
    pub use atune_core::clock::{Clock, ManualClock};
}

/// The error type every fallible path in the framework returns.
pub mod error {
    pub use atune_core::error::{Error, Result};
}

/// Identifiers, including the determinism-critical trial *number*.
pub mod id {
    pub use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
}

/// The user-code seam: the objective and the handle it talks to.
pub mod objective {
    pub use atune_core::objective::{Objective, Outcome, TrialCtx};
}

/// The sampling seam and the built-in samplers.
pub mod sampler {
    pub use atune_core::sampler::{Grid, Qmc, Random, Sampler, SamplerState, Tpe};
}

/// The pruning/pause/fork seam.
///
/// For now there is only [`NopScheduler`], which never stops anything; ASHA, median
/// and PBT arrive later.
pub mod scheduler {
    pub use atune_core::scheduler::{Command, Decision, NopScheduler, Scheduler, SchedulerState};
}

/// Seed derivation and the pinned RNG.
pub mod seed {
    pub use atune_core::seed::{Stream, rng_for, rng_from_seed, seed_for};
}

/// Values, distributions, the transform layer and search-space schemas.
pub mod space {
    pub use atune_core::space::{
        Assignment, CatChoices, Distribution, ParamSpec, ParamValue, Scale, SpaceSchema, ValueKind,
    };
}

/// The persistence seam and the in-memory backend.
pub mod storage {
    /// The backend-agnostic conformance suite every storage backend must pass.
    ///
    /// Enabled by the `conformance` feature; it is the specification a
    /// third-party backend is written against.
    #[cfg(feature = "conformance")]
    pub use atune_core::storage::conformance;
    pub use atune_core::storage::{Cursor, MemStorage, Scope, StateBlob, Storage};
    /// The flagship single-file, resume-by-replay backend (needs `system`).
    #[cfg(feature = "system")]
    pub use atune_core::storage::{Durability, FailedOver, JournalOptions, JournalStorage};
}

/// Studies: configuration, budgets, the read snapshot, and the loop.
pub mod study {
    pub use atune_core::study::{
        Budget, Cursor, Direction, ResourceUnit, RetryPolicy, RetryRecord, Study, StudyBuilder,
        StudyConfig, StudyView,
    };
}

/// The trial life cycle, its snapshots and its deltas.
pub mod trial {
    pub use atune_core::trial::{
        FrozenTrial, TrialDelta, TrialMeta, TrialRecord, TrialState, TrialTemplate,
    };
}
