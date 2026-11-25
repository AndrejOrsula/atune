#![forbid(unsafe_code)]
// Google Rust Style Guide: library assertions carry a context string that
// names the broken contract. Clippy exempts test code from this lint.
#![warn(clippy::missing_assert_message)]
//! `atune` is the Rust facade for hyperparameter optimization, especially
//! reinforcement learning. Its re-exports are the public entry point; optional
//! algorithms and backends are enabled with crate features. Depend on this crate
//! rather than `atune_core` so feature unification stays centralized.
//!
//! # Quickstart
//!
//! This tunes the two-dimensional Rastrigin function with four workers:
//!
//! ```
//! use atune::space::Scale;
//! use atune::study::{Budget, Study, StudyConfig};
//!
//! let study = Study::builder()
//!     .parallelism(4)
//!     .budget(Budget::new_with_trials(256))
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
//! Storage defaults to memory and sampling to [`Random`]. Use
//! [`StudyBuilder::storage`](study::StudyBuilder::storage) for durable storage,
//! or [`optimize_with`](study::Study::optimize_with) to pass an
//! [`Objective`] trait object. The runnable example is
//! `cargo run -p atune --example rastrigin`.
//!
//! Stateless samplers derive trial *n* from `(study seed, n, space)`, so their
//! configurations do not depend on worker count when the template queue is
//! empty. Enqueued templates and retries can make that mapping order-dependent;
//! such runs remain replayable from their history. See the
//! [determinism contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/).
//!
//! ## Facade surface
//!
//! <a id="what-this-crate-exports"></a>
//!
//! Core modules mirror `atune_core` and expose the seams for implementing
//! samplers, schedulers, storage, and objectives. The [`atune_core`] re-export
//! remains available when you need an item outside the curated facade.
//!
//! <a id="features"></a>
//!
//! - `system` (default) enables OS facilities and parallel `optimize`; without
//!   it the facade supports `wasm32` and rejects parallelism above one.
//! - `cmaes`, `gp`, `pb2`, and `carbs` add model-based algorithms; `pb2` and
//!   `carbs` imply `gp`.
//! - `sqlite` adds bundled `SQLite` storage and implies `system`.
//! - `remote` adds TCP storage and `atune serve`. It is host-functional; on
//!   `wasm32-unknown-unknown` it is compile-only because TCP calls fail.
//! - `optuna-compat` adds journal import/export; `optuna-rdb` adds RDB-SQLite
//!   export and implies `sqlite`.
//! - `importance` adds deterministic PED-ANOVA; `diagnose` adds the advisory
//!   engine and implies `importance`.
//! - `conformance` re-exports the storage conformance suite.
//! - `async` is reserved and currently has no implementation.
//!
//! <a id="status"></a>
//!
//! Public stability is described by the
//! [versioning guide](https://andrejorsula.github.io/atune/latest/project/versioning-and-stability/).

pub use atune_core;

// Common types are lifted to the crate root for ergonomic access. Full module
// paths remain available for callers implementing a seam or choosing a
// specific subsystem API.
pub use atune_core::objective::{Objective, Outcome, TrialCtx};
pub use atune_core::online::{Mabc, OnlineTuner, PbtLite};
pub use atune_core::sampler::{Dehb, Grid, Nsga2, Nsga3, Qmc, Random, Sampler, Tpe};
pub use atune_core::scheduler::{
    AshaPruner, Decision, FanReportMode, FreezeThaw, HyperbandPruner, MedianPruner, NopScheduler,
    Patient, Pbt, PopulationDecision, PopulationReport, PopulationReportMode, Scheduler,
    WilcoxonPruner,
};
pub use atune_core::seed::Stream;
pub use atune_core::seed_protocol::{Aggregate, Pairing, SeedProtocol};
pub use atune_core::space::{Distribution, ParamSpec, ParamValue, Scale, Space, SpaceSchema};
pub use atune_core::storage::{MemStorage, Storage};
pub use atune_core::study::{
    Budget, Direction, Study, StudyConfig, StudyEvent, StudyObserver, StudyReader, StudySnapshot,
    StudyView, TracingObserver,
};
pub use atune_core::trial::{FrozenTrial, TrialState};
pub use atune_core::{Error, RESERVED_USER_ATTR_PREFIX, Result, UserAttrs, validate_user_attr_key};

/// `#[derive(Space)]` — turn a flat config struct into a typed search space.
///
/// The derive lives in `atune_derive`; the facade re-exports it (and the
/// [`Space` trait](space::Space) it implements) so a caller depends only on
/// `atune`. The generated impl lowers to the same
/// [`SpaceSchema`]/[`Distribution`] engine as the string DSL — see [search
/// spaces](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/)
/// and the `atune_derive` crate docs for the full `#[space(...)]` attribute
/// grammar.
///
/// ```
/// use atune::space::Assignment;
/// use atune::Space;
///
/// #[derive(Space, Default)]
/// struct Ppo {
///     #[space(log, range = 1e-5..=1e-2)]
///     learning_rate: f64,
///     #[space(range = 0.9..=0.999)]
///     gae_lambda: f64,
///     #[space(choices = [64, 128, 256])]
///     hidden: usize,
///     #[space(range = 1..=16)]
///     epochs: u32,
///     #[space(fixed)]
///     seed_base: u64, // present in the config, not tuned
/// }
///
/// // The schema keeps declaration order and excludes the fixed field.
/// let schema = Ppo::schema()?;
/// assert_eq!(
///     schema.names().collect::<Vec<_>>(),
///     ["learning_rate", "gae_lambda", "hidden", "epochs"],
/// );
///
/// // A typed config encodes to a point and decodes back.
/// let ppo = Ppo { learning_rate: 3e-4, gae_lambda: 0.95, hidden: 128, epochs: 8, seed_base: 7 };
/// let point: Assignment = ppo.encode();
/// let back = Ppo::decode(&point)?;
/// assert_eq!(back.hidden, 128);
/// assert_eq!(back.seed_base, 0); // fixed fields decode from `Default`
/// # Ok::<(), atune::Error>(())
/// ```
pub use atune_derive::Space;

// The shared "open a backend by spec string" front door. A private module with
// a single re-export: the CLI, the Python bindings and `atune serve` all route
// through it, so it is a facade helper.
mod open_storage;

/// The self-cleaning temporary directory the integration tests share,
/// compiled into the unit tests too so the crate keeps one copy.
#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod test_support;

/// Open a storage backend named by a spec string.
///
/// The one-call front door every tool and binding shares: `":memory:"` for the
/// ephemeral [`MemStorage`], a `*.atj` path for the flagship
/// [`JournalStorage`](storage::JournalStorage) (needs `system`), and a
/// `*.db`/`*.sqlite`/`*.sqlite3` path for the
/// [`SqliteStorage`](storage) (needs `sqlite`). The extension match is
/// case-insensitive; `":memory:"` is matched exactly, before any extension
/// check. A spec that names a backend this build was compiled without, or one
/// in no recognized form, is a typed [`Error`] ([the four
/// backends](https://andrejorsula.github.io/atune/latest/concepts/storage/)).
///
/// ```
/// use atune::storage::Storage;
/// use atune::study::StudyConfig;
///
/// let storage = atune::open_storage(":memory:")?;
/// let id = storage.create_study(StudyConfig::new("demo"))?;
/// assert_eq!(storage.study_config(id)?.name(), "demo");
/// # Ok::<(), atune::Error>(())
/// ```
pub use open_storage::{open_storage, open_storage_read_only};
#[cfg(feature = "system")]
pub use open_storage::{open_storage_read_only_with_options, open_storage_with_options};

// Named-constraint key order shared by the Optuna importer and the Python
// binding; workspace plumbing, not user API.
#[doc(hidden)]
pub mod constraint_order;

// File exporters use OS-only identity and staged-publication facilities. Keep
// this module out of browser-clean/no-default builds with the facade's system
// feature, alongside the file-backed storage seams.
#[cfg(feature = "system")]
pub mod output;

// Transfer / warm-start: seed a fresh study from a prior study's
// completed trials. A pure facade helper over the raw `Storage` seam — plain
// `//` (not `///`) for the same reason as `cmaes`/`gp` below, since the module
// carries its own `//!` docs with intra-doc links an outer `///` would
// concatenate and misresolve in this scope.
pub mod transfer;

// The rule-based AutoSampler: a public module (its `//!` docs carry the
// rule ladder and the `SamplerChoice` discriminant), with the headline
// `auto_sampler` entry point also lifted to the crate root so a caller writes
// `atune::auto_sampler(...)` — the same "module plus a lifted front door" shape
// as `open_storage`. Pure facade code; the `GpEi`/`Cmaes` arms are
// feature-gated so it compiles in every feature combination. Plain `//` (not
// `///`) because the module carries its own `//!` docs, as `cmaes`/`gp` do.
pub mod auto_sampler;
pub use auto_sampler::auto_sampler;

/// Portable user-owned JSON metadata and its reserved namespace.
pub mod attrs {
    pub use atune_core::attrs::{RESERVED_USER_ATTR_PREFIX, UserAttrs, validate_user_attr_key};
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

/// Online hyperparameter tuning within one training run.
pub mod online {
    pub use atune_core::online::{
        Choice, DEFAULT_EXPLORATION, DEFAULT_PERTURB_DOWN, DEFAULT_PERTURB_UP, DEFAULT_WINDOW,
        MAX_WINDOW, Mabc, ONLINE_BLOB_KIND, ONLINE_BLOB_VERSION, OnlineTuner, OnlineTunerBuilder,
        PbtLite, Policy,
    };
}

/// The sampling seam and the built-in samplers.
pub mod sampler {
    /// The in-house CARBS cost-aware Bayesian-optimization sampler (needs the
    /// `carbs` feature, which implies `gp`). It lives in the facade rather than in
    /// `atune_core` because it pulls `faer` through the shared [`crate::gp`] core;
    /// see [`crate::carbs`].
    #[cfg(feature = "carbs")]
    pub use crate::carbs::Carbs;
    /// The in-house CMA-ES sampler (needs the `cmaes` feature). It lives in the
    /// facade rather than in `atune_core` because it pulls `faer`; see
    /// [`crate::cmaes`].
    #[cfg(feature = "cmaes")]
    pub use crate::cmaes::Cmaes;
    /// The in-house GP-EI (logEI) sampler (needs the `gp` feature). It lives in
    /// the facade rather than in `atune_core` because it pulls `faer`; see
    /// [`crate::gp`]. [`HyperFit`] selects its hyperparameter source (MLE by
    /// default, or the median heuristic).
    #[cfg(feature = "gp")]
    pub use crate::gp::{GpEi, HyperFit};
    pub use atune_core::sampler::{
        DEFAULT_CROSSOVER_ETA, DEFAULT_CROSSOVER_PROB, DEFAULT_DIVIDING_PARAMETER,
        DEFAULT_MUTATION_ETA, DEFAULT_MUTATION_FACTOR, DEFAULT_POPULATION_SIZE,
        DEFAULT_SWAPPING_PROB, Dehb, Grid, HALTON_DIMENSIONS, MAX_POPULATION_SIZE,
        MAX_REFERENCE_POINTS, MAX_TOTAL_POP_SIZE, MIN_POPULATION_SIZE, Nsga2, Nsga3, Qmc,
        QmcSequence, Random, Sampler, SamplerState, Tpe, dehb, nsga2, nsga3,
    };
}

/// The pruning/pause/fork seam and its built-in schedulers.
///
/// [`NopScheduler`] never stops anything; the pruners are
/// [`MedianPruner`] (with a variance-aware variant for noisy curves),
/// [`AshaPruner`] and [`HyperbandPruner`] (which share the reusable
/// `RungLadder`/`is_promotable`/`bracket_of` core), the [`Patient`]
/// decorator, and the statistical [`WilcoxonPruner`] (built on the in-house
/// `wilcoxon_signed_rank` statistic). [`Pbt`] is the first fork-capable
/// population scheduler: an underperformer copies and perturbs a top performer's
/// checkpoint via [`Decision::Fork`] (exploit + explore).
pub mod scheduler {
    /// The in-house PB2 (Population-Based Bandit) scheduler — the first *facade*
    /// scheduler (needs the `pb2` feature). It lives in the facade rather than in
    /// `atune_core` because its time-varying GP pulls `faer`; see [`crate::pb2`].
    #[cfg(feature = "pb2")]
    pub use crate::pb2::Pb2;
    // Mirrors `atune_core::scheduler`'s public surface exactly, `FreezeThaw`'s
    // whole group included. That group used to be missing here while
    // `FreezeThaw` was exported at the crate root, so
    // `atune::FreezeThaw` resolved and `atune::scheduler::FreezeThaw` did not
    // either. The `catalog` generator now fails on that shape of divergence rather
    // than documenting whichever list happens to be longer, so it cannot come
    // back silently.
    pub use atune_core::scheduler::{
        AshaPruner, Command, DEFAULT_ALPHA, DEFAULT_BOTTOM_FRACTION, DEFAULT_FREEZE_FACTOR,
        DEFAULT_KAPPA, DEFAULT_MIN_PAIRS, DEFAULT_MIN_POINTS, DEFAULT_PERTURB_DOWN,
        DEFAULT_PERTURB_UP, DEFAULT_REDUCTION_FACTOR, DEFAULT_TOP_FRACTION, Decision, Dispersion,
        FREEZE_THAW_BLOB_KIND, FREEZE_THAW_BLOB_VERSION, FanReportMode, FreezeThaw,
        HyperbandPruner, MIN_ALPHA, MIN_REDUCTION_FACTOR, MedianPruner, NopScheduler, Patient, Pbt,
        Perturb, PopulationDecision, PopulationReport, PopulationReportMode, Pow3Fit,
        REMAINING_FACTOR, RestartMode, RungLadder, RungOccupancy, RungTable, Scheduler,
        SchedulerState, TieBreak, WilcoxonPruner, WilcoxonReport, bracket_of, crc32_ieee, fit_pow3,
        is_promotable, wilcoxon_signed_rank, wilcoxon_worse,
    };
}

/// Seed derivation and the pinned RNG.
pub mod seed {
    pub use atune_core::seed::{Stream, rng_for, rng_from_seed, seed_for};
}

/// The RL multi-seed protocol: trial fans, paired common-random-numbers seeds
/// and the interquartile-mean family of aggregates ([use a multi-seed
/// evaluation protocol](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)).
///
/// Attach a [`SeedProtocol`] with
/// [`StudyBuilder::seed_protocol`](study::StudyBuilder::seed_protocol) and drive
/// the final held-out-seed stage with
/// [`Study::reevaluate`](study::Study::reevaluate).
pub mod seed_protocol {
    pub use atune_core::seed_protocol::{
        Aggregate, FAN_BLOB_KIND, FAN_BLOB_VERSION, PAIRED_TRIAL_SLOT, Pairing, ReplicateFan,
        ReplicateResult, SeedProtocol, TEST_REPLICATE_OFFSET, aggregate_columns, overfit_gap,
    };
}

/// Values, distributions, the transform layer and search-space schemas.
pub mod space {
    /// The string DSL: parse a compact text spec into a [`Distribution`], and
    /// render one back (`atune_core::space::dsl`). The zero-code path shared by
    /// the CLI and TOML-driven consumers.
    pub use atune_core::space::dsl;
    pub use atune_core::space::{
        Assignment, CatChoiceValue, CatChoices, Distribution, GrowthDecision, GrowthReason,
        GrowthReplay, LimitBound, Open, ParamSpec, ParamValue, Scale, Side, Sides, Space,
        SpacePolicy, SpaceSchema, Spread, ValueKind, widen, widen_with,
    };
}

/// Multi-objective comparison: Pareto dominance, fronts, crowding distance,
/// typed constraints and hypervolume.
///
/// The layer [`Nsga2`] ranks with, and the answer to the question
/// [`StudyView::best`](study::StudyView::best) deliberately refuses for a
/// multi-objective study — read the front with
/// [`Study::pareto_front`](study::Study::pareto_front). Constraints are
/// **feasibility-first** (`≤ 0` satisfied, `> 0` violated) and are recorded as
/// typed state with
/// [`TrialCtx::record_constraints`](objective::TrialCtx::record_constraints); a
/// multi-seed trial carries the componentwise worst of its replicates'
/// ([`worst_constraints`](pareto::worst_constraints)), so "feasible" means
/// feasible on every seed.
pub mod pareto {
    pub use atune_core::pareto::{
        CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, MAX_EXACT_HYPERVOLUME_DIM, Point,
        TrialConstraints, compare_violations, constrained_dominates, constraint, constraint_scope,
        crowding_distance, dominates, fast_non_dominated_sort, hssp, hypervolume, hypervolume_wfg,
        is_feasible, nadir_point, non_domination_ranks, pareto_front_indices, total_violation,
        worst_constraints,
    };
}

/// The persistence seam and the in-memory backend.
pub mod storage {
    /// The network backend that talks to an `atune serve` process (`remote`
    /// feature). The LAN/tailscale multi-workstation counterpart to the
    /// shared-filesystem journal — see [`crate::remote`].
    #[cfg(feature = "remote")]
    pub use crate::remote::RemoteStorage;
    /// The SQL backend for many-worker single-host studies and tooling queries
    /// (`sqlite` feature). It lives in the facade, not in `atune_core`, because
    /// bundled `rusqlite` is the heaviest edge in the graph — see
    /// [`crate::sqlite`].
    #[cfg(feature = "sqlite")]
    pub use crate::sqlite::{
        DEFAULT_BUSY_TIMEOUT_MILLIS, MAX_BUSY_TIMEOUT_MILLIS, SCHEMA_VERSION, SqliteOptions,
        SqliteStorage,
    };
    /// The backend-agnostic conformance suite every storage backend must pass.
    ///
    /// Enabled by the `conformance` feature; it is the specification a
    /// third-party backend is written against.
    #[cfg(feature = "conformance")]
    pub use atune_core::storage::conformance;
    pub use atune_core::storage::{
        AbandonRequest, AtomicImportStorage, ClaimRequest, ClaimTarget, Cursor,
        DEFAULT_OUTBOX_PAGE_MAX_BYTES, DEFAULT_OUTBOX_PAGE_MAX_RECORDS, FailStaleRequest,
        FailedOver, FailoverPolicy, FencedMutation, FencedMutationRequest,
        FinalizationAcquireRequest, FinalizationAdvanceRequest, FinalizationHold,
        FinalizationIntent, FinalizationObservation, FinalizationPhase, FinalizationToken,
        FinalizedStateRequest, ImportBatch, ImportBatchResult, ImportOutcome, ImportStudy,
        ImportTrial, ImportTrialOutcome, LeaseObservation, MemStorage, OutboxAdvanceRequest,
        OutboxCursor, OutboxEffect, OutboxEffectCompletion, OutboxEffectIntent, OutboxEffectKey,
        OutboxKey, OutboxPage, OutboxPageItem, OutboxPageRequest, OutboxPhase, OutboxRecord,
        ParamWrite, RenewRequest, ReplacementOutcome, ReplacementRestart, ReplacementSpec,
        ReservationOutcome, ReserveAndCreateRequest, ReserveOutcome, Scope, SnapshotConsistency,
        SnapshotRequest, StateBlob, Storage, StorageSnapshot, StudyCatalog, StudyCreateOutcome,
        StudyLoadOutcome, StudySummary, SyncPage, TerminalOutcome, TerminalRequest,
        TrialLifecycleStorage, TrialOwnerToken, TrialReservation, append_terminal_trial,
        apply_import_batch, fail_over_stale, finalization,
    };
    /// The flagship single-file, resume-by-replay backend (needs `system`).
    #[cfg(feature = "system")]
    pub use atune_core::storage::{Durability, JournalOptions, JournalStorage};
}

/// The subprocess executor: run any program, in any language, as a trial.
///
/// The any-language path ([tune any
/// program](https://andrejorsula.github.io/atune/latest/howto/tune-any-program/)): each trial
/// becomes a child process fed the sampled parameters through
/// its argument vector and environment, with the objective read back from the
/// child's output. Needs `system` (spawning a process is OS code); the module
/// path exists on every target but is empty without the feature, exactly as
/// [`storage::JournalStorage`] is.
pub mod exec {
    #[cfg(feature = "system")]
    pub use atune_core::exec::{
        CappedRun, CommandTemplate, DEFAULT_PARAM_PREFIX, ENV_CHECKPOINT, ENV_EVALUATE, ENV_RECIPE,
        ENV_RESTART_MODE, ENV_RESTART_NOISE, ENV_RESTART_SEED, ENV_RESTART_SHRINK, ENV_SEED,
        ENV_SPACEDECK_CLI, ENV_STUDY, ENV_TRIAL, ENV_TRIAL_EPOCH, ENV_TRIAL_NUMBER,
        ENV_TRIAL_WORKER, PRUNE_EXIT_CODE, SpacedeckExecutor, SpacedeckPick, SpacedeckPrefer,
        Subprocess, SubprocessError, run_capped, run_capped_in_parent_group,
    };
}

/// The checkpoint contract: atune moves *references*, never bytes.
///
/// A trial records a checkpoint reference (a run-dir path, an artifact id) with
/// [`TrialCtx::record_checkpoint`](objective::TrialCtx::record_checkpoint); a
/// [`Fork`](scheduler::Decision::Fork) child or a resumed trial then starts from
/// it ([population-based
/// training](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)). Read a trial's references back with
/// [`Study::trial_checkpoints`](study::Study::trial_checkpoints).
pub mod checkpoint {
    pub use atune_core::checkpoint::{
        CHECKPOINT_BLOB_KIND, CHECKPOINT_BLOB_VERSION, CheckpointRef, TrialCheckpoints,
        checkpoint_scope,
    };
}

/// Studies: configuration, budgets, the read snapshot, and the loop.
pub mod study {
    pub use atune_core::study::{
        Budget, Cursor, Direction, ESTIMATE_BLOB_KIND, ESTIMATE_BLOB_VERSION, EstimateRecord,
        EstimateSource, Evaluation, EvaluationStage, FinalReport, ForkOrigin, IncumbentPoint,
        LINEAGE_BLOB_KIND, LINEAGE_BLOB_VERSION, LedgerEntry, LedgerEvaluation, LineageEntry,
        RECIPE_SCHEMA, RECIPE_VERSION, Recipe, RecipeEvent, RecipeSegment, ReevalEntry,
        ResourceLedger, ResourceUnit, Restart, RetryPolicy, RetryRecord, StopHandle, Study,
        StudyBuilder, StudyCatalog, StudyConfig, StudyCreateOutcome, StudyEvent, StudyLoadOutcome,
        StudyLocator, StudyObserver, StudyReader, StudySnapshot, StudySummary, StudyView,
        TracingObserver, TrialEstimates, fork_lineage,
    };
}

/// The trial life cycle, its snapshots and its deltas.
pub mod trial {
    pub use atune_core::trial::{
        FrozenTrial, Intermediate, TrialDelta, TrialMeta, TrialRecord, TrialState, TrialTemplate,
    };
}

/// The structured-observability contract: the
/// [`OperationId`](telemetry::OperationId) every [`StudyEvent`] carries, and
/// the closed [`Metric`](telemetry::Metric)/[`Outcome`](telemetry::Outcome)
/// sets with their cardinality and privacy rules.
pub mod telemetry {
    pub use atune_core::telemetry::{METRICS_TARGET, Metric, OperationId, Outcome, record};
}

// The in-house CMA-ES sampler (the `cmaes` feature). Its documentation lives on
// the module itself; an outer doc comment here would be concatenated with the
// module's own and resolved in *this* scope, breaking its intra-doc links.
#[cfg(feature = "cmaes")]
pub mod cmaes;

// The in-house GP-EI (logEI) sampler (the `gp` feature). Same reason as `cmaes`
// above for the plain `//` here: the module carries its own `//!` documentation
// with intra-doc links that an outer `///` would concatenate and misresolve in
// this scope.
#[cfg(feature = "gp")]
pub mod gp;

// The in-house PB2 (Population-Based Bandit) scheduler (the `pb2` feature). Same
// reason as `cmaes`/`gp` above for the plain `//` here: the module documents
// itself with intra-doc links an outer `///` would misresolve in this scope.
#[cfg(feature = "pb2")]
pub mod pb2;

// The in-house CARBS cost-aware Bayesian-optimization sampler (the `carbs`
// feature). Same reason as `cmaes`/`gp`/`pb2` above for the plain `//` here: the
// module documents itself with intra-doc links an outer `///` would misresolve in
// this scope.
#[cfg(feature = "carbs")]
pub mod carbs;

// Shared implementation details for the model-based samplers. This stays
// private to the facade; the public sampler and scheduler contracts are
// unchanged.
#[cfg(any(feature = "gp", feature = "pb2", feature = "carbs"))]
mod sampler_utils;

// The seeded Box–Muller standard-normal draws CMA-ES and CARBS share (each
// consumes the same uniforms in the same order). Private: `cmaes::box_muller`
// stays the public spelling.
#[cfg(any(feature = "cmaes", feature = "carbs"))]
mod normal;

// The `SQLite` storage backend (the `sqlite` feature). Same reason as `cmaes`
// above for the missing outer doc comment: the module documents itself.
#[cfg(feature = "sqlite")]
pub mod sqlite;

// The network storage backend (the `remote` feature): `RemoteStorage` + the
// `atune serve` loop. Same reason as `cmaes`/`sqlite` above for the missing
// outer doc comment — the module documents itself, and an outer `///` here
// would break its intra-doc links.
#[cfg(feature = "remote")]
pub mod remote;

/// Optuna interoperability (the `optuna-compat` feature).
///
/// The GUI strategy with zero GUI code: [`export_study`] writes an
/// atune study as an Optuna journal-file op log, so an existing `optuna-dashboard`
/// (or `optuna.load_study`, the whole Optuna viz stack) reads atune studies
/// directly ([interoperate with
/// Optuna](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/)).
/// Both journal directions ship — [`export_study`] and the
/// [`import_journal`](optuna_compat::import_journal) reader — and the RDB-sqlite
/// writer `export_study_rdb` ships behind the extra `optuna-rdb` feature (`atune
/// export --optuna-rdb`, Optuna's relational `sqlite:///…` store).
///
/// [`export_study`]: optuna_compat::export_study
#[cfg(feature = "optuna-compat")]
pub mod optuna_compat;

// In-house PED-ANOVA hyperparameter importance (the `importance` feature).
// Same reason as `cmaes`/`sqlite`/`remote` above for the plain `//` here: the
// module carries its own `//!` documentation with intra-doc links that an outer
// `///` would concatenate and misresolve in this scope.
#[cfg(feature = "importance")]
pub mod importance;

// The two importance entry points, lifted to the crate root alongside the other
// feature-gated surfaces so `atune::param_importances` resolves without a glob
// (the `importance` module is their home; this is the convenience path).
#[cfg(feature = "importance")]
pub use importance::{PedAnova, normalized, param_importances};

// `atune doctor`'s advisory engine (the `diagnose` feature). Same reason as
// `importance` above for the plain `//` here: the module carries its own `//!`
// documentation with intra-doc links that an outer `///` would concatenate and
// misresolve in this scope.
#[cfg(feature = "diagnose")]
pub mod diagnose;

// The four public types, lifted to the crate root alongside `importance`'s own
// convenience path so `atune::Diagnosis` resolves without a glob.
#[cfg(feature = "diagnose")]
pub use diagnose::{Diagnosis, Finding, Fix, Rule};
