#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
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
//! configurations whether it runs on four threads or one (the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
//! `tests/determinism.rs` asserts exactly that, through this facade.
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
//! | [`attrs`], [`checkpoint`], [`clock`], [`error`], [`exec`], [`id`], [`objective`], [`online`], [`pareto`], [`sampler`], [`scheduler`], [`seed`], [`seed_protocol`], [`space`], [`storage`], [`study`], [`telemetry`], [`trial`] | one module per `atune_core` module, complete enough to *implement* a seam |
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
//! - **`cmaes`** — the in-house CMA-ES sampler, in the `atune::cmaes`
//!   module (only present with the feature, which is why this is not a link).
//!   The first
//!   algorithm that lives *in the facade* rather than in `atune_core`, because
//!   it is the first that needs a heavy numerical dependency: `faer` does its
//!   covariance eigendecomposition (the pure-Rust linalg floor,
//!   no BLAS, no GPU ever). Keeping it here is what lets `atune_core` stay tiny
//!   and `wasm32`-green in **every** feature combination.
//! - **`sqlite`** — the `SQLite` storage backend, in the `atune::sqlite`
//!   module (only present with the feature, which is why this is not a link),
//!   re-exported as [`storage::SqliteStorage`](storage). Here rather than in
//!   `atune_core` for the same reason `cmaes` is: bundled `rusqlite` compiles
//!   `SQLite` from C and is the heaviest edge in the graph, so `atune_core` never
//!   gains it and the wasm gate stays green by construction. Implies `system` —
//!   a file-backed database is OS code. The many-worker-single-host, long-study,
//!   `SELECT`-it-yourself counterpart to the shared-filesystem journal.
//! - **`optuna-compat`** — the Optuna interoperability facade
//!   ([`optuna_compat`]). Ships both journal-file directions: the **export** half
//!   (`atune export --optuna`) so an atune study opens in optuna-dashboard and the
//!   whole Optuna viz stack with zero atune GUI code, and the **import** half
//!   (`atune import`, an Optuna-journal reader) so an Optuna study is read,
//!   resumed and tuned by atune ([interoperate with
//!   Optuna](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/)). The
//!   RDB-sqlite writer is the separate **`optuna-rdb`** feature (`= ["optuna-compat",
//!   "sqlite"]`): `atune export --optuna-rdb` writes Optuna's relational
//!   `sqlite:///…` `RDBStorage` database, its schema mirrored from Optuna 4.9.0's
//!   own output.
//! - **`remote`** — the network storage backend, in the [`remote`]
//!   module, re-exported as [`storage::RemoteStorage`](storage). A thin
//!   newline-delimited-JSON wire protocol over `std::net` TCP: `atune serve`
//!   wraps any storage and [`RemoteStorage`](storage) is a fourth backend that
//!   passes the same conformance suite. It is host-functional and **off by
//!   default**, so an ordinary wasm / `--no-default-features` build excludes it.
//!   An explicit `wasm32-unknown-unknown` plus `remote` build is compile-only:
//!   that target supplies `std::net` stubs whose TCP calls fail, not a browser
//!   transport. Needs no new dependency (only `serde_json`, already in the graph).
//!
//! - **`importance`** — in-house **PED-ANOVA** hyperparameter importance,
//!   in the [`importance`] module: a closed-form, fully deterministic
//!   [`param_importances`] over completed trials,
//!   matching Optuna's `PedAnovaImportanceEvaluator` to floating-point
//!   precision. In the facade rather than `atune_core` only because it wants a
//!   high-accuracy `erf` (`libm`); a default or `--no-default-features` build
//!   compiles neither.
//! - **`gp`** — the in-house **GP-EI** sampler, in the `atune::gp` module
//!   (only present with the feature, which is why this is not a link),
//!   re-exported as [`sampler::GpEi`](sampler). A Matérn-5/2 Gaussian process over
//!   the `[0, 1]^d` unit hypercube with a `faer` Cholesky and the numerically
//!   stable analytic **logEI** acquisition (Ament et al. 2023). Here rather than in
//!   `atune_core` for the same reason `cmaes` is: it pulls `faer`, so keeping it in
//!   the facade is what lets `atune_core` stay tiny and `wasm32`-green in every
//!   feature combination.
//! - **`pb2`** — the Population-Based Bandit scheduler; implies `gp`.
//! - **`carbs`** — the CARBS cost-aware Bayesian-optimization sampler; implies `gp`.
//! - **`diagnose`** — the advisory `atune doctor` engine; implies `importance`.
//! - **`optuna-rdb`** — Optuna RDB-SQLite export; implies `optuna-compat` and `sqlite`.
//!
//! The following name is reserved and currently a no-op until an adapter exists
//! `async`.
//!
//! # Status
//!
//! atune is RL-first. What exists is what is exported: the domain model;
//! [`MemStorage`], the flagship [`JournalStorage`](storage::JournalStorage)
//! (resume-by-replay, shared-fs safe), the `SqliteStorage` backend and
//! the network [`RemoteStorage`](storage) + `atune serve`; the
//! [`Random`], [`Grid`], [`Tpe`], [`Qmc`], the stateful
//! differential-evolution-Hyperband [`Dehb`], the in-house `Cmaes` and
//! the multi-objective [`Nsga2`] samplers with the [`pareto`] comparison layer; the
//! [`scheduler::MedianPruner`]/[`scheduler::AshaPruner`]/
//! [`scheduler::HyperbandPruner`] schedulers and the
//! [`scheduler::Patient`]/[`scheduler::WilcoxonPruner`] wrappers; the multi-seed
//! [`seed_protocol::SeedProtocol`] (CRN fans, aggregation, tune/test split);
//! `#[derive(Space)]` and the string DSL; the ask/tell study loop and subprocess
//! executor; Optuna journal import + journal and
//! RDB-sqlite export; in-house PED-ANOVA [`param_importances`]; the
//! in-loop real-time [`OnlineTuner`]; the [`open_storage`] spec front door
//! (`:memory:`/`*.atj`/`*.db`/`atune://`); the `run`/`ask`/`tell`/`best`/`trials`/
//! `export`/`import`/`serve`/`importance`/`doctor`/`top`/`report` CLI; and a Python
//! package (`atune_py`). No API is stable yet, except the cross-repository
//! subset the [stability
//! page](https://andrejorsula.github.io/atune/latest/project/versioning-and-stability/)
//! declares and `tests/facade_contract.rs` pins.

pub use atune_core;

// The crate root carries the prelude's own names (minus `Arc`), for callers
// who prefer `atune::Study` to a glob import, plus a few extras: `atune_core`,
// the user-attribute names, `open_storage`/`open_storage_read_only`, and
// `auto_sampler`.
// Every root sampler, scheduler, and storage name is also in the prelude (the
// catalog generator checks both directions). Anything larger belongs in a
// module below.
pub use atune_core::objective::{Objective, Outcome, TrialCtx};
pub use atune_core::online::{Mabc, OnlineTuner, PbtLite};
pub use atune_core::sampler::{Dehb, Grid, Nsga2, Nsga3, Qmc, Random, Sampler, Tpe};
pub use atune_core::scheduler::{
    AshaPruner, Decision, FanReportMode, FreezeThaw, HyperbandPruner, MedianPruner, NopScheduler,
    Patient, Pbt, Scheduler, WilcoxonPruner,
};
pub use atune_core::scheduler::{PopulationDecision, PopulationReport, PopulationReportMode};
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
/// use atune::prelude::*;
/// use atune::space::Assignment;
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
    pub use atune_core::online::{Mabc, OnlineTuner, PbtLite};
    pub use atune_core::sampler::{Dehb, Grid, Nsga2, Nsga3, Qmc, Random, Sampler, Tpe};
    pub use atune_core::scheduler::{
        AshaPruner, Decision, FanReportMode, FreezeThaw, HyperbandPruner, MedianPruner,
        NopScheduler, Patient, Pbt, Scheduler, WilcoxonPruner,
    };
    pub use atune_core::scheduler::{PopulationDecision, PopulationReport, PopulationReportMode};
    pub use atune_core::seed::Stream;
    pub use atune_core::seed_protocol::{Aggregate, Pairing, SeedProtocol};
    pub use atune_core::space::{Distribution, ParamSpec, ParamValue, Scale, Space, SpaceSchema};
    pub use atune_core::storage::{MemStorage, Storage};
    pub use atune_core::study::{
        Budget, Direction, Study, StudyConfig, StudyEvent, StudyObserver, StudyReader,
        StudySnapshot, StudyView, TracingObserver,
    };
    pub use atune_core::trial::{FrozenTrial, TrialState};
    /// The `#[derive(Space)]` macro, so `#[derive(Space)]` resolves from the
    /// prelude glob (the trait of the same name is re-exported just above).
    pub use atune_derive::Space;
}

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

/// In-loop online tuning: a real-time tuner that runs *inside* one training
/// run.
///
/// [`OnlineTuner`] adapts hyperparameters mid-run from the per-round return — the
/// clustered sliding-window UCB [`Mabc`] bandit or the [`PbtLite`]
/// scalar-perturbation policy — on an `O(clusters)`, allocation-free,
/// deadline-safe hot path. The honest ablation (online vs static vs PBT-lite over
/// a seed sweep) lives in `atune_bench`'s `online_oracle`.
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
    // `FreezeThaw` was exported at the crate root and from the prelude, so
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
        Perturb, Pow3Fit, REMAINING_FACTOR, RestartMode, RungLadder, RungOccupancy, RungTable,
        Scheduler, SchedulerState, TieBreak, WilcoxonPruner, WilcoxonReport, bracket_of,
        crc32_ieee, fit_pow3, is_promotable, wilcoxon_signed_rank, wilcoxon_worse,
    };
    pub use atune_core::scheduler::{PopulationDecision, PopulationReport, PopulationReportMode};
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
    /// the CLI and the TOML overlay.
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
    pub use atune_core::pareto::constraint;
    pub use atune_core::pareto::{
        CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, MAX_EXACT_HYPERVOLUME_DIM, Point,
        TrialConstraints, constrained_dominates, constraint_scope, crowding_distance, dominates,
        fast_non_dominated_sort, hssp, hypervolume, hypervolume_wfg, is_feasible, nadir_point,
        non_domination_ranks, pareto_front_indices, total_violation, worst_constraints,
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
    pub use atune_core::storage::finalization;
    pub use atune_core::storage::{
        AbandonRequest, AtomicImportStorage, ClaimRequest, ClaimTarget, Cursor,
        DEFAULT_OUTBOX_PAGE_MAX_BYTES, DEFAULT_OUTBOX_PAGE_MAX_RECORDS, FailStaleRequest,
        FailedOver, FailoverPolicy, FencedMutation, FencedMutationRequest,
        FinalizationAcquireRequest, FinalizationAdvanceRequest, FinalizationIntent,
        FinalizationObservation, FinalizationPhase, FinalizationToken, FinalizedStateRequest,
        ImportBatch, ImportBatchResult, ImportOutcome, ImportStudy, ImportTrial,
        ImportTrialOutcome, LeaseObservation, MemStorage, OutboxAdvanceRequest, OutboxCursor,
        OutboxEffect, OutboxEffectCompletion, OutboxEffectIntent, OutboxEffectKey, OutboxKey,
        OutboxPage, OutboxPageItem, OutboxPageRequest, OutboxPhase, OutboxRecord, ParamWrite,
        RenewRequest, ReplacementOutcome, ReplacementRestart, ReplacementSpec, ReservationOutcome,
        ReserveAndCreateRequest, ReserveOutcome, Scope, SnapshotConsistency, SnapshotRequest,
        StateBlob, Storage, StorageSnapshot, StudyCatalog, StudyCreateOutcome, StudyLoadOutcome,
        StudySummary, TerminalOutcome, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
        TrialReservation, append_terminal_trial, apply_import_batch, fail_over_stale,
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
        CHECKPOINT_BLOB_KIND, CHECKPOINT_BLOB_VERSION, TrialCheckpoints, checkpoint_scope,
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
        FrozenTrial, TrialDelta, TrialMeta, TrialRecord, TrialState, TrialTemplate,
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
